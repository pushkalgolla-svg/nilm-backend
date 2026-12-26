import os
import sys

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import time
import math
import json
import csv
import queue
import random
import sqlite3
import threading
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

import paho.mqtt.client as mqtt

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DELTA_I_THRESHOLD = float(os.getenv("DELTA_I_THRESHOLD", "0.15"))  # RMS current jump trigger (Amps)

DATASET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nilm_telemetry.db")

FEATURE_COLUMNS = [
    "current_rms",
    "delta_i",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "vibration_magnitude_g",
]

# Global trained model and metrics storage
trained_classifier: Optional[DecisionTreeClassifier] = None
model_metrics: Dict[str, Any] = {
    "accuracy": 0.0,
    "classes": [],
    "train_samples": 0,
    "test_samples": 0,
    "trained_at": None,
}

# Thread control & lock
stop_event = threading.Event()
data_lock = threading.Lock()

# MQTT & Security Configuration
MQTT_BROKER = os.getenv("MQTT_BROKER", "broker.hivemq.com")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC_TELEMETRY = "nilm/pushkal/telemetry"
MQTT_TOPIC_STATUS    = "nilm/pushkal/status"
MQTT_TOPIC_CONTROL   = "nilm/pushkal/control"
MQTT_TOPIC_ACK       = "nilm/pushkal/ack"
AUTH_TOKEN_EXPECTED  = os.getenv("NILM_CONTROL_SECRET") or os.getenv("AUTH_TOKEN_EXPECTED") or "nilm_sec_token_2026"
CUSTOM_SECRET_CONFIGURED = bool(os.getenv("NILM_CONTROL_SECRET") or os.getenv("AUTH_TOKEN_EXPECTED"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "https://nilm-frontend.vercel.app,http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if o.strip()
]

mqtt_client_instance = None
mqtt_status_info = {"connected": False, "error": None, "last_msg": None}
active_source: str = "wokwi"
session_start_time: float = time.time()


def _create_channel_state(source_key: str, device_id: str, mode_label: str) -> Dict[str, Any]:
    """Creates an isolated live telemetry, analytics, and breaker state container per edge source."""
    return {
        "source": source_key,
        "device_id": device_id,
        "edge_node": {
            "device_id": device_id,
            "status": "OFFLINE",
            "mode": mode_label,
            "firmware": "2.1.0",
            "last_seen": None,
            "free_heap_bytes": 0,
        },
        "breaker_status": "ARMED",
        "session_start_time": time.time(),
        "peak_demand_w": 0.0,
        "accumulated_energy_kwh": 0.0,
        "last_energy_calc_time": time.time(),
        "last_db_telemetry_save": 0.0,
        "appliance_runtimes_sec": {
            "Ceiling Fan": 0.0,
            "Electric Iron": 0.0,
            "Fast Charger": 0.0,
        },
        "event_history": [],
        "latest_data": {
            "timestamp": None,
            "mode": f"{source_key} ({device_id})",
            "breaker_status": "ARMED",
            "total_current_rms": 0.0,
            "delta_i": 0.0,
            "voltage_rms": 230.0,
            "imu": {
                "accel_x_g": 0.0,
                "accel_y_g": 0.0,
                "accel_z_g": 1.0,
                "gyro_x_dps": 0.0,
                "gyro_y_dps": 0.0,
                "gyro_z_dps": 0.0,
                "vibration_magnitude_g": 1.0,
            },
            "harmonics": {
                "source": "standby",
                "thd_pct": 0.9,
                "h1_pct": 100.0,
                "h3_pct": 0.8,
                "h5_pct": 0.4,
                "h7_pct": 0.2,
                "h9_pct": 0.1,
            },
            "ml_inference": {
                "predicted_appliance": "Standby",
                "confidence": 1.0,
                "model": "DecisionTreeClassifier (max_depth=5)",
                "last_inference_time": None,
            },
            "appliances": {
                "Ceiling Fan": {"current_rms": 0.0, "status": "OFF"},
                "Electric Iron": {"current_rms": 0.0, "status": "OFF"},
                "Fast Charger": {"current_rms": 0.0, "status": "OFF"},
            },
        },
    }


channels: Dict[str, Dict[str, Any]] = {
    "wokwi": _create_channel_state("wokwi", "esp32-wokwi-01", "WOKWI_SIMULATION"),
    "hardware": _create_channel_state("hardware", "esp32-hardware-01", "PHYSICAL_HARDWARE"),
}


def normalize_source(source: Optional[str]) -> str:
    """Resolves query/payload source identifiers to 'wokwi' or 'hardware'."""
    if not source:
        return active_source
    s = source.strip().lower()
    if s in ("hardware", "real", "physical", "esp32-hardware-01"):
        return "hardware"
    if s in ("wokwi", "sim", "simulation", "esp32-wokwi-01"):
        return "wokwi"
    return active_source


def resolve_source_from_payload(payload_dict: dict) -> str:
    """Determines whether an incoming MQTT payload originated from Wokwi or Physical Hardware."""
    device_id = str(payload_dict.get("device_id", "")).lower()
    mode = str(payload_dict.get("mode", "")).upper()
    if mode == "PHYSICAL_HARDWARE" or "hardware" in device_id or "real" in device_id:
        return "hardware"
    return "wokwi"

# -----------------------------------------------------------------------------
# SQLite Database Persistence Layer
# -----------------------------------------------------------------------------
def get_db_conn():
    """Returns a thread-safe connection to SQLite with a 10s busy timeout."""
    return sqlite3.connect(DB_PATH, timeout=10.0)


def init_db():
    """Initializes persistent SQLite database tables with WAL mode for concurrency."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    device_id TEXT,
                    current_rms REAL,
                    voltage REAL,
                    power_w REAL,
                    vib_mag REAL,
                    predicted_appliance TEXT,
                    breaker_status TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS events_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    device_id TEXT,
                    appliance TEXT,
                    current_a REAL,
                    delta_i_a REAL,
                    power_w REAL,
                    vibration_g REAL,
                    latency_us INTEGER,
                    status TEXT,
                    health_status TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    device_id TEXT,
                    command_id TEXT,
                    action TEXT,
                    operator TEXT,
                    status TEXT,
                    breaker_status TEXT,
                    execution_time_ms INTEGER
                )
            """)
            # Backwards-compatible migration for existing SQLite files
            try:
                cursor.execute("ALTER TABLE audit_commands ADD COLUMN device_id TEXT")
            except sqlite3.OperationalError:
                pass
            conn.commit()
            print(f"[SQLite] Database initialized at {DB_PATH} with WAL journal mode.")
    except Exception as e:
        print(f"[SQLite Init Error] {e}")


def load_events_from_db(limit: int = 50, device_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Loads existing persisted events to populate in-memory history on startup."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            if device_ids:
                placeholders = ",".join("?" for _ in device_ids)
                cursor.execute(f"""
                    SELECT id, timestamp, appliance, current_a, delta_i_a, power_w, vibration_g, latency_us, status, health_status
                    FROM events_log WHERE device_id IN ({placeholders}) ORDER BY id DESC LIMIT ?
                """, (*device_ids, limit))
            else:
                cursor.execute("""
                    SELECT id, timestamp, appliance, current_a, delta_i_a, power_w, vibration_g, latency_us, status, health_status
                    FROM events_log ORDER BY id DESC LIMIT ?
                """, (limit,))
            rows = cursor.fetchall()
            events = []
            for r in reversed(rows):
                events.append({
                    "id": r[0],
                    "timestamp": r[1],
                    "appliance": r[2],
                    "current_a": r[3],
                    "delta_i_a": r[4],
                    "power_w": r[5],
                    "vibration_g": r[6],
                    "latency_us": r[7],
                    "status": r[8],
                    "health_status": r[9]
                })
            return events
    except Exception as e:
        print(f"[SQLite Load Error] {e}")
        return []


def save_event_to_db(ev: Dict[str, Any]):
    """Persists a new appliance transition event to SQLite."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO events_log (timestamp, device_id, appliance, current_a, delta_i_a, power_w, vibration_g, latency_us, status, health_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ev.get("timestamp"), ev.get("device_id", "esp32-nilm-01"), ev.get("appliance"),
                ev.get("current_a"), ev.get("delta_i_a"), ev.get("power_w"),
                ev.get("vibration_g"), ev.get("latency_us"), ev.get("status"), ev.get("health_status")
            ))
            conn.commit()
    except Exception as e:
        print(f"[SQLite Save Event Error] {e}")


def save_telemetry_to_db(t: Dict[str, Any]):
    """Downsampled telemetry logger."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO telemetry_history (timestamp, device_id, current_rms, voltage, power_w, vib_mag, predicted_appliance, breaker_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                t.get("timestamp"), t.get("device_id", "esp32-nilm-01"), t.get("current_rms"),
                t.get("voltage", 230.0), t.get("power_w"), t.get("vib_mag"),
                t.get("predicted_appliance"), t.get("breaker_status")
            ))
            conn.commit()
    except Exception as e:
        print(f"[SQLite Save Telemetry Error] {e}")


def save_audit_command_to_db(cmd: Dict[str, Any]):
    """Persists an authenticated remote control execution record."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO audit_commands (timestamp, device_id, command_id, action, operator, status, breaker_status, execution_time_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                cmd.get("timestamp"), cmd.get("device_id", "esp32-wokwi-01"), cmd.get("command_id"), cmd.get("action"),
                cmd.get("operator", "SCADA_Operator"), cmd.get("status", "SUCCESS"),
                cmd.get("breaker_status", "ARMED"), cmd.get("execution_time_ms", 0)
            ))
            conn.commit()
    except Exception as e:
        print(f"[SQLite Save Audit Error] {e}")


def get_recent_audit_commands(limit: int = 15, device_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Retrieves recent remote breaker commands filtered optionally by device_id."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            if device_ids:
                placeholders = ",".join("?" for _ in device_ids)
                cursor.execute(f"""
                    SELECT id, timestamp, device_id, command_id, action, operator, status, breaker_status, execution_time_ms
                    FROM audit_commands WHERE device_id IN ({placeholders}) ORDER BY id DESC LIMIT ?
                """, (*device_ids, limit))
            else:
                cursor.execute("""
                    SELECT id, timestamp, device_id, command_id, action, operator, status, breaker_status, execution_time_ms
                    FROM audit_commands ORDER BY id DESC LIMIT ?
                """, (limit,))
            rows = cursor.fetchall()
            return [
                {
                    "id": r[0],
                    "timestamp": r[1],
                    "device_id": r[2],
                    "command_id": r[3],
                    "action": r[4],
                    "operator": r[5],
                    "status": r[6],
                    "breaker_status": r[7],
                    "execution_time_ms": r[8]
                }
                for r in rows
            ]
    except Exception as e:
        print(f"[SQLite Audit Query Error] {e}")
        return []


def get_db_metrics() -> Dict[str, Any]:
    """Returns row counts and database health."""
    try:
        with get_db_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM telemetry_history")
            t_count = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM events_log")
            e_count = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM audit_commands")
            a_count = cursor.fetchone()[0]
            return {
                "connected": True,
                "telemetry_rows": t_count,
                "events_rows": e_count,
                "audit_rows": a_count,
            }
    except Exception as e:
        return {"connected": False, "error": str(e)}


# -----------------------------------------------------------------------------
# Tariff & Financial Calculations
# -----------------------------------------------------------------------------
def get_tod_tariff_info() -> Dict[str, Any]:
    """Calculates Time-of-Day (ToD) tariff rate according to Indian utility benchmarks."""
    hour = datetime.now().hour
    if 18 <= hour < 22:
        slot = "PEAK"
        rate = 10.00
    elif 22 <= hour or hour < 6:
        slot = "OFF-PEAK"
        rate = 5.00
    else:
        slot = "NORMAL"
        rate = 7.50
    return {
        "rate_inr": rate,
        "slot": slot,
        "base_rate_inr": 7.50,
        "peak_rate_inr": 10.00,
        "off_peak_rate_inr": 5.00,
    }


TARIFF_INR_PER_KWH: float = 7.50
CARBON_FACTOR_KG_PER_KWH: float = 0.82


def calculate_health_score(vib_mag: float, appliance: str) -> Tuple[int, str, bool]:
    """
    Unified continuous Health Score formula:
    H = max(55, 100 - max(0, |a| - 1.10) * 220)
    Ensures 98-100% baseline when |a| <= 1.10 g, zero dead branches.
    """
    excess = max(0.0, vib_mag - 1.10)
    score = int(max(55, round(100.0 - excess * 220.0)))

    if appliance == "Ceiling Fan":
        if vib_mag >= 1.20:
            status = "Bearing Wear / Unbalanced Rotor Alert"
            fault = True
        elif vib_mag > 1.10:
            status = "Elevated Vibration / Motor Inspection Recommended"
            fault = False
        else:
            status = "Optimal Motor Condition"
            fault = False
    elif appliance == "Electric Iron":
        if vib_mag >= 1.15:
            status = "Abnormal Vibration on Thermal Load"
            fault = False
        else:
            status = "Optimal Thermal State"
            fault = False
    elif appliance == "Fast Charger":
        status = "Stable SMPS Regulation"
        fault = False
    else:
        status = "System Idle / Standby"
        fault = False
        score = 100

    return score, status, fault


def update_analytics_and_events(ch: Dict[str, Any], current_rms: float, voltage: float, delta_i: float, pred_label: str, vib_mag: float, latency_us: int):
    now_ts = time.time()
    dt_sec = max(0.0, now_ts - ch["last_energy_calc_time"])
    if dt_sec > 120.0:  # Cap large gaps
        dt_sec = 1.0
    dt_hours = dt_sec / 3600.0
    ch["last_energy_calc_time"] = now_ts

    power_w = current_rms * voltage
    if power_w > ch["peak_demand_w"]:
        ch["peak_demand_w"] = round(power_w, 1)

    # Accumulate duty cycle runtime for ON appliances in this channel
    for app_name, app_info in ch["latest_data"].get("appliances", {}).items():
        if app_info.get("status") == "ON" or app_info.get("state") == "ON":
            ch["appliance_runtimes_sec"][app_name] = ch["appliance_runtimes_sec"].get(app_name, 0.0) + dt_sec

    tod = get_tod_tariff_info()
    effective_rate = tod["rate_inr"]

    ch["accumulated_energy_kwh"] += (power_w / 1000.0) * dt_hours

    # Unified Predictive Maintenance Assessment
    health_score, anomaly_status, bearing_fault = calculate_health_score(vib_mag, pred_label)

    cost_inr = round(ch["accumulated_energy_kwh"] * effective_rate, 2)
    projected_monthly = round((power_w / 1000.0) * 24 * 30 * effective_rate, 2)
    carbon_kg = round(ch["accumulated_energy_kwh"] * CARBON_FACTOR_KG_PER_KWH, 4)
    carbon_g = round(carbon_kg * 1000, 1)

    potential_savings_hourly = round(((power_w / 1000.0) * (tod["peak_rate_inr"] - tod["off_peak_rate_inr"])), 2)

    total_session_sec = max(1.0, now_ts - ch["session_start_time"])
    duty_cycles = {}
    for app_name, sec_val in ch["appliance_runtimes_sec"].items():
        mins = int(sec_val // 60)
        hrs = int(mins // 60)
        rem_mins = mins % 60
        duty_cycles[app_name] = {
            "runtime_seconds": round(sec_val, 1),
            "runtime_str": f"{hrs}h {rem_mins}m" if hrs > 0 else f"{rem_mins}m {int(sec_val % 60)}s",
            "duty_cycle_pct": round(min(100.0, (sec_val / total_session_sec) * 100.0), 1),
        }

    # Log event if delta_i represents a state jump or first event
    ev_hist = ch["event_history"]
    if abs(delta_i) >= 0.15 or len(ev_hist) == 0:
        now_iso = datetime.now(timezone.utc).isoformat()
        new_ev = {
            "id": len(ev_hist) + 1,
            "device_id": ch["device_id"],
            "timestamp": now_iso,
            "appliance": pred_label,
            "current_a": round(current_rms, 2),
            "delta_i_a": round(delta_i, 2),
            "power_w": round(power_w, 1),
            "vibration_g": round(vib_mag, 3),
            "latency_us": latency_us,
            "status": "ACTIVE" if current_rms >= 0.18 else "STANDBY",
            "health_status": anomaly_status
        }
        ev_hist.append(new_ev)
        save_event_to_db(new_ev)
        if len(ev_hist) > 50:
            ev_hist.pop(0)

    is_hw = ch["source"] == "hardware"
    return {
        "energy_kwh": round(ch["accumulated_energy_kwh"], 5),
        "cost_inr": cost_inr,
        "tariff_rate_inr": effective_rate,
        "tod_tariff": tod,
        "potential_savings_hourly_inr": potential_savings_hourly,
        "duty_cycles": duty_cycles,
        "peak_demand_w": ch["peak_demand_w"],
        "projected_monthly_inr": projected_monthly,
        "carbon_kg": carbon_kg,
        "carbon_g": carbon_g,
        "predictive_maintenance": {
            "health_score": health_score,
            "anomaly_status": anomaly_status,
            "bearing_fault": bearing_fault,
            "vibration_severity": "High" if vib_mag >= 1.20 else ("Elevated" if vib_mag > 1.10 else "Normal"),
        },
        "edge_benchmark": {
            "inference_latency_us": latency_us,
            "free_heap_kb": round((ch["edge_node"].get("free_heap_bytes") or 0) / 1024.0, 1),
            "ram_usage_kb": 42.6,
            "flash_usage_kb": 184.2,
            "hardware": "DOIT ESP32 DEVKIT V1 (240MHz)" if is_hw else "ESP32 DevKit V1 (Wokwi)",
            "execution_location": "Physical Hardware (On-Chip)" if is_hw else "Edge Node (Wokwi on-chip)",
        }
    }


# -----------------------------------------------------------------------------
# MQTT & HTTPS Telemetry Ingestion
# -----------------------------------------------------------------------------
def process_mqtt_telemetry(payload_dict: dict):
    """Processes incoming telemetry and routes it to the isolated Wokwi or Hardware buffer."""
    now_iso = datetime.now(timezone.utc).isoformat()

    source_key = resolve_source_from_payload(payload_dict)
    ch = channels[source_key]

    # Extract electrical parameters (support flat or nested 'electrical')
    elec = payload_dict.get("electrical", {})
    current_rms = float(payload_dict.get("current_rms", elec.get("current_rms_a", 0.0)))
    delta_i = float(payload_dict.get("delta_i", elec.get("delta_i_a", 0.0)))
    voltage = float(payload_dict.get("voltage", elec.get("voltage_v", 230.0)))

    # Extract IMU parameters (support flat or nested 'imu')
    imu = payload_dict.get("imu", {})
    accel_x = float(payload_dict.get("accel_x", imu.get("accel_x_g", 0.0)))
    accel_y = float(payload_dict.get("accel_y", imu.get("accel_y_g", 0.0)))
    accel_z = float(payload_dict.get("accel_z", imu.get("accel_z_g", 1.0)))
    gyro_x = float(payload_dict.get("gyro_x", imu.get("gyro_x_dps", 0.0)))
    gyro_y = float(payload_dict.get("gyro_y", imu.get("gyro_y_dps", 0.0)))
    gyro_z = float(payload_dict.get("gyro_z", imu.get("gyro_z_dps", 0.0)))
    vib_mag = float(payload_dict.get("vibration_magnitude", imu.get("vibration_magnitude_g", 0.0)))
    if vib_mag == 0.0:
        vib_mag = round(math.sqrt(accel_x**2 + accel_y**2 + accel_z**2), 4)

    # Extract TinyML & Goertzel DFT Harmonics parameters
    tinyml = payload_dict.get("tinyml", {})
    predicted_appliance = payload_dict.get("predicted_appliance", tinyml.get("predicted_appliance", ""))
    confidence_val = float(payload_dict.get("confidence", tinyml.get("confidence", 1.0)))
    latency_us = int(payload_dict.get("inference_latency_us", tinyml.get("latency_us", 14)))
    state_event = payload_dict.get("state_event", tinyml.get("state_event", "STEADY_STATE"))

    has_live_harmonics = "thd_pct" in payload_dict or "h3_pct" in payload_dict
    harmonics_data = {
        "source": "esp32_goertzel_dft" if has_live_harmonics else "standby",
        "thd_pct": round(float(payload_dict.get("thd_pct", 0.9)), 1),
        "h1_pct": 100.0,
        "h3_pct": round(float(payload_dict.get("h3_pct", 0.8)), 1),
        "h5_pct": round(float(payload_dict.get("h5_pct", 0.4)), 1),
        "h7_pct": round(float(payload_dict.get("h7_pct", 0.2)), 1),
        "h9_pct": round(float(payload_dict.get("h9_pct", 0.1)), 1),
    }

    default_dev_id = "esp32-hardware-01" if source_key == "hardware" else "esp32-wokwi-01"
    device_id = payload_dict.get("device_id", default_dev_id)

    ch["device_id"] = device_id
    ch["edge_node"]["device_id"] = device_id
    ch["edge_node"]["last_seen"] = now_iso
    ch["edge_node"]["status"] = "ONLINE"
    if "mode" in payload_dict:
        ch["edge_node"]["mode"] = payload_dict["mode"]
    else:
        ch["edge_node"]["mode"] = "PHYSICAL_HARDWARE" if source_key == "hardware" else "WOKWI_SIMULATION"
    if "free_heap_bytes" in payload_dict:
        ch["edge_node"]["free_heap_bytes"] = payload_dict["free_heap_bytes"]

    imu_data = {
        "accel_x_g": accel_x, "accel_y_g": accel_y, "accel_z_g": accel_z,
        "gyro_x_dps": gyro_x, "gyro_y_dps": gyro_y, "gyro_z_dps": gyro_z,
        "vibration_magnitude_g": vib_mag,
    }

    if predicted_appliance and predicted_appliance.strip() not in ("", "Unknown"):
        pred_label = predicted_appliance.strip()
        confidence = confidence_val
        model_source = "TinyML ESP32 (inference.h)"
    else:
        pred_label, confidence = run_live_inference(current_rms, delta_i, imu_data)
        model_source = "DecisionTreeClassifier (Cloud)"

    if "breaker_status" in payload_dict:
        ch["breaker_status"] = payload_dict["breaker_status"]

    classified_apps = apply_inference_to_appliances(pred_label, current_rms, imu_data, ch["breaker_status"])
    analytics = update_analytics_and_events(ch, current_rms, voltage, delta_i, pred_label, vib_mag, latency_us)

    with data_lock:
        ch["latest_data"]["timestamp"] = now_iso
        ch["latest_data"]["mode"] = f"{source_key} ({device_id})"
        ch["latest_data"]["breaker_status"] = ch["breaker_status"]
        ch["latest_data"]["total_current_rms"] = round(current_rms, 3)
        ch["latest_data"]["delta_i"] = round(delta_i, 3)
        ch["latest_data"]["voltage_rms"] = round(voltage, 1)
        ch["latest_data"]["appliances"] = classified_apps
        ch["latest_data"]["imu"] = imu_data
        ch["latest_data"]["harmonics"] = harmonics_data
        ch["latest_data"]["analytics"] = analytics
        ch["latest_data"]["predictive_maintenance"] = analytics["predictive_maintenance"]
        ch["latest_data"]["edge_benchmark"] = analytics["edge_benchmark"]
        ch["latest_data"]["ml_inference"] = {
            "predicted_appliance": pred_label,
            "confidence": round(confidence, 3),
            "model": model_source,
            "last_inference_time": now_iso,
        }

    # Downsampled database persistence (every 5 seconds or whenever event occurs)
    now_sec = time.time()
    if abs(delta_i) >= 0.15 or (now_sec - ch["last_db_telemetry_save"] >= 5.0):
        ch["last_db_telemetry_save"] = now_sec
        save_telemetry_to_db({
            "timestamp": now_iso,
            "device_id": device_id,
            "current_rms": current_rms,
            "voltage": voltage,
            "power_w": round(current_rms * voltage, 1),
            "vib_mag": vib_mag,
            "predicted_appliance": pred_label,
            "breaker_status": ch["breaker_status"]
        })

    print(f"[MQTT {source_key.upper()}] Node: {device_id} | I: {current_rms:.2f}A | dI: {delta_i:+.2f}A | {state_event} -> {pred_label} ({confidence*100:.1f}%)")


def on_mqtt_connect(client, userdata, flags, reason_code, properties=None):
    mqtt_status_info["connected"] = True
    mqtt_status_info["rc"] = str(reason_code)
    print(f"[MQTT] Connected to {MQTT_BROKER}:{MQTT_PORT} (rc={reason_code})")
    client.subscribe(MQTT_TOPIC_TELEMETRY)
    client.subscribe(MQTT_TOPIC_STATUS)
    client.subscribe(MQTT_TOPIC_ACK)
    print(f"[MQTT] Subscribed to {MQTT_TOPIC_TELEMETRY}, {MQTT_TOPIC_STATUS}, {MQTT_TOPIC_ACK}")


def on_mqtt_message(client, userdata, msg):
    try:
        raw_str = msg.payload.decode("utf-8")
        mqtt_status_info["last_msg"] = raw_str
        payload_dict = json.loads(raw_str)
        if isinstance(payload_dict, str):
            payload_dict = {"status": payload_dict}
        elif not isinstance(payload_dict, dict):
            return

        source_key = resolve_source_from_payload(payload_dict)
        ch = channels[source_key]

        if msg.topic == MQTT_TOPIC_STATUS:
            # Handle node birth or Last-Will-and-Testament death per channel
            node_status = payload_dict.get("status", "ONLINE")
            ch["edge_node"]["status"] = node_status
            ch["edge_node"]["last_seen"] = datetime.now(timezone.utc).isoformat()
            if "device_id" in payload_dict:
                ch["device_id"] = payload_dict["device_id"]
                ch["edge_node"]["device_id"] = payload_dict["device_id"]
            if "mode" in payload_dict:
                ch["edge_node"]["mode"] = payload_dict["mode"]
            if "free_heap" in payload_dict:
                ch["edge_node"]["free_heap_bytes"] = payload_dict["free_heap"]
            print(f"[MQTT NODE STATUS] {source_key} ({ch['device_id']}) is now {node_status}")

        elif msg.topic == MQTT_TOPIC_ACK:
            # Handle remote command execution acknowledgment per channel
            cmd_id = payload_dict.get("command_id", "unknown")
            action = payload_dict.get("action", "")
            status = payload_dict.get("status", "SUCCESS")
            exec_ms = payload_dict.get("execution_time_ms", 0)
            if "breaker_status" in payload_dict:
                ch["breaker_status"] = payload_dict["breaker_status"]
                with data_lock:
                    ch["latest_data"]["breaker_status"] = ch["breaker_status"]
            print(f"[MQTT COMMAND ACK] {source_key} Command {cmd_id} ({action}) completed: {status} in {exec_ms}ms")

        elif msg.topic == MQTT_TOPIC_TELEMETRY:
            process_mqtt_telemetry(payload_dict)

    except Exception as e:
        mqtt_status_info["error"] = str(e)
        print(f"[MQTT Error] Failed to parse message on {msg.topic}: {e}")


def start_mqtt_subscriber():
    global mqtt_client_instance
    try:
        mqtt_client_instance = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        mqtt_client_instance.on_connect = on_mqtt_connect
        mqtt_client_instance.on_message = on_mqtt_message
        mqtt_client_instance.connect(MQTT_BROKER, MQTT_PORT, 60)
        mqtt_client_instance.loop_start()
        print(f"[MQTT] Subscriber thread started -> {MQTT_BROKER}:{MQTT_PORT}")
    except Exception as e:
        mqtt_status_info["error"] = str(e)
        print(f"[MQTT Error] Failed to start subscriber: {e}")


# -----------------------------------------------------------------------------
# Synthetic Baseline Data Generator (ensures dataset.csv has balanced classes)
# -----------------------------------------------------------------------------
def ensure_baseline_dataset(min_samples_per_class: int = 25):
    """
    Checks dataset.csv. If missing or underpopulated, generates a balanced
    multi-sensor fusion dataset capturing realistic electrical & MPU6050 vibration
    characteristics for Fan, Iron, Charger, and Standby states.
    """
    existing_rows = []
    if os.path.exists(DATASET_FILE):
        try:
            with open(DATASET_FILE, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_rows = list(reader)
        except Exception:
            existing_rows = []

    if len(existing_rows) >= (min_samples_per_class * 4):
        return

    print(f"[Dataset] Populating baseline dataset.csv with {min_samples_per_class * 4} sensor fusion samples...")

    classes_config = [
        ("Standby", (0.02, 0.08), (0.0, 0.05), (0.002, 0.005), (0.002, 0.005), (0.998, 1.002), (0.02, 0.05), (0.02, 0.05), (0.02, 0.05)),
        ("Ceiling Fan", (0.35, 0.42), (0.32, 0.40), (0.10, 0.16), (0.12, 0.18), (0.95, 1.02), (2.0, 3.2), (-2.2, -1.2), (3.0, 4.5)),
        ("Electric Iron", (5.40, 5.85), (5.10, 5.75), (0.01, 0.03), (-0.02, 0.02), (0.98, 1.02), (0.1, 0.3), (-0.2, 0.2), (0.0, 0.2)),
        ("Fast Charger", (0.20, 0.26), (0.18, 0.25), (0.004, 0.008), (0.004, 0.008), (0.995, 1.005), (0.04, 0.08), (0.04, 0.08), (0.04, 0.08)),
    ]

    new_rows = []
    base_time = datetime.now(timezone.utc)

    for label, i_rng, d_rng, ax_rng, ay_rng, az_rng, gx_rng, gy_rng, gz_rng in classes_config:
        for _ in range(min_samples_per_class):
            c_rms = round(random.uniform(*i_rng), 3)
            d_i = round(random.uniform(*d_rng), 3)
            ax = round(random.uniform(*ax_rng), 4)
            ay = round(random.uniform(*ay_rng), 4)
            az = round(random.uniform(*az_rng), 4)
            gx = round(random.uniform(*gx_rng), 2)
            gy = round(random.uniform(*gy_rng), 2)
            gz = round(random.uniform(*gz_rng), 2)
            v_mag = round(math.sqrt(ax**2 + ay**2 + az**2), 4)

            new_rows.append({
                "timestamp": base_time.isoformat(),
                "current_rms": c_rms,
                "delta_i": d_i,
                "accel_x_g": ax,
                "accel_y_g": ay,
                "accel_z_g": az,
                "gyro_x_dps": gx,
                "gyro_y_dps": gy,
                "gyro_z_dps": gz,
                "vibration_magnitude_g": v_mag,
                "label": label,
            })

    fieldnames = [
        "timestamp", "current_rms", "delta_i",
        "accel_x_g", "accel_y_g", "accel_z_g",
        "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
        "vibration_magnitude_g", "label"
    ]
    with open(DATASET_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print(f"[Dataset] Baseline dataset created: {len(new_rows)} samples across 4 appliance classes.")


# -----------------------------------------------------------------------------
# Confusion Matrix & Model Evaluation Report Utility
# -----------------------------------------------------------------------------
def print_confusion_matrix_report(y_true: List[str], y_pred: List[str], labels: List[str], accuracy: float):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    col_width = max(len(l) for l in labels) + 2

    print("\n" + "=" * 74)
    print(" [REPORT] AIoT NILM DECISION TREE CLASSIFIER - EVALUATION REPORT")
    print("=" * 74)
    print(f" Model Architecture:       Scikit-Learn DecisionTreeClassifier (max_depth=5)")
    print(f" Evaluation Test Accuracy: {accuracy * 100:.2f}%\n")

    print(" --- CONFUSION MATRIX ---")
    title_cell = "True / Pred"
    header = f"{title_cell:<{col_width}}" + "".join(f"{lbl:>{col_width}}" for lbl in labels)
    print(" " + header)
    print(" " + "-" * len(header))

    for i, true_label in enumerate(labels):
        row_str = f" {true_label:<{col_width-1}}" + "".join(f"{cm[i][j]:>{col_width}}" for j in range(len(labels)))
        print(row_str)

    print("\n --- CLASSIFICATION PERFORMANCE METRICS ---")
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    for line in report.splitlines():
        print("  " + line)
    print("=" * 74 + "\n")


# -----------------------------------------------------------------------------
# Train Decision Tree on Startup
# -----------------------------------------------------------------------------
def train_decision_tree() -> Tuple[DecisionTreeClassifier, float]:
    ensure_baseline_dataset()

    X_data = []
    y_data = []

    with open(DATASET_FILE, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                features = [float(row[col]) for col in FEATURE_COLUMNS]
                label = row["label"].strip()
                if label:
                    X_data.append(features)
                    y_data.append(label)
            except (ValueError, KeyError):
                continue

    if len(X_data) < 10:
        raise ValueError("Insufficient data in dataset.csv to train model.")

    X = np.array(X_data, dtype=np.float32)
    y = np.array(y_data)

    unique_classes = [str(c) for c in sorted(list(set(y_data)))]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_split=2,
        random_state=42
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    print_confusion_matrix_report(y_test.tolist(), y_pred.tolist(), unique_classes, acc)

    global trained_classifier
    trained_classifier = clf
    model_metrics["accuracy"] = round(acc, 4)
    model_metrics["classes"] = list(unique_classes)
    model_metrics["train_samples"] = int(len(X_train))
    model_metrics["test_samples"] = int(len(X_test))
    model_metrics["trained_at"] = datetime.now(timezone.utc).isoformat()

    return clf, acc


# -----------------------------------------------------------------------------
# Simulated MPU6050 Vibration Snapshot
# -----------------------------------------------------------------------------
def generate_mpu6050_snapshot(current_rms: float, delta_i: float) -> Dict[str, float]:
    abs_delta = abs(delta_i)

    if abs_delta >= 4.0 or current_rms >= 4.0:
        ax = round(random.gauss(0.015, 0.01), 4)
        ay = round(random.gauss(-0.012, 0.01), 4)
        az = round(random.gauss(1.002, 0.015), 4)
        gx = round(random.gauss(0.12, 0.2), 2)
        gy = round(random.gauss(-0.08, 0.2), 2)
        gz = round(random.gauss(0.02, 0.15), 2)
    elif 0.25 <= abs_delta < 4.0 or 0.25 <= current_rms < 1.5:
        ax = round(random.gauss(0.125, 0.03), 4)
        ay = round(random.gauss(0.148, 0.03), 4)
        az = round(random.gauss(0.975, 0.025), 4)
        gx = round(random.gauss(2.4, 0.6), 2)
        gy = round(random.gauss(-1.7, 0.5), 2)
        gz = round(random.gauss(3.9, 0.8), 2)
    elif 0.10 <= abs_delta < 0.25 or 0.10 <= current_rms < 0.30:
        ax = round(random.gauss(0.005, 0.006), 4)
        ay = round(random.gauss(0.005, 0.006), 4)
        az = round(random.gauss(1.001, 0.008), 4)
        gx = round(random.gauss(0.06, 0.08), 2)
        gy = round(random.gauss(0.04, 0.08), 2)
        gz = round(random.gauss(0.05, 0.08), 2)
    else:
        ax = round(random.gauss(0.002, 0.004), 4)
        ay = round(random.gauss(0.002, 0.004), 4)
        az = round(random.gauss(1.000, 0.005), 4)
        gx = round(random.gauss(0.02, 0.04), 2)
        gy = round(random.gauss(0.02, 0.04), 2)
        gz = round(random.gauss(0.02, 0.04), 2)

    vibration_mag = round(math.sqrt(ax**2 + ay**2 + az**2), 4)

    return {
        "accel_x_g": ax,
        "accel_y_g": ay,
        "accel_z_g": az,
        "gyro_x_dps": gx,
        "gyro_y_dps": gy,
        "gyro_z_dps": gz,
        "vibration_magnitude_g": vibration_mag,
    }


# -----------------------------------------------------------------------------
# Real-Time Decision Tree Inference Handler
# -----------------------------------------------------------------------------
def run_live_inference(total_current: float, delta_i: float, imu_data: Dict[str, float]) -> Tuple[str, float]:
    global trained_classifier
    if trained_classifier is None:
        return "Unknown", 0.0

    features = [
        total_current,
        delta_i,
        imu_data.get("accel_x_g", 0.0),
        imu_data.get("accel_y_g", 0.0),
        imu_data.get("accel_z_g", 1.0),
        imu_data.get("gyro_x_dps", 0.0),
        imu_data.get("gyro_y_dps", 0.0),
        imu_data.get("gyro_z_dps", 0.0),
        imu_data.get("vibration_magnitude_g", 1.0),
    ]

    features_arr = np.array([features], dtype=np.float32)
    pred_label = trained_classifier.predict(features_arr)[0]
    try:
        probs = trained_classifier.predict_proba(features_arr)[0]
        confidence = float(np.max(probs))
    except Exception:
        confidence = 1.0

    return pred_label, confidence


def apply_inference_to_appliances(pred_label: str, total_current: float, imu_data: Optional[Dict[str, float]] = None, current_breaker_status: str = "ARMED"):
    """
    Combinatorial NILM load decomposition across concurrent appliances.
    """
    new_appliances = {
        "Ceiling Fan": {"current_rms": 0.0, "status": "OFF"},
        "Electric Iron": {"current_rms": 0.0, "status": "OFF"},
        "Fast Charger": {"current_rms": 0.0, "status": "OFF"},
    }

    if total_current < 0.10 or current_breaker_status == "TRIPPED":
        return new_appliances

    gyro_y = imu_data.get("gyro_y_dps", 0.0) if imu_data else 0.0
    has_motor_vibration = (gyro_y <= -0.58)

    # 1. High Thermal Heating Load (Electric Iron) >= 4.50 A
    if total_current >= 4.50:
        new_appliances["Electric Iron"]["status"] = "ON"
        new_appliances["Electric Iron"]["current_rms"] = 5.50
        remaining_current = total_current - 5.50

        if has_motor_vibration or remaining_current >= 0.35:
            new_appliances["Ceiling Fan"]["status"] = "ON"
            new_appliances["Ceiling Fan"]["current_rms"] = 0.38
            remaining_current -= 0.38

        if remaining_current >= 0.18:
            new_appliances["Fast Charger"]["status"] = "ON"
            new_appliances["Fast Charger"]["current_rms"] = 0.22

    # 2. Composite Fan + Charger Load >= 0.55 A
    elif total_current >= 0.55:
        if has_motor_vibration:
            new_appliances["Ceiling Fan"]["status"] = "ON"
            new_appliances["Ceiling Fan"]["current_rms"] = 0.38
            new_appliances["Fast Charger"]["status"] = "ON"
            new_appliances["Fast Charger"]["current_rms"] = round(total_current - 0.38, 2)
        else:
            new_appliances["Fast Charger"]["status"] = "ON"
            new_appliances["Fast Charger"]["current_rms"] = round(min(total_current, 0.40), 2)

    # 3. Single Sub-load (0.18 A to 0.55 A)
    elif total_current >= 0.18:
        if has_motor_vibration or pred_label == "Ceiling Fan":
            new_appliances["Ceiling Fan"]["status"] = "ON"
            new_appliances["Ceiling Fan"]["current_rms"] = round(total_current, 2)
        else:
            new_appliances["Fast Charger"]["status"] = "ON"
            new_appliances["Fast Charger"]["current_rms"] = round(total_current, 2)

    return new_appliances


# -----------------------------------------------------------------------------
# Lifespan Handler: Train Scikit-Learn Model & Init SQLite
# -----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global trained_classifier
    stop_event.clear()

    # 1. Initialize SQLite Database and load recent events per source channel
    init_db()
    wokwi_loaded = load_events_from_db(50, ["esp32-wokwi-01", "esp32-nilm-01"])
    hw_loaded = load_events_from_db(50, ["esp32-hardware-01"])
    if wokwi_loaded:
        channels["wokwi"]["event_history"] = wokwi_loaded
    if hw_loaded:
        channels["hardware"]["event_history"] = hw_loaded
    if wokwi_loaded or hw_loaded:
        print(f"[SQLite] Restored events -> Wokwi: {len(wokwi_loaded)}, Hardware: {len(hw_loaded)}")

    # 2. Train Decision Tree Model on dataset.csv upon startup
    try:
        trained_classifier, _ = train_decision_tree()
    except Exception as e:
        print(f"[Error] Failed to train Decision Tree: {e}")

    # 3. Start MQTT subscriber (always, listens for ESP32 telemetry via MQTT)
    start_mqtt_subscriber()

    yield

    # Shutdown
    stop_event.set()
    if mqtt_client_instance:
        mqtt_client_instance.loop_stop()
        mqtt_client_instance.disconnect()


# -----------------------------------------------------------------------------
# FastAPI App & Endpoints
# -----------------------------------------------------------------------------
app = FastAPI(
    title="AIoT NILM Cloud Edge Backend with TinyML & SQLite",
    description="Multi-Sensor Fusion NILM with on-chip Decision Tree and persistent SQLite telemetry",
    version="2.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Device-Key"],
)


def _build_sources_summary() -> Dict[str, Any]:
    """Returns live online/standby status and summary telemetry for both Wokwi and Real Hardware."""
    now_ts = time.time()
    summary: Dict[str, Any] = {"active_source": active_source}
    for key, ch in channels.items():
        node = ch["edge_node"]
        last_seen_iso = node.get("last_seen") or ch["latest_data"].get("timestamp")
        is_fresh = False
        if last_seen_iso:
            try:
                seen_dt = datetime.fromisoformat(last_seen_iso.replace("Z", "+00:00"))
                is_fresh = (now_ts - seen_dt.timestamp()) < 25.0
            except Exception:
                is_fresh = False
        computed_status = "ONLINE" if (node.get("status") == "ONLINE" and is_fresh) else "OFFLINE"
        summary[key] = {
            "device_id": ch["device_id"],
            "status": computed_status,
            "mode": node.get("mode"),
            "last_seen": last_seen_iso,
            "total_current_a": ch["latest_data"].get("total_current_rms", 0.0),
            "predicted_appliance": ch["latest_data"].get("ml_inference", {}).get("predicted_appliance", "Standby"),
            "breaker_status": ch["breaker_status"],
        }
    return summary


@app.get("/")
def read_root():
    ch = channels[active_source]
    return {
        "status": "online",
        "service": "AIoT NILM Edge Node with Decision Tree Classifier & SQLite",
        "active_source": active_source,
        "custom_secret_configured": CUSTOM_SECRET_CONFIGURED,
        "delta_i_threshold_a": DELTA_I_THRESHOLD,
        "model_accuracy": f"{model_metrics.get('accuracy', 0) * 100:.2f}%",
        "classes": model_metrics.get("classes", []),
        "edge_node": ch["edge_node"],
        "sources": _build_sources_summary(),
    }


@app.get("/health")
def health_check():
    """Waking and database diagnostics endpoint for Render cold-start handling."""
    db_metrics = get_db_metrics()
    return {
        "status": "healthy",
        "waking": False,
        "service": "NILM Cloud Backend & SQLite",
        "custom_secret_configured": CUSTOM_SECRET_CONFIGURED,
        "database": db_metrics,
        "mqtt": {
            "connected": mqtt_client_instance.is_connected() if mqtt_client_instance else False,
            "broker": f"{MQTT_BROKER}:{MQTT_PORT}",
            "edge_node_status": channels[active_source]["edge_node"].get("status", "OFFLINE"),
            "sources": _build_sources_summary(),
        },
        "model_loaded": trained_classifier is not None,
        "uptime_seconds": round(time.time() - session_start_time, 1)
    }


class SourceSwitchPayload(BaseModel):
    source: str = Field(..., description="Active telemetry source: wokwi or hardware")


@app.post("/api/source")
def switch_active_source(payload: SourceSwitchPayload):
    """Switches the backend's default telemetry/control source between Wokwi and Real Hardware."""
    global active_source
    src = payload.source.strip().lower()
    if src not in ("wokwi", "hardware"):
        raise HTTPException(status_code=400, detail="Source must be 'wokwi' or 'hardware'.")
    active_source = src
    return {
        "status": "success",
        "active_source": active_source,
        "sources": _build_sources_summary(),
    }


@app.post("/api/telemetry")
def ingest_https_telemetry(
    payload: Dict[str, Any],
    x_device_key: Optional[str] = Header(None, alias="X-Device-Key")
):
    """
    Authenticated HTTPS ingestion endpoint for physical ESP32 hardware
    when bypassing public MQTT brokers.
    """
    expected_device_key = os.getenv("NILM_DEVICE_KEY") or AUTH_TOKEN_EXPECTED
    if not x_device_key or x_device_key != expected_device_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Device-Key.")
    process_mqtt_telemetry(payload)
    src = resolve_source_from_payload(payload)
    return {
        "status": "ingested",
        "source": src,
        "breaker_status": channels[src]["breaker_status"],
    }


class ControlPayload(BaseModel):
    command: str = Field(..., description="Control command: TRIP or RESET")
    auth_token: str = Field(..., min_length=4, description="Required control authentication token")
    command_id: Optional[str] = Field(None, description="Optional command ID for idempotency")
    operator: Optional[str] = Field("SCADA_Operator", description="Operator identity")
    source: Optional[str] = Field(None, description="Target source channel: wokwi or hardware")


@app.post("/api/control")
def send_control_command(payload: ControlPayload):
    """
    Two-Way IoT Cloud-to-Edge Remote Load Shedding.
    Authenticates token and sends targeted remote breaker trip/reset commands over MQTT.
    """
    if payload.auth_token != AUTH_TOKEN_EXPECTED:
        raise HTTPException(status_code=401, detail="Unauthorized control token.")

    src = normalize_source(payload.source)
    ch = channels[src]

    cmd = payload.command.upper().strip()
    if cmd in ("TRIP", "SHED"):
        ch["breaker_status"] = "TRIPPED"
        action = "TRIP"
    else:
        ch["breaker_status"] = "ARMED"
        action = "RESET"

    cmd_id = payload.command_id or f"cmd_{int(time.time() * 1000) % 1000000:06d}"
    now_iso = datetime.now(timezone.utc).isoformat()

    # Dispatch targeted structured JSON to MQTT control topic
    control_msg = {
        "command_id": cmd_id,
        "action": action,
        "target": "RELAY_MAIN",
        "target_device_id": ch["device_id"],
        "source": src,
        "auth_token": payload.auth_token,
        "operator": payload.operator,
        "timestamp": int(time.time())
    }

    if mqtt_client_instance and mqtt_client_instance.is_connected():
        try:
            mqtt_client_instance.publish(MQTT_TOPIC_CONTROL, json.dumps(control_msg))
            print(f"[CONTROL -> {src.upper()}] Dispatched MQTT command: {control_msg}")
        except Exception as e:
            print(f"[CONTROL Error] Failed to publish MQTT control message: {e}")

    with data_lock:
        ch["latest_data"]["breaker_status"] = ch["breaker_status"]

    # Persist in SQLite audit log tagged with target device_id
    audit_record = {
        "timestamp": now_iso,
        "device_id": ch["device_id"],
        "command_id": cmd_id,
        "action": f"{action} ({src})",
        "operator": payload.operator,
        "status": "DISPATCHED",
        "breaker_status": ch["breaker_status"],
        "execution_time_ms": 2
    }
    save_audit_command_to_db(audit_record)

    return {
        "status": "success",
        "source": src,
        "target_device_id": ch["device_id"],
        "command_id": cmd_id,
        "command": action,
        "breaker_status": ch["breaker_status"],
        "timestamp": now_iso
    }


def _source_device_ids(src: str) -> List[str]:
    return ["esp32-wokwi-01", "esp32-nilm-01"] if src == "wokwi" else ["esp32-hardware-01"]


@app.get("/api/audit-commands")
def get_audit_log(source: Optional[str] = None):
    """Returns recent remote load-shedding and breaker actuation audit records filtered by source."""
    src = normalize_source(source)
    return get_recent_audit_commands(20, _source_device_ids(src))


@app.get("/api/events")
def get_persisted_events(source: Optional[str] = None):
    """Returns historical appliance transition events from SQLite filtered by source."""
    src = normalize_source(source)
    return load_events_from_db(50, _source_device_ids(src))


@app.get("/api/status")
def get_status(source: Optional[str] = None):
    """Returns live telemetry for the requested source ('wokwi' or 'hardware') plus dual-source health summary."""
    src = normalize_source(source)
    ch = channels[src]
    with data_lock:
        data = ch["latest_data"]
        voltage = data.get("voltage_rms", 230.0)
        total_current = data.get("total_current_rms", 0.0)
        total_power = round(total_current * voltage, 2)

        appliance_details = {}
        appliance_states = {}
        for name, details in data.get("appliances", {}).items():
            current = details.get("current_rms", 0.0)
            status = details.get("status", "UNKNOWN")
            power_w = round(current * voltage, 2)
            appliance_states[name] = status
            appliance_details[name] = {
                "state": status,
                "current_rms_a": current,
                "power_w": power_w,
            }

        tod_info = data.get("analytics", {}).get("tod_tariff", get_tod_tariff_info())
        duty_cycles = data.get("analytics", {}).get("duty_cycles", {})

        return {
            "timestamp": data.get("timestamp"),
            "active_source": src,
            "sources": _build_sources_summary(),
            "mode": data.get("mode"),
            "edge_node": ch["edge_node"],
            "breaker_status": data.get("breaker_status", ch["breaker_status"]),
            "peak_demand_kw": round(ch["peak_demand_w"] / 1000.0, 3),
            "tod_tariff": tod_info,
            "duty_cycles": duty_cycles,
            "voltage_v": voltage,
            "total_current_a": total_current,
            "delta_i_a": data.get("delta_i", 0.0),
            "total_power_w": total_power,
            "imu": data.get("imu", {
                "accel_x_g": 0.0,
                "accel_y_g": 0.0,
                "accel_z_g": 1.0,
                "gyro_x_dps": 0.0,
                "gyro_y_dps": 0.0,
                "gyro_z_dps": 0.0,
                "vibration_magnitude_g": 1.0,
            }),
            "harmonics": data.get("harmonics", {
                "source": "standby",
                "thd_pct": 0.9,
                "h1_pct": 100.0,
                "h3_pct": 0.8,
                "h5_pct": 0.4,
                "h7_pct": 0.2,
                "h9_pct": 0.1,
            }),
            "analytics": data.get("analytics", {
                "energy_kwh": 0.0,
                "cost_inr": 0.0,
                "tariff_rate_inr": TARIFF_INR_PER_KWH,
                "projected_monthly_inr": 0.0,
                "carbon_kg": 0.0,
                "carbon_g": 0.0,
                "tod_tariff": tod_info,
                "potential_savings_hourly_inr": 0.0,
                "duty_cycles": duty_cycles,
                "peak_demand_w": ch["peak_demand_w"],
            }),
            "predictive_maintenance": data.get("predictive_maintenance", {
                "health_score": 100,
                "anomaly_status": "System Idle / Optimal",
                "bearing_fault": False,
                "vibration_severity": "Normal",
            }),
            "edge_benchmark": data.get("edge_benchmark", {
                "inference_latency_us": 14,
                "free_heap_kb": 0.0,
                "ram_usage_kb": 42.6,
                "flash_usage_kb": 184.2,
                "hardware": "DOIT ESP32 DEVKIT V1 (240MHz)" if src == "hardware" else "ESP32 DevKit V1 (Wokwi)",
                "execution_location": "Physical Hardware (On-Chip)" if src == "hardware" else "Edge Node (Wokwi on-chip)",
            }),
            "recent_events": ch["event_history"][-20:],
            "recent_audits": get_recent_audit_commands(5, _source_device_ids(src)),
            "ml_inference": data.get("ml_inference"),
            "model_metrics": model_metrics,
            "appliance_states": appliance_states,
            "appliances": appliance_details,
        }


@app.get("/api/export-csv")
def export_csv_report(source: Optional[str] = None):
    """Generates and downloads a CSV audit report of logged NILM appliance events for the selected source."""
    from fastapi.responses import Response
    import io

    src = normalize_source(source)
    ch = channels[src]
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Event ID", "Source", "Device ID", "Timestamp (UTC)", "Appliance Detected",
        "Current (A)", "Delta-I (A)", "Active Power (W)",
        "Vibration Magnitude (g)", "Edge Latency (us)",
        "State", "Diagnostic Health Status"
    ])
    with data_lock:
        for ev in ch["event_history"]:
            writer.writerow([
                ev.get("id"), src, ev.get("device_id", ch["device_id"]),
                ev.get("timestamp"), ev.get("appliance"),
                ev.get("current_a"), ev.get("delta_i_a"), ev.get("power_w"),
                ev.get("vibration_g"), ev.get("latency_us"),
                ev.get("status"), ev.get("health_status")
            ])

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=nilm_audit_{src}.csv"}
    )


@app.get("/api/model")
def get_model_details():
    """Returns trained Decision Tree parameters and performance metrics."""
    return {
        "model": "DecisionTreeClassifier",
        "criterion": "gini",
        "max_depth": 5,
        "accuracy": model_metrics.get("accuracy"),
        "classes": model_metrics.get("classes"),
        "feature_columns": FEATURE_COLUMNS,
        "train_samples": model_metrics.get("train_samples"),
        "test_samples": model_metrics.get("test_samples"),
        "trained_at": model_metrics.get("trained_at"),
    }


if __name__ == "__main__":
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
