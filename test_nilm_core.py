"""
Unit & Integration Test Suite for AIoT NILM Backend (backend.py)
Directly imports and verifies production backend logic:
- Real Health Score formula (calculate_health_score)
- Combinatorial multi-appliance load decomposition (apply_inference_to_appliances)
- Dual-source isolation (Wokwi vs Real Hardware telemetry, harmonics, audits, & breaker control)
- Auth enforcement on remote control & HTTPS telemetry ingestion
"""

import unittest
from fastapi import HTTPException
import backend


class TestNILMBackendProductionLogic(unittest.TestCase):

    def setUp(self):
        backend.init_db()

    def test_health_score_continuity_from_backend(self):
        """Test production calculate_health_score across normal and fault vibration regimes."""
        score_ok, _, fault_ok = backend.calculate_health_score(1.00, "Ceiling Fan")
        self.assertEqual(score_ok, 100)
        self.assertFalse(fault_ok)

        score_edge, _, _ = backend.calculate_health_score(1.10, "Ceiling Fan")
        self.assertEqual(score_edge, 100)

        score_wear, _, fault_wear = backend.calculate_health_score(1.20, "Ceiling Fan")
        self.assertEqual(score_wear, 78)
        self.assertTrue(fault_wear)

        score_floor, _, _ = backend.calculate_health_score(1.50, "Ceiling Fan")
        self.assertEqual(score_floor, 55)

    def test_concurrent_fan_and_iron_decomposition(self):
        """Test production apply_inference_to_appliances decomposes Iron + Fan concurrently."""
        apps = backend.apply_inference_to_appliances(
            "Ceiling Fan",
            total_current=5.93,
            imu_data={"gyro_y_dps": -1.75},
            current_breaker_status="ARMED",
        )
        self.assertEqual(apps["Electric Iron"]["status"], "ON")
        self.assertEqual(apps["Ceiling Fan"]["status"], "ON")
        self.assertEqual(apps["Fast Charger"]["status"], "OFF")

        # When breaker is TRIPPED, all loads must be forced OFF
        tripped_apps = backend.apply_inference_to_appliances(
            "Electric Iron",
            total_current=5.55,
            imu_data={"gyro_y_dps": 0.0},
            current_breaker_status="TRIPPED",
        )
        self.assertEqual(tripped_apps["Electric Iron"]["status"], "OFF")
        self.assertEqual(tripped_apps["Ceiling Fan"]["status"], "OFF")

    def test_dual_source_isolation_harmonics_and_audits(self):
        """Wokwi and Real Hardware telemetry, Goertzel harmonics, and audit logs stay isolated."""
        backend.process_mqtt_telemetry({
            "device_id": "esp32-wokwi-01",
            "mode": "WOKWI_SIMULATION",
            "current_rms": 0.22,
            "delta_i": 0.22,
            "gyro_y": 0.01,
            "thd_pct": 18.2,
            "h3_pct": 33.8,
            "h5_pct": 17.9,
            "h7_pct": 8.1,
            "h9_pct": 3.5,
            "predicted_appliance": "Fast Charger",
            "breaker_status": "ARMED",
        })
        backend.process_mqtt_telemetry({
            "device_id": "esp32-hardware-01",
            "mode": "PHYSICAL_HARDWARE",
            "current_rms": 5.55,
            "delta_i": 5.55,
            "gyro_y": 0.0,
            "thd_pct": 1.1,
            "h3_pct": 0.9,
            "h5_pct": 0.5,
            "h7_pct": 0.2,
            "h9_pct": 0.1,
            "predicted_appliance": "Electric Iron",
            "breaker_status": "ARMED",
        })

        sw = backend.get_status("wokwi")
        sh = backend.get_status("hardware")

        self.assertEqual(sw["total_current_a"], 0.22)
        self.assertEqual(sw["harmonics"]["source"], "esp32_goertzel_dft")
        self.assertEqual(sw["harmonics"]["h3_pct"], 33.8)

        self.assertEqual(sh["total_current_a"], 5.55)
        self.assertEqual(sh["harmonics"]["thd_pct"], 1.1)

        # Authenticated trip on wokwi must NOT trip hardware or appear in hardware audit log
        backend.send_control_command(
            backend.ControlPayload(
                command="TRIP",
                auth_token=backend.AUTH_TOKEN_EXPECTED,
                source="wokwi",
                operator="TestSuite",
            )
        )
        self.assertEqual(backend.get_status("wokwi")["breaker_status"], "TRIPPED")
        self.assertEqual(backend.get_status("hardware")["breaker_status"], "ARMED")

        wokwi_audits = backend.get_audit_log("wokwi")
        hw_audits = backend.get_audit_log("hardware")
        self.assertTrue(any(a["device_id"] == "esp32-wokwi-01" for a in wokwi_audits))
        self.assertFalse(any(a["device_id"] == "esp32-wokwi-01" for a in hw_audits))

    def test_control_and_https_telemetry_reject_invalid_tokens(self):
        """Control and HTTPS telemetry ingestion must reject bad credentials with HTTP 401."""
        with self.assertRaises(HTTPException) as ctx_ctrl:
            backend.send_control_command(
                backend.ControlPayload(command="TRIP", auth_token="wrong_secret_xyz", source="hardware")
            )
        self.assertEqual(ctx_ctrl.exception.status_code, 401)

        with self.assertRaises(HTTPException) as ctx_https:
            backend.ingest_https_telemetry({"device_id": "esp32-hardware-01"}, x_device_key="bad_key")
        self.assertEqual(ctx_https.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
