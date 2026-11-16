# NILM Edge-to-Cloud Backend & TinyML Classification Service

[![API Status](https://img.shields.io/badge/API-FastAPI%20%7C%20Uvicorn-teal.svg?logo=fastapi)](https://nilm-backend.onrender.com/health)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/TinyML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Frontend Dashboard](https://img.shields.io/badge/Frontend-Next.js%20Dashboard-black.svg)](https://nilm-frontend.vercel.app)

High-performance, asynchronous backend service powering an edge-to-cloud **Non-Intrusive Load Monitoring (NILM)** architecture. Ingests high-frequency current data and 6-DOF kinetic vibration telemetry to resolve electrical signature ambiguity, and provides automated TinyML Decision Tree transpilation for microcontrollers.

---

## 🌐 Production Endpoints & Architecture Links

* **Live Cloud API Health Check:** [https://nilm-backend.onrender.com/health](https://nilm-backend.onrender.com/health)
* **Frontend Dashboard:** [https://nilm-frontend.vercel.app](https://nilm-frontend.vercel.app)
* **Frontend Repository:** [pushkalgolla-svg/nilm-frontend](https://github.com/pushkalgolla-svg/nilm-frontend)

---

## ⚡ Problem Statement & Multi-Sensor Innovation

Traditional NILM systems rely strictly on single-point current sensing (e.g., current transformers), which frequently fails when two appliances share overlapping active power signatures (such as a ~60W inductive ceiling fan motor vs. a ~65W GaN laptop charger).

This project resolves signature ambiguity by pairing **high-frequency AC current sensing (SCT-013)** with **6-DOF kinetic vibration telemetry (MPU-6050)**. Micro-vibration patterns unique to mechanical and motor-driven appliances provide the orthogonal dimension needed for reliable classification directly at the edge.

---

## 📦 Key System Modules

* **FastAPI Core (`backend.py` / `nilm_backend.py`):** Asynchronous REST and WebSocket endpoints for low-latency telemetry ingestion, health monitoring, and live status distribution.
* **TinyML Transpiler (`export_tinyml.py`):** Trains an optimized Decision Tree on multi-sensor dataset signatures and transpiles the resulting model directly into pure C headers (`inference.h`) with zero dynamic heap allocation (< 15 µs execution time on ESP32).
* **Multi-Sensor Dataset (`dataset.csv` & `dataset_doc.md`):** Benchmarked training dataset capturing voltage, current, and accelerometer/gyroscope channels across distinct operational appliance cycles.
* **Replay Telemetry Simulator (`replay_simulator.py`):** Generates realistic hardware telemetry replays for offline benchmarking and end-to-end dashboard testing.
* **Core Unit Tests (`test_nilm_core.py`):** Automated test suite covering tariff formulas, appliance state transitions, and health scoring algorithms.

---

## 🔌 API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health status and uptime verification |
| `GET` | `/telemetry/latest` | Returns the most recent sensor fusion payload |
| `POST` | `/telemetry/ingest` | Ingests live edge readings (Current RMS, IMU vibration vectors) |
| `GET` | `/appliances/status` | Current classified states and estimated energy consumption |
| `WS` | `/ws/telemetry` | Real-time WebSocket stream feeding the web dashboard |

---

## 🛠️ Local Development & Execution

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/pushkalgolla-svg/nilm-backend.git
cd nilm-backend

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launching the Backend Service
```bash
uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
```
API documentation (Swagger UI) is automatically available at `http://localhost:8000/docs`.

### 3. Running Telemetry Replay Simulation
To stream simulated hardware telemetry to a running backend:
```bash
python replay_simulator.py
```

### 4. Running Unit Tests
```bash
pytest test_nilm_core.py -v
```

### 5. Regenerating TinyML C Headers
To retrain the model and export an updated C header:
```bash
python export_tinyml.py
```

---

## 👤 Author
**Pushkal Golla** — [GitHub](https://github.com/pushkalgolla-svg) • [LinkedIn](https://www.linkedin.com/in/pushkal-golla/)
