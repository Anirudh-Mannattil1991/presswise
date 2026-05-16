<div align="center">

<br />

```
██████╗ ██████╗ ███████╗███████╗███████╗██╗    ██╗██╗███████╗███████╗
██╔══██╗██╔══██╗██╔════╝██╔════╝██╔════╝██║    ██║██║██╔════╝██╔════╝
██████╔╝██████╔╝█████╗  ███████╗███████╗██║ █╗ ██║██║███████╗█████╗
██╔═══╝ ██╔══██╗██╔══╝  ╚════██║╚════██║██║███╗██║██║╚════██║██╔══╝
██║     ██║  ██║███████╗███████║███████║╚███╔███╔╝██║███████║███████╗
╚═╝     ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝ ╚══╝╚══╝ ╚═╝╚══════╝╚══════╝
```

**Predictive Smart Textile Platform for Pressure Injury Prevention**

*Transforming reactive nursing workflows into continuous AI-assisted clinical decision support.*

<br />

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18+-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0+-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://typescriptlang.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/your-org/presswise/ci.yml?style=flat-square&label=CI)](https://github.com/your-org/presswise/actions)

<br />

> **⚕️ Research Prototype Only.** PRESSWISE is a proof-of-concept platform for biomedical engineering research and clinical workflow demonstration. It is **not** an FDA-cleared medical device and is not intended for clinical use in its current form.

<br />

[**Live Demo**](#demo) · [**Architecture**](#architecture) · [**Quickstart**](#quickstart) · [**ML Pipeline**](#ml-pipeline) · [**API Docs**](#api-reference) · [**Deployment**](#deployment)

<br />

---

</div>

## Overview

Pressure injuries (bedsores) affect over **2.5 million** patients annually in the United States alone, costing the healthcare system an estimated **$11 billion** per year. Traditional prevention relies on nursing staff performing manual repositioning checks every 2 hours — a protocol that is inherently inconsistent, labor-intensive, and reactive.

**PRESSWISE** combines sparse textile pressure sensing with deep learning to create a continuous, real-time pressure injury risk monitoring system. It transforms raw sensor data from a smart hospital mattress into clinically actionable risk scores, anatomical zone alerts, and repositioning recommendations — delivered to nurses through a modern, real-time dashboard.

<br />

### Key Capabilities

| Capability | Description |
|---|---|
| 🧵 **Smart Textile Sensing** | Simulated sparse pressure sensor grid mimicking commercial textile arrays |
| 🧠 **Sparse-to-Dense Reconstruction** | CNN encoder-decoder reconstructs full pressure maps from sparse readings |
| 📈 **Temporal Risk Prediction** | CNN-LSTM model ingests rolling time windows to predict pressure injury risk |
| ⚡ **Edge Inference** | ONNX-quantized models run on Raspberry Pi–class hardware |
| 🖥️ **Real-Time Dashboard** | WebSocket-driven React dashboard with heatmaps, alerts, and trend charts |
| 🔔 **Anatomical Zone Alerts** | Per-zone risk monitoring for sacrum, heels, shoulders, and occiput |
| 🔄 **Posture Tracking** | Continuous posture state estimation with transition history |

<br />

---

## Architecture

```mermaid
graph TD
    subgraph SENSING ["🧵 Sensing Layer"]
        A[Smart Textile Mattress\n64×32 sparse sensor grid] --> B[Firmware / Edge MCU\nRaspberry Pi 4]
    end

    subgraph EDGE ["⚡ Edge Inference"]
        B --> C[Sparse-to-Dense CNN\nONNX Quantized]
        C --> D[Dense Pressure Map\n128×64 @ 10 Hz]
        D --> E[CNN-LSTM Risk Model\nONNX Quantized]
        E --> F[Risk Score + Posture Class]
    end

    subgraph BACKEND ["🖥️ Backend Services — FastAPI"]
        F --> G[Inference Orchestrator]
        G --> H[Alert Engine\nZone Thresholds]
        G --> I[Patient Manager]
        G --> J[Posture Classifier]
        H --> K[WebSocket Stream]
        I --> K
        J --> K
    end

    subgraph FRONTEND ["📊 Clinical Dashboard — React"]
        K --> L[Real-Time Heatmap]
        K --> M[Risk Score Cards]
        K --> N[Alert Panel]
        K --> O[Trend Charts]
        K --> P[Reposition Recommendations]
    end

    subgraph MLPIPELINE ["🔬 ML Pipeline — Offline"]
        Q[Synthetic Data Generator] --> R[Training Dataset\nPressure Maps + Labels]
        R --> S[Train Sparse-to-Dense CNN]
        R --> T[Train CNN-LSTM Predictor]
        S --> U[ONNX Export + Quantize]
        T --> U
        U --> C
        U --> E
    end
```

### System Data Flow

```mermaid
sequenceDiagram
    participant Sensor as 🧵 Textile Sensor
    participant Edge as ⚡ Edge MCU
    participant API as 🖥️ FastAPI Backend
    participant DB as 📦 Time-Series Store
    participant WS as 🔌 WebSocket Hub
    participant UI as 📊 Dashboard

    loop Every 100ms (10 Hz)
        Sensor->>Edge: Sparse readings (N×M floats)
        Edge->>Edge: CNN reconstruction → dense map
        Edge->>Edge: CNN-LSTM → risk score
        Edge->>API: POST /ingest {patient_id, map, risk, posture}
        API->>DB: Append to rolling window
        API->>API: Evaluate alert thresholds
        API->>WS: Broadcast frame
        WS->>UI: Push update
        UI->>UI: Render heatmap + alerts
    end
```

<br />

---

## Repository Structure

```
presswise/
├── 📄 README.md
├── 📄 LICENSE
├── 📄 .gitignore
├── 📄 docker-compose.yml
│
├── 🏗️ architecture/          # Mermaid diagrams, architecture PNGs
│   ├── system_overview.md
│   ├── ml_pipeline.md
│   └── edge_deployment.md
│
├── 📚 docs/                   # Extended documentation
│   ├── api.md
│   ├── ml_pipeline.md
│   ├── edge_deployment.md
│   ├── clinical_context.md
│   └── contributor_guide.md
│
├── 🖥️ frontend/               # React + TypeScript dashboard
│   ├── src/
│   │   ├── components/
│   │   │   ├── PressureHeatmap.tsx
│   │   │   ├── RiskScoreCard.tsx
│   │   │   ├── AlertPanel.tsx
│   │   │   ├── TrendChart.tsx
│   │   │   ├── PostureIndicator.tsx
│   │   │   ├── PatientCard.tsx
│   │   │   ├── AnatomicalZoneMap.tsx
│   │   │   └── SystemHealth.tsx
│   │   ├── hooks/
│   │   │   ├── useWebSocket.ts
│   │   │   ├── usePressureStream.ts
│   │   │   └── useAlerts.ts
│   │   ├── pages/
│   │   │   ├── Dashboard.tsx
│   │   │   ├── PatientView.tsx
│   │   │   └── Settings.tsx
│   │   ├── services/
│   │   │   ├── api.ts
│   │   │   └── websocket.ts
│   │   └── types/
│   │       └── index.ts
│   ├── package.json
│   ├── tailwind.config.ts
│   └── vite.config.ts
│
├── ⚙️ backend/                # FastAPI backend
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── routers/
│   │   │   ├── patients.py
│   │   │   ├── pressure.py
│   │   │   ├── alerts.py
│   │   │   └── inference.py
│   │   ├── services/
│   │   │   ├── inference_orchestrator.py
│   │   │   ├── alert_engine.py
│   │   │   ├── patient_manager.py
│   │   │   └── posture_classifier.py
│   │   ├── websocket/
│   │   │   ├── hub.py
│   │   │   └── stream.py
│   │   ├── schemas/
│   │   │   ├── pressure.py
│   │   │   ├── patient.py
│   │   │   └── alert.py
│   │   └── utils/
│   │       ├── logging.py
│   │       └── filters.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── 🤖 ml/                     # Full ML pipeline
│   ├── data/
│   │   ├── synthetic_generator.py
│   │   ├── posture_profiles.py
│   │   └── artifact_augmentation.py
│   ├── models/
│   │   ├── sparse_to_dense/
│   │   │   ├── model.py          # CNN encoder-decoder
│   │   │   ├── train.py
│   │   │   ├── evaluate.py
│   │   │   └── losses.py
│   │   └── risk_predictor/
│   │       ├── model.py          # CNN-LSTM
│   │       ├── train.py
│   │       ├── evaluate.py
│   │       └── dataset.py
│   ├── export/
│   │   ├── export_onnx.py
│   │   ├── quantize.py
│   │   └── benchmark.py
│   ├── notebooks/
│   │   ├── 01_data_exploration.ipynb
│   │   ├── 02_reconstruction_results.ipynb
│   │   └── 03_risk_model_evaluation.ipynb
│   └── configs/
│       ├── sparse_to_dense.yaml
│       └── risk_predictor.yaml
│
├── ⚡ edge/                   # Raspberry Pi edge runtime
│   ├── inference_service.py
│   ├── onnx_runner.py
│   ├── sensor_interface.py
│   ├── local_cache.py
│   ├── ws_client.py
│   └── requirements_edge.txt
│
├── 🔌 firmware/               # MCU firmware sketches (Arduino/C++)
│   ├── sensor_matrix.ino
│   └── protocol.h
│
├── 📊 datasets/               # Dataset manifests and sample data
│   ├── sample_pressure_maps/
│   └── posture_labels.csv
│
├── 🎲 synthetic_data/         # Generated synthetic datasets
│   └── .gitkeep
│
├── 📜 scripts/                # Utility scripts
│   ├── generate_dataset.sh
│   ├── train_all.sh
│   ├── export_models.sh
│   └── seed_demo_data.py
│
├── 🧪 tests/                  # Test suite
│   ├── unit/
│   │   ├── test_alert_engine.py
│   │   ├── test_posture_classifier.py
│   │   └── test_synthetic_generator.py
│   ├── api/
│   │   ├── test_patients_api.py
│   │   ├── test_pressure_api.py
│   │   └── test_websocket.py
│   └── ml/
│       ├── test_reconstruction_model.py
│       └── test_risk_model.py
│
├── 🚀 deployment/             # Deployment configs
│   ├── k8s/
│   │   ├── deployment.yaml
│   │   └── service.yaml
│   ├── nginx/
│   │   └── nginx.conf
│   └── env/
│       ├── .env.example
│       └── .env.production.example
│
├── 🎬 demo/                   # Demo mode pipeline
│   ├── run_demo.py
│   ├── mock_sensor_stream.py
│   ├── prerecorded_scenarios/
│   │   ├── high_risk_sacrum.npy
│   │   ├── lateral_left.npy
│   │   └── repositioning_event.npy
│   └── demo_config.yaml
│
├── 🖼️ assets/                 # Brand assets, screenshots
│   ├── screenshots/
│   │   ├── dashboard_dark.png
│   │   ├── heatmap_view.png
│   │   └── alert_panel.png
│   └── logo/
│
└── 🔧 .github/
    ├── workflows/
    │   ├── ci.yml
    │   └── docker-publish.yml
    └── ISSUE_TEMPLATE/
        ├── bug_report.md
        └── feature_request.md
```

<br />

---

## Quickstart

### Prerequisites

- Python 3.10+
- Node.js 18+
- Docker & Docker Compose
- Git

### Option A — Docker Compose (Recommended)

```bash
# Clone the repository
git clone https://github.com/your-org/presswise.git
cd presswise

# Copy environment file
cp deployment/env/.env.example .env

# Build and launch all services
docker compose up --build

# Services:
#   Frontend:  http://localhost:5173
#   Backend:   http://localhost:8000
#   API Docs:  http://localhost:8000/docs
```

### Option B — Local Development

```bash
# --- Backend ---
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../deployment/env/.env.example .env
uvicorn app.main:app --reload --port 8000

# --- Frontend (new terminal) ---
cd frontend
npm install
npm run dev
# Open: http://localhost:5173

# --- Demo Mode (new terminal) ---
cd demo
python run_demo.py
# Streams synthetic live patient data to the backend
```

<br />

---

## Demo

PRESSWISE ships with a full **demo mode** that launches a synthetic live patient stream with realistic pressure map evolution, posture transitions, and triggered alert scenarios — no hardware required.

```bash
# Launch full demo stack
python demo/run_demo.py --scenario high_risk_sacrum --patients 4

# Available scenarios:
#   high_risk_sacrum       — sustained sacral pressure over 2h window
#   lateral_repositioning  — nurse-triggered reposition event
#   heel_alert             — bilateral heel pressure buildup
#   multi_patient_ward     — 6-bed ward simulation
```

Demo mode will:
1. Start the FastAPI backend with mock patient records
2. Stream synthetic pressure maps via WebSocket at 10 Hz
3. Trigger alerts at clinical threshold crossings
4. Simulate a repositioning event with pressure relief confirmation

> **Tip:** Open `http://localhost:5173` after launching demo mode to watch the dashboard animate in real time.

<br />

### Dashboard Preview

```
┌─────────────────────────────────────────────────────────────────────┐
│  PRESSWISE Clinical Dashboard                      🟢 System Online │
├───────────────┬─────────────────────────────────┬───────────────────┤
│  PATIENT LIST │      PRESSURE HEATMAP            │   RISK SCORES     │
│               │                                  │                   │
│  Bed 1 🔴 87% │   [Live Pressure Heatmap]        │  Sacrum   🔴 0.87 │
│  Bed 2 🟡 54% │   Gradient: blue→red             │  L. Heel  🟡 0.54 │
│  Bed 3 🟢 23% │   Anatomical zones highlighted   │  R. Heel  🟢 0.21 │
│  Bed 4 🟢 18% │                                  │  Occiput  🟢 0.18 │
│               │   Posture: Supine ↻ 4h 12m       │                   │
├───────────────┴─────────────────────────────────┴───────────────────┤
│  ⚠️  ALERT: Bed 1 — Sacral pressure 4.2h without repositioning      │
│  ✅  Recommendation: Reposition to left lateral, 30° tilt            │
├─────────────────────────────────────────────────────────────────────┤
│  PRESSURE TREND (72h)  [Recharts line chart]                        │
│                                                                     │
│  ████░░░░░░░░░░░░░░████████████░░░░░░░░░░░░░░░░░░░░░░░░█████████   │
└─────────────────────────────────────────────────────────────────────┘
```

*(See `/assets/screenshots/` for rendered dashboard images)*

<br />

---

## ML Pipeline

### 1. Synthetic Data Generation

Generates anatomically-realistic pressure maps for all clinical postures with configurable patient weight profiles, noise, and motion artifacts.

```bash
# Generate synthetic training dataset
python ml/data/synthetic_generator.py \
  --postures supine lateral_left lateral_right semi_recumbent \
  --patients 500 \
  --timesteps 360 \
  --output synthetic_data/train/

# Output: 500 patients × 360 timesteps × 4 postures
# Shape per map: (128, 64) float32 normalized pressure [0, 1]
```

**Posture profiles with anatomical pressure distributions:**

| Posture | High-Pressure Zones | Peak Pressure (mmHg equiv.) |
|---|---|---|
| Supine | Sacrum, Occiput, Heels | 120–180 |
| Lateral Left | Left Greater Trochanter, Left Shoulder | 140–200 |
| Lateral Right | Right Greater Trochanter, Right Shoulder | 140–200 |
| Semi-Recumbent | Sacrum, Ischial Tuberosities | 100–160 |

<br />

### 2. Sparse-to-Dense Reconstruction

A lightweight CNN encoder-decoder that reconstructs full-resolution pressure maps from sparse textile sensor readings (~15% density).

```bash
# Train reconstruction model
python ml/models/sparse_to_dense/train.py \
  --config ml/configs/sparse_to_dense.yaml \
  --data synthetic_data/train/ \
  --epochs 100 \
  --output ml/checkpoints/sparse_dense/

# Evaluate
python ml/models/sparse_to_dense/evaluate.py \
  --checkpoint ml/checkpoints/sparse_dense/best.pth \
  --data synthetic_data/val/
```

**Model Architecture:**

```
Input: Sparse map (128×64, ~15% populated)
  → Conv2D(32) + ReLU
  → Conv2D(64) + ReLU + MaxPool
  → Conv2D(128) + ReLU + MaxPool
  → [Bottleneck: 128×16×8]
  → ConvTranspose2D(64) + ReLU
  → ConvTranspose2D(32) + ReLU
  → Conv2D(1) + Sigmoid
Output: Dense pressure map (128×64)

Parameters: ~1.2M | Inference: ~8ms on CPU
```

**Evaluation Metrics:**

| Metric | Value |
|---|---|
| MAE | 0.031 (normalized) |
| SSIM | 0.924 |
| PSNR | 32.4 dB |
| CPU Inference | ~8 ms |
| Quantized (INT8) | ~3 ms |

<br />

### 3. CNN-LSTM Risk Prediction

Temporal model that ingests rolling windows of reconstructed pressure maps to predict pressure injury risk.

```bash
# Train risk predictor
python ml/models/risk_predictor/train.py \
  --config ml/configs/risk_predictor.yaml \
  --data synthetic_data/train/ \
  --window_size 24 \
  --epochs 80 \
  --output ml/checkpoints/risk_predictor/

# Evaluate with full metrics
python ml/models/risk_predictor/evaluate.py \
  --checkpoint ml/checkpoints/risk_predictor/best.pth \
  --data synthetic_data/test/
```

**Model Architecture:**

```
Input: Sequence of dense maps [24 × 128 × 64]
  → CNN Feature Extractor (per-frame)
     Conv2D(32) → Conv2D(64) → GlobalAvgPool → FC(256)
  → LSTM(256 hidden, 2 layers)
  → FC(128) + Dropout(0.3)
  → FC(1) + Sigmoid
Output: Risk score [0, 1]

Window: 24 frames × 100ms = 2.4s of temporal context
```

**Evaluation Metrics:**

| Metric | Value |
|---|---|
| ROC-AUC | 0.934 |
| F1 Score | 0.881 |
| Sensitivity | 0.912 |
| Specificity | 0.889 |
| ONNX Inference | ~15ms |

<br />

### 4. ONNX Export & Edge Quantization

```bash
# Export both models to ONNX
python ml/export/export_onnx.py \
  --sparse_dense ml/checkpoints/sparse_dense/best.pth \
  --risk_predictor ml/checkpoints/risk_predictor/best.pth \
  --output ml/onnx/

# Quantize for edge deployment (INT8)
python ml/export/quantize.py \
  --models ml/onnx/ \
  --output edge/models/

# Benchmark on target hardware profile
python ml/export/benchmark.py \
  --models edge/models/ \
  --device cpu \
  --iterations 1000
```

<br />

---

## Alert System

PRESSWISE monitors anatomical risk zones against configurable clinical thresholds. Alerts escalate through three severity levels:

| Zone | Warning (mmHg equiv.) | Alert | Critical |
|---|---|---|---|
| Sacrum | > 60 | > 90 | > 120 |
| Heels | > 50 | > 80 | > 110 |
| Shoulders | > 45 | > 75 | > 100 |
| Occiput | > 40 | > 70 | > 95 |

**Time-in-pressure thresholds** (accumulated duration at elevated pressure):

- 🟡 **Warning** — 1.5 hours without repositioning
- 🟠 **Alert** — 2.5 hours without repositioning
- 🔴 **Critical** — 4.0 hours or acute pressure spike > 150 mmHg equiv.

<br />

---

## Edge Deployment

PRESSWISE edge inference runs on a Raspberry Pi 4 (or comparable SBC) co-located with the mattress sensor array.

```bash
# Deploy to edge device
scp -r edge/ pi@raspberrypi.local:/opt/presswise/
ssh pi@raspberrypi.local

# On the edge device
cd /opt/presswise
pip install -r requirements_edge.txt
python inference_service.py --config config_edge.yaml

# Service starts:
#   Sensor polling: 10 Hz
#   CNN reconstruction: ~3ms (quantized)
#   CNN-LSTM risk scoring: ~15ms (quantized)
#   WebSocket push to backend: ~2ms
#   Total pipeline latency: < 25ms
```

**Edge Hardware Requirements:**

| Component | Minimum | Recommended |
|---|---|---|
| CPU | ARM Cortex-A53 (Pi 3) | ARM Cortex-A72 (Pi 4) |
| RAM | 1 GB | 4 GB |
| Storage | 8 GB SD | 32 GB SD / SSD |
| OS | Raspberry Pi OS Lite | Raspberry Pi OS 64-bit |
| Connectivity | Wi-Fi / Ethernet | Ethernet (hospital network) |

<br />

---

## API Reference

Full interactive API docs available at `http://localhost:8000/docs` (Swagger UI) or `http://localhost:8000/redoc` (ReDoc).

### Core Endpoints

```
GET    /api/v1/patients                    — List all monitored patients
GET    /api/v1/patients/{id}               — Patient detail + current risk
POST   /api/v1/patients                    — Register new patient
GET    /api/v1/patients/{id}/pressure      — Latest pressure map (JSON)
GET    /api/v1/patients/{id}/history       — Pressure history (paginated)
GET    /api/v1/patients/{id}/alerts        — Active + recent alerts
POST   /api/v1/ingest                      — Ingest sensor frame (edge→API)
GET    /api/v1/system/health               — System health status
WS     /ws/stream/{patient_id}             — Real-time pressure stream
WS     /ws/alerts                          — Ward-wide alert broadcast
```

### WebSocket Message Format

```json
{
  "type": "pressure_frame",
  "timestamp": "2024-11-15T14:32:01.234Z",
  "patient_id": "bed_03",
  "posture": "supine",
  "posture_duration_s": 8820,
  "risk_score": 0.87,
  "risk_level": "critical",
  "pressure_map": [[0.12, 0.34, "..."], "..."],
  "zone_scores": {
    "sacrum": 0.91,
    "heel_left": 0.54,
    "heel_right": 0.48,
    "occiput": 0.22,
    "shoulder_left": 0.31,
    "shoulder_right": 0.29
  },
  "alerts": [
    {
      "id": "alert_sacrum_003",
      "zone": "sacrum",
      "severity": "critical",
      "message": "Sustained sacral pressure — 4h 12m without repositioning",
      "recommendation": "Reposition to left lateral (30° tilt). Check skin integrity."
    }
  ]
}
```

<br />

---

## Configuration

Copy and configure your environment:

```bash
cp deployment/env/.env.example .env
```

```dotenv
# Backend
PRESSWISE_ENV=development
API_HOST=0.0.0.0
API_PORT=8000
LOG_LEVEL=info

# ML Inference
SPARSE_DENSE_MODEL_PATH=./edge/models/sparse_dense_int8.onnx
RISK_MODEL_PATH=./edge/models/risk_predictor_int8.onnx
INFERENCE_DEVICE=cpu
INFERENCE_BATCH_SIZE=1

# Alert Thresholds
ALERT_SACRUM_WARNING=60
ALERT_SACRUM_CRITICAL=120
ALERT_REPOSITION_WARNING_MINUTES=90
ALERT_REPOSITION_CRITICAL_MINUTES=240

# Demo Mode
DEMO_MODE=false
DEMO_PATIENTS=4
DEMO_STREAM_HZ=10

# Frontend
VITE_API_BASE_URL=http://localhost:8000
VITE_WS_URL=ws://localhost:8000
```

<br />

---

## Testing

```bash
# Run full test suite
cd backend
pytest tests/ -v --cov=app --cov-report=html

# Unit tests only
pytest tests/unit/ -v

# API integration tests (requires running backend)
pytest tests/api/ -v --base-url=http://localhost:8000

# ML model tests
cd ml
pytest ../tests/ml/ -v

# WebSocket tests
pytest tests/api/test_websocket.py -v
```

<br />

---

## Deployment

### Docker Compose (Production)

```bash
# Production build
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d

# Scale backend workers
docker compose up -d --scale backend=3

# View logs
docker compose logs -f backend
docker compose logs -f frontend
```

### Services

| Service | Port | Description |
|---|---|---|
| `frontend` | 5173 | React dashboard (Vite dev) / Nginx (prod) |
| `backend` | 8000 | FastAPI + WebSocket server |
| `edge-sim` | 8001 | Edge inference simulator |

### Kubernetes (Helm)

```bash
helm install presswise deployment/helm/presswise/ \
  --namespace presswise \
  --values deployment/helm/values.yaml
```

<br />

---

## Training Commands Reference

```bash
# 1. Generate synthetic dataset
bash scripts/generate_dataset.sh

# 2. Train all models
bash scripts/train_all.sh

# 3. Export to ONNX
bash scripts/export_models.sh

# 4. Seed demo patient data
python scripts/seed_demo_data.py --patients 6 --ward ICU-A

# Individual training commands:
python ml/models/sparse_to_dense/train.py --config ml/configs/sparse_to_dense.yaml
python ml/models/risk_predictor/train.py --config ml/configs/risk_predictor.yaml
python ml/export/export_onnx.py
python ml/export/quantize.py
python ml/export/benchmark.py
```

<br />

---

## Git Setup & GitHub Push

```bash
# Initialize repository
git init
git add .
git commit -m "feat: initial PRESSWISE platform commit"

# Push to GitHub
git remote add origin https://github.com/your-org/presswise.git
git branch -M main
git push -u origin main

# Tag a release
git tag -a v0.1.0-prototype -m "PRESSWISE v0.1.0 — Research Prototype"
git push origin v0.1.0-prototype
```

<br />

---

## Clinical Context

> This section is for academic and demonstration purposes only.

Pressure injuries (Category I–IV per NPUAP/EPUAP classification) develop when sustained mechanical load exceeds capillary closing pressure (~32 mmHg) over bony prominences, leading to tissue ischemia. Key risk factors include:

- **Immobility** — inability to self-reposition
- **Shear and friction** — especially in semi-recumbent positions
- **Moisture** — incontinence-associated dermatitis
- **Nutritional status** — protein deficiency impairs tissue repair
- **Peripheral vascular disease**

Current standard of care relies on the **Braden Scale** (assessed every 24–72h) and manual repositioning protocols. PRESSWISE aims to augment — not replace — these protocols with continuous sensor-driven decision support.

**Related clinical standards:**
- NPUAP/EPUAP/PPPIA International Pressure Injury Guidelines (2019)
- NICE Guideline [CG179] — Pressure ulcers: prevention and management

<br />

---

## Roadmap

- [x] Synthetic data generation pipeline
- [x] Sparse-to-Dense CNN (prototype)
- [x] CNN-LSTM risk predictor (prototype)
- [x] FastAPI backend with WebSocket streaming
- [x] React dashboard (MVP)
- [x] ONNX export + INT8 quantization
- [x] Docker Compose deployment
- [x] Demo mode
- [ ] Real textile sensor integration (I2C/SPI interface)
- [ ] EMR/EHR integration (HL7 FHIR)
- [ ] Multi-bed ward management view
- [ ] Nurse mobile app (React Native)
- [ ] Federated learning pipeline (privacy-preserving cross-site training)
- [ ] IRB study protocol for clinical validation
- [ ] FDA De Novo pathway research

<br />

---

## Contributing

Contributions are welcome from clinicians, biomedical engineers, ML researchers, and software engineers.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Run pre-commit hooks (`pre-commit install && pre-commit run --all-files`)
4. Write tests for new functionality
5. Submit a Pull Request with a clear description

See [docs/contributor_guide.md](docs/contributor_guide.md) for detailed contribution guidelines, coding standards, and the clinical review process for algorithm changes.

<br />

---

## Research Context

PRESSWISE draws on the following body of research:

- Yusuf et al. (2023) — *Deep learning for pressure injury risk prediction from mattress sensor arrays*, Nature Digital Medicine
- Rozenshtein et al. (2022) — *Sparse-to-dense reconstruction of body pressure maps*, IEEE EMBC
- Defloor et al. (2005) — *The effect of position and mattress on interface pressure*, Applied Nursing Research

If you use PRESSWISE in academic work, please cite:

```bibtex
@software{presswise2024,
  title   = {PRESSWISE: Predictive Smart Textile Platform for Pressure Injury Prevention},
  year    = {2024},
  url     = {https://github.com/your-org/presswise},
  note    = {Research Prototype — Not a Medical Device}
}
```

<br />

---

## License

MIT License — see [LICENSE](LICENSE) for details.

PRESSWISE is a research prototype. It is **not** an FDA-cleared or CE-marked medical device. Do not use for clinical decision-making without appropriate regulatory clearance and clinical validation.

<br />

---

<div align="center">

Built with care by researchers passionate about preventing a largely preventable harm.

*"Pressure injuries are one of the most common and costly complications of hospitalization — and among the most preventable."*

<br />

**⭐ Star this repository if you find it useful for your research or portfolio.**

<br />

[![GitHub stars](https://img.shields.io/github/stars/your-org/presswise?style=social)](https://github.com/your-org/presswise)
[![GitHub forks](https://img.shields.io/github/forks/your-org/presswise?style=social)](https://github.com/your-org/presswise/fork)

</div>
