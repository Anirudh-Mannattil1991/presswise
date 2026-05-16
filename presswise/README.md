# PRESSWISE — Smart Textile Pressure Injury Prevention Platform

<div align="center">

![PRESSWISE Banner](assets/banner_placeholder.png)

**Continuous AI-assisted pressure injury prevention for hospitals and long-term care**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react)](https://reactjs.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://docker.com)
[![CI](https://github.com/presswise/presswise/actions/workflows/ci.yml/badge.svg)](https://github.com/presswise/presswise/actions)

[Demo](#demo) · [Architecture](#architecture) · [Setup](#setup) · [ML Pipeline](#ml-pipeline) · [API Docs](#api-docs)

</div>

---

> **⚠️ Research Prototype Notice**  
> PRESSWISE is a biomedical engineering research prototype and is **not** an FDA-cleared or CE-marked medical device. It is intended for research, academic, and demonstration purposes only.

---

## Overview

Pressure injuries (bedsores) affect **2.5 million** patients annually in the US alone, costing the healthcare system **\$26.8 billion** per year and causing significant patient suffering. Current prevention relies on manual repositioning protocols every 2 hours — a reactive, labor-intensive approach that cannot account for individual patient variability.

**PRESSWISE** transforms this paradigm with a continuous AI-assisted decision system:

```
Sparse Textile Sensors → CNN Reconstruction → CNN-LSTM Risk Model → Real-time Alerts
```

### Key Capabilities

| Feature | Description |
|---|---|
| 🔴 **Real-time Pressure Mapping** | 32×32 sparse sensor array reconstructed to 128×128 dense maps |
| 🧠 **AI Risk Prediction** | CNN-LSTM temporal model with 30-minute risk horizon |
| 📍 **Anatomical Zone Analysis** | Sacrum, heels, occiput, shoulders, trochanters |
| ⚡ **Edge Inference** | ONNX runtime on Raspberry Pi 4 (<50ms latency) |
| 🔔 **Intelligent Alerts** | Context-aware repositioning recommendations |
| 📊 **Clinical Dashboard** | Real-time visualization for nursing staff |

---

## Architecture

```mermaid
graph TB
    subgraph "Textile Sensor Layer"
        TS[32×32 Pressure Textile]
        ADC[ADC / Signal Conditioning]
        MCU[STM32 Microcontroller]
    end

    subgraph "Edge Node (RPi 4)"
        SPARSE[Sparse Data Buffer]
        RECONST[CNN Reconstruction\nONNX Runtime]
        RISK[CNN-LSTM Risk Model\nONNX Runtime]
        CACHE[Local SQLite Cache]
    end

    subgraph "Backend (FastAPI)"
        WS[WebSocket Stream]
        REST[REST API]
        ALERT[Alert Engine]
        PM[Patient Manager]
        INFER[Inference Orchestrator]
    end

    subgraph "Frontend (React)"
        HEATMAP[Pressure Heatmap]
        RISK_CARD[Risk Score Cards]
        ALERTS_UI[Alert Feed]
        CHARTS[Trend Charts]
        DASH[Clinical Dashboard]
    end

    TS --> ADC --> MCU
    MCU -->|BLE/WiFi| SPARSE
    SPARSE --> RECONST
    RECONST --> RISK
    RISK --> CACHE
    CACHE -->|WebSocket| WS
    WS --> HEATMAP
    WS --> RISK_CARD
    REST --> ALERTS_UI
    REST --> CHARTS
    HEATMAP --> DASH
    RISK_CARD --> DASH
    ALERTS_UI --> DASH
```

### ML Pipeline

```mermaid
graph LR
    subgraph "Data Generation"
        SYN[Synthetic Generator\nPosture Templates]
        NOISE[Noise & Artifact\nInjection]
        SPLIT[Train/Val/Test Split]
    end

    subgraph "Model Training"
        CNN[Sparse→Dense CNN\nEncoder-Decoder]
        LSTM[CNN-LSTM\nRisk Predictor]
        EVAL[Evaluation\nMAE / F1 / AUC]
    end

    subgraph "Export & Deploy"
        ONNX[ONNX Export]
        QUANT[INT8 Quantization]
        BENCH[Edge Benchmark]
    end

    SYN --> NOISE --> SPLIT
    SPLIT --> CNN --> LSTM --> EVAL
    EVAL --> ONNX --> QUANT --> BENCH
```

---

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- Docker & Docker Compose (optional)
- CUDA GPU (optional, for training)

### Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/presswise/presswise.git
cd presswise

# 2. Run setup script
chmod +x scripts/setup.sh
./scripts/setup.sh

# 3. Start backend
cd backend
uvicorn main:app --reload --port 8000

# 4. Start frontend (new terminal)
cd frontend
npm install && npm run dev

# 5. Open dashboard
open http://localhost:5173
```

### Demo Mode (Single Command)

```bash
python run_demo.py
```

Launches backend + WebSocket stream + frontend with live synthetic patient data.

### Docker Compose

```bash
docker-compose up --build
# Dashboard: http://localhost:3000
# API Docs:  http://localhost:8000/docs
```

---

## ML Pipeline

### Generate Synthetic Dataset

```bash
cd ml
python data/synthetic_generator.py \
    --output ../datasets/synthetic \
    --n_patients 100 \
    --sequence_length 48 \
    --postures supine lateral_left lateral_right semi_recumbent
```

### Train Reconstruction Model

```bash
python training/train_reconstruction.py \
    --data_path ../datasets/synthetic \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-3 \
    --output_dir ../checkpoints/reconstruction
```

### Train Risk Prediction Model

```bash
python training/train_risk_model.py \
    --data_path ../datasets/synthetic \
    --sequence_length 12 \
    --epochs 30 \
    --batch_size 8 \
    --output_dir ../checkpoints/risk
```

### Export to ONNX

```bash
python export/export_onnx.py \
    --reconstruction_ckpt ../checkpoints/reconstruction/best.pt \
    --risk_ckpt ../checkpoints/risk/best.pt \
    --output_dir ../edge/models \
    --quantize
```

### Run Evaluation

```bash
python evaluation/evaluate.py \
    --data_path ../datasets/synthetic/test \
    --reconstruction_model ../checkpoints/reconstruction/best.pt \
    --risk_model ../checkpoints/risk/best.pt
```

---

## API Docs

Interactive API documentation is available at `http://localhost:8000/docs` when the backend is running.

### Key Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/patients` | List all patients |
| `GET` | `/api/v1/patients/{id}` | Patient details + risk score |
| `GET` | `/api/v1/patients/{id}/heatmap` | Current pressure heatmap |
| `GET` | `/api/v1/patients/{id}/history` | Pressure history (last N frames) |
| `GET` | `/api/v1/alerts` | Active alerts |
| `POST` | `/api/v1/alerts/{id}/acknowledge` | Acknowledge alert |
| `GET` | `/api/v1/system/health` | System health status |
| `WS` | `/ws/stream/{patient_id}` | Real-time pressure stream |

---

## Project Structure

```
presswise/
├── README.md
├── LICENSE
├── .gitignore
├── docker-compose.yml
├── run_demo.py                    # One-command demo launcher
│
├── architecture/                  # Architecture diagrams
│   ├── system_architecture.md
│   ├── ml_pipeline.md
│   └── edge_deployment.md
│
├── backend/                       # FastAPI backend
│   ├── main.py
│   ├── config.py
│   ├── requirements.txt
│   ├── api/
│   │   ├── routes/
│   │   └── schemas/
│   ├── core/
│   │   ├── inference.py
│   │   ├── alert_engine.py
│   │   └── patient_manager.py
│   └── services/
│
├── frontend/                      # React + TypeScript dashboard
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── components/
│       ├── hooks/
│       ├── pages/
│       └── services/
│
├── ml/                            # ML pipeline
│   ├── data/
│   │   └── synthetic_generator.py
│   ├── models/
│   │   ├── reconstruction.py
│   │   └── risk_predictor.py
│   ├── training/
│   ├── evaluation/
│   └── export/
│
├── edge/                          # Edge inference simulation
│   ├── inference_service.py
│   └── runtime/
│
├── datasets/                      # Data storage
├── scripts/                       # Setup & utility scripts
├── tests/                         # Test suite
└── .github/workflows/             # CI/CD
```

---

## Clinical Context

### Pressure Injury Risk Zones

PRESSWISE monitors the following anatomical zones with zone-specific thresholds:

| Zone | Interface Pressure Threshold | Risk Window |
|---|---|---|
| Sacrum | >32 mmHg sustained | 2 hours |
| Heels | >28 mmHg sustained | 2 hours |
| Occiput | >25 mmHg sustained | 1.5 hours |
| Trochanters | >35 mmHg sustained | 2 hours |
| Shoulders | >30 mmHg sustained | 2 hours |

*Thresholds derived from NPUAP/EPUAP clinical guidelines (research context only).*

### Risk Stratification

| Score | Level | Action |
|---|---|---|
| 0.0 – 0.3 | 🟢 Low | Standard monitoring |
| 0.3 – 0.6 | 🟡 Moderate | Increased surveillance |
| 0.6 – 0.85 | 🟠 High | Immediate repositioning recommended |
| 0.85 – 1.0 | 🔴 Critical | Emergency intervention |

---

## Research & References

1. National Pressure Injury Advisory Panel (NPIAP) guidelines
2. Coleman et al. (2013). "A systematic review of the incidence and prevalence of pressure ulcers"
3. Jiang et al. (2021). "Deep learning-based pressure injury prediction using electronic health records"
4. Lustig et al. (2020). "Sparse MRI reconstruction via deep learning"

---

## Contributing

See [CONTRIBUTING.md](docs/CONTRIBUTING.md) for development guidelines.

---

## License

MIT License — see [LICENSE](LICENSE).

---

<div align="center">
Built with ❤️ for better patient outcomes · Not a medical device · Research prototype
</div>
