# PRESSWISE System Architecture

## Overview

PRESSWISE implements a three-tier edge-to-cloud architecture optimised for low-latency,
continuous pressure monitoring in clinical settings.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SENSOR LAYER                                 │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  Smart Textile Mattress Cover                                │   │
│  │  • 32×32 piezoresistive sensor grid (1024 nodes)            │   │
│  │  • Sensing range: 0–200 mmHg                                │   │
│  │  • Spatial resolution: ~3.5 cm between nodes                │   │
│  │  • Update rate: 2–4 Hz                                      │   │
│  └──────────────────────────────┬───────────────────────────────┘   │
│                                 │ UART / BLE 5.0                    │
│  ┌──────────────────────────────▼───────────────────────────────┐   │
│  │  STM32L4 Microcontroller                                     │   │
│  │  • ADC multiplexing (12-bit, 1kSPS)                         │   │
│  │  • Signal conditioning & offset calibration                 │   │
│  │  • Zero-insertion missing-sensor flagging                   │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │ BLE / WiFi / Ethernet
┌─────────────────────────────────▼───────────────────────────────────┐
│                         EDGE NODE (Raspberry Pi 4)                  │
│                                                                     │
│  ┌─────────────────┐   ┌──────────────────┐   ┌─────────────────┐  │
│  │ Sparse Buffer   │   │  CNN Reconstruct  │   │  CNN-LSTM Risk  │  │
│  │ (circular, 32   │──▶│  ONNX Runtime     │──▶│  Predictor      │  │
│  │  frames)        │   │  ~15 ms/frame     │   │  ~25 ms/seq     │  │
│  └─────────────────┘   └──────────────────┘   └────────┬────────┘  │
│                                                          │           │
│  ┌────────────────────────────────────────────────────▼─────────┐  │
│  │  SQLite Cache (local buffering during connectivity loss)      │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │ WebSocket / HTTPS
┌─────────────────────────────────▼───────────────────────────────────┐
│                      BACKEND (FastAPI)                               │
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │ Patient      │  │ Alert Engine │  │  Inference   │             │
│  │ Manager      │  │ (thresholds, │  │  Orchestrator│             │
│  │              │  │  cooldowns)  │  │  (ONNX/mock) │             │
│  └──────────────┘  └──────────────┘  └──────────────┘             │
│                                                                     │
│  REST API (/api/v1)          WebSocket (/ws/stream/{patient_id})   │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │ HTTP / WebSocket
┌─────────────────────────────────▼───────────────────────────────────┐
│                      DASHBOARD (React)                               │
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │  Pressure    │  │   Alert      │  │ Trend Charts │             │
│  │  Heatmap     │  │   Feed       │  │  (Recharts)  │             │
│  │  (Canvas)    │  │              │  │              │             │
│  └──────────────┘  └──────────────┘  └──────────────┘             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │  Risk Score  │  │   Posture    │  │  Zone Panel  │             │
│  │  Cards       │  │   Indicator  │  │              │             │
│  └──────────────┘  └──────────────┘  └──────────────┘             │
└─────────────────────────────────────────────────────────────────────┘
```

## ML Pipeline Detail

```
Raw Sparse Frame (32×32)
         │
         │  ~40% missing sensors (textile faults, gaps)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│   Sparse-to-Dense CNN (PressureReconstructionNet)   │
│                                                      │
│   Encoder: 32×32 → 16×16 → 8×8 → 4×4              │
│   Bottleneck: 4×4 with dilated convolutions         │
│   Decoder:  4×4 → 8×8 → 16×16 → 32×32 → 128×128  │
│   Output:   128×128 dense pressure map              │
│                                                      │
│   Loss:   L1 (0.7) + SSIM (0.3)                    │
│   Metric: MAE < 5.0 pressure units                  │
│   Size:   ~2.1M parameters                          │
└─────────────────────────────────────────────────────┘
         │
         │  Dense frame pushed to rolling window (T=12)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│   CNN-LSTM Risk Predictor (RiskPredictor)           │
│                                                      │
│   Per-frame:  CNN spatial extractor → 128-dim feat  │
│   Temporal:   BiLSTM (2 layers, 128 hidden)         │
│   Attention:  Temporal self-attention                │
│   Heads:      Regression (risk score) +              │
│               Classification (high/low risk)         │
│                                                      │
│   Loss:   MSE (0.6) + BCE (0.4)                     │
│   Metric: AUC-ROC > 0.85, F1 > 0.75                │
│   Size:   ~4.2M parameters                          │
└─────────────────────────────────────────────────────┘
         │
         ▼
   Risk Score ∈ [0.0, 1.0]
   Attention weights (interpretable temporal attribution)
```

## Data Flow

```
Sensor Acquisition (2 Hz)
    └── Sparse frame (32×32, ~40% missing) ──▶ Edge buffer
                                                    │
                                              CNN reconstruct
                                                    │
                                         Dense map (128×128)
                                                    │
                                              Risk sequence
                                              (last 12 frames)
                                                    │
                                          CNN-LSTM predict
                                                    │
                                            Risk score
                                                    │
                                  ┌─────────────────┴──────────────────┐
                                  │                                     │
                              Zone eval                          Threshold check
                                  │                                     │
                          Zone pressure stats              Alert generation
                                  │                                     │
                              WebSocket broadcast ◀──────────────────────┘
                                  │
                           React dashboard update (2 Hz)
```

## Alert Escalation Logic

```
Zone pressure > threshold?
        │
    YES ├──▶ Was last alert > 5 min ago?
        │           │
        │       YES ├──▶ Severity = pressure > 1.25× threshold? CRITICAL : HIGH : WARNING
        │           │           │
        │           │    Generate alert with repositioning recommendations
        │           │
        │       NO  ├──▶ Suppressed (cooldown)
        │
Risk score > 0.60?
        │
    YES ├──▶ Was last risk alert > 3 min ago?
        │           │
        │       YES ├──▶ Severity = score > 0.85? CRITICAL : HIGH
        │           │           │
        │           │    Generate alert + escalation recommendations
        │           │
        │       NO  ├──▶ Suppressed
        │
Last repositioned > 120 min?
        │
    YES ├──▶ Generate repositioning reminder (WARNING)
```
