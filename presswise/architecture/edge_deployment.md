# PRESSWISE — Edge Deployment Architecture

## Target Hardware: Raspberry Pi 4 (4GB)

| Component | Spec |
|---|---|
| CPU | ARM Cortex-A72, quad-core @ 1.8 GHz |
| RAM | 4 GB LPDDR4 |
| Storage | 32 GB microSD (Class 10) |
| OS | Raspberry Pi OS Lite (64-bit) |
| Connectivity | Gigabit Ethernet, WiFi 802.11ac, BLE 5.0 |
| Power | 5V/3A USB-C |

## Inference Performance Targets

| Model | Size | Latency (RPi 4) | Latency (Server) |
|---|---|---|---|
| CNN Reconstruction | ~8 MB | ~15 ms/frame | ~2 ms/frame |
| CNN-LSTM Risk | ~16 MB | ~25 ms/seq | ~5 ms/seq |
| **Total pipeline** | ~24 MB | **<50 ms** | **<10 ms** |

*INT8 quantization reduces size ~75% and improves latency ~2× on ARM.*

## Edge Deployment Steps

```bash
# 1. Flash Raspberry Pi OS Lite (64-bit) to SD card
# 2. Enable SSH, configure WiFi

# 3. Install ONNX Runtime for ARM64
pip install onnxruntime

# 4. Copy edge inference service
scp -r edge/ pi@presswise-edge-01:/home/pi/presswise/

# 5. Copy quantized ONNX models
scp edge/models/reconstruction_int8.onnx pi@presswise-edge-01:/home/pi/presswise/models/
scp edge/models/risk_predictor_int8.onnx pi@presswise-edge-01:/home/pi/presswise/models/

# 6. Install systemd service
scp deployment/edge/presswise-edge.service pi@presswise-edge-01:/etc/systemd/system/
systemctl enable presswise-edge
systemctl start presswise-edge

# 7. Run edge inference service
python edge/inference_service.py \
    --reconstruction_model models/reconstruction_int8.onnx \
    --risk_model models/risk_predictor_int8.onnx \
    --patient_id P001 \
    --backend_url http://presswise-server:8000/api/v1/edge/frames
```

## Offline Resilience

The edge node buffers all data locally in SQLite during connectivity loss:

```
Network outage detected
    │
    ▼
Continue local inference at 2 Hz
    │
Store frames + risk scores in SQLite (edge_cache.db)
    │
Connectivity restored
    │
    ▼
Sync buffered frames to backend (batch upload)
    │
Mark frames as synced in local DB
    │
Resume real-time streaming
```

## Security Considerations (Production)

1. **TLS**: All backend communication over HTTPS/WSS
2. **Device auth**: JWT tokens per edge device
3. **Network isolation**: Edge node on dedicated VLAN
4. **Data minimisation**: Only aggregate statistics sent to cloud; raw frames stay on edge
5. **Update mechanism**: OTA firmware updates via signed packages

## Systemd Service File

```ini
[Unit]
Description=PRESSWISE Edge Inference Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/presswise
ExecStart=/usr/bin/python3 edge/inference_service.py \
    --reconstruction_model models/reconstruction_int8.onnx \
    --risk_model models/risk_predictor_int8.onnx \
    --patient_id P001 \
    --sample_rate_hz 2.0
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```
