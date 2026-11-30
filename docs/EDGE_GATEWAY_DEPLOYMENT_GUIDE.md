# PulseForge AI — Edge Gateway Deployment Guide (Milestone M13)

Deploy PulseForge AI across resource-constrained industrial edge gateways (**Raspberry Pi 5**, **NVIDIA Jetson Orin Nano**, or factory IPCs) using **ONNX Runtime CPU** with zero runtime PyTorch dependency and automatic store-and-forward SQLite offline failover.

---

## 1. Export & Validate ONNX Models

Generate dynamic-batch dual-output ONNX models (`input -> (reconstruction, latent)`) for all 4 trained MIMII equipment families (`fan`, `pump`, `valve`, `slider`):

```bash
.venv/bin/python scripts/export_onnx.py
```

### Empirical Verification & CPU Latency (`results/onnx_benchmark.json`)
Measured on 10-second acoustic recordings (`19` overlapping 1.0s Mel segments, `onnxruntime 1.32.0`, `opset 18`):

| Machine Family | Exported File | Max Reconstruction Diff ($\epsilon < 10^{-5}$) | Max Latent Diff | PyTorch CPU Mean | ONNX CPU Mean | P95 Latency |
|---|---|---|---|---|---|---|
| Centrifugal Fan | `autoencoder_fan_id_00.onnx` (16.63 MB) | `1.073e-06` | `3.576e-07` | `3.73 ms` | **`2.13 ms`** | `2.56 ms` |
| Centrifugal Pump | `autoencoder_pump_id_00.onnx` (16.63 MB) | `6.557e-07` | `4.172e-07` | `3.09 ms` | **`2.25 ms`** | `2.78 ms` |
| Control Valve | `autoencoder_valve_id_00.onnx` (16.63 MB) | `8.345e-07` | `1.788e-07` | `3.73 ms` | **`2.26 ms`** | `2.81 ms` |
| Linear Slide Rail | `autoencoder_slider_id_00.onnx` (16.63 MB) | `8.345e-07` | `2.384e-07` | `3.93 ms` | **`2.14 ms`** | `2.57 ms` |

All 4 machine families match PyTorch outputs within `~1e-6` and execute ~14x faster than the `< 30 ms` edge target.

---

## 2. Switching Runtime Backends (`PULSEFORGE_INFERENCE_BACKEND`)

Control which backend `ModelRegistry` (`src/models/registry.py`) loads:

- `PULSEFORGE_INFERENCE_BACKEND=pytorch` *(default)* — Standard PyTorch checkpoint inference.
- `PULSEFORGE_INFERENCE_BACKEND=onnx` — Runs strictly on `OnnxAutoencoderRunner` (`src/models/onnx_runner.py`) with zero PyTorch requirement.
- `PULSEFORGE_INFERENCE_BACKEND=auto` — Uses ONNX Runtime when `.onnx` artifacts exist, falling back seamlessly to PyTorch otherwise.

---

## 3. Standalone Docker Edge Container (`deploy/Dockerfile.edge`)

`deploy/requirements.edge.txt` omits PyTorch completely and installs only `onnxruntime`, `numpy`, `scipy`, `librosa`, `soundfile`, `scikit-learn`, and FastAPI/Uvicorn.

```bash
# 1. Ensure ONNX graphs are exported locally first
.venv/bin/python scripts/export_onnx.py

# 2. Build the lean edge gateway container
docker build -f deploy/Dockerfile.edge -t pulseforge-edge:v1 .

# 3. Run edge service on localhost (add --env-file .env for optional cloud sync)
docker run -d \
  --name pulseforge-edge \
  -p 127.0.0.1:8000:8000 \
  -v pulseforge_edge_data:/app/data \
  --restart unless-stopped \
  pulseforge-edge:v1

# 4. Verify health & active ONNX backend
curl -s http://127.0.0.1:8000/api/v1/system/status
```

---

## 4. 24/7 Bare-Metal Systemd Recipe (Raspberry Pi 5 / Jetson Orin Nano)

1. Provision `/opt/pulseforge-ai` with a Python 3.11+ venv using `deploy/requirements.edge.txt` and copy exported `model_artifacts/*.onnx`.
2. Create dedicated unprivileged service user:
   ```bash
   sudo useradd --system --no-create-home --shell /usr/sbin/nologin pulseforge
   sudo chown -R pulseforge:pulseforge /opt/pulseforge-ai/data
   ```
3. Install and enable [`deploy/pulseforge-edge.service`](../deploy/pulseforge-edge.service):
   ```bash
   sudo cp deploy/pulseforge-edge.service /etc/systemd/system/pulseforge-edge.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now pulseforge-edge
   sudo systemctl status pulseforge-edge
   ```

---

## 5. Offline-First Resilience on the Factory Floor

When factory Wi-Fi or WAN drops, the edge gateway continues full ONNX anomaly screening (`< 3 ms`), writes metadata locally to SQLite (`sync_status = 'pending'`), and reports `"Offline Mode : Operating Locally"`. Once internet reconnects, queued inspection runs automatically batch-upsert to your cloud database idempotently by UUID (`DEC-017`).
