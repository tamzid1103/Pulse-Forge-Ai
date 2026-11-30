"""
ONNX Export, Numerical Parity Validation, and CPU Latency Benchmark (Milestone M13).

Exports trained PyTorch AcousticAutoencoder checkpoints (`autoencoder_<type>_id_00.pt`)
into optimized ONNX graphs with dynamic batching (`reconstruction`, `latent` outputs),
validates numerical agreement against PyTorch within epsilon = 1e-5, and benchmarks
CPU inference latency vs PyTorch.

Usage:
    python scripts/export_onnx.py
    python scripts/export_onnx.py --machines fan pump --tolerance 1e-5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import onnx
import onnxruntime as ort

from src.config import AppConfig, setup_logging
from src.features import FeatureTensor
from src.models.autoencoder import AcousticAutoencoder, AutoencoderDetector
from src.models.onnx_runner import OnnxAutoencoderRunner


class _OnnxAutoencoderExportWrapper(torch.nn.Module):
    """Wraps AcousticAutoencoder to emit `(reconstruction, latent)` in one ONNX graph pass."""

    def __init__(self, autoencoder: AcousticAutoencoder) -> None:
        super().__init__()
        self.autoencoder = autoencoder

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.autoencoder.encode(x)
        reconstruction = self.autoencoder.decode(latent)
        return reconstruction, latent


def export_machine_to_onnx(
    pt_path: Path,
    onnx_path: Path,
    opset_version: int = 18,
    tolerance: float = 1e-5,
    benchmark_runs: int = 40,
) -> dict[str, Any]:
    """Export one PyTorch Autoencoder checkpoint to ONNX, verify parity, and benchmark CPU latency."""
    detector = AutoencoderDetector.load(pt_path, device="cpu")
    detector.model.eval()

    input_dim = detector.config.input_dim
    wrapper = _OnnxAutoencoderExportWrapper(detector.model)
    wrapper.eval()

    dummy_input = torch.randn(4, input_dim, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Export using legacy TorchScript exporter when possible for compact self-contained weights,
    # falling back cleanly if PyTorch forces dynamo exporter.
    try:
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["reconstruction", "latent"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "reconstruction": {0: "batch_size"},
                "latent": {0: "batch_size"},
            },
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["reconstruction", "latent"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "reconstruction": {0: "batch_size"},
                "latent": {0: "batch_size"},
            },
        )

    # Structural ONNX check
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    # Numerical Parity Verification across dynamic batch sizes (1, 7, 19 segments = ~10s WAV)
    runner = OnnxAutoencoderRunner.load(onnx_path, intra_op_threads=2)
    rng = np.random.default_rng(42)

    max_rec_diff = 0.0
    max_lat_diff = 0.0
    max_score_diff = 0.0

    for n_segs in (1, 7, 19):
        raw_feats = rng.standard_normal((n_segs, 128, 32), dtype=np.float32)
        ft = FeatureTensor(
            features=raw_feats,
            sample_rate=16000,
            n_mels=128,
            n_frames=32,
        )
        pt_rec, pt_mse = detector.reconstruct(ft)
        pt_lat = detector.extract_latent_embeddings(ft)
        pt_score = detector.predict_recording_score(ft)

        ox_rec, ox_mse = runner.reconstruct(ft)
        ox_lat = runner.extract_latent_embeddings(ft)
        ox_score = runner.predict_recording_score(ft)

        max_rec_diff = max(max_rec_diff, float(np.max(np.abs(pt_rec - ox_rec))))
        max_lat_diff = max(max_lat_diff, float(np.max(np.abs(pt_lat - ox_lat))))
        max_score_diff = max(max_score_diff, abs(float(pt_score) - float(ox_score)))

        if max_rec_diff >= tolerance or max_lat_diff >= tolerance:
            raise RuntimeError(
                f"ONNX parity check failed for {onnx_path.name} (batch={n_segs}): "
                f"rec_diff={max_rec_diff:.2e}, lat_diff={max_lat_diff:.2e} >= tol={tolerance:.2e}"
            )

    # Benchmark CPU latency on a 10-second audio segment tensor (19 overlapping 1.0s windows)
    bench_ft = FeatureTensor(
        features=rng.standard_normal((19, 128, 32), dtype=np.float32),
        sample_rate=16000,
        n_mels=128,
        n_frames=32,
    )

    # Warmup
    for _ in range(5):
        detector.predict_recording_score(bench_ft)
        detector.extract_latent_embeddings(bench_ft)
        runner.predict_recording_score(bench_ft)
        runner.extract_latent_embeddings(bench_ft)

    pt_times_ms: list[float] = []
    ox_times_ms: list[float] = []
    for _ in range(benchmark_runs):
        t0 = time.perf_counter()
        detector.predict_recording_score(bench_ft)
        detector.extract_latent_embeddings(bench_ft)
        pt_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        runner.predict_recording_score(bench_ft)
        runner.extract_latent_embeddings(bench_ft)
        ox_times_ms.append((time.perf_counter() - t1) * 1000.0)

    pt_mean = float(np.mean(pt_times_ms))
    ox_mean = float(np.mean(ox_times_ms))
    ox_p95 = float(np.percentile(ox_times_ms, 95))
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)

    return {
        "pt_artifact": pt_path.name,
        "onnx_artifact": onnx_path.name,
        "onnx_size_mb": size_mb,
        "opset_version": opset_version,
        "onnxruntime_version": ort.__version__,
        "parity": {
            "tolerance": tolerance,
            "max_reconstruction_abs_diff": float(f"{max_rec_diff:.3e}"),
            "max_latent_abs_diff": float(f"{max_lat_diff:.3e}"),
            "max_score_abs_diff": float(f"{max_score_diff:.3e}"),
            "passed": bool(max_rec_diff < tolerance and max_lat_diff < tolerance),
        },
        "latency_10s_segment_ms": {
            "pytorch_mean_ms": round(pt_mean, 3),
            "onnx_mean_ms": round(ox_mean, 3),
            "onnx_p95_ms": round(ox_p95, 3),
            "speedup_ratio": round(pt_mean / max(ox_mean, 1e-6), 2),
            "under_30ms_target": bool(ox_mean < 30.0),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PulseForge Autoencoders to ONNX")
    parser.add_argument(
        "--machines",
        nargs="+",
        default=["fan", "pump", "valve", "slider"],
        help="Machine types to export (default: all 4 families).",
    )
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version.")
    parser.add_argument("--tolerance", type=float, default=1e-5, help="Parity max abs diff.")
    parser.add_argument("--runs", type=int, default=40, help="Benchmark repetitions.")
    args = parser.parse_args()

    setup_logging("INFO")
    cfg = AppConfig()
    summary: dict[str, Any] = {}

    for m_type in args.machines:
        pt_path = cfg.paths.model_artifacts_dir / f"autoencoder_{m_type}_id_00.pt"
        onnx_path = cfg.paths.model_artifacts_dir / f"autoencoder_{m_type}_id_00.onnx"
        if not pt_path.is_file():
            print(f"[SKIP] Missing checkpoint: {pt_path}")
            continue
        metrics = export_machine_to_onnx(
            pt_path=pt_path,
            onnx_path=onnx_path,
            opset_version=args.opset,
            tolerance=args.tolerance,
            benchmark_runs=args.runs,
        )
        summary[m_type] = metrics
        print(
            f"[OK] {m_type}: rec_diff={metrics['parity']['max_reconstruction_abs_diff']:.2e}, "
            f"lat_diff={metrics['parity']['max_latent_abs_diff']:.2e}, "
            f"PyTorch={metrics['latency_10s_segment_ms']['pytorch_mean_ms']:.2f}ms -> "
            f"ONNX={metrics['latency_10s_segment_ms']['onnx_mean_ms']:.2f}ms"
        )

    out_path = cfg.paths.results_dir / "onnx_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved ONNX benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
