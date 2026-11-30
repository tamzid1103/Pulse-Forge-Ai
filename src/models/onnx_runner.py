"""
Lightweight ONNX Runtime CPU Autoencoder Runner for PulseForge AI (Milestone M13).

Provides zero-PyTorch edge inference using onnxruntime CPUExecutionProvider while
matching the exact public interface and output precision of AutoencoderDetector.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.config import ModelConfig
from src.exceptions import ModelNotFoundError
from src.features import FeatureTensor
from src.schemas import AutoencoderPrediction

logger = logging.getLogger("pulseforge.models.onnx_runner")

try:
    import onnxruntime as ort

    ORT_AVAILABLE = True
except ImportError:
    ort = None  # type: ignore[assignment]
    ORT_AVAILABLE = False


class OnnxAutoencoderRunner:
    """
    ONNX Runtime CPU inference wrapper mirroring AutoencoderDetector.

    Executes exported dual-output ONNX graphs (`input` -> `reconstruction`, `latent`)
    with dynamic batch sizing and no runtime dependency on PyTorch.
    """

    def __init__(
        self,
        onnx_path: Path | str,
        config: ModelConfig | None = None,
        threshold: float | None = None,
        intra_op_threads: int = 2,
    ) -> None:
        if not ORT_AVAILABLE or ort is None:
            raise ImportError(
                "onnxruntime is not installed. Install onnxruntime to run ONNX edge inference."
            )

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise ModelNotFoundError(f"ONNX model artifact not found: {self.onnx_path}")

        self.config = config or ModelConfig()
        self.threshold = threshold
        self.is_trained: bool = True

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = max(1, int(intra_op_threads))
        sess_options.inter_op_num_threads = 1

        try:
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ModelNotFoundError(
                f"Failed to initialize ONNX Runtime session from '{self.onnx_path.name}': {exc}"
            ) from exc

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 2:
            raise ModelNotFoundError(
                f"Invalid ONNX graph signature in '{self.onnx_path.name}': "
                f"expected 1 input and >=2 outputs (reconstruction, latent)."
            )

        self._input_name = inputs[0].name
        self._output_names = [outputs[0].name, outputs[1].name]

    def _run_session(self, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Validate input array shape/finiteness and run single ORT pass."""
        if feats.ndim != 2 or feats.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Expected flattened feature shape (N, {self.config.input_dim}), got {feats.shape}"
            )
        if feats.shape[0] == 0:
            raise ValueError("Input feature batch cannot be empty.")
        if not np.all(np.isfinite(feats)):
            raise ValueError("Input feature tensor contains NaN or Inf values.")

        x = np.ascontiguousarray(feats, dtype=np.float32)
        rec_raw, latent_raw = self._session.run(self._output_names, {self._input_name: x})
        return np.asarray(rec_raw, dtype=np.float32), np.asarray(latent_raw, dtype=np.float32)

    def reconstruct(self, tensor: FeatureTensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Reconstruct a FeatureTensor via ONNX Runtime and compute per-segment MSE.

        Returns:
            (reconstructed segments `(N, n_mels, n_frames)`, segment MSEs `(N,)`)
        """
        feats = tensor.to_flattened()
        n_segs, n_mels, n_frames = tensor.features.shape
        x_rec, _ = self._run_session(feats)
        segment_mse = np.mean((feats.astype(np.float32) - x_rec) ** 2, axis=1)
        rec_array = x_rec.reshape(n_segs, n_mels, n_frames)
        return rec_array.astype(np.float32), segment_mse.astype(np.float32)

    def predict_segment_scores(self, tensor: FeatureTensor) -> np.ndarray:
        """Compute reconstruction MSE error for each segment."""
        _, segment_mse = self.reconstruct(tensor)
        return segment_mse

    @staticmethod
    def _aggregate_scores(seg_scores: np.ndarray, aggregation: str) -> float:
        """Aggregate segment MSE scores into a recording-level scalar."""
        if aggregation == "max":
            return float(np.max(seg_scores))
        if aggregation == "percentile_95":
            return float(np.percentile(seg_scores, 95))
        return float(np.mean(seg_scores))

    def predict_recording_score(self, tensor: FeatureTensor) -> float:
        """Aggregate segment MSE scores into recording-level anomaly score."""
        seg_scores = self.predict_segment_scores(tensor)
        return self._aggregate_scores(seg_scores, self.config.score_aggregation)

    def extract_latent_embeddings(self, tensor: FeatureTensor) -> np.ndarray:
        """Extract latent bottleneck embeddings `(N, latent_dim)` for familiarity checks."""
        feats = tensor.to_flattened()
        _, latent = self._run_session(feats)
        return latent.astype(np.float32)

    def predict(self, tensor: FeatureTensor) -> AutoencoderPrediction:
        """Run end-to-end ONNX inference and return structured AutoencoderPrediction."""
        if self.threshold is None:
            raise RuntimeError("Threshold must be set before running prediction.")

        seg_scores = self.predict_segment_scores(tensor)
        rec_score = self._aggregate_scores(seg_scores, self.config.score_aggregation)
        is_anomaly = bool(rec_score >= self.threshold)
        status: Literal["normal", "possible_anomaly"] = (
            "possible_anomaly" if is_anomaly else "normal"
        )

        return AutoencoderPrediction(
            anomaly_score=round(rec_score, 4),
            threshold=round(self.threshold, 4),
            is_anomaly=is_anomaly,
            status=status,
            reconstruction_errors=[round(float(s), 4) for s in seg_scores],
            score_aggregation=self.config.score_aggregation,
        )

    @classmethod
    def load(
        cls,
        filepath: Path | str,
        intra_op_threads: int = 2,
    ) -> OnnxAutoencoderRunner:
        """
        Load an ONNX model (.onnx) and its paired metadata (.json).
        Refuses to load if metadata config fields or calibration threshold are missing.
        """
        raw_path = Path(filepath)
        onnx_path = raw_path if raw_path.suffix == ".onnx" else raw_path.with_suffix(".onnx")
        json_path = onnx_path.with_suffix(".json")

        if not onnx_path.is_file():
            raise ModelNotFoundError(f"ONNX model artifact not found: {onnx_path}")
        if not json_path.is_file():
            raise ModelNotFoundError(f"Model metadata JSON not found: {json_path}")

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta: dict[str, Any] = json.load(f)
        except Exception as exc:
            raise ModelNotFoundError(f"Corrupt model metadata JSON '{json_path.name}': {exc}") from exc

        arch = meta.get("architecture")
        tr_cfg = meta.get("training_config", {})
        threshold = meta.get("threshold")
        if not isinstance(arch, dict) or threshold is None:
            raise ModelNotFoundError(
                f"Incompatible metadata in '{json_path.name}': missing 'architecture' or 'threshold'."
            )

        cfg = ModelConfig(
            input_dim=int(arch.get("input_dim", 4096)),
            hidden_dims=tuple(int(d) for d in arch.get("hidden_dims", (512, 128, 64))),
            latent_dim=int(arch.get("latent_dim", 32)),
            score_aggregation=str(tr_cfg.get("score_aggregation", "mean")),
            target_fpr=float(tr_cfg.get("target_fpr", 0.10)),
        )

        runner = cls(
            onnx_path=onnx_path,
            config=cfg,
            threshold=float(threshold),
            intra_op_threads=intra_op_threads,
        )
        logger.info("Loaded OnnxAutoencoderRunner from %s (threshold=%s)", onnx_path.name, runner.threshold)
        return runner
