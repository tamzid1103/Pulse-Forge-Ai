"""PulseForge AI Models package.

PyTorch classes (AcousticAutoencoder, AutoencoderDetector) are resolved lazily via
__getattr__ so edge deployments using ONNX Runtime never fail when torch is absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.models.baseline import BaselineIsolationForest, BaselinePrediction
from src.models.onnx_runner import ORT_AVAILABLE, OnnxAutoencoderRunner
from src.models.registry import MachineModelBundle, ModelRegistry
from src.schemas import AutoencoderPrediction

if TYPE_CHECKING:
    from src.models.autoencoder import AcousticAutoencoder, AutoencoderDetector

__all__ = [
    "AcousticAutoencoder",
    "AutoencoderDetector",
    "AutoencoderPrediction",
    "BaselineIsolationForest",
    "BaselinePrediction",
    "MachineModelBundle",
    "ModelRegistry",
    "ORT_AVAILABLE",
    "OnnxAutoencoderRunner",
]


def __getattr__(name: str) -> Any:
    if name in ("AcousticAutoencoder", "AutoencoderDetector"):
        from src.models import autoencoder

        return getattr(autoencoder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
