"""
Unit and Integration Tests for ONNX Edge Runtime Packaging (Milestone M13).

Validates:
- Numerical parity between PyTorch AutoencoderDetector and OnnxAutoencoderRunner (epsilon < 1e-5).
- Dynamic batch sizes (1, 7, 19 segments).
- Error handling on missing/corrupt ONNX or JSON files, bad dimensions, and non-finite inputs.
- ModelRegistry backend selection ('pytorch', 'onnx', 'auto') and fallback behavior.
- End-to-end PulseForgeService inference via ONNX on real fan & pump demo audio.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.export_onnx import export_machine_to_onnx
from src.config import AppConfig, ModelConfig
from src.decision import DecisionStatus
from src.exceptions import ModelNotFoundError
from src.features import FeatureTensor
from src.models.autoencoder import AutoencoderDetector
from src.models.onnx_runner import OnnxAutoencoderRunner
from src.models.registry import ModelRegistry
from src.persistence import AnalysisStore
from src.service import PulseForgeService

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestOnnxAutoencoderRunner:
    def test_parity_and_dynamic_batches_across_all_machines(self) -> None:
        cfg = AppConfig()
        rng = np.random.default_rng(123)

        for m_type in ("fan", "pump", "valve", "slider"):
            pt_path = cfg.paths.model_artifacts_dir / f"autoencoder_{m_type}_id_00.pt"
            onnx_path = cfg.paths.model_artifacts_dir / f"autoencoder_{m_type}_id_00.onnx"
            assert onnx_path.is_file(), f"Missing exported ONNX model: {onnx_path}"

            pt_det = AutoencoderDetector.load(pt_path, device="cpu")
            ox_run = OnnxAutoencoderRunner.load(onnx_path, intra_op_threads=2)

            assert ox_run.threshold == pytest.approx(pt_det.threshold, rel=1e-6)

            for n_segs in (1, 7, 19):
                ft = FeatureTensor(
                    features=rng.standard_normal((n_segs, 128, 32), dtype=np.float32),
                    sample_rate=16000,
                    n_mels=128,
                    n_frames=32,
                )
                pt_rec, pt_mse = pt_det.reconstruct(ft)
                pt_lat = pt_det.extract_latent_embeddings(ft)

                ox_rec, ox_mse = ox_run.reconstruct(ft)
                ox_lat = ox_run.extract_latent_embeddings(ft)

                assert ox_rec.shape == pt_rec.shape
                assert ox_lat.shape == pt_lat.shape
                assert float(np.max(np.abs(pt_rec - ox_rec))) < 1e-5
                assert float(np.max(np.abs(pt_lat - ox_lat))) < 1e-5
                assert float(np.max(np.abs(pt_mse - ox_mse))) < 1e-5

                pt_pred = pt_det.predict(ft)
                ox_pred = ox_run.predict(ft)
                assert ox_pred.status == pt_pred.status
                assert ox_pred.anomaly_score == pytest.approx(pt_pred.anomaly_score, abs=1e-4)

    def test_missing_corrupt_and_invalid_inputs(self, tmp_path: Path) -> None:
        missing_onnx = tmp_path / "does_not_exist.onnx"
        with pytest.raises(ModelNotFoundError):
            OnnxAutoencoderRunner.load(missing_onnx)

        # ONNX exists, metadata missing
        bad_onnx = tmp_path / "corrupt.onnx"
        bad_onnx.write_bytes(b"not-an-onnx-protobuf")
        with pytest.raises(ModelNotFoundError):
            OnnxAutoencoderRunner.load(bad_onnx)

        # Metadata present & valid, ONNX bytes corrupt
        meta_file = tmp_path / "corrupt.json"
        meta_file.write_text(
            json.dumps(
                {
                    "threshold": 0.5,
                    "architecture": {"input_dim": 4096, "hidden_dims": [512, 128, 64], "latent_dim": 32},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ModelNotFoundError):
            OnnxAutoencoderRunner.load(bad_onnx)

        # Validate input shape and NaN checks on real model
        fan_onnx = PROJECT_ROOT / "model_artifacts" / "autoencoder_fan_id_00.onnx"
        runner = OnnxAutoencoderRunner.load(fan_onnx)

        bad_shape = FeatureTensor(
            features=np.zeros((2, 64, 32), dtype=np.float32),
            sample_rate=16000,
            n_mels=64,
            n_frames=32,
        )
        with pytest.raises(ValueError):
            runner.reconstruct(bad_shape)

        nan_arr = np.zeros((2, 128, 32), dtype=np.float32)
        nan_arr[0, 0, 0] = np.nan
        bad_nan = FeatureTensor(features=nan_arr, sample_rate=16000, n_mels=128, n_frames=32)
        with pytest.raises(ValueError):
            runner.predict_recording_score(bad_nan)

    def test_export_and_parity_in_isolated_tmp(self, tmp_path: Path) -> None:
        fan_pt = PROJECT_ROOT / "model_artifacts" / "autoencoder_fan_id_00.pt"
        fan_tmp_pt = tmp_path / "autoencoder_fan_id_00.pt"
        fan_tmp_json = tmp_path / "autoencoder_fan_id_00.json"
        onnx_out = tmp_path / "autoencoder_fan_id_00.onnx"
        fan_tmp_pt.write_bytes(fan_pt.read_bytes())
        fan_tmp_json.write_bytes(fan_pt.with_suffix(".json").read_bytes())

        report = export_machine_to_onnx(
            pt_path=fan_tmp_pt,
            onnx_path=onnx_out,
            tolerance=1e-5,
            benchmark_runs=5,
        )
        assert onnx_out.is_file()
        assert report["parity"]["passed"] is True
        assert report["latency_10s_segment_ms"]["under_30ms_target"] is True


class TestOnnxRegistryAndServiceIntegration:
    def test_registry_onnx_and_auto_routing(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        reg_onnx = ModelRegistry(
            model_dir=cfg.paths.model_artifacts_dir,
            supported_types=("fan", "pump", "valve", "slider"),
            inference_backend="onnx",
        )
        summary = reg_onnx.get_status_summary()
        for m in ("fan", "pump", "valve", "slider"):
            assert summary[m]["model_ready"] is True
            assert summary[m]["runtime_backend"] == "onnx"
            assert isinstance(reg_onnx.get_bundle(m).detector, OnnxAutoencoderRunner)  # type: ignore[union-attr]

        # When .onnx is absent, 'auto' falls back cleanly to PyTorch
        for fn in (
            "autoencoder_fan_id_00.pt",
            "autoencoder_fan_id_00.json",
            "scaler_params.json",
            "familiarity_fan_id_00.joblib",
        ):
            (tmp_path / fn).write_bytes((cfg.paths.model_artifacts_dir / fn).read_bytes())

        reg_auto_fallback = ModelRegistry(
            model_dir=tmp_path,
            supported_types=("fan",),
            inference_backend="auto",
        )
        fan_bundle = reg_auto_fallback.get_bundle("fan")
        assert fan_bundle is not None and fan_bundle.is_ready
        assert fan_bundle.runtime_backend == "pytorch"

    def test_end_to_end_service_onnx_matches_pytorch_on_demo_wavs(self) -> None:
        demo_dir = PROJECT_ROOT / "demo_audio"
        svc_pt = PulseForgeService(
            config=AppConfig(inference_backend="pytorch"),
            store=AnalysisStore(":memory:"),
        )
        svc_ox = PulseForgeService(
            config=AppConfig(inference_backend="onnx"),
            store=AnalysisStore(":memory:"),
        )

        cases = [
            ("fan", "01_normal_fan.wav", DecisionStatus.NORMAL),
            ("fan", "02_bearing_anomaly.wav", DecisionStatus.POSSIBLE_ANOMALY),
            ("pump", "06_pump_normal.wav", DecisionStatus.NORMAL),
            ("pump", "07_pump_anomaly.wav", DecisionStatus.POSSIBLE_ANOMALY),
        ]
        for m_type, fname, expected_status in cases:
            wav_path = demo_dir / fname
            res_pt, _, _ = svc_pt.analyze_audio(wav_path, filename=fname, machine_type=m_type, record_to_db=False)
            res_ox, _, _ = svc_ox.analyze_audio(wav_path, filename=fname, machine_type=m_type, record_to_db=False)

            assert res_ox.status == expected_status
            assert res_ox.status == res_pt.status
            assert res_ox.model_prediction is not None and res_pt.model_prediction is not None
            assert res_ox.model_prediction.anomaly_score == pytest.approx(
                res_pt.model_prediction.anomaly_score, abs=1e-4
            )
            assert res_ox.familiarity is not None and res_pt.familiarity is not None
            assert res_ox.familiarity.score == pytest.approx(res_pt.familiarity.score, abs=1e-3)

    def test_registry_onnx_missing_artifact_reports_not_ready(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cfg = AppConfig()
        for fn in (
            "autoencoder_fan_id_00.pt",
            "autoencoder_fan_id_00.json",
            "scaler_params.json",
            "familiarity_fan_id_00.joblib",
        ):
            (tmp_path / fn).write_bytes((cfg.paths.model_artifacts_dir / fn).read_bytes())

        with caplog.at_level(logging.ERROR, logger="pulseforge.registry"):
            reg = ModelRegistry(
                model_dir=tmp_path,
                supported_types=("fan",),
                inference_backend="onnx",
            )

        bundle = reg.get_bundle("fan")
        assert bundle is not None
        assert bundle.runtime_backend == "onnx"
        assert bundle.detector is None
        assert bundle.is_ready is False
        assert any("Missing ONNX artifact" in rec.message for rec in caplog.records)

    def test_zero_pytorch_edge_subprocess_inference(self) -> None:
        script = (
            "import importlib.abc, os, sys\n"
            "BLOCKED = ('torch', 'matplotlib', 'onnx', 'onnxscript', 'groq', 'streamlit', 'pandas', 'plotly')\n"
            "class EdgeBlocker(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        top = fullname.split('.')[0]\n"
            "        if top == 'onnxruntime':\n"
            "            return None\n"
            "        if top in BLOCKED:\n"
            "            raise ModuleNotFoundError(f'Blocked in edge check: {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, EdgeBlocker())\n"
            "os.environ['PULSEFORGE_INFERENCE_BACKEND'] = 'onnx'\n"
            "from src.config import get_default_config\n"
            "from src.decision import DecisionStatus\n"
            "from src.persistence import AnalysisStore\n"
            "from src.service import PulseForgeService\n"
            "svc = PulseForgeService(config=get_default_config(), store=AnalysisStore(':memory:'))\n"
            "assert 'torch' not in sys.modules\n"
            "assert svc.registry.get_bundle('fan').runtime_backend == 'onnx'\n"
            "res, _, _ = svc.analyze_audio('demo_audio/01_normal_fan.wav', machine_type='fan', record_to_db=False)\n"
            "assert res.status == DecisionStatus.NORMAL\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
