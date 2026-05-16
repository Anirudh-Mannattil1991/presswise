"""
PRESSWISE — ONNX Export & Quantization Pipeline
=================================================
Exports trained PyTorch models to ONNX format for edge deployment.
Supports INT8 quantization for Raspberry Pi 4 target.

Usage:
    python export/export_onnx.py \
        --reconstruction_ckpt ../../checkpoints/reconstruction/best.pt \
        --risk_ckpt ../../checkpoints/risk/best.pt \
        --output_dir ../../edge/models \
        --quantize
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.reconstruction import PressureReconstructionNet
from models.risk_predictor import RiskPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Export Helpers
# ---------------------------------------------------------------------------

def export_reconstruction_model(
    checkpoint_path: Path,
    output_path: Path,
    opset_version: int = 17,
) -> Dict:
    """Export reconstruction CNN to ONNX."""
    logger.info("Loading reconstruction checkpoint: %s", checkpoint_path)

    model = PressureReconstructionNet()

    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            logger.info("Loaded checkpoint from epoch %d", ckpt.get("epoch", "?"))
        else:
            model.load_state_dict(ckpt)
    else:
        logger.warning("Checkpoint not found. Exporting untrained model (demo only).")

    model.eval()

    # Example input
    dummy_input = torch.zeros(1, 1, 32, 32)

    logger.info("Exporting reconstruction model to ONNX...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["sparse_map"],
        output_names=["dense_map"],
        dynamic_axes={
            "sparse_map": {0: "batch_size"},
            "dense_map": {0: "batch_size"},
        },
        do_constant_folding=True,
        export_params=True,
    )

    # Benchmark
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    latency_ms = (time.perf_counter() - t0) / 100 * 1000

    file_size_kb = output_path.stat().st_size / 1024

    info = {
        "model": "reconstruction",
        "output_path": str(output_path),
        "file_size_kb": round(file_size_kb, 1),
        "pytorch_latency_ms": round(latency_ms, 2),
        "input_shape": [1, 1, 32, 32],
        "output_shape": [1, 1, 128, 128],
        "opset_version": opset_version,
        "n_parameters": model.n_parameters,
    }
    logger.info("✅ Reconstruction model exported: %.1f KB, %.2f ms/frame", file_size_kb, latency_ms)
    return info


def export_risk_model(
    checkpoint_path: Path,
    output_path: Path,
    sequence_length: int = 12,
    opset_version: int = 17,
) -> Dict:
    """Export risk predictor CNN-LSTM to ONNX."""
    logger.info("Loading risk checkpoint: %s", checkpoint_path)

    model = RiskPredictor(sequence_length=sequence_length)

    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            seq_len = ckpt.get("sequence_length", sequence_length)
            logger.info("Loaded checkpoint from epoch %d", ckpt.get("epoch", "?"))
        else:
            model.load_state_dict(ckpt)
    else:
        logger.warning("Checkpoint not found. Exporting untrained model (demo only).")

    model.eval()

    # Example input: (B, T, 128, 128)
    dummy_input = torch.zeros(1, sequence_length, 128, 128)

    logger.info("Exporting risk model to ONNX...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["pressure_sequence"],
        output_names=["risk_score", "risk_logit", "attention_weights"],
        dynamic_axes={
            "pressure_sequence": {0: "batch_size"},
            "risk_score": {0: "batch_size"},
            "risk_logit": {0: "batch_size"},
            "attention_weights": {0: "batch_size"},
        },
        do_constant_folding=True,
        export_params=True,
    )

    # Benchmark
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = model(dummy_input)
    latency_ms = (time.perf_counter() - t0) / 20 * 1000

    file_size_kb = output_path.stat().st_size / 1024

    info = {
        "model": "risk_predictor",
        "output_path": str(output_path),
        "file_size_kb": round(file_size_kb, 1),
        "pytorch_latency_ms": round(latency_ms, 2),
        "input_shape": [1, sequence_length, 128, 128],
        "output_shapes": {"risk_score": [1, 1], "risk_logit": [1, 1], "attention_weights": [1, sequence_length]},
        "opset_version": opset_version,
        "n_parameters": model.n_parameters,
    }
    logger.info("✅ Risk model exported: %.1f KB, %.2f ms/inference", file_size_kb, latency_ms)
    return info


def quantize_model(onnx_path: Path, output_path: Path) -> None:
    """Apply INT8 dynamic quantization to an ONNX model."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType  # type: ignore[import]
        logger.info("Quantizing %s → %s", onnx_path.name, output_path.name)
        quantize_dynamic(
            str(onnx_path),
            str(output_path),
            weight_type=QuantType.QInt8,
        )
        orig_kb = onnx_path.stat().st_size / 1024
        quant_kb = output_path.stat().st_size / 1024
        logger.info(
            "Quantized: %.1f KB → %.1f KB (%.1f%% reduction)",
            orig_kb, quant_kb, (1 - quant_kb / orig_kb) * 100,
        )
    except ImportError:
        logger.warning("onnxruntime.quantization not available; skipping quantization")


def benchmark_onnx(onnx_path: Path, dummy_input: np.ndarray, n_runs: int = 100) -> Dict:
    """Benchmark ONNX model inference latency."""
    try:
        import onnxruntime as ort  # type: ignore[import]
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name

        # Warmup
        for _ in range(5):
            sess.run(None, {input_name: dummy_input})

        t0 = time.perf_counter()
        for _ in range(n_runs):
            sess.run(None, {input_name: dummy_input})
        latency_ms = (time.perf_counter() - t0) / n_runs * 1000

        return {"onnx_latency_ms": round(latency_ms, 2), "n_runs": n_runs}
    except Exception as e:
        logger.warning("ONNX benchmark failed: %s", e)
        return {}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    reconstruction_ckpt: Path,
    risk_ckpt: Path,
    output_dir: Path,
    quantize: bool = False,
    sequence_length: int = 12,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    export_info = {}

    # --- Reconstruction model ---
    recon_onnx = output_dir / "reconstruction.onnx"
    recon_info = export_reconstruction_model(reconstruction_ckpt, recon_onnx)
    export_info["reconstruction"] = recon_info

    # Benchmark ONNX
    dummy_sparse = np.zeros((1, 1, 32, 32), dtype=np.float32)
    bench = benchmark_onnx(recon_onnx, dummy_sparse)
    recon_info.update(bench)

    if quantize:
        recon_quant = output_dir / "reconstruction_int8.onnx"
        quantize_model(recon_onnx, recon_quant)
        bench_quant = benchmark_onnx(recon_quant, dummy_sparse)
        recon_info["quantized"] = {"path": str(recon_quant), **bench_quant}

    # --- Risk model ---
    risk_onnx = output_dir / "risk_predictor.onnx"
    risk_info = export_risk_model(risk_ckpt, risk_onnx, sequence_length=sequence_length)
    export_info["risk_predictor"] = risk_info

    dummy_seq = np.zeros((1, sequence_length, 128, 128), dtype=np.float32)
    bench_risk = benchmark_onnx(risk_onnx, dummy_seq, n_runs=20)
    risk_info.update(bench_risk)

    if quantize:
        risk_quant = output_dir / "risk_predictor_int8.onnx"
        quantize_model(risk_onnx, risk_quant)

    # --- Save export manifest ---
    manifest_path = output_dir / "model_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(export_info, f, indent=2)
    logger.info("Export manifest saved: %s", manifest_path)

    logger.info("\n=== EXPORT SUMMARY ===")
    for name, info in export_info.items():
        logger.info(
            "  %s: %.1f KB | PyTorch %.2fms | ONNX %.2fms",
            name,
            info.get("file_size_kb", 0),
            info.get("pytorch_latency_ms", 0),
            info.get("onnx_latency_ms", 0),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export PRESSWISE models to ONNX")
    parser.add_argument("--reconstruction_ckpt", type=str, default="../../checkpoints/reconstruction/best.pt")
    parser.add_argument("--risk_ckpt", type=str, default="../../checkpoints/risk/best.pt")
    parser.add_argument("--output_dir", type=str, default="../../edge/models")
    parser.add_argument("--sequence_length", type=int, default=12)
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()

    main(
        reconstruction_ckpt=Path(args.reconstruction_ckpt),
        risk_ckpt=Path(args.risk_ckpt),
        output_dir=Path(args.output_dir),
        quantize=args.quantize,
        sequence_length=args.sequence_length,
    )
