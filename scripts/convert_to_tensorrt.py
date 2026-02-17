"""
Python script to convert ONNX model to TensorRT engine.

Requires: tensorrt package installed
Installation:
    TensorRT is not available on standard PyPI. Install from NVIDIA:
    1. Download from: https://developer.nvidia.com/tensorrt
    2. Or use pip with NVIDIA index: pip install tensorrt
    3. Or install nvidia-tensorrt wheel manually

Usage:
    poetry run python scripts/convert_to_tensorrt.py \\
        artifacts/onnx/model.onnx \\
        --output-dir=artifacts/tensorrt \\
        --precision=fp16
"""

from __future__ import annotations

import logging
from pathlib import Path

import fire

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import tensorrt as trt
except ImportError:
    raise ImportError(
        "TensorRT is not installed. "
        "Install from: https://developer.nvidia.com/tensorrt "
        "or use: pip install tensorrt"
    )


def convert_onnx_to_tensorrt(
    onnx_path: str | Path,
    output_dir: str | Path = "artifacts/tensorrt",
    precision: str = "fp16",
    workspace_size: int = 4096,
) -> Path:
    """
    Convert ONNX model to TensorRT engine.

    Args:
        onnx_path: Path to ONNX model
        output_dir: Directory to save TensorRT engine
            (default: artifacts/tensorrt)
        precision: fp32, fp16, or int8 (default: fp16)
        workspace_size: Workspace size in MB (default: 4096)

    Returns:
        Path to the TensorRT engine file
    """
    onnx_path = Path(onnx_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading ONNX model from {onnx_path}")
    logger.info(f"Precision: {precision}, Workspace: {workspace_size}MB")

    # Create TensorRT logger
    trt_logger = trt.Logger(trt.Logger.WARNING)

    # Create builder and network
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    # Parse ONNX
    with open(onnx_path, "rb") as model_file:
        if not parser.parse(model_file.read()):
            for error_idx in range(parser.num_errors):
                logger.error(parser.get_error(error_idx))
            raise RuntimeError("Failed to parse ONNX model")

    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size << 20)

    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("Using FP16 precision")
        else:
            logger.warning("FP16 not supported, using FP32")
    elif precision == "int8":
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("Using INT8 precision (calibration required for best results)")
        else:
            logger.warning("INT8 not supported, using FP32")

    # Build engine
    logger.info("Building TensorRT engine...")
    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("Failed to build TensorRT engine")

    # Save engine
    engine_path = output_dir / "model.engine"
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

    logger.info(f"TensorRT engine saved to {engine_path}")
    return engine_path


def main():
    """CLI entry point using Fire."""
    fire.Fire(convert_onnx_to_tensorrt)


if __name__ == "__main__":
    main()
