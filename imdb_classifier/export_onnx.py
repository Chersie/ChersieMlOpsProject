"""
ONNX export functionality.

Note: If you encounter opset23 ImportError, update onnxscript:
    poetry update onnxscript
Or use opset 13 or 14 in configs/export/onnx.yaml
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig
from transformers import AutoTokenizer

from imdb_classifier.model import ImdbLightningModule
from imdb_classifier.utils.hydra import resolve_config_paths
from imdb_classifier.utils.paths import ensure_dir, project_root

logger = logging.getLogger(__name__)

# Try to import torch.onnx, handle opset23 compatibility issue
try:
    import torch
    import torch.onnx
except ImportError as e:
    if "opset23" in str(e) or "onnxscript" in str(e).lower():
        logger.error(
            "ONNX export requires onnxscript with opset23 support. "
            "Please update onnxscript:\n"
            "  poetry update onnxscript\n"
            "Or use opset 13 or 14 in configs/export/onnx.yaml"
        )
        raise ImportError(
            "onnxscript version incompatible with PyTorch 2.3.1. "
            "Update with: poetry update onnxscript"
        ) from e
    raise


def export_onnx_from_checkpoint(checkpoint_path: str | Path, cfg: DictConfig) -> Path:
    """
    Export a trained model checkpoint to ONNX format.

    Args:
        checkpoint_path: Path to the PyTorch Lightning checkpoint
        cfg: Hydra config

    Returns:
        Path to the exported ONNX file
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_dir = Path(cfg.export.output_dir)
    ensure_dir(output_dir)
    onnx_path = output_dir / cfg.export.onnx_filename

    logger.info(f"Loading checkpoint from {checkpoint_path}")
    model = ImdbLightningModule.load_from_checkpoint(str(checkpoint_path), cfg=cfg)
    model.eval()

    # Move model to CPU for ONNX export (ONNX models are device-agnostic)
    # This avoids device mismatch errors between model (CUDA) and inputs (CPU)
    model.model = model.model.cpu()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)

    # Create dummy input on CPU
    dummy_text = "This is a sample review for ONNX export."
    dummy_inputs = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=int(cfg.model.max_length),
    )

    # Ensure inputs are on CPU
    input_ids = dummy_inputs["input_ids"].cpu()
    attention_mask = dummy_inputs["attention_mask"].cpu()

    logger.info(f"Exporting to ONNX: {onnx_path}")
    opset_version = int(cfg.export.get("opset_version", 14))

    # Export to ONNX
    # Note: If you get opset23 ImportError, update onnxscript: poetry update onnxscript
    torch.onnx.export(
        model.model,  # Export the underlying transformers model
        (input_ids, attention_mask),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        export_params=True,
        verbose=False,
    )

    logger.info(f"ONNX export saved to {onnx_path}")
    return onnx_path


@hydra.main(version_base=None, config_path=str(project_root() / "configs"), config_name="config")
def export_onnx(cfg: DictConfig) -> None:
    """
    CLI command to export the best checkpoint to ONNX.

    Usage:
        python -m imdb_classifier.commands export_onnx \\
            export.checkpoint_path=artifacts/checkpoints/last.ckpt
    """
    cfg = resolve_config_paths(cfg)

    checkpoint_path = cfg.export.get("checkpoint_path")
    if not checkpoint_path:
        # Try to find checkpoints (ModelCheckpoint saves last.ckpt and best based on monitor)
        checkpoint_dir = Path(cfg.train.checkpoint_dir)
        last_ckpt = checkpoint_dir / "last.ckpt"

        # Look for best checkpoint (pattern: epoch_XX-val_loss_X.XXX.ckpt)
        best_ckpts = list(checkpoint_dir.glob("epoch_*-val_loss_*.ckpt"))
        if best_ckpts:
            # Sort by val_loss value (lower is better)
            best_ckpt = min(best_ckpts, key=lambda p: float(p.stem.split("val_loss_")[1]))
        else:
            best_ckpt = None

        if best_ckpt and best_ckpt.exists():
            checkpoint_path = best_ckpt
            logger.info(f"Using best checkpoint: {checkpoint_path}")
        elif last_ckpt.exists():
            checkpoint_path = last_ckpt
            logger.info(f"Using last checkpoint: {checkpoint_path}")
        else:
            raise FileNotFoundError(
                f"No checkpoint found in {checkpoint_dir}. "
                f"Specify export.checkpoint_path or train first."
            )

    export_onnx_from_checkpoint(checkpoint_path, cfg)


if __name__ == "__main__":
    export_onnx()
