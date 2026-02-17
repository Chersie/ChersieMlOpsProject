"""
Inference CLI for making predictions on new text data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig
from transformers import AutoTokenizer

from imdb_classifier.model import ImdbLightningModule
from imdb_classifier.utils.hydra import resolve_config_paths
from imdb_classifier.utils.paths import ensure_dir, project_root

logger = logging.getLogger(__name__)


def predict_texts(
    texts: list[str],
    checkpoint_path: str | Path,
    cfg: DictConfig,
    device: str = "cpu",
) -> list[dict]:
    """
    Predict sentiment for a list of texts.

    Args:
        texts: List of text strings to predict
        checkpoint_path: Path to the trained checkpoint
        cfg: Hydra config
        device: Device to run inference on

    Returns:
        List of prediction dicts with 'text', 'prediction', 'confidence'
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading model from {checkpoint_path}")
    model = ImdbLightningModule.load_from_checkpoint(str(checkpoint_path), cfg=cfg)
    model.eval()
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)

    predictions = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=int(cfg.model.max_length),
            ).to(device)

            outputs = model.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_class].item()

            label = "positive" if pred_class == 1 else "negative"
            predictions.append(
                {
                    "text": text,
                    "prediction": label,
                    "confidence": round(confidence, 4),
                }
            )

    return predictions


@hydra.main(version_base=None, config_path=str(project_root() / "configs"), config_name="config")
def infer(cfg: DictConfig) -> None:
    """
    CLI command to run inference on text data.

    Usage:
        python -m imdb_classifier.commands infer infer.input_path=data/examples/texts.txt
    """
    cfg = resolve_config_paths(cfg)

    input_path = Path(cfg.infer.input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Load texts
    texts = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)

    logger.info(f"Loaded {len(texts)} texts from {input_path}")

    # Get checkpoint
    checkpoint_path = cfg.infer.get("checkpoint_path")
    if not checkpoint_path:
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
                f"Specify infer.checkpoint_path or train first."
            )

    # Run predictions
    device = cfg.infer.get("device", "cpu")
    predictions = predict_texts(texts, checkpoint_path, cfg, device=device)

    # Save output
    output_path = Path(cfg.infer.output_path)
    ensure_dir(output_path.parent)
    with open(output_path, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    logger.info(f"Predictions saved to {output_path}")
    logger.info(f"Sample prediction: {predictions[0] if predictions else 'N/A'}")


if __name__ == "__main__":
    infer()
