from __future__ import annotations

from typing import Any

import torch
from omegaconf import DictConfig
from pytorch_lightning import LightningModule
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup


class ImdbLightningModule(LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model.name, num_labels=int(cfg.model.num_labels)
        )

        self.train_acc = MulticlassAccuracy(num_classes=int(cfg.model.num_labels))
        self.val_acc = MulticlassAccuracy(num_classes=int(cfg.model.num_labels))
        self.train_f1 = MulticlassF1Score(num_classes=int(cfg.model.num_labels), average="macro")
        self.val_f1 = MulticlassF1Score(num_classes=int(cfg.model.num_labels), average="macro")

    def forward(self, **batch: Any):
        return self.model(**batch)

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1)
        labels = batch["labels"]

        if stage == "train":
            self.train_acc.update(preds, labels)
            self.train_f1.update(preds, labels)
            self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        else:
            self.val_acc.update(preds, labels)
            self.val_f1.update(preds, labels)
            self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def on_train_epoch_end(self) -> None:
        self.log("train/acc", self.train_acc.compute(), on_epoch=True, prog_bar=True)
        self.log("train/f1", self.train_f1.compute(), on_epoch=True, prog_bar=True)
        self.train_acc.reset()
        self.train_f1.reset()

    def on_validation_epoch_end(self) -> None:
        self.log("val/acc", self.val_acc.compute(), on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1.compute(), on_epoch=True, prog_bar=True)
        self.val_acc.reset()
        self.val_f1.reset()

    def configure_optimizers(self):
        lr = float(self.cfg.model.lr)
        weight_decay = float(self.cfg.model.weight_decay)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        total_steps = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
        warmup_steps = int(total_steps * float(self.cfg.model.warmup_ratio))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
