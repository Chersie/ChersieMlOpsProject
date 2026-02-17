from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from omegaconf import DictConfig
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from imdb_classifier.data import load_dataset_from_cfg


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class ImdbDataModule(LightningDataModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, use_fast=True)
        self.train_ds = None
        self.val_ds = None

    def prepare_data(self) -> None:
        # Download / DVC pull (no state should be assigned here)
        load_dataset_from_cfg(self.cfg)

    def setup(self, stage: str | None = None) -> None:
        dataset = load_dataset_from_cfg(self.cfg)
        train_name = str(self.cfg.data.train_split_name)
        val_name = str(self.cfg.data.val_split_name)

        train_ds = dataset[train_name]
        val_ds = dataset[val_name]

        train_limit = int(self.cfg.train.get("limit_train_samples", 0))
        val_limit = int(self.cfg.train.get("limit_val_samples", 0))
        if train_limit > 0:
            train_ds = train_ds.select(range(min(train_limit, len(train_ds))))
        if val_limit > 0:
            val_ds = val_ds.select(range(min(val_limit, len(val_ds))))

        self.train_ds = train_ds
        self.val_ds = val_ds

    def _collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        text_field = str(self.cfg.data.text_field)
        label_field = str(self.cfg.data.label_field)
        texts = [item[text_field] for item in batch]
        labels = torch.tensor([int(item[label_field]) for item in batch], dtype=torch.long)

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=int(self.cfg.data.max_length),
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=int(self.cfg.data.train_batch_size),
            shuffle=True,
            num_workers=int(self.cfg.data.num_workers),
            collate_fn=self._collate,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=int(self.cfg.data.val_batch_size),
            shuffle=False,
            num_workers=int(self.cfg.data.num_workers),
            collate_fn=self._collate,
        )
