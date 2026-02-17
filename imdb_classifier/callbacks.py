from __future__ import annotations

from pathlib import Path

import mlflow
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.loggers import MLFlowLogger

from imdb_classifier.utils.paths import ensure_dir
from imdb_classifier.utils.plotting import MetricsHistory, save_plots


class PlottingCallback(Callback):
    def __init__(self, plots_dir: Path, log_to_mlflow: bool = False):
        super().__init__()
        self.history = MetricsHistory()
        self.plots_dir = Path(plots_dir)
        self.log_to_mlflow = log_to_mlflow

    def _get_run_id(self, trainer: Trainer) -> str:
        loggers_list = trainer.loggers if isinstance(trainer.loggers, list) else [trainer.logger]
        for logger in loggers_list:
            if isinstance(logger, MLFlowLogger) and getattr(logger, "run_id", None):
                return str(logger.run_id)
        return "no_mlflow"

    def on_validation_epoch_end(self, trainer: Trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        epoch = int(trainer.current_epoch)

        def _get(key: str) -> float:
            value = metrics.get(key)
            if value is None:
                return float("nan")
            if hasattr(value, "detach"):
                return float(value.detach().cpu().item())
            return float(value)

        self.history.epochs.append(epoch)
        self.history.train_loss.append(_get("train/loss_epoch"))
        self.history.val_loss.append(_get("val/loss"))
        self.history.train_acc.append(_get("train/acc"))
        self.history.val_acc.append(_get("val/acc"))
        self.history.train_f1.append(_get("train/f1"))
        self.history.val_f1.append(_get("val/f1"))

    def on_fit_end(self, trainer: Trainer, pl_module) -> None:
        ensure_dir(self.plots_dir)
        save_plots(self.history, self.plots_dir)

        # If mlflow is enabled and run is active, log plots as artifacts
        if self.log_to_mlflow:
            if mlflow.active_run() is not None:
                mlflow.log_artifacts(str(self.plots_dir), artifact_path="plots")
