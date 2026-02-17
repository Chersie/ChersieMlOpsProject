"""
Training orchestration with PyTorch Lightning, Hydra, and MLflow.
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger

from imdb_classifier.callbacks import PlottingCallback
from imdb_classifier.datamodule import ImdbDataModule
from imdb_classifier.model import ImdbLightningModule
from imdb_classifier.utils.git import get_git_commit_id
from imdb_classifier.utils.hydra import resolve_config_paths
from imdb_classifier.utils.paths import ensure_dir, project_root

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(project_root() / "configs"), config_name="config")
def train(cfg: DictConfig) -> None:
    """
    Train the IMDB sentiment classifier.

    This function:
    - Loads data (with DVC fallback to Hugging Face download)
    - Initializes PyTorch Lightning model and datamodule
    - Sets up MLflow logging
    - Trains the model
    - Exports to ONNX (if configured)
    - Logs model as MLflow pyfunc for serving
    """
    cfg = resolve_config_paths(cfg)
    logger.info(f"Starting training with config:\n{cfg}")

    # Log git commit for reproducibility (optional)
    commit_id = get_git_commit_id()
    if commit_id:
        logger.info(f"Git commit: {commit_id}")

    # Setup paths
    checkpoint_dir = Path(cfg.train.checkpoint_dir)
    ensure_dir(checkpoint_dir)

    # Initialize datamodule
    datamodule = ImdbDataModule(cfg)
    datamodule.setup("fit")

    # Initialize model
    model = ImdbLightningModule(cfg)

    # Setup callbacks
    callbacks = []

    # Checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch_{epoch:02d}-val_loss_{val/loss:.3f}",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    callbacks.append(checkpoint_callback)

    # Plotting callback (generates plots/ directory)
    plots_dir = Path(cfg.train.plots_dir)
    ensure_dir(plots_dir)
    plotting_callback = PlottingCallback(
        plots_dir=plots_dir,
        log_to_mlflow=cfg.mlflow.get("enabled", False),
    )
    callbacks.append(plotting_callback)

    # Setup MLflow logger (optional - skip if not available)
    loggers = []
    if cfg.mlflow.get("enabled", False):
        # Test connection quickly before creating logger
        import socket
        from urllib.parse import urlparse

        import mlflow

        # Parse URI and test TCP connection
        parsed = urlparse(cfg.mlflow.tracking_uri)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8080

        # Quick TCP connection test (1 second timeout)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1.0)
        result = sock.connect_ex((host, port))
        sock.close()
        if result == 0:
            # Connection works, create logger
            mlflow_logger = MLFlowLogger(
                experiment_name=cfg.mlflow.experiment_name,
                tracking_uri=cfg.mlflow.tracking_uri,
                log_model=True,
            )
            mlflow_logger.log_hyperparams(cfg)
            if commit_id:
                mlflow_logger.log_hyperparams({"git_commit": commit_id})
            loggers.append(mlflow_logger)
            logger.info(f"MLflow tracking URI: {cfg.mlflow.tracking_uri}")
        else:
            logger.warning(
                f"MLflow server not available at {cfg.mlflow.tracking_uri}. "
                f"Continuing without MLflow logging."
            )
            logger.info(
                "To use MLflow, start the server: "
                "poetry run mlflow server --host 127.0.0.1 --port 8080"
            )

    # Initialize trainer
    trainer = Trainer(
        max_epochs=int(cfg.train.max_epochs),
        accelerator=cfg.train.get("accelerator", "auto"),
        devices=cfg.train.get("devices", "auto"),
        callbacks=callbacks,
        logger=loggers,
        log_every_n_steps=int(cfg.train.get("log_every_n_steps", 50)),
        val_check_interval=float(cfg.train.get("val_check_interval", 1.0)),
    )

    # Train
    trainer.fit(model, datamodule=datamodule)

    # Log model to MLflow (for serving)
    if cfg.mlflow.get("enabled", False) and loggers:
        mlflow_logger = loggers[0]
        run_id = mlflow_logger.run_id
        logger.info(f"Training complete. MLflow run ID: {run_id}")

        # Log the checkpoint as artifact
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        with mlflow.start_run(run_id=run_id):
            checkpoint_path = (
                checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
            )
            if checkpoint_path:
                mlflow.log_artifact(str(checkpoint_path), "checkpoints")
                logger.info(
                    f"Checkpoint logged. To serve: "
                    f"mlflow models serve -m runs:/{run_id}/checkpoints"
                )
            else:
                logger.warning("No checkpoint to log to MLflow")

    # Export to ONNX if configured
    if cfg.export.get("enabled", False):
        checkpoint_path = checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
        if checkpoint_path:
            logger.info("Exporting to ONNX...")
            from imdb_classifier.export_onnx import export_onnx_from_checkpoint

            export_onnx_from_checkpoint(
                checkpoint_path=checkpoint_path,
                cfg=cfg,
            )
            logger.info("ONNX export complete.")
        else:
            logger.warning("No checkpoint found for ONNX export. Skipping.")

    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    train()
