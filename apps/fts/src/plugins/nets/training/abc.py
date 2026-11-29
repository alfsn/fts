import io
import logging
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from trading_bot.core.schemas import BarData
from trading_bot.core.transforms import BaseTransform, LogReturnTransform
from trading_bot.modeling import (
    BaseONNXModelTrainer,
    BaseOutputSelector,
    extract_validation_bars,
    selector_summary,
)

from ..models import NNTrainingConfig
from .dataset import TimeSeriesDataset
from .evaluator import ValidationEvaluator

logger = logging.getLogger(__name__)


class BasePyTorchTrainer(BaseONNXModelTrainer):
    """
    Abstract trainer base for PyTorch models that handles dataset creation,
    optional TensorBoard logging, training loops, and exporting to ONNX.
    """

    def __init__(
        self,
        lookback_period: int = 20,
        training_config: Union[NNTrainingConfig, Dict[str, Any], None] = None,
        output_selector: Optional[BaseOutputSelector] = None,
        transform: Optional[BaseTransform] = None,
    ) -> None:
        self.lookback_period = lookback_period
        self.transform = transform or LogReturnTransform()
        self.training_config = (
            training_config
            if isinstance(training_config, NNTrainingConfig)
            else NNTrainingConfig(**(training_config or {}))
        )
        self.output_selector = output_selector
        self.model_class = None
        self.model_config = None

    def log_to_tensorboard(self) -> None:
        """Logs hyperparameters and final validation metrics to TensorBoard HParams
        (when the training config names a ``tensorboard_log_dir``)."""
        config = getattr(self, "config", getattr(self, "training_config", None))
        if config is None or not getattr(config, "tensorboard_log_dir", None):
            return

        metrics = getattr(self, "best_val_metrics", None)
        if not metrics:
            return

        import os

        from torch.utils.tensorboard import SummaryWriter

        log_dir = config.tensorboard_log_dir
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)

        # Build hparam_dict
        hparam_dict = {
            "lr": getattr(config, "learning_rate", 0.0),
            "batch_size": getattr(config, "batch_size", 0),
            "epochs": getattr(config, "epochs", 0),
            "optimizer": getattr(config, "optimizer", "none"),
            "loss_fn": getattr(config, "loss_fn", "none"),
            "lookback": self.lookback_period,
            "horizon": config.horizon,
            "target": config.target.label,
        }

        # Add model config details if available (PyTorch models)
        model_config = getattr(self, "model_config", None)
        if model_config:
            from pydantic import BaseModel

            cfg_dict = (
                model_config.model_dump()
                if isinstance(model_config, BaseModel)
                else dict(model_config)
            )
            for k, v in cfg_dict.items():
                if isinstance(v, (int, float, str, bool)):
                    hparam_dict[f"model/{k}"] = v
                elif isinstance(v, list):
                    hparam_dict[f"model/{k}"] = str(v)

        # Build metric_dict
        metric_dict = {
            "hparam/val_loss": metrics.get("loss", 999.0),
            "hparam/val_ic": metrics.get("ic", float("nan")),
            "hparam/val_ic_se": metrics.get("ic_se", float("nan")),
            "hparam/val_directional_accuracy": metrics.get(
                "directional_accuracy", float("nan")
            ),
        }
        if "selector_accuracy" in metrics:
            metric_dict["hparam/val_selector_accuracy"] = metrics["selector_accuracy"]
            metric_dict["hparam/val_selector_hit_n"] = metrics["selector_hit_n"]

        writer.add_hparams(hparam_dict, metric_dict)
        writer.close()

    def _train_to_onnx(self, historical_bars: Sequence[BarData]) -> Any:
        if self.model_class is None:
            raise NotImplementedError("Subclass must set model_class")
        if self.model_config is None:
            raise NotImplementedError("Subclass must set model_config")

        model_name = self.model_class.__name__.replace("Simple", "")
        logger.info(f"Training {model_name} on {len(historical_bars)} bars.")
        data = self._prepare_data(historical_bars)
        if data is None:
            return None

        X_train, y_train, X_val, y_val, X_mean, X_std = data
        n_features = len(self.training_config.feature_cols)

        model = self.model_class(
            input_dim=self.lookback_period,
            n_features=n_features,
            config=self.model_config,
            mean=X_mean,
            std=X_std,
        )

        dummy_input = torch.randn(1, n_features, self.lookback_period)

        val_bars = None
        if self.output_selector is not None and len(X_val) > 0:
            val_bars = extract_validation_bars(
                historical_bars=historical_bars,
                val_signal_bars=self.val_signal_bars_,
                lookback_period=self.lookback_period,
            )

        trained = self._train_model_loop(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            dummy_input=dummy_input,
            val_bars=val_bars,
        )
        if not trained:
            return None
        return self._export_to_onnx(model)

    def _prepare_data(self, historical_bars: Sequence[BarData]) -> Union[
        None,
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]:
        data = self._prepare_windows(historical_bars, self.training_config)
        if data is None:
            return None
        X_train, y_train, X_val, y_val = data

        # Calculate mean & std from training features only to prevent data leakage
        n_features = len(self.training_config.feature_cols)
        if len(X_train) > 0:
            X_mean = X_train.mean(axis=(0, 1))
            X_std = X_train.std(axis=(0, 1)) + 1e-8
        else:
            X_mean = np.zeros(n_features)
            X_std = np.ones(n_features)

        return X_train, y_train, X_val, y_val, X_mean, X_std

    def _train_model_loop(
        self,
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        dummy_input: torch.Tensor,
        val_bars: Optional[Sequence[Sequence[BarData]]] = None,
    ) -> bool:
        if len(X_train) == 0:
            logger.error("No training data available after split.")
            return False

        train_dataset = TimeSeriesDataset(X_train, y_train)
        dataloader = DataLoader(
            train_dataset, batch_size=self.training_config.batch_size, shuffle=False
        )

        val_loader = None
        if len(X_val) > 0:
            val_dataset = TimeSeriesDataset(X_val, y_val)
            val_loader = DataLoader(
                val_dataset, batch_size=self.training_config.batch_size, shuffle=False
            )

        # Loss function
        if self.training_config.loss_fn == "mse":
            criterion = nn.MSELoss()
        elif self.training_config.loss_fn == "mae":
            criterion = nn.L1Loss()
        elif self.training_config.loss_fn == "huber":
            criterion = nn.HuberLoss()
        else:
            criterion = nn.MSELoss()

        # Optimizer
        if self.training_config.optimizer == "adam":
            optimizer = optim.Adam(
                model.parameters(), lr=self.training_config.learning_rate
            )
        elif self.training_config.optimizer == "sgd":
            optimizer = optim.SGD(
                model.parameters(), lr=self.training_config.learning_rate
            )
        elif self.training_config.optimizer == "rmsprop":
            optimizer = optim.RMSprop(
                model.parameters(), lr=self.training_config.learning_rate
            )
        else:
            optimizer = optim.Adam(
                model.parameters(), lr=self.training_config.learning_rate
            )

        # Optional TensorBoard logging
        writer = None
        if self.training_config.tensorboard_log_dir:
            import os

            from torch.utils.tensorboard import SummaryWriter

            os.makedirs(self.training_config.tensorboard_log_dir, exist_ok=True)
            writer = SummaryWriter(log_dir=self.training_config.tensorboard_log_dir)
            try:
                writer.add_graph(model, dummy_input)
            except Exception as e:
                logger.warning(f"Could not log model graph to TensorBoard: {e}")

        import copy
        import math

        best_val_loss = float("inf")
        best_model_state = None
        best_val_metrics_dct = None
        epochs_since_improvement = 0

        global_step = 0
        epoch_loss = 0.0
        for epoch in range(self.training_config.epochs):
            model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()

                # B) Gradient clipping
                if self.training_config.clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.training_config.clip_grad_norm
                    )

                optimizer.step()

                loss_val = loss.item()
                epoch_loss += loss_val
                if writer:
                    writer.add_scalar("Loss/train_step", loss_val, global_step)
                global_step += 1

            epoch_loss /= len(dataloader)
            if writer:
                writer.add_scalar("Loss/train_epoch", epoch_loss, epoch)

            # Validation step (SRP: delegated to ValidationEvaluator)
            if val_loader is not None:
                val_metrics = ValidationEvaluator.evaluate(
                    model=model,
                    dataloader=val_loader,
                    criterion=criterion,
                    horizon=self.training_config.horizon,
                    output_selector=self.output_selector,
                    val_bars=val_bars,
                )

                # Log to TensorBoard
                if writer:
                    ValidationEvaluator.log_to_tensorboard(writer, val_metrics, epoch)

                val_loss = val_metrics["loss"]
                logger.info(
                    f"Epoch {epoch}: Train Loss = {epoch_loss:.6f}, Val Loss = {val_loss:.6f}, "
                    f"Val IC = {val_metrics['ic']:.4f} ± {val_metrics['ic_se']:.4f}, Val Dir Acc = {val_metrics['directional_accuracy']:.4f}"
                )
                if "selector_accuracy" in val_metrics:
                    logger.info(f"Epoch {epoch}: Val {selector_summary(val_metrics)}")

                # Early stopping & model checkpointing
                if (
                    val_loss
                    < best_val_loss - self.training_config.early_stopping_min_delta
                ):
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_val_metrics_dct = copy.deepcopy(val_metrics)
                    epochs_since_improvement = 0
                else:
                    epochs_since_improvement += 1

                if (
                    epochs_since_improvement
                    >= self.training_config.early_stopping_patience
                ):
                    logger.info(f"Early stopping triggered at epoch {epoch}.")
                    break
            else:
                logger.info(
                    f"Epoch {epoch}: Train Loss = {epoch_loss:.6f} (No validation data)"
                )

        # Restore best model state (checkpointing)
        if val_loader is not None:
            if best_model_state is None or best_val_metrics_dct is None:
                logger.error(
                    "Training produced no finite validation checkpoint; refusing to export untrained weights."
                )
                if writer:
                    writer.close()
                return False
            logger.info(
                f"Restoring best model state with validation loss: {best_val_loss:.6f}"
            )
            model.load_state_dict(best_model_state)
            self.best_val_loss = best_val_loss
            self.best_val_metrics = best_val_metrics_dct
        else:
            if self.training_config.epochs <= 0 or not math.isfinite(epoch_loss):
                logger.error(
                    "Training produced no finite training loss; refusing to export untrained weights."
                )
                if writer:
                    writer.close()
                return False
            self.best_val_loss = epoch_loss
            self.best_val_metrics = {"loss": epoch_loss}

        if writer:
            writer.close()
        return True

    def _export_to_onnx(self, model: nn.Module) -> bytes:
        model.eval()
        n_features = len(self.training_config.feature_cols)
        dummy_input = torch.randn(1, n_features, self.lookback_period)
        f = io.BytesIO()
        torch.onnx.export(
            model,
            dummy_input,
            f,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
        )
        return f.getvalue()
