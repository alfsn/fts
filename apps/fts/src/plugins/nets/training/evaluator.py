import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from trading_bot.core.schemas import BarData
from trading_bot.modeling import BaseOutputSelector, MetricsCalculator

logger = logging.getLogger(__name__)


class ValidationEvaluator:
    """
    Evaluator for out-of-sample validation metrics.
    Adheres to the Single Responsibility Principle.
    """

    @staticmethod
    def evaluate(
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module,
        horizon: int,
        output_selector: Optional[BaseOutputSelector] = None,
        val_bars: Optional[Sequence[Sequence[BarData]]] = None,
    ) -> Dict[str, Any]:
        """
        Runs the evaluation loop on the validation dataloader.
        Collects predictions and targets and delegates metrics calculation.
        """
        model.eval()
        val_preds = []
        val_targets = []

        with torch.no_grad():
            for batch_X, batch_y in dataloader:
                outputs = model(batch_X)
                val_preds.append(outputs.cpu().numpy())
                val_targets.append(batch_y.cpu().numpy())

        preds_arr = np.concatenate(val_preds, axis=0)
        targets_arr = np.concatenate(val_targets, axis=0)

        # Delegate metrics calculation
        metrics = MetricsCalculator.calculate_metrics(
            preds=preds_arr,
            targets=targets_arr,
            horizon=horizon,
            output_selector=output_selector,
            val_bars=val_bars,
        )

        # If criterion is MAE or Huber, recalculate loss with that criterion
        # (Since MetricsCalculator defaults to MSE loss)
        if not isinstance(criterion, nn.MSELoss):
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in dataloader:
                    outputs = model(batch_X)
                    val_loss += criterion(outputs, batch_y).item()
            metrics["loss"] = val_loss / len(dataloader)

        return metrics

    @staticmethod
    def log_to_tensorboard(
        writer: Any,
        metrics: Dict[str, Any],
        epoch: int,
    ) -> None:
        """
        Logs the computed metrics to TensorBoard SummaryWriter.
        """
        if writer is None:
            return

        writer.add_scalar("Loss/val_epoch", metrics["loss"], epoch)
        writer.add_scalar("Metrics/val_ic", metrics["ic"], epoch)
        writer.add_scalar("Metrics/val_ic_se", metrics["ic_se"], epoch)
        writer.add_scalar(
            "Metrics/val_directional_accuracy",
            metrics["directional_accuracy"],
            epoch,
        )
        if "selector_accuracy" in metrics:
            writer.add_scalar(
                "Metrics/val_selector_accuracy", metrics["selector_accuracy"], epoch
            )
            writer.add_scalar(
                "Metrics/val_selector_hit_n", metrics["selector_hit_n"], epoch
            )
        if "selector_signal_counts" in metrics:
            for sig, count in metrics["selector_signal_counts"].items():
                writer.add_scalar(f"Metrics/val_selector_count_{sig}", count, epoch)

        for lag, lag_ic in metrics["ic_decay"].items():
            writer.add_scalar(f"Metrics/val_ic_decay_lag_{lag}", lag_ic, epoch)
