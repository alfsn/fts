import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np
from quant_core.metrics import compute_forecast_metrics
from quant_core.models import ForecastMetrics
from trading_bot.core.schemas import BarData

from .signals import BaseOutputSelector, PredictionSignal

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Validation metrics from raw prediction and target arrays: the losses here,
    the forecast scores (rank IC with its SE, hit rate, IC decay) from
    ``quant_core.metrics.compute_forecast_metrics`` (R1).
    """

    @staticmethod
    def calculate_metrics(
        preds: np.ndarray,
        targets: np.ndarray,
        horizon: int,
        output_selector: Optional[BaseOutputSelector] = None,
        val_bars: Optional[Sequence[Sequence[BarData]]] = None,
    ) -> Dict[str, Any]:
        """
        Computes MSE, MAE, Huber and Cross Entropy losses, and puts the
        forecast scores under ``forecast`` (a ``ForecastMetrics``); ``ic``,
        ``directional_accuracy`` and ``ic_decay`` read from it. If
        output_selector and val_bars are provided, the selector's signals are
        scored the same way. Undefined values are NaN, never 0.0.
        """
        preds_flat = np.asarray(preds, dtype=float).flatten()
        targets_flat = np.asarray(targets, dtype=float).flatten()
        forecast = compute_forecast_metrics(preds_flat, targets_flat, horizon=horizon)

        nan = float("nan")
        mse = mae = huber = cross_entropy = nan
        if len(preds_flat) > 0 and len(targets_flat) > 0:
            mse = float(np.mean((preds_flat - targets_flat) ** 2))
            mae = float(np.mean(np.abs(preds_flat - targets_flat)))

            # Huber loss
            delta = 1.0
            diff = np.abs(preds_flat - targets_flat)
            huber_loss = np.where(
                diff < delta, 0.5 * (diff**2), delta * (diff - 0.5 * delta)
            )
            huber = float(np.mean(huber_loss))

            # Cross Entropy (for 3-class probability predictions)
            if len(preds.shape) > 1 and preds.shape[1] == 3:
                # Check if predictions are valid probabilities
                is_prob = (
                    np.all(preds >= 0)
                    and np.all(preds <= 1)
                    and np.allclose(np.sum(preds, axis=1), 1.0, atol=1e-2)
                )
                if is_prob:
                    threshold = 0.001
                    targets_cls = np.zeros(len(targets_flat), dtype=np.int32)
                    targets_cls[targets_flat > threshold] = 2
                    targets_cls[
                        (targets_flat >= -threshold) & (targets_flat <= threshold)
                    ] = 1
                    targets_cls[targets_flat < -threshold] = 0

                    eps = 1e-15
                    clipped_preds = np.clip(preds, eps, 1 - eps)
                    log_loss = -np.mean(
                        np.log(clipped_preds[np.arange(len(targets_cls)), targets_cls])
                    )
                    cross_entropy = float(log_loss)

        metrics = {
            "loss": mse,
            "mse": mse,
            "mae": mae,
            "huber": huber,
            "cross_entropy": cross_entropy,
            "forecast": forecast,
            "ic": forecast.rank_ic,
            "ic_se": forecast.rank_ic_se,
            "directional_accuracy": forecast.hit_rate,
            "ic_decay": forecast.ic_decay,
        }

        # Score the output selector's signals (+1 / 0 / -1) the same way:
        # flat signals have no direction and are left out of the hit rate.
        if output_selector is not None and val_bars is not None:
            selected_signals = [
                output_selector.select_output(pred_val, bars_val)[0]
                for pred_val, bars_val in zip(preds, val_bars)
            ]
            direction = {PredictionSignal.UP: 1.0, PredictionSignal.DOWN: -1.0}
            signal_values = [direction.get(s, 0.0) for s in selected_signals]
            selector = compute_forecast_metrics(
                signal_values, targets_flat[: len(signal_values)], horizon=horizon
            )
            metrics["selector"] = selector
            metrics["selector_accuracy"] = selector.hit_rate
            metrics["selector_hit_n"] = selector.hit_n
            metrics["selector_signal_counts"] = {
                "up": sum(1 for s in selected_signals if s == PredictionSignal.UP),
                "flat": sum(1 for s in selected_signals if s == PredictionSignal.FLAT),
                "down": sum(1 for s in selected_signals if s == PredictionSignal.DOWN),
            }

        return metrics


def selector_summary(metrics: Dict[str, Any]) -> str:
    """The selector's hit rate with the signals it was scored on. NaN means
    too few signals to judge; a rate near 0.5 on many signals means no skill;
    on few signals, anything within about 1/sqrt(n) of 0.5 is noise."""
    s: ForecastMetrics = metrics["selector"]
    return (
        f"Selector Accuracy = {s.hit_rate:.4f} on {s.hit_n} directional "
        f"signals (NaN below {s.min_obs})"
    )


def registry_metrics(metrics: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """The validation scores the model registry stores (R1-D7), from a
    trainer's ``best_val_metrics``. NaN when there was no validation set:
    the trainers' fallback loss (999.0, or the last training loss) is not a
    validation score."""
    metrics = metrics or {}
    forecast = metrics.get("forecast")
    val_loss = metrics["loss"] if forecast is not None else float("nan")
    forecast = forecast or ForecastMetrics()
    return {
        "val_loss": val_loss,
        "val_ic": forecast.rank_ic,
        "val_ic_se": forecast.rank_ic_se,
        "val_ic_n": forecast.n_obs,
        "val_min_obs": forecast.min_obs,
        "val_hit_rate": forecast.hit_rate,
    }
