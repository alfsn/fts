"""Framework-free training base: the trainer interface, the ONNX template that
stamps training metadata into every exported model, and the shared data prep
(windows + purged split) every model family can reuse."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from trading_bot.core.dataset import DatasetBuilder
from trading_bot.core.schemas import BarData
from trading_bot.core.transforms import BaseTransform

from .config import BaseTrainerConfig
from .metadata import ONNXModelMetadata

logger = logging.getLogger(__name__)


class BaseModelTrainer(ABC):
    """
    Interface for asynchronous model training.
    Implementations should handle data fetching, training, and artifact saving.
    """

    @abstractmethod
    def train(self, historical_bars: Sequence[BarData]) -> Any:
        """
        Trains a model on the provided data and returns the trained artifact.
        """
        pass


def _get_training_metadata(
    historical_bars: Sequence[BarData],
    lookback_period: int,
    horizon: int,
    val_ratio: float,
    transform: Optional[BaseTransform] = None,
) -> ONNXModelMetadata:
    """
    Computes metadata about the training period, ensuring we exactly identify
    the training range boundary of the split.
    """
    if not historical_bars:
        raise ValueError("Cannot compute metadata for empty historical bars.")

    n_returns = len(historical_bars) - 1
    n_samples = n_returns - lookback_period - horizon + 1
    if n_samples <= 2:
        train_end_idx = len(historical_bars) - 1
    else:
        val_size = int(n_samples * val_ratio)
        if val_size == 0:
            val_size = min(1, n_samples // 5)
            if val_size == 0:
                val_size = 1
        train_size = n_samples - val_size
        last_train_sample_idx = train_size - horizon - 1
        train_end_idx = max(
            0,
            min(
                len(historical_bars) - 1,
                last_train_sample_idx + lookback_period + horizon,
            ),
        )

    feature_pipeline_json = None
    if transform is not None:
        feature_pipeline_json = json.dumps(transform.to_dict())

    return ONNXModelMetadata(
        train_start_date=historical_bars[0].timestamp,
        train_end_date=historical_bars[train_end_idx].timestamp,
        lookback_period=lookback_period,
        horizon=horizon,
        val_ratio=val_ratio,
        feature_pipeline=feature_pipeline_json,
    )


def _add_onnx_metadata(onnx_bytes: bytes, metadata: ONNXModelMetadata) -> bytes:
    """Loads ONNX bytes, adds metadata key-value properties, and returns serialized bytes."""
    model = onnx.load_model_from_string(onnx_bytes)
    custom_map = metadata.to_custom_metadata()
    for key, val in custom_map.items():
        prop = None
        for p in model.metadata_props:
            if p.key == key:
                prop = p
                break
        if prop is None:
            prop = model.metadata_props.add()
            prop.key = key
        prop.value = str(val)
    return model.SerializeToString()


def extract_validation_bars(
    historical_bars: Sequence[BarData],
    val_size: int,
    lookback_period: int,
    horizon: int,
) -> List[Sequence[BarData]]:
    """Helper to extract validation bars chronologically corresponding to the validation split."""
    n_returns = len(historical_bars) - 1
    n_raw_samples = n_returns - lookback_period - horizon + 1
    val_start_idx = n_raw_samples - val_size
    val_bars = []
    for j in range(val_size):
        idx = val_start_idx + j
        window = historical_bars[idx : idx + lookback_period + 1]
        val_bars.append(window)
    return val_bars


class BaseONNXModelTrainer(BaseModelTrainer, ABC):
    """
    Base trainer that implements the Template Method Pattern to automatically
    inject training metadata into exported ONNX models.

    Subclasses set ``self.lookback_period`` and ``self.transform`` and keep
    their ``BaseTrainerConfig`` in ``self.config`` or ``self.training_config``.
    """

    @abstractmethod
    def _train_to_onnx(self, historical_bars: Sequence[BarData]) -> bytes:
        """Trains the model and returns the raw ONNX bytes representation."""
        pass

    def log_to_tensorboard(self) -> None:
        """Hook to log hyperparameters and final validation metrics. A family
        with a TensorBoard writer overrides it (nets' ``BasePyTorchTrainer``)."""

    def _prepare_windows(
        self, historical_bars: Sequence[BarData], config: BaseTrainerConfig
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Bars → feature matrix → ``self.transform`` → sliding windows → purged,
        embargoed chronological split. Returns ``(X_train, y_train, X_val,
        y_val)`` with X of shape (samples, lookback, features), or None when
        there are too few rows. The target is column 0 of the transformed
        matrix (``y[:, -1, 0]``).
        """
        matrix = DatasetBuilder.to_matrix(
            historical_bars, feature_cols=config.feature_cols
        )
        returns = self.transform.transform(matrix)

        if len(returns) < self.lookback_period + 1:
            logger.error(
                f"Insufficient data for training {type(self).__name__}: "
                f"{len(returns)} rows for a lookback of {self.lookback_period}."
            )
            return None

        returns = np.asarray(returns)
        width = returns.shape[1] if returns.ndim == 2 else 1
        if width != len(config.feature_cols):
            raise ValueError(
                f"The feature transform gives {width} columns but feature_cols "
                f"has {len(config.feature_cols)} ({config.feature_cols}). They must match."
            )

        X_raw, y_raw = DatasetBuilder.create_sliding_windows(
            returns, lookback=self.lookback_period, horizon=config.horizon
        )
        return DatasetBuilder.split_train_val_purged_embargoed(
            X_raw,
            y_raw,
            val_ratio=config.validation_split,
            horizon=config.horizon,
            embargo_pct=config.embargo_pct,
        )

    def train(self, historical_bars: Sequence[BarData]) -> bytes:
        onnx_bytes = self._train_to_onnx(historical_bars)
        if not onnx_bytes:
            return onnx_bytes

        config = getattr(self, "config", getattr(self, "training_config", None))
        if config is not None:
            self.log_to_tensorboard()

        metadata = _get_training_metadata(
            historical_bars=historical_bars,
            lookback_period=self.lookback_period,
            horizon=config.horizon if config else 1,
            val_ratio=config.validation_split if config else 0.2,
            transform=getattr(self, "transform", None),
        )
        return _add_onnx_metadata(onnx_bytes, metadata)
