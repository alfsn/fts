"""Framework-free training base: the trainer interface, the ONNX template that
stamps training metadata into every exported model, and the shared data prep
(windows + purged split) every model family can reuse."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import onnx
import pandas as pd
from quant_core.analytics import target_returns
from quant_core.models import CorporateAction
from quant_core.price_points import TargetSpec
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
    def train(
        self,
        historical_bars: Sequence[BarData],
        actions: Sequence[CorporateAction] = (),
    ) -> Any:
        """
        Trains a model on the provided data and returns the trained artifact.
        ``actions`` are the instrument's corporate actions (the target is on
        total-return prices, T1).
        """
        pass


def _get_training_metadata(
    historical_bars: Sequence[BarData],
    lookback_period: int,
    target: TargetSpec,
    val_ratio: float,
    transform: Optional[BaseTransform] = None,
    last_train_bar: Optional[int] = None,
) -> ONNXModelMetadata:
    """
    The metadata stamped into the model file. ``train_end_date`` is the last
    bar any training label reads (``last_train_bar``: the last training
    sample's signal bar plus the target's exit offset); without it, the last
    bar given.
    """
    if not historical_bars:
        raise ValueError("Cannot compute metadata for empty historical bars.")
    if last_train_bar is None:
        last_train_bar = len(historical_bars) - 1
    intervals = {bar.interval for bar in historical_bars}
    if len(intervals) != 1 or None in intervals:
        raise ValueError(
            "A model trains on bars of one interval, the bar size its file "
            f"records (F1); these have {sorted(map(str, intervals))}."
        )

    feature_pipeline_json = None
    if transform is not None:
        feature_pipeline_json = json.dumps(transform.to_dict())

    return ONNXModelMetadata(
        train_start_date=historical_bars[0].timestamp,
        train_end_date=historical_bars[last_train_bar].timestamp,
        lookback_period=lookback_period,
        target=target,
        interval=intervals.pop(),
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
    val_signal_bars: Sequence[int],
    lookback_period: int,
) -> List[Sequence[BarData]]:
    """The bars up to each validation sample's signal bar (``lookback + 1`` of
    them), in order, for the output selector."""
    return [
        historical_bars[max(0, t - lookback_period) : t + 1] for t in val_signal_bars
    ]


def _prices(bars: Sequence[BarData]) -> pd.DataFrame:
    """The bars' raw OHLC prices for ``quant_core.analytics.target_returns``."""
    return pd.DataFrame(
        {f: [getattr(b, f) for b in bars] for f in ("open", "high", "low", "close")},
        index=pd.DatetimeIndex([b.timestamp for b in bars]),
    )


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
        y_val)`` with X of shape (samples, lookback, features) and y of shape
        (samples,), or None when there are too few rows.

        Each window ends on its signal bar t; its label is ``config.target``
        from t (``quant_core.analytics.target_returns``, total-return prices
        from the actions given to ``train``), never a column of the features.
        The signal bars of the split are kept in ``train_signal_bars_`` and
        ``val_signal_bars_``.
        """
        target = config.target
        matrix = DatasetBuilder.to_matrix(
            historical_bars, feature_cols=config.feature_cols
        )
        rows = np.asarray(self.transform.transform(matrix))

        if len(rows) < self.lookback_period + target.exit.offset:
            logger.error(
                f"Insufficient data for training {type(self).__name__}: "
                f"{len(rows)} rows for a lookback of {self.lookback_period} "
                f"and a target ending {target.exit.offset} bars after the signal."
            )
            return None

        width = rows.shape[1] if rows.ndim == 2 else 1
        if width != len(config.feature_cols):
            raise ValueError(
                f"The feature transform gives {width} columns but feature_cols "
                f"has {len(config.feature_cols)} ({config.feature_cols}). They must match."
            )
        rows = rows.reshape(len(rows), width)

        # The transform drops rows at the start only (FeaturePipeline aligns
        # on the last row), so row j is bar j + skip.
        skip = len(historical_bars) - len(rows)
        signal = np.arange(
            skip + self.lookback_period - 1,
            len(historical_bars) - target.exit.offset,
        )
        X = np.stack(
            [rows[t - skip - self.lookback_period + 1 : t - skip + 1] for t in signal]
        ).astype(np.float32)
        y_all = target_returns(
            _prices(historical_bars), target, getattr(self, "_actions", ())
        ).to_numpy()
        y = y_all[signal].astype(np.float32)

        X_train, train_idx, X_val, val_idx = (
            DatasetBuilder.split_train_val_purged_embargoed(
                X,
                np.arange(len(signal)),
                val_ratio=config.validation_split,
                horizon=target.horizon,
                embargo_pct=config.embargo_pct,
            )
        )
        self.train_signal_bars_ = signal[train_idx]
        self.val_signal_bars_ = signal[val_idx]
        return X_train, y[train_idx], X_val, y[val_idx]

    def train(
        self,
        historical_bars: Sequence[BarData],
        actions: Sequence[CorporateAction] = (),
    ) -> bytes:
        """Trains, then stamps the training metadata (target included) into
        the model file. ``actions`` are the instrument's corporate actions:
        the target is on total-return prices (T1-D6)."""
        self._actions = list(actions)
        onnx_bytes = self._train_to_onnx(historical_bars)
        if not onnx_bytes:
            return onnx_bytes

        config = getattr(self, "config", getattr(self, "training_config", None))
        if config is None:
            raise ValueError(f"{type(self).__name__} has no trainer config (target).")
        self.log_to_tensorboard()

        train_bars = getattr(self, "train_signal_bars_", None)
        last_train_bar = (
            int(train_bars.max()) + config.target.exit.offset
            if train_bars is not None and len(train_bars)
            else None
        )
        metadata = _get_training_metadata(
            historical_bars=historical_bars,
            lookback_period=self.lookback_period,
            target=config.target,
            val_ratio=config.validation_split,
            transform=getattr(self, "transform", None),
            last_train_bar=last_train_bar,
        )
        return _add_onnx_metadata(onnx_bytes, metadata)
