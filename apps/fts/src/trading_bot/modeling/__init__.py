"""Generic, framework-free model training and ONNX inference (M8).

Model families (torch, sklearn, XGBoost, ...) live in plugins and build on
this package; trading_bot never imports a plugin or an ML library here.
"""

from .base import BaseModelTrainer, BaseONNXModelTrainer, extract_validation_bars
from .config import BaseTrainerConfig
from .evaluation import MetricsCalculator, registry_metrics, selector_summary
from .inference import ONNXPredictor
from .metadata import LookaheadViolationError, ONNXModelMetadata
from .registry import get_trainer_and_config, register_trainer, trainer_types
from .signals import BaseOutputSelector, BaseRegressionOutputSelector, PredictionSignal

__all__ = [
    "BaseModelTrainer",
    "BaseONNXModelTrainer",
    "BaseOutputSelector",
    "BaseRegressionOutputSelector",
    "BaseTrainerConfig",
    "LookaheadViolationError",
    "MetricsCalculator",
    "ONNXModelMetadata",
    "ONNXPredictor",
    "PredictionSignal",
    "extract_validation_bars",
    "get_trainer_and_config",
    "register_trainer",
    "registry_metrics",
    "selector_summary",
    "trainer_types",
]
