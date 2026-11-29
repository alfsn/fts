from typing import List, Literal, Optional

from pydantic import ConfigDict, Field
from trading_bot.modeling import BaseTrainerConfig


class NNTrainingConfig(BaseTrainerConfig):
    """Configuration for neural network training loops and TensorBoard monitoring."""

    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=10, ge=1, description="Number of training epochs")
    batch_size: int = Field(default=32, ge=1, description="Training batch size")
    learning_rate: float = Field(
        default=0.001, gt=0.0, description="Optimizer learning rate"
    )
    optimizer: Literal["adam", "sgd", "rmsprop"] = Field(
        default="adam", description="Optimizer type"
    )
    loss_fn: Literal["mse", "mae", "huber"] = Field(
        default="mse", description="Loss function type"
    )
    tensorboard_log_dir: Optional[str] = Field(
        default=None,
        description="Directory to save TensorBoard logs (relative to project root/artifacts)",
    )
    early_stopping_patience: int = Field(
        default=5,
        ge=1,
        description="Epochs to wait for validation loss improvement before stopping",
    )
    early_stopping_min_delta: float = Field(
        default=0.0,
        ge=0.0,
        description="Minimum change in validation loss to qualify as an improvement",
    )
    clip_grad_norm: Optional[float] = Field(
        default=1.0, gt=0.0, description="Gradient clipping max norm value"
    )


class CNNConfig(NNTrainingConfig):
    """Configuration for Convolutional Neural Network architectures."""

    model_config = ConfigDict(extra="forbid")

    out_channels: List[int] = Field(
        default_factory=lambda: [16, 32],
        description="Number of output channels for each conv layer",
    )
    kernel_sizes: List[int] = Field(
        default_factory=lambda: [3, 3], description="Kernel size for each conv layer"
    )
    pool_sizes: List[Optional[int]] = Field(
        default_factory=lambda: [None, None],
        description="Max pooling size for each conv layer, or None to skip",
    )
    dense_units: int = Field(
        default=64, ge=1, description="Number of units in the final dense layer"
    )
    dropout: float = Field(
        default=0.0, ge=0.0, le=0.9, description="Dropout rate after pooling/dense"
    )


class RNNConfig(NNTrainingConfig):
    """Configuration for Recurrent Neural Network (Elman RNN) architectures."""

    model_config = ConfigDict(extra="forbid")

    hidden_dim: int = Field(
        default=32, ge=1, description="Hidden dimension size for the recurrent layer"
    )
    num_layers: int = Field(default=1, ge=1, description="Number of recurrent layers")
    dropout: float = Field(
        default=0.0, ge=0.0, le=0.9, description="Dropout rate between layers"
    )
    nonlinearity: Literal["tanh", "relu"] = Field(
        default="tanh", description="The non-linearity function to use in RNN"
    )


class LSTMConfig(NNTrainingConfig):
    """Configuration for Long Short-Term Memory Network architectures."""

    model_config = ConfigDict(extra="forbid")

    hidden_dim: int = Field(
        default=32, ge=1, description="Hidden dimension size for the LSTM layer"
    )
    num_layers: int = Field(default=1, ge=1, description="Number of recurrent layers")
    dropout: float = Field(
        default=0.0, ge=0.0, le=0.9, description="Dropout rate between layers"
    )
    bidirectional: bool = Field(
        default=False, description="Whether the LSTM is bidirectional"
    )


class XGBoostConfig(BaseTrainerConfig):
    """Configuration for XGBoost Regressor model training."""

    model_config = ConfigDict(extra="forbid")

    n_estimators: int = Field(default=100, ge=1, description="Number of boosting trees")
    max_depth: int = Field(
        default=3, ge=1, description="Maximum tree depth for base learners"
    )
    learning_rate: float = Field(
        default=0.05, gt=0.0, description="Boosting learning rate (eta)"
    )
    subsample: float = Field(
        default=1.0, gt=0.0, le=1.0, description="Subsample ratio of training instances"
    )
    colsample_bytree: float = Field(
        default=1.0, gt=0.0, le=1.0, description="Subsample ratio of columns per tree"
    )
    early_stopping_rounds: int = Field(
        default=10, ge=1, description="Validation early stopping rounds"
    )
    reg_alpha: float = Field(
        default=0.0, ge=0.0, description="L1 regularization term on weights"
    )
    reg_lambda: float = Field(
        default=1.0, ge=0.0, description="L2 regularization term on weights"
    )
    gamma: float = Field(
        default=0.0, ge=0.0, description="Minimum loss reduction required for split"
    )
