# Nets Plugin (Forecasting & ML)

The `nets` plugin provides a standardized, S.O.L.I.D. framework for implementing machine learning based forecasting strategies within the FTS (Financial Trading System) core. It leverages **ONNX** for cross-framework inference and a **UFD (Up/Flat/Down)** classification system for robust signal generation.

---

## 1. Architecture & Design

The plugin follows a decoupled pipeline to ensure that trading logic is isolated from ML model specifics:

1.  **Structural Conversion**: `DatasetBuilder` in core converts raw bars into feature matrices and sliding windows.
2.  **Inference (ONNX)**: An `.onnx` model predicts the next return. This standardized approach allows models trained in PyTorch, XGBoost, or Scikit-Learn to be used interchangeably, with preprocessing like scaling baked directly into the model artifact.
3.  **Classification (UFD)**: The predicted return is classified as `UP`, `FLAT`, or `DOWN` based on dynamic or fixed thresholds.
4.  **Signal Generation**: The classification is mapped to a `TradeSignal` (BUY, SELL, or FLAT).

---

## 2. Package Layout

The framework-free parts every model family shares live in core, in `trading_bot.modeling`:
the trainer interfaces (`BaseModelTrainer`, `BaseONNXModelTrainer`), `BaseTrainerConfig`, the ONNX model
metadata (`ONNXModelMetadata`), the `ONNXPredictor`, the signal enum (`PredictionSignal`) and the selector
interfaces (`BaseOutputSelector`, `BaseRegressionOutputSelector`), the validation scorer (`MetricsCalculator`,
`registry_metrics`) and the trainer registry. They import no ML library.

The plugin holds the model families, organized into domain-focused subfolders under `src/plugins/nets/`:

*   **`output_selectors/`**: Concrete selectors (`SimpleThresholdClassifier`, `DynamicThresholdClassifier`, `ClassificationOutputSelector`, `QuantileOutputSelector`).
*   **`models/`**: Neural network structures and validation schemas:
    *   `models.py`: Concrete PyTorch model structures (`SimpleCNN`, `SimpleRNN`, `SimpleLSTM`).
    *   `schemas.py`: Pydantic config schemas (`CNNConfig`, `LSTMConfig`, `RNNConfig`, `NNTrainingConfig`, `XGBoostConfig`).
*   **`training/`**: ML model trainers and the torch validation loop:
    *   `training.py`: Concrete trainers (`CNNTrainer`, `LSTMTrainer`, `XGBoostTrainer`, etc.), each registered with `@register_trainer`.
    *   `abc.py`: `BasePyTorchTrainer` (training loop, TensorBoard logging, ONNX export).
    *   `evaluator.py`: `ValidationEvaluator` (the torch validation loop, scored by `MetricsCalculator`).
*   **`sizing/`**: Sizer plugin implementation (`ConfidenceSizer`).

---

## 3. Core Components

### `ONNXPredictor` (`trading_bot.modeling`)
The heart of the inference engine. It loads an ONNX model file and performs standardized inference. 
*   **Contract**: Accepts arbitrary `numpy.ndarray` or `Dict[str, np.ndarray]` inputs and returns an `ndarray` of predictions. Input preparation is delegated to the `Transform` layer or the Strategy.
*   **Version**: `model_file_params = ("model_path",)` tells `trading_bot.deployment` that `model_path` names the model file. The file's bytes go into the deployment ID, and the path is left out of the strategy line. A new predictor that loads a file declares the same thing.

### `BaseOutputSelector` (`trading_bot.modeling`)
Converts model predictions into unified signals and confidence.
*   **`BaseRegressionOutputSelector`**: Abstract base for regression return predictions. Subclasses:
    *   **`SimpleThresholdClassifier`**: Uses a fixed threshold to filter noise and computes return-based confidence.
    *   **`DynamicThresholdClassifier`**: Uses ATR to dynamically adjust the "Flat" zone.
*   **`ClassificationOutputSelector`**: Converts probabilities to signals using configured class labels.
*   **`QuantileOutputSelector`**: Converts `[q10, q50, q90]` quantile predictions using spread-based confidence.

### `BaseModelTrainer` (`trading_bot.modeling`)
Standardized interfaces for offline training and ONNX export. `BaseONNXModelTrainer.train` stamps the training
dates, lookback, target and feature pipeline into the exported file, and `_prepare_windows` gives every family the
same windows and purged split. Each window ends on its signal bar t and its label is the config's `target`
(`quant_core.price_points.TargetSpec`, from `quant_core.analytics.target_returns`; fill to fill by default), never a
column of the features. A model file without a target is refused. The plugin's trainers:
*   **`LinearRegressionTrainer`**: Baseline statistical model.
*   **`XGBoostTrainer`**: Gradient boosting for non-linear patterns.
*   **`CNNTrainer`**: Convolutional Neural Network for sequence/pattern recognition.
*   **`RNNTrainer`**: Recurrent Neural Network (Elman RNN) for sequence modeling.
*   **`LSTMTrainer`**: Long Short-Term Memory Network for tracking long-term time-series dependencies.

---

## 4. Configuration & Parameterization

Neural network models are dynamically configured and validated using Pydantic models defined in `models/schemas.py`, while their network structures reside in `models/models.py`.

### Configuration Schemas (`models/schemas.py`)
*   **`BaseTrainerConfig`** (`trading_bot.modeling`): Holds basic options common to all trainers (e.g. `lookback_period` and `feature_cols`).
*   **`NNTrainingConfig`**: Deep learning training configurations (epochs, batch size, learning rate, optimizer, loss function, and TensorBoard logging directory).
*   **`CNNConfig`**: Specific hyperparameters for CNNs (channels, kernels, pooling sizes, dropout). Inherits from `NNTrainingConfig`.
*   **`RNNConfig` & `LSTMConfig`**: Specific recurrent architecture parameters (hidden dimension, layers, dropout, bidirectional options). Both inherit from `NNTrainingConfig`.

### Neural Network Architectures (`models/models.py`)
*   **`SimpleCNN`**, **`SimpleRNN`**, and **`SimpleLSTM`**: Standard PyTorch model classes.
*   *Note: These models save training dataset parameters (`mean` and `std`) as internal PyTorch parameters, baking feature scaling directly into the exported `.onnx` file. No separate scaling pipeline is needed during live inference.*

---

## 5. Model Visualization & Monitoring

### Graph Inspection (Netron)
[Netron](https://netron.app/) is the open-source standard for visualizing exported model structures. You can drag and drop any exported `.onnx` file into Netron to interactively inspect the layers, tensor dimensions, and weights.

### Metrics & Graph Tracking (TensorBoard)
If `tensorboard_log_dir` is configured in `NNTrainingConfig`, the training loop logs metrics and registers the computational graph using PyTorch's native `SummaryWriter`.
*   **Launch TensorBoard**:
    ```bash
    uv run tensorboard --logdir=runs/
    ```

#### Reading the selector accuracy
With an `output_selector`, validation also scores the selector's signals (UP = +1, DOWN = −1, FLAT left out). The accuracy appears in the training log (`Val Selector Accuracy = 0.5800 on 40 directional signals (NaN below 30)`), in TensorBoard as `Metrics/val_selector_accuracy` beside `Metrics/val_selector_hit_n` (per epoch, torch trainers), and in the TensorBoard HPARAMS tab as `hparam/val_selector_accuracy` and `hparam/val_selector_hit_n`. Always read the accuracy with its count `n`, the signals with a non-zero target:

| Accuracy | `n` | Meaning |
|---|---|---|
| NaN | below 30 | Too few signals: the selector barely trades, so it can't be judged |
| near 0.5 | large | No skill: it trades often and is right about as often as a coin |
| within about `1/sqrt(n)` of 0.5 (±0.16 at 40, ±0.10 at 100) | any | Can't tell yet: indistinguishable from a coin |

---

## 6. Usage & Configuration

To use the `nets` plugin, define a **Task** in a YAML configuration file.

### Example Configuration (`nets_task.yaml`)

```yaml
name: "nets_forecasting_example"
market_ids: ["BTC_USD"]

strategies:
  - class_path: "nets.strategies.nets_strategy.NetsStrategy"
    params:
      lookback_period: 20
      name_suffix: "v1"
      predictor:
        class_path: "trading_bot.modeling.inference.ONNXPredictor"
        params:
          model_path: "models/my_lstm_model.onnx"
      transform:
        class_path: "trading_bot.core.transforms.LogReturnTransform"
      output_selector:
        class_path: "nets.output_selectors.DynamicThresholdClassifier"
        params:
          k: 0.5
          period: 10

### Alternative Output Selector Configurations

#### 1. For Softmax Probability Models (Classification)
If your ONNX model outputs discrete class probabilities (such as softmax [DOWN, FLAT, UP]):
```yaml
      output_selector:
        class_path: "nets.output_selectors.ClassificationOutputSelector"
        params:
          class_labels:
            - "down"
            - "flat"
            - "up"
```

#### 2. For Quantile Forecasts (q10, q50, q90)
If your ONNX model outputs three conditional quantiles representing uncertainty:
```yaml
      output_selector:
        class_path: "nets.output_selectors.QuantileOutputSelector"
        params:
          threshold: 0.001
          spread_scale: 1.5
```

sizing_strategy:
  class_path: "nets.sizing.confidence_sizer.ConfidenceSizer"
  params:
    base_amount_quote: 1000.0

# Where orders go: the simulator and its fill rules (trading_bot.execution.spec.SimVenueSpec).
# Orders fill at the model's target entry on its bar size (F1); a what-if run
# sets fill_override: {field: close, offset: 1}.
venue:
  kind: simulated
  slippage: {kind: flat, fraction: 0.001}
  commission: {kind: fraction_of_value, fraction: 0.001}
  order: {entry: {kind: market}, exit: {kind: market}}  # order styles (M5)
```

A full task (loop driver, data reader) is `apps/fts/nets_task.yaml`.

---

## 7. Development Workflow

### Adding a New Trainer
1.  Inherit from `trading_bot.modeling.BaseONNXModelTrainer` (or `BasePyTorchTrainer` for a torch model) and implement `_train_to_onnx`. Call `self._prepare_windows(bars, config)` for the windows and purged split.
2.  Define any custom architecture in `models/models.py` and its configuration schema (a `BaseTrainerConfig` subclass) in `models/schemas.py`.
3.  Register it: `@register_trainer("my_model", config=MyConfig)` on the class. A YAML then names it with `model_type: "my_model"`.
4.  The module holding the trainer must be listed under `[project.entry-points."fts.trainers"]` in the plugin's `pyproject.toml` (nets lists `nets.training`). A new plugin adds its own line, then runs `uv sync --all-extras --dev --all-packages`.
5.  Add any new dependencies to `pyproject.toml`.

### Adding a New Output Selector
1.  Implement `trading_bot.modeling.BaseOutputSelector` (or inherit from `BaseRegressionOutputSelector`) in `output_selectors/output_selectors.py`.
2.  Return a `(PredictionSignal, confidence)` tuple from `select_output()`.

---

## 8. Advanced Training Features

All model trainers support advanced time-series training and validation capabilities designed for quantitative finance:

### 1. Leakage Prevention (Purging & Embargoing)
Standard cross-validation and splits leak information when label windows overlap or if features are serially correlated. 
- **Purging**: Removes training observations whose target horizons overlap with the validation set.
- **Embargoing**: Removes training observations that immediately succeed the validation set to prevent spillover correlation.
- **Scaling Isolation**: Training features' mean and standard deviation are computed **strictly on the training split** to prevent look-ahead bias from entering preprocessing.

### 2. Checkpointing & Early Stopping
- **PyTorch Models**: The training loop tracks validation loss at the end of each epoch, keeps a deep copy of the model weights that achieved the best validation score, and halts training early if validation loss does not improve for `early_stopping_patience` epochs. The best model state is restored before ONNX export.
- **XGBoost**: Employs XGBoost's native `early_stopping_rounds` and automatically returns the best iteration's state.

### 3. Gradient Norm Clipping
- Prevents extreme time-series spikes (e.g. flash crashes) from destabilizing network weights by capping the gradients using `torch.nn.utils.clip_grad_norm_` during training.

### 4. Metrics & Evaluation
- **`TimeSeriesDataset`**: An idiomatic PyTorch dataset that converts inputs and targets to float32 tensors and transposes inputs to `[batch, features, sequence_length]`.
- **`MetricsCalculator`** (`trading_bot.modeling.evaluation`): A model-agnostic class that calculates the validation losses on raw predictions and targets, and takes the forecast scores from `quant_core.metrics.compute_forecast_metrics` (a `ForecastMetrics` under `metrics["forecast"]`): the rank IC (Spearman) with its Newey-West standard error, the directional hit rate (zero signs left out) and the rank IC decay at lags 0 to 5. Every score is NaN below 30 pairs (`n_obs`) or when undefined (e.g. constant predictions), never 0.0. The hit rate also needs 30 pairs where neither the prediction nor the target is zero (`hit_n`); zero targets are common, so the hit rate can be NaN while the IC is defined. Each decay lag `k` is scored on the `n_obs - k` shifted pairs and is NaN when fewer than 30 are left. `registry_metrics` turns a trainer's `best_val_metrics` into the registry's `val_loss`, `val_ic`, `val_ic_se`, `val_ic_n`, `val_min_obs` and `val_hit_rate`; without a validation set they are all NaN. An undefined score is stored as JSON `null`.
- **`get_scored_models`** (`training/hparam_search.py`, used by notebook 02): ranks the registered models by a composite of min-max scaled IC, hit rate and validation loss (weights 0.4 / 0.4 / 0.2). A model is ranked only when its `val_loss` and `val_ic` are defined; when its hit rate is undefined, the other two weights are rescaled. The rest are listed last with `composite_score` NaN and an `unscored_reason`:

  | `unscored_reason` | Cause | What to do |
  |---|---|---|
  | `no validation set` | `validation_split` is 0, or too few bars were left for one | Set a validation split, or train on more history |
  | `12 validation pairs, needs 30` | The validation window is too short to score | Train on more history (validation is ~20% of the bars after lookback, horizon and embargo) |
  | `IC undefined (constant predictions or targets)` | Enough pairs, but the model predicts one value (a dead network) | Fix the model: more data won't help |
- **`ValidationEvaluator`**: Coordinates the PyTorch validation loop and forwards prediction/target tensors to `MetricsCalculator`.

---

## 9. Verification

Run the test suite to ensure architectural integrity:
```bash
uv run pytest
```
