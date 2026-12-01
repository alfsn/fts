from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from nets.output_selectors import DynamicThresholdClassifier, SimpleThresholdClassifier
from quant_core.enums import AssetType, BarType, Geography, OrderPurpose
from quant_core.models import CashBalance, TradFiDetails
from quant_core.price_points import TargetSpec
from trading_bot.core.schemas import BarData
from trading_bot.core.transforms import LogReturnTransform
from trading_bot.modeling import PredictionSignal

# tests/unit/test_nets_plugin.py


def test_log_return_transform():
    transform = LogReturnTransform()
    prices = np.array([100.0, 110.0, 105.0]).reshape(-1, 1)
    returns = transform.transform(prices)

    # ln(110/100) = 0.0953
    # ln(105/110) = -0.0465
    assert len(returns) == 2
    assert pytest.approx(float(returns[0, 0]), 0.001) == 0.0953
    assert pytest.approx(float(returns[1, 0]), 0.001) == -0.0465


def test_threshold_selectors():
    dummy = SimpleThresholdClassifier(threshold=0.01)
    assert dummy.select_output(np.array([0.005]), [])[0] == PredictionSignal.FLAT
    assert dummy.select_output(np.array([0.015]), [])[0] == PredictionSignal.UP
    assert dummy.select_output(np.array([-0.015]), [])[0] == PredictionSignal.DOWN

    dynamic = DynamicThresholdClassifier(k=1.0, period=2)
    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100,
            high=102,
            low=98,
            close=100,
            volume=1,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        ),
        BarData(
            timestamp=datetime.now(),
            open=100,
            high=101,
            low=99,
            close=100,
            volume=1,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        ),
    ]
    # ATR_pct = ((4/100) + (2/100)) / 2 = 0.03
    # Threshold = 1.0 * 0.03 = 0.03
    assert dynamic.select_output(np.array([0.02]), bars)[0] == PredictionSignal.FLAT
    assert dynamic.select_output(np.array([0.04]), bars)[0] == PredictionSignal.UP
    assert dynamic.select_output(np.array([-0.04]), bars)[0] == PredictionSignal.DOWN


def test_pytorch_trainers(tmp_path):
    from nets.models import CNNConfig, LSTMConfig, NNTrainingConfig, RNNConfig
    from nets.training import CNNTrainer, LSTMTrainer, RNNTrainer

    # Create dummy data
    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100 + i * 0.1,
            high=101 + i * 0.1,
            low=99 + i * 0.1,
            close=100 + i * 0.1,
            volume=100,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        )
        for i in range(40)
    ]

    # CNN Trainer
    cnn_trainer = CNNTrainer(
        lookback_period=10,
        model_config=CNNConfig(
            out_channels=[8], kernel_sizes=[3], pool_sizes=[None], dense_units=16
        ),
        training_config=NNTrainingConfig(
            epochs=2, batch_size=4, tensorboard_log_dir=str(tmp_path / "cnn_tb")
        ),
    )
    onnx_bytes_cnn = cnn_trainer.train(bars)
    assert onnx_bytes_cnn is not None
    assert len(onnx_bytes_cnn) > 0

    # RNN Trainer
    rnn_trainer = RNNTrainer(
        lookback_period=10,
        model_config=RNNConfig(hidden_dim=8, num_layers=1),
        training_config=NNTrainingConfig(
            epochs=2, batch_size=4, tensorboard_log_dir=str(tmp_path / "rnn_tb")
        ),
    )
    onnx_bytes_rnn = rnn_trainer.train(bars)
    assert onnx_bytes_rnn is not None
    assert len(onnx_bytes_rnn) > 0

    # LSTM Trainer
    lstm_trainer = LSTMTrainer(
        lookback_period=10,
        model_config=LSTMConfig(hidden_dim=8, num_layers=1, bidirectional=True),
        training_config=NNTrainingConfig(
            epochs=2, batch_size=4, tensorboard_log_dir=str(tmp_path / "lstm_tb")
        ),
    )
    onnx_bytes_lstm = lstm_trainer.train(bars)
    assert onnx_bytes_lstm is not None
    assert len(onnx_bytes_lstm) > 0


def test_pytorch_trainers_validation_and_early_stopping(tmp_path):
    from nets.models import CNNConfig, NNTrainingConfig
    from nets.training import CNNTrainer

    # Create dummy data
    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100 + i * 0.1,
            high=101 + i * 0.1,
            low=99 + i * 0.1,
            close=100 + i * 0.1,
            volume=100,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        )
        for i in range(50)
    ]

    # Set epochs to 50 but early stopping patience to 2 so it exits quickly
    cnn_trainer = CNNTrainer(
        lookback_period=10,
        model_config=CNNConfig(
            out_channels=[8], kernel_sizes=[3], pool_sizes=[None], dense_units=16
        ),
        training_config=NNTrainingConfig(
            epochs=50,
            batch_size=4,
            validation_split=0.2,
            early_stopping_patience=2,
            early_stopping_min_delta=0.0,
            clip_grad_norm=0.5,
            tensorboard_log_dir=str(tmp_path / "cnn_tb_es"),
        ),
    )
    onnx_bytes = cnn_trainer.train(bars)
    assert onnx_bytes is not None
    assert len(onnx_bytes) > 0


def test_sklearn_trainers(tmp_path):
    from nets.training import LinearRegressionTrainer, XGBoostTrainer
    from trading_bot.modeling import BaseTrainerConfig

    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100 + i * 0.1,
            high=101 + i * 0.1,
            low=99 + i * 0.1,
            close=100 + i * 0.1,
            volume=100,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        )
        for i in range(50)
    ]

    # Linear Regression Trainer
    lr_trainer = LinearRegressionTrainer(
        lookback_period=10,
        config=BaseTrainerConfig(
            validation_split=0.2,
            embargo_pct=0.01,
            target=TargetSpec.fill_to_fill(1),
        ),
    )
    onnx_bytes_lr = lr_trainer.train(bars)
    assert onnx_bytes_lr is not None
    assert len(onnx_bytes_lr) > 0

    # XGBoost Trainer
    xgb_trainer = XGBoostTrainer(
        lookback_period=10,
        config=BaseTrainerConfig(
            validation_split=0.2,
            embargo_pct=0.01,
            target=TargetSpec.fill_to_fill(1),
        ),
    )
    onnx_bytes_xgb = xgb_trainer.train(bars)
    assert onnx_bytes_xgb is not None
    assert len(onnx_bytes_xgb) > 0


def test_output_selectors():
    from nets.output_selectors import (
        ClassificationOutputSelector,
        QuantileOutputSelector,
    )

    # 1. ClassificationOutputSelector
    # Expected probs: [DOWN, FLAT, UP]
    ufd = ClassificationOutputSelector(
        [PredictionSignal.DOWN, PredictionSignal.FLAT, PredictionSignal.UP]
    )
    sig, conf = ufd.select_output(np.array([0.1, 0.2, 0.7]), [])
    assert sig == PredictionSignal.UP
    assert pytest.approx(conf) == 0.7

    sig, conf = ufd.select_output(np.array([0.6, 0.3, 0.1]), [])
    assert sig == PredictionSignal.DOWN
    assert pytest.approx(conf) == 0.6

    # 2. QuantileOutputSelector
    # Inputs: [q10, q50, q90]
    q_selector = QuantileOutputSelector(threshold=0.01, spread_scale=2.0)
    sig, conf = q_selector.select_output(np.array([-0.05, 0.02, 0.05]), [])
    assert sig == PredictionSignal.UP
    # spread = 0.05 - (-0.05) = 0.10. conf = exp(-0.10 * 2.0) = exp(-0.2) = 0.8187
    assert pytest.approx(conf) == np.exp(-0.2)

    # Flat region
    sig, conf = q_selector.select_output(np.array([-0.05, 0.005, 0.05]), [])
    assert sig == PredictionSignal.FLAT


def test_onnx_predictor_shaping():
    from unittest.mock import MagicMock, patch

    from trading_bot.modeling import ONNXPredictor

    # Mock ort.InferenceSession with required ONNX metadata
    mock_session = MagicMock()
    mock_session.get_modelmeta.return_value.custom_metadata_map = {
        "train_start_date": "2026-01-01T00:00:00+00:00",
        "train_end_date": "2026-02-01T00:00:00+00:00",
        "lookback_period": "10",
        "target": TargetSpec.fill_to_fill(1).model_dump_json(),
        "interval": "1d",
        "val_ratio": "0.2",
    }
    mock_session.run.return_value = [np.array([[0.01]], dtype=np.float32)]

    # Mock get_inputs
    mock_input = MagicMock()
    mock_input.name = "input"

    # 1. Test 3D input expected (e.g. PyTorch models: [batch, features, lookback])
    mock_input.shape = ["batch_size", 2, 10]
    mock_session.get_inputs.return_value = [mock_input]

    # Instantiate predictor and override session
    with patch("onnxruntime.InferenceSession", return_value=mock_session):
        predictor = ONNXPredictor("dummy.onnx")
        predictor.input_metadata = {"input": mock_input}

    # Pass a 2D array of (lookback, features) = (10, 2)
    dummy_input = np.ones((10, 2))
    out = predictor.predict(dummy_input)
    assert float(out.ravel()[0]) == pytest.approx(0.01)

    # Check that session.run was called with shape (1, 2, 10)
    called_inputs = mock_session.run.call_args[0][1]
    assert "input" in called_inputs
    assert called_inputs["input"].shape == (1, 2, 10)

    # 2. Test 2D input expected (e.g. Sklearn/XGBoost models: [batch, lookback * features])
    mock_input.shape = ["batch_size", 20]
    predictor.predict(dummy_input)
    called_inputs = mock_session.run.call_args[0][1]
    assert called_inputs["input"].shape == (1, 20)


def test_multidimensional_training(tmp_path):
    from nets.models import CNNConfig, NNTrainingConfig
    from nets.training import CNNTrainer, LinearRegressionTrainer
    from trading_bot.modeling import BaseTrainerConfig

    # Create multi-feature data
    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100 + i * 0.1,
            high=101 + i * 0.1,
            low=99 + i * 0.1,
            close=100 + i * 0.1,
            volume=100 + i,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        )
        for i in range(50)
    ]

    # Use close and volume as features
    config = BaseTrainerConfig(
        lookback_period=10,
        feature_cols=["close", "volume"],
        validation_split=0.2,
        embargo_pct=0.01,
        target=TargetSpec.fill_to_fill(1),
    )

    lr_trainer = LinearRegressionTrainer(
        lookback_period=10,
        config=config,
    )
    onnx_bytes_lr = lr_trainer.train(bars)
    assert onnx_bytes_lr is not None
    assert len(onnx_bytes_lr) > 0

    # Test CNN with multiple features and output selector
    from nets.output_selectors import SimpleThresholdClassifier

    selector = SimpleThresholdClassifier(threshold=0.001)

    nn_config = NNTrainingConfig(
        lookback_period=10,
        feature_cols=["close", "volume"],
        validation_split=0.2,
        embargo_pct=0.01,
        target=TargetSpec.fill_to_fill(1),
        epochs=2,
        batch_size=4,
        tensorboard_log_dir=str(tmp_path / "multi_tb"),
    )

    cnn_trainer = CNNTrainer(
        lookback_period=10,
        model_config=CNNConfig(
            out_channels=[8], kernel_sizes=[3], pool_sizes=[None], dense_units=16
        ),
        training_config=nn_config,
        output_selector=selector,
    )
    onnx_bytes_cnn = cnn_trainer.train(bars)
    assert onnx_bytes_cnn is not None
    assert len(onnx_bytes_cnn) > 0


def test_confidence_sizer_zero_size():
    from nets.sizing.confidence_sizer import ConfidenceSizer
    from quant_core.enums import AssetType, BarType, Geography, SignalType
    from quant_core.models import TradFiDetails
    from trading_bot.core.schemas import (
        Instrument,
        MarketData,
        Portfolio,
        SizingInput,
        TradeSignal,
    )

    sizer = ConfidenceSizer(base_amount_quote=1000.0)

    # Mock input data
    signal_flat = TradeSignal(
        instrument_id="BTC_USD",
        strategy_name="test_strat",
        signal_type=SignalType.FLAT,
        confidence=0.5,
    )
    signal_hold = TradeSignal(
        instrument_id="BTC_USD",
        strategy_name="test_strat",
        signal_type=SignalType.HOLD,
        confidence=0.5,
    )
    signal_buy = TradeSignal(
        instrument_id="BTC_USD",
        strategy_name="test_strat",
        signal_type=SignalType.BUY,
        confidence=0.5,
    )

    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
            volume=1.0,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100.0,
        )
    ]

    details = Instrument(
        instrument_id="BTC_USD",
        name="BTC_USD",
        details=TradFiDetails(
            asset_type=AssetType.STOCK,
            geography=Geography.US,
            industry="Tech",
            currency="USD",
        ),
    )
    market_data = MarketData(instrument_id="BTC_USD", recent_bars=bars, details=details)

    portfolio = Portfolio(
        cash_balances=[CashBalance(currency="USD", total=10000.0, available=10000.0)],
        positions=[],
        open_orders=[],
    )

    input_flat = SizingInput(
        signal=signal_flat, market_data=market_data, portfolio_state=portfolio
    )
    input_hold = SizingInput(
        signal=signal_hold, market_data=market_data, portfolio_state=portfolio
    )
    input_buy = SizingInput(
        signal=signal_buy, market_data=market_data, portfolio_state=portfolio
    )

    output_flat = sizer.calculate_size(input_flat)
    output_hold = sizer.calculate_size(input_hold)
    output_buy = sizer.calculate_size(input_buy)

    assert output_flat.amount_quote == 0.0
    assert output_flat.quantity_shares == 0.0
    assert output_hold.amount_quote == 0.0
    assert output_hold.quantity_shares == 0.0

    assert output_buy.amount_quote == 500.0
    assert output_buy.quantity_shares == 5.0


def test_calculate_atr_pct_with_gaps():
    from nets.output_selectors.output_selectors import calculate_atr_pct

    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100,
            high=102,
            low=98,
            close=100,
            volume=1,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        ),
        # Gap up: prev close was 100, now low is 105, high is 110, close is 108
        # High-low range = 5.
        # Gapped true range = max(5, 110-100, |105-100|) = 10.
        # Prev close denom = 100. So TR_pct = 10 / 100 = 0.10.
        BarData(
            timestamp=datetime.now(),
            open=106,
            high=110,
            low=105,
            close=108,
            volume=1,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=108,
        ),
    ]

    # calculate_atr_pct over 1 period
    atr_pct = calculate_atr_pct(bars, period=1)
    # Expected TR_pct = 0.10
    assert pytest.approx(atr_pct) == 0.10


def test_bidirectional_lstm_slicing():
    import torch
    from nets.models import LSTMConfig, SimpleLSTM

    config = LSTMConfig(hidden_dim=4, num_layers=1, bidirectional=True)
    # 2 features, mean/std zero/one
    model = SimpleLSTM(
        input_dim=5, n_features=2, config=config, mean=[0.0, 0.0], std=[1.0, 1.0]
    )

    # Input shape: [batch, features, seq_len] = [2, 2, 5]
    x = torch.randn(2, 2, 5)
    out = model(x)
    # Since bidirectional=True and hidden_dim=4, the dense layer gets features of dim 8
    # and outputs shape [batch, 1] = [2, 1]
    assert out.shape == (2, 1)


def test_trainers_with_multi_step_horizon(tmp_path):
    from nets.models import CNNConfig, NNTrainingConfig
    from nets.training import CNNTrainer, LinearRegressionTrainer, XGBoostTrainer
    from trading_bot.modeling import BaseTrainerConfig

    bars = [
        BarData(
            timestamp=datetime.now(),
            open=100 + i * 0.1,
            high=101 + i * 0.1,
            low=99 + i * 0.1,
            close=100 + i * 0.1,
            volume=100,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        )
        for i in range(40)
    ]

    # 1. LinearRegressionTrainer with a 3-bar target
    config = BaseTrainerConfig(
        lookback_period=10, validation_split=0.2, target=TargetSpec.fill_to_fill(3)
    )
    lr_trainer = LinearRegressionTrainer(lookback_period=10, config=config)
    onnx_bytes_lr = lr_trainer.train(bars)
    assert onnx_bytes_lr is not None

    # 2. XGBoostTrainer with horizon = 3
    xgb_trainer = XGBoostTrainer(lookback_period=10, config=config)
    onnx_bytes_xgb = xgb_trainer.train(bars)
    assert onnx_bytes_xgb is not None

    # 3. CNNTrainer with horizon = 3
    nn_config = NNTrainingConfig(
        lookback_period=10,
        validation_split=0.2,
        target=TargetSpec.fill_to_fill(3),
        epochs=2,
        batch_size=4,
        tensorboard_log_dir=str(tmp_path / "cnn_tb_h3"),
    )
    cnn_trainer = CNNTrainer(
        lookback_period=10,
        model_config=CNNConfig(
            out_channels=[4], kernel_sizes=[3], pool_sizes=[None], dense_units=8
        ),
        training_config=nn_config,
    )
    onnx_bytes_cnn = cnn_trainer.train(bars)
    assert onnx_bytes_cnn is not None


def test_onnx_metadata_serialization_and_guardrails(tmp_path):
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock

    import onnx
    import onnxruntime as ort
    from nets.models import CNNConfig, NNTrainingConfig
    from nets.output_selectors import SimpleThresholdClassifier
    from nets.strategies.nets_strategy import NetsStrategy
    from nets.training import CNNTrainer, LinearRegressionTrainer, XGBoostTrainer
    from quant_core.enums import AssetType, Geography
    from quant_core.models import TradFiDetails
    from trading_bot.core.schemas import (
        IngestionEngineOutput,
        Instrument,
        MarketData,
    )
    from trading_bot.modeling import BaseTrainerConfig, ONNXPredictor

    # Generate sequential historical bars with fixed timezone
    base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    bars = [
        BarData(
            timestamp=base_time + timedelta(hours=i),
            open=100.0 + i,
            high=102.0 + i,
            low=98.0 + i,
            close=101.0 + i,
            volume=1000.0,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100000.0,
        )
        for i in range(50)
    ]

    # Train a LinearRegression model
    config = BaseTrainerConfig(
        lookback_period=10, validation_split=0.2, target=TargetSpec.fill_to_fill(2)
    )
    trainer = LinearRegressionTrainer(lookback_period=10, config=config)
    onnx_bytes = trainer.train(bars)

    # 1. Assert metadata was serialized correctly
    model = onnx.load_model_from_string(onnx_bytes)
    props = {p.key: p.value for p in model.metadata_props}

    assert "train_start_date" in props
    assert "train_end_date" in props
    assert "lookback_period" in props
    assert "target" in props
    assert "val_ratio" in props

    assert props["train_start_date"] == bars[0].timestamp.isoformat()
    # Expected end timestamp index is 40
    assert props["train_end_date"] == bars[40].timestamp.isoformat()

    # Save the model to file to load via ONNXPredictor
    model_path = tmp_path / "test_model.onnx"
    model_path.write_bytes(onnx_bytes)

    # 2. Assert ONNXPredictor correctly loads custom_metadata and parses to ONNXModelMetadata
    from trading_bot.modeling import ONNXModelMetadata

    predictor = ONNXPredictor(str(model_path))
    assert isinstance(predictor.model_metadata, ONNXModelMetadata)
    assert predictor.model_metadata.train_start_date == bars[0].timestamp
    assert predictor.model_metadata.train_end_date == bars[40].timestamp
    assert predictor.model_metadata.lookback_period == 10
    assert predictor.model_metadata.horizon == 2
    assert predictor.model_metadata.val_ratio == 0.2

    # 3. Assert NetsStrategy guardrail checks
    transform = LogReturnTransform()
    output_selector = SimpleThresholdClassifier(threshold=0.001)

    strategy = NetsStrategy(
        predictor=predictor,
        transform=transform,
        output_selector=output_selector,
        lookback_period=10,
        allow_in_sample=False,
    )

    # Mock ingestion inputs at different timestamps
    # Inside training range:
    mdata_in_sample = MarketData(
        instrument_id="mock-market",
        details=Instrument(
            instrument_id="mock-market",
            name="mock",
            details=TradFiDetails(
                asset_type=AssetType.STOCK,
                geography=Geography.US,
                industry="Tech",
                currency="USD",
            ),
        ),
        recent_bars=bars[:12],
    )
    tick_in_sample = IngestionEngineOutput(
        timestamp=bars[11].timestamp,  # <= train_end_date
        market_data=[mdata_in_sample],
        external_data=[],
    )

    with pytest.raises(ValueError) as excinfo:
        strategy.evaluate(tick_in_sample)
    assert "Lookahead Guardrail Violation" in str(excinfo.value)

    # Strategy with allow_in_sample=True should bypass the check without error
    strategy_allowed = NetsStrategy(
        predictor=predictor,
        transform=transform,
        output_selector=output_selector,
        lookback_period=10,
        allow_in_sample=True,
    )
    # Mock predictor to not fail inside strategy evaluate
    predictor.predict = MagicMock(return_value=np.array([0.01]))
    signals = strategy_allowed.evaluate(tick_in_sample)
    assert len(signals) == 1

    # Outside training range:
    mdata_out_of_sample = MarketData(
        instrument_id="mock-market",
        details=Instrument(
            instrument_id="mock-market",
            name="mock",
            details=TradFiDetails(
                asset_type=AssetType.STOCK,
                geography=Geography.US,
                industry="Tech",
                currency="USD",
            ),
        ),
        recent_bars=bars[35:48],
    )
    tick_out_of_sample = IngestionEngineOutput(
        timestamp=bars[47].timestamp,  # > train_end_date (bars[40])
        market_data=[mdata_out_of_sample],
        external_data=[],
    )
    signals = strategy.evaluate(tick_out_of_sample)
    assert len(signals) == 1


def test_trainer_base_classes():
    from nets.training import (
        BasePyTorchTrainer,
        CNNTrainer,
        LinearRegressionTrainer,
        LSTMTrainer,
        RNNTrainer,
        XGBoostTrainer,
    )
    from trading_bot.modeling import BaseONNXModelTrainer

    # Assert explicit BaseONNXModelTrainer inheritance
    assert issubclass(LinearRegressionTrainer, BaseONNXModelTrainer)
    assert issubclass(XGBoostTrainer, BaseONNXModelTrainer)
    assert issubclass(BasePyTorchTrainer, BaseONNXModelTrainer)
    assert issubclass(CNNTrainer, BaseONNXModelTrainer)
    assert issubclass(LSTMTrainer, BaseONNXModelTrainer)
    assert issubclass(RNNTrainer, BaseONNXModelTrainer)


def test_run_hparam_search_date_filtering():
    from nets.training.hparam_search import parse_datetime_param

    dt_str = "2025-11-04T19:30:00+00:00"
    parsed_dt = parse_datetime_param(dt_str)
    assert parsed_dt == datetime(2025, 11, 4, 19, 30, 0, tzinfo=timezone.utc)

    dt_obj = datetime(2025, 5, 30, 19, 30, 0)
    parsed_dt_obj = parse_datetime_param(dt_obj)
    assert parsed_dt_obj == datetime(2025, 5, 30, 19, 30, 0, tzinfo=timezone.utc)


def test_run_parameter_sweep_accepts_loaded_spec(tmp_path):
    from nets.spec import SweepSpec
    from nets.training.sweep_runner import run_parameter_sweep

    spec_path = "specs/train/BTCUSDT/sweep/lstm_num_layers.yaml"
    spec = SweepSpec.from_yaml(spec_path)

    # Verify that passing spec object directly correctly resolves spec without throwing TypeError
    from unittest.mock import MagicMock, patch

    with (
        patch("nets.training.sweep_runner.train_and_register_candidate") as mock_train,
        patch("nets.training.sweep_runner.SessionLocal"),
        patch("nets.training.sweep_runner.ModelRepository"),
        patch("nets.training.sweep_runner.run_model_backtest") as mock_bt,
    ):

        mock_train.return_value = MagicMock(
            model_id="model_123", val_ic=0.1, val_loss=0.5
        )
        mock_bt.return_value = {
            "run_id": "run_123",
            "total_pnl": 100.0,
            "sharpe_ratio": 1.5,
            "max_drawdown": 0.05,
            "win_rate": 0.6,
            "total_trades": 10,
            "final_equity": 1100.0,
        }
        result = run_parameter_sweep(spec, output_dir=None)
        assert result.sweep_name == spec.sweep_name
        assert len(result.trials) == len(spec.sweep_values)


def test_trained_model_reports_its_ic_to_the_registry():
    """R1: the registry used to read ``trainer.last_val_ic``, which no trainer
    sets, so every model's val_ic was None. It now reads best_val_metrics."""
    from nets.training import LinearRegressionTrainer
    from trading_bot.modeling import BaseTrainerConfig, registry_metrics

    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    bars = [
        BarData(
            timestamp=datetime(2024, 1, 1) + timedelta(hours=i),
            open=c,
            high=c * 1.001,
            low=c * 0.999,
            close=c,
            volume=100,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=100,
        )
        for i, c in enumerate(closes)
    ]
    trainer = LinearRegressionTrainer(
        lookback_period=10,
        config=BaseTrainerConfig(
            validation_split=0.2, embargo_pct=0.01, target=TargetSpec.fill_to_fill(1)
        ),
    )
    trainer.train(bars)

    metrics = registry_metrics(trainer.best_val_metrics)

    assert metrics["val_ic_n"] >= 30
    assert np.isfinite(metrics["val_ic"]) and np.isfinite(metrics["val_ic_se"])


def test_registry_val_loss_is_nan_without_a_validation_set():
    """The trainers' fallback ({"loss": 999.0}, or the last training loss)
    is not a validation score."""
    from trading_bot.modeling import registry_metrics

    metrics = registry_metrics({"loss": 999.0})

    assert np.isnan(metrics["val_loss"]) and metrics["val_ic_n"] == 0


def test_sweep_yaml_slippage_reaches_the_fills(tmp_path):
    """Regression (M4): the sweep read `execution_delay_bars` / `slippage_bps`
    while its YAML said `execution_delay_k` / `slippage_pct`, so every sweep ran
    with 5 bp whatever it said. Now the YAML's `venue:` builds the venue:
    a different slippage gives a different fill price and its own run_id."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import yaml
    from nets.spec import SweepSpec
    from nets.training.sweep_runner import run_parameter_sweep
    from quant_core.enums import OrderSide
    from quant_core.models import OrderRequest
    from trading_bot.backtesting.engine import BacktestEngine

    base = yaml.safe_load(
        open("specs/train/BTCUSDT/sweep/lstm_num_layers.yaml", encoding="utf-8")
    )
    base["imports"] = [i for i in base["imports"] if "components/venue" not in i]
    base["sweep_values"] = [1]

    def fill_and_run_id(fraction):
        raw = dict(
            base,
            venue={
                "kind": "simulated",
                "slippage": {"kind": "flat", "fraction": fraction},
                "commission": {"kind": "fraction_of_value", "fraction": 0.0},
                "order": {"entry": {"kind": "market"}, "exit": {"kind": "market"}},
            },
        )
        path = tmp_path / f"sweep_{fraction}.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        seen = {}

        def fake_engine(pipeline, **kwargs):
            # One bar to place a buy, the next bar to fill it, through the venue
            venue = pipeline.execution.handler
            from test_sim_venue import tick  # the venue tests' bar fixture

            venue.on_tick(tick(0, 100.0, 100.0))
            order_id = venue.execute_order(
                OrderRequest(
                    instrument_id="GGAL",
                    side=OrderSide.BUY,
                    quantity=1.0,
                    price=100.0,
                    purpose=OrderPurpose.ENTRY,
                )
            ).order_id
            venue.on_tick(tick(1, 100.0, 100.0))
            seen["price"] = venue.get_order_status(order_id).avg_price

            def run(run_id, **_):
                seen["run_id"] = run_id
                return SimpleNamespace(
                    final_equity=1.0,
                    initial_equity=1.0,
                    total_trades=0,
                    record=SimpleNamespace(fills=[]),
                    sharpe_ratio=0.0,
                    max_drawdown_pct=0.0,
                )

            engine = MagicMock(spec=BacktestEngine)
            engine.run.side_effect = run
            return engine

        model = MagicMock(model_id="model_123", dataset_id="ds_1", onnx_path="x.onnx")
        model.instrument_id, model.interval = "GGAL", "30m"
        with (
            patch("nets.training.sweep_runner.train_and_register_candidate") as train,
            patch("nets.training.sweep_runner.ModelRepository") as repo,
            patch("nets.training.sweep_runner.SessionLocal"),
            patch("nets.training.sweep_runner.CacheSessionLocal"),
            patch("nets.training.sweep_runner.ONNXPredictor"),
            patch("nets.training.sweep_runner.NetsStrategy") as strategy,
            patch("nets.training.sweep_runner.SQLBacktestDataReader"),
            patch("nets.training.sweep_runner.BacktestEngine", side_effect=fake_engine),
        ):
            train.return_value = MagicMock(
                model_id="model_123", val_ic=0.1, val_loss=0.5
            )
            strategy.return_value.name = "nets_lstm"
            # The fill is read from the model's file (F1)
            strategy.return_value.target = TargetSpec.fill_to_fill(1)
            strategy.return_value.interval = "30m"
            repo.return_value.get_model.return_value = model
            run_parameter_sweep(SweepSpec.from_yaml(path), output_dir=None)
        return seen["price"], seen["run_id"]

    low, high = fill_and_run_id(0.001), fill_and_run_id(0.002)
    assert low[0] == pytest.approx(100.1)
    assert high[0] == pytest.approx(100.2)
    assert low[1] != high[1]


def test_xgboost_trainer_builds_with_its_default_config():
    from nets.models import XGBoostConfig
    from nets.training import XGBoostTrainer

    trainer = XGBoostTrainer(lookback_period=10)
    assert isinstance(trainer.config, XGBoostConfig)
    assert trainer.lookback_period == 10


def test_onnx_predictor_fails_loud_on_bad_metadata_and_inference_errors():
    from unittest.mock import MagicMock, patch

    from trading_bot.modeling import ONNXPredictor

    # 1. Missing metadata must fail load (never silently disable lookahead guardrails)
    missing_meta_session = MagicMock()
    missing_meta_session.get_inputs.return_value = []
    missing_meta_session.get_modelmeta.return_value.custom_metadata_map = {}
    with patch("onnxruntime.InferenceSession", return_value=missing_meta_session):
        with pytest.raises(RuntimeError, match="Missing required ONNX model metadata"):
            ONNXPredictor("no_meta.onnx")

    # 2. Corrupted feature_pipeline JSON must fail load (never silently fall back)
    bad_pipe_session = MagicMock()
    bad_pipe_session.get_inputs.return_value = []
    bad_pipe_session.get_modelmeta.return_value.custom_metadata_map = {
        "train_start_date": "2026-01-01T00:00:00+00:00",
        "train_end_date": "2026-02-01T00:00:00+00:00",
        "lookback_period": "10",
        "target": TargetSpec.fill_to_fill(1).model_dump_json(),
        "interval": "1d",
        "val_ratio": "0.2",
        "feature_pipeline": "{not valid json",
    }
    with patch("onnxruntime.InferenceSession", return_value=bad_pipe_session):
        with pytest.raises(RuntimeError):
            ONNXPredictor("bad_pipe.onnx")

    # 3. Runtime error during session.run must propagate (never return 0.0)
    failing_session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "input"
    mock_input.shape = ["batch_size", 1, 10]
    failing_session.get_inputs.return_value = [mock_input]
    failing_session.get_modelmeta.return_value.custom_metadata_map = {
        "train_start_date": "2026-01-01T00:00:00+00:00",
        "train_end_date": "2026-02-01T00:00:00+00:00",
        "lookback_period": "10",
        "target": TargetSpec.fill_to_fill(1).model_dump_json(),
        "interval": "1d",
        "val_ratio": "0.2",
    }
    failing_session.run.side_effect = RuntimeError("shape mismatch")
    with patch("onnxruntime.InferenceSession", return_value=failing_session):
        predictor = ONNXPredictor("failing.onnx")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        predictor.predict(np.ones((10, 1)))


def test_pytorch_trainer_refuses_to_export_untrained_weights(monkeypatch):
    from nets.models import CNNConfig, NNTrainingConfig
    from nets.training import CNNTrainer
    from nets.training.evaluator import ValidationEvaluator

    def _bars(n: int):
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        return [
            BarData(
                timestamp=t0 + timedelta(hours=i),
                open=100.0 + i * 0.1,
                high=101.0 + i * 0.1,
                low=99.0 + i * 0.1,
                close=100.0 + i * 0.1,
                volume=100.0,
                bar_type=BarType.TIME,
                interval="1d",
                ticks_count=1,
                dollar_volume=100.0,
            )
            for i in range(n)
        ]

    # Case 1: horizon > 1 leaves zero training windows despite len(returns) >= lookback + 1
    tiny_trainer = CNNTrainer(
        lookback_period=5,
        model_config=CNNConfig(
            out_channels=[4], kernel_sizes=[3], pool_sizes=[None], dense_units=8
        ),
        training_config=NNTrainingConfig(
            epochs=2, batch_size=4, target=TargetSpec.fill_to_fill(5)
        ),
    )
    assert tiny_trainer.train(_bars(8)) is None

    # Case 2: every epoch produces NaN validation loss -> must not export initial weights
    nan_metrics = {
        "loss": float("nan"),
        "ic": float("nan"),
        "ic_se": float("nan"),
        "ic_n": 0,
        "directional_accuracy": float("nan"),
        "ic_decay": {},
    }
    monkeypatch.setattr(
        ValidationEvaluator, "evaluate", staticmethod(lambda **_: nan_metrics)
    )
    nan_trainer = CNNTrainer(
        lookback_period=5,
        model_config=CNNConfig(
            out_channels=[4], kernel_sizes=[3], pool_sizes=[None], dense_units=8
        ),
        training_config=NNTrainingConfig(
            epochs=3, batch_size=4, validation_split=0.2, early_stopping_patience=2
        ),
    )
    assert nan_trainer.train(_bars(40)) is None
