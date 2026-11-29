import argparse
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Optional, Union

import optuna
import yaml
from nets.models import NNTrainingConfig
from quant_core.price_points import TargetSpec
from quant_data.db import MarketDataRepository
from trading_bot.config import settings
from trading_bot.core.bars import load_research_bars
from trading_bot.core.database import create_db_session, init_db
from trading_bot.core.dataset import calculate_dataset_hash
from trading_bot.core.repository import ModelRepository

logger = logging.getLogger(__name__)

from trading_bot.core.transforms import BaseTransform
from trading_bot.modeling import get_trainer_and_config, registry_metrics
from trading_bot.utils.model_id import generate_model_id


def parse_datetime_param(val: Optional[Union[str, datetime]]) -> Optional[datetime]:
    if val is None:
        return None
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val
    if isinstance(val, str):
        dt = datetime.fromisoformat(val)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt
    return None


def parse_search_space(trial: optuna.Trial, space_config: dict) -> dict:
    params = {}
    for param_name, cfg in space_config.items():
        cfg_type = cfg["type"]
        if cfg_type == "float":
            params[param_name] = trial.suggest_float(
                param_name,
                float(cfg["low"]),
                float(cfg["high"]),
                log=cfg.get("log", False),
            )
        elif cfg_type == "int":
            params[param_name] = trial.suggest_int(
                param_name, int(cfg["low"]), int(cfg["high"])
            )
        elif cfg_type == "categorical":
            params[param_name] = trial.suggest_categorical(param_name, cfg["choices"])
    return params


def run_hparam_search(
    config_path: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
):
    from nets.spec import HParamStudySpec
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    if isinstance(config_path, HParamStudySpec):
        spec = config_path
    else:
        spec = HParamStudySpec.from_yaml(config_path)

    from trading_bot.core.database import (
        CacheSessionLocal,
        SessionLocal,
        init_db,
        init_market_cache,
    )

    # Initialize DB (creates model_registry table if not exists)
    init_db(extra_models=["trading_bot.core.models"])
    init_market_cache()

    # Load data ONCE with short-lived session to prevent session leak
    instrument_id = spec.market.instrument_id
    interval = spec.market.interval
    start_dt = parse_datetime_param(start_date) or spec.dates.start_date
    end_dt = parse_datetime_param(end_date) or spec.dates.end_date

    with CacheSessionLocal() as cache_db:
        research = load_research_bars(
            MarketDataRepository(cache_db), instrument_id, interval, start_dt, end_dt
        )
    bar_schemas = research.bars
    if not bar_schemas:
        raise ValueError(
            f"No bar data found in the price cache for market {instrument_id}"
        )

    dataset_full_hash = calculate_dataset_hash(bar_schemas)
    with SessionLocal() as db:
        model_repo = ModelRepository(db)
        dataset_obj = model_repo.get_or_create_dataset(
            instrument_id=instrument_id,
            interval=interval,
            start_time=bar_schemas[0].timestamp,
            end_time=bar_schemas[-1].timestamp,
            hash_val=dataset_full_hash,
        )
        db.commit()
        dataset_id = dataset_obj.dataset_id

    model_type = spec.study.model_type
    trainer_cls, config_cls = get_trainer_and_config(model_type)

    # The spec's feature pipeline (None → the trainer's default LogReturnTransform).
    pipeline_spec = spec.features.feature_pipeline

    def objective(trial: optuna.Trial) -> float:
        trial_params = parse_search_space(trial, spec.search_space)
        run_id = f"trial_{trial.number}_{uuid.uuid4().hex[:8]}"

        # Separate NNTrainingConfig vs architecture config_cls
        train_params = {
            k: v for k, v in trial_params.items() if k in NNTrainingConfig.model_fields
        }
        train_params["tensorboard_log_dir"] = os.path.join(
            settings.RUNS_DIR, "optuna", spec.study.study_name, run_id
        )
        train_params["feature_cols"] = spec.features.feature_cols
        train_params["target"] = spec.target
        train_params["validation_split"] = 0.2
        training_config = NNTrainingConfig(**train_params)

        model_params = {
            k: v for k, v in trial_params.items() if k in config_cls.model_fields
        }

        import inspect

        sig = inspect.signature(trainer_cls.__init__)
        if "model_config" not in sig.parameters:
            # A one-config trainer (sklearn, XGBoost) reads its features from it,
            # as in the orchestrator; the torch trainers read training_config.
            model_params["feature_cols"] = spec.features.feature_cols
            model_params["lookback_period"] = spec.features.lookback_period
            model_params["target"] = spec.target
        model_config = config_cls(**model_params)
        trainer_kwargs = {}
        if pipeline_spec and "transform" in sig.parameters:
            trainer_kwargs["transform"] = BaseTransform.from_dict(pipeline_spec)
        if "model_config" in sig.parameters:
            trainer = trainer_cls(
                lookback_period=spec.features.lookback_period,
                model_config=model_config,
                training_config=training_config,
                **trainer_kwargs,
            )
        else:
            trainer = trainer_cls(
                lookback_period=spec.features.lookback_period,
                config=model_config,
                **trainer_kwargs,
            )

        # Train model
        onnx_bytes = trainer.train(bar_schemas, actions=research.actions)
        if not onnx_bytes:
            raise optuna.TrialPruned("Training failed or returned empty bytes.")

        # Save ONNX artifact to trials subdirectory
        registry_dir = os.path.join(settings.MODELS_DIR, "registry", "trials")
        os.makedirs(registry_dir, exist_ok=True)
        model_id = generate_model_id(onnx_bytes)
        print(f"\n---> [TRIAL {trial.number}] Generated Model ID: {model_id}\n")
        onnx_filename = os.path.join(registry_dir, f"{model_id}.onnx")
        with open(onnx_filename, "wb") as f:
            f.write(onnx_bytes)

        # Retrieve validation metrics
        val_loss = getattr(trainer, "best_val_loss", 999.0)
        metrics = registry_metrics(getattr(trainer, "best_val_metrics", None))

        # Log details to SQLite Model Registry inside a context-managed session per trial
        with create_db_session(settings.DATABASE_URL) as trial_db:
            model_repo = ModelRepository(trial_db)
            try:
                model_repo.register_model(
                    model_id=model_id,
                    model_type=model_type,
                    instrument_id=instrument_id,
                    interval=interval,
                    target=training_config.target,
                    onnx_path=onnx_filename,
                    hyperparameters={
                        **trial_params,
                        "feature_cols": spec.features.feature_cols,
                        "lookback_period": spec.features.lookback_period,
                        "feature_pipeline": trainer.transform.to_dict(),
                    },
                    metrics=metrics,
                    run_id=run_id,
                    status="candidate",
                    dataset_id=dataset_id,
                )
                trial_db.commit()  # Decoupled commit managed at caller level
            except Exception as e:
                trial_db.rollback()  # Decoupled rollback managed at caller level
                logger.error(f"Failed to register model in database: {e}")
                raise e

        return val_loss

    # Dynamic Optuna storage path mapping
    optuna_storage = settings.DATABASE_URL.replace("sqlite+pysqlite://", "sqlite://")

    study = optuna.create_study(
        study_name=spec.study.study_name,
        direction=spec.study.direction,
        storage=optuna_storage,  # Coherent settings database
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=spec.study.n_trials)
    print(f"Best trial: {study.best_trial.number} with loss {study.best_value}")


def get_scored_models(
    db_session,
    model_type: str = None,
    instrument_id: str = None,
    interval: str = None,
    target: Optional[TargetSpec] = None,
    weight_ic: float = 0.4,
    weight_da: float = 0.4,
    weight_val_loss: float = 0.2,
) -> "pd.DataFrame":
    """
    Registered models matching the signature, ranked by a composite score
    (higher is better) of min-max scaled IC, hit rate and validation loss.

    A model is scored only when its ``val_loss`` and ``val_ic`` are defined.
    Its hit rate counts when defined; when not, the score uses the other two
    with their weights rescaled. Unscored models are listed after the ranked
    ones with ``composite_score`` NaN and an ``unscored_reason``.

    Models with different targets are never ranked together (T1): an IC on
    close to close and one on fill to fill are not comparable. Pass ``target``
    when the registry holds more than one.
    """
    import json

    import numpy as np
    import pandas as pd
    from trading_bot.core.models import ModelRegistryLog

    query = db_session.query(ModelRegistryLog)
    if model_type:
        query = query.filter(ModelRegistryLog.model_type == model_type)
    if instrument_id:
        query = query.filter(ModelRegistryLog.instrument_id == instrument_id)
    if interval:
        query = query.filter(ModelRegistryLog.interval == interval)
    if target is not None:
        query = query.filter(ModelRegistryLog.target == target.label)

    df_models = pd.read_sql(query.statement, db_session.bind)
    if df_models.empty:
        return df_models
    targets = sorted(df_models["target"].unique())
    if len(targets) > 1:
        raise ValueError(
            f"The matching models have different targets {targets}; their scores "
            "are not comparable. Pass `target` to rank one of them."
        )

    def stored(metrics_raw) -> dict:
        if isinstance(metrics_raw, str):
            return json.loads(metrics_raw)
        return metrics_raw or {}

    metrics = df_models["metrics"].apply(stored)

    def metric(key):
        # null in the registry is an undefined score: NaN, never a default.
        return metrics.apply(lambda m: m.get(key)).astype(float)

    df_models["val_loss"] = metric("val_loss")
    df_models["ic"] = metric("val_ic")
    df_models["directional_accuracy"] = metric("val_hit_rate")
    df_models["unscored_reason"] = metrics.apply(_unscored_reason)

    scored = df_models["unscored_reason"].isna()
    if not scored.all():
        logger.info(
            f"{scored.sum()} models ranked, {(~scored).sum()} unscored "
            "(see unscored_reason)."
        )

    def scaled(col: str) -> "pd.Series":
        """Min-max over the scored models; 0.5 when they all tie."""
        values = df_models.loc[scored, col]
        lo, hi = values.min(), values.max()
        if not hi > lo:
            return pd.Series(np.where(values.notna(), 0.5, np.nan), index=values.index)
        return (values - lo) / (hi - lo)

    norm_ic = scaled("ic")
    norm_da = scaled("directional_accuracy")
    norm_vl = scaled("val_loss")
    weighted_da = (weight_da * norm_da).fillna(0.0)
    da_weight = np.where(norm_da.notna(), weight_da, 0.0)
    df_models["composite_score"] = (
        weight_ic * norm_ic + weighted_da + weight_val_loss * (1.0 - norm_vl)
    ) / (weight_ic + weight_val_loss + da_weight)

    return df_models.sort_values(
        by="composite_score", ascending=False, na_position="last"
    )


def _unscored_reason(metrics: dict):
    """Why a registry row can't be ranked, or None when it can."""
    if not metrics.get("val_ic_n"):
        return "no validation set"
    n, min_obs = metrics["val_ic_n"], metrics.get("val_min_obs")
    if min_obs is not None and n < min_obs:
        return f"{n} validation pairs, needs {min_obs}"
    if metrics.get("val_loss") is None:
        return "no validation loss"
    if metrics.get("val_ic") is None:
        return "IC undefined (constant predictions or targets)"
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        "--config",
        dest="spec",
        type=str,
        default="specs/train/BTCUSDT/lstm_hparam_search.yaml",
    )
    args = parser.parse_args()
    run_hparam_search(args.spec)
