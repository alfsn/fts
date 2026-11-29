# src/trading_bot/config.py

"""
Handles all configuration management for the application.

This module uses pydantic-settings to load configuration from
environment variables and .env files, providing a single, validated
source of truth for all other modules.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from dotenv import dotenv_values
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from trading_bot.execution.spec import ExecutionSpec


class ComponentConfig(BaseModel):
    """Configuration for a dynamically loaded component."""

    class_path: str = Field(
        ...,
        description="Full module path to the class "
        "(e.g., 'trading_bot.strategy.strategies.dummy_strategy.DummyStrategy')",
    )
    params: Dict[str, Any] = Field(
        default_factory=dict, description="Arguments to pass to the constructor"
    )


class TaskConfig(BaseModel):
    """Configuration for a specific trading or backtesting task."""

    name: str
    loop_driver: Optional[ComponentConfig] = Field(
        None, description="Dynamic event loop timing/scheduling configuration"
    )
    market_provider: Optional[ComponentConfig] = Field(
        None, description="Dynamic market data provider configuration"
    )
    external_providers: List[ComponentConfig] = Field(default_factory=list)
    strategies: List[ComponentConfig]
    sizing_strategy: ComponentConfig
    # Exactly one of the two: a simulated venue built from its spec (M4), or
    # a real venue loaded by class path.
    execution: Optional[ExecutionSpec] = Field(
        None, description="How a simulated run fills (built into a SimVenue)"
    )
    execution_handler: Optional[ComponentConfig] = Field(
        None,
        description="A real venue's handler (e.g., PolymarketHandler)",
    )
    market_ids: List[str]
    extra_models: List[str] = Field(
        default_factory=list, description="Plugin DB models to register"
    )

    @model_validator(mode="after")
    def _one_venue(self) -> "TaskConfig":
        if (self.execution is None) == (self.execution_handler is None):
            raise ValueError(
                "Set exactly one of `execution` (a simulated run) or "
                "`execution_handler` (a real venue)."
            )
        if self.execution_handler and self.execution_handler.class_path.endswith(
            ".SimVenue"
        ):
            raise ValueError(
                "A simulated venue is built from `execution:`, not loaded by class_path."
            )
        return self


from trading_bot.core.loader import PluginLoader

ROOT_DIR = str(Path(__file__).resolve().parents[2])


def get_env_filename() -> str:
    """
    Determines which .env file to load based on the APP_ENV variable.
    """
    # We need to manually check the OS environ first for APP_ENV
    # to decide which .env file to load.
    app_env = os.environ.get("APP_ENV", "dev")
    return f".env.{app_env}"


class Settings(BaseSettings):
    """
    Defines the application's configuration settings.

    This class is environment-aware and will load variables from the
    correct .env file (e.g., .env.dev or .env.prod) based on the
    `APP_ENV` environment variable.
    """

    # --- Environment Configuration ---
    # This setting determines which .env file to load.
    # Set APP_ENV=prod in your production environment.
    APP_ENV: Literal["dev", "prod"] = "dev"

    # --- Core Application Settings ---
    LOG_LEVEL: str = "INFO"

    # --- Database Configuration ---
    # DATABASE_URL is fts's research database (models, datasets, runs, Optuna).
    # Example for dev (SQLite): "sqlite+pysqlite:///./dev.db"
    # Example for prod (PostgreSQL): "postgresql+psycopg2://user:pass@db:5432/trading"
    DATABASE_URL: str = "sqlite+pysqlite:///./dev.db"
    # The shared price cache (bars, corporate actions, FX; D18) is not an fts
    # setting: quant_data.db.cache.cache_url reads $MARKET_CACHE_URL from the
    # environment, so both apps and the reset tool always agree.

    # --- Path Configuration ---
    # Central repository paths, resolved relative to project root
    ROOT_DIR: str = ROOT_DIR
    MODELS_DIR: str = os.path.join(ROOT_DIR, "models")
    RUNS_DIR: str = os.path.join(ROOT_DIR, "runs")

    # Configure the settings model to load from the .env file
    # determined by the `get_env_filename` method.
    model_config = SettingsConfigDict(
        env_file=get_env_filename(),
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra fields not defined in the model
    )

    @model_validator(mode="after")
    def _no_cache_url_in_env_file(self) -> "Settings":
        """The analyser never reads fts's .env file, so a cache URL there
        would split the one shared cache in two (D18)."""
        env_file = self.model_config.get("env_file")
        if env_file and os.path.exists(env_file):
            if "MARKET_CACHE_URL" in dotenv_values(env_file):
                raise ValueError(
                    f"MARKET_CACHE_URL is set in {env_file}, where only fts sees "
                    "it. Export it in the shell instead, so both apps share it."
                )
        return self

    @model_validator(mode="after")
    def _resolve_database_url(self) -> "Settings":
        """Ensure relative SQLite database URLs resolve relative to project ROOT_DIR."""
        for field in ("DATABASE_URL",):
            val = getattr(self, field, None)
            if not val:
                continue
            for prefix in ("sqlite+pysqlite:///", "sqlite:///"):
                if val.startswith(prefix):
                    raw_path = val[len(prefix) :]
                    if not os.path.isabs(raw_path):
                        abs_path = os.path.abspath(os.path.join(ROOT_DIR, raw_path))
                        setattr(self, field, f"{prefix}{abs_path}")
                    break
        return self


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached instance of the Settings object.

    Using lru_cache ensures that the .env file is read and
    settings are validated only once, improving performance.

    :return: A singleton Settings instance.
    """
    return Settings()


# Create a single, globally accessible settings instance.
# Other modules (like database.py or logger.py) can import this
# object directly: `from .config import settings`
settings = get_settings()
