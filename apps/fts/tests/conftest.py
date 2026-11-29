# isort: off
import os
import tempfile
from pathlib import Path

# Before anything imports trading_bot: `trading_bot.core.database` builds its
# cache engine from MARKET_CACHE_URL at import, so the test process must never
# see the real workspace cache, not even between modules (D18).
_SESSION_CACHE_DIR = Path(tempfile.mkdtemp(prefix="fts-test-cache-"))
_ORIGINAL_CACHE_URL = os.environ.get("MARKET_CACHE_URL")
os.environ["MARKET_CACHE_URL"] = (
    f"sqlite+pysqlite:///{_SESSION_CACHE_DIR / 'market_cache.db'}"
)

import pytest  # noqa: E402
from quant_data.db import create_db_engine, init_cache  # noqa: E402
from trading_bot.config import settings  # noqa: E402
from trading_bot.core import database  # noqa: E402

# isort: on


@pytest.fixture(scope="session", autouse=True)
def no_real_market_cache():
    """Fail loudly if trading_bot was imported before this conftest and holds
    an engine on the real cache."""
    url = database.cache_engine.url.database or ""
    if not Path(url).is_relative_to(_SESSION_CACHE_DIR):
        pytest.exit(
            f"The fts tests' cache engine points at {url}, not a temp file: "
            "trading_bot.core.database was imported before tests/conftest.py.",
            returncode=1,
        )
    init_cache(database.cache_engine)
    yield
    if _ORIGINAL_CACHE_URL is None:
        os.environ.pop("MARKET_CACHE_URL", None)
    else:
        os.environ["MARKET_CACHE_URL"] = _ORIGINAL_CACHE_URL


@pytest.fixture(scope="module", autouse=True)
def isolated_market_cache(no_real_market_cache, tmp_path_factory):
    """A fresh, empty price cache for each test module; between modules the
    cache falls back to the session's temp file, never the real one."""
    url = f"sqlite+pysqlite:///{tmp_path_factory.mktemp('cache') / 'market_cache.db'}"
    os.environ["MARKET_CACHE_URL"] = url
    engine = create_db_engine(url)
    init_cache(engine)
    database.CacheSessionLocal.configure(bind=engine)
    yield url
    os.environ["MARKET_CACHE_URL"] = str(database.cache_engine.url)
    database.CacheSessionLocal.configure(bind=database.cache_engine)


@pytest.fixture(scope="module", autouse=True)
def isolated_models_dir(tmp_path_factory):
    """Trained ONNX files go to a temp folder, never the real models/."""
    original = settings.MODELS_DIR
    settings.MODELS_DIR = str(tmp_path_factory.mktemp("models"))
    yield settings.MODELS_DIR
    settings.MODELS_DIR = original
