"""The trainer registry: model type name → (trainer class, config class).

A model family registers its trainers with ``@register_trainer(name, config=...)``
and declares the module that holds them as an entry point in its plugin's
``pyproject.toml``::

    [project.entry-points."fts.trainers"]
    nets = "nets.training"

The registry imports every module in that group the first time a name is
missing, so trading_bot never names a plugin.
"""

from importlib.metadata import entry_points
from typing import Callable, Dict, List, Tuple, Type

from .config import BaseTrainerConfig

ENTRY_POINT_GROUP = "fts.trainers"

_TRAINERS: Dict[str, Tuple[Type, Type[BaseTrainerConfig]]] = {}
_plugins_loaded = False


def _qualname(cls: Type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def register_trainer(
    name: str, config: Type[BaseTrainerConfig]
) -> Callable[[Type], Type]:
    """Class decorator: registers the trainer under ``name`` with its config class."""

    def decorator(trainer_cls: Type) -> Type:
        current = _TRAINERS.get(name)
        # The same class re-registering (a module reload) replaces the entry.
        if current is not None and _qualname(current[0]) != _qualname(trainer_cls):
            raise ValueError(
                f"Model type '{name}' is already registered by "
                f"{_qualname(current[0])}."
            )
        _TRAINERS[name] = (trainer_cls, config)
        return trainer_cls

    return decorator


def _load_plugins() -> None:
    global _plugins_loaded
    if _plugins_loaded:
        return
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            ep.load()
        except Exception as e:
            raise ImportError(
                f"Trainer plugin '{ep.name}' ({ep.value}) failed to load: {e}"
            ) from e
    # Set only after every plugin loaded, so a failed import is retried (and
    # its real error shown) on the next lookup.
    _plugins_loaded = True


def trainer_types() -> List[str]:
    """The registered model type names, plugins included."""
    _load_plugins()
    return sorted(_TRAINERS)


def get_trainer_and_config(model_type: str) -> Tuple[Type, Type[BaseTrainerConfig]]:
    """Retrieves the Trainer class and Config model class for a given model type."""
    if model_type not in _TRAINERS:
        _load_plugins()
    if model_type not in _TRAINERS:
        raise ValueError(
            f"Model type '{model_type}' is not registered. "
            f"Available types: {trainer_types()}"
        )
    return _TRAINERS[model_type]
