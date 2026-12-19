"""
Abstract Base Classes for the Strategy Engine (Module 2).

This file defines the core interface for any trading strategy.
A strategy's role is to receive data and produce signals.
"""

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from quant_core.price_points import TargetSpec

from ..core.schemas import IngestionEngineOutput, TradeSignal


class BaseStrategy(ABC):
    """
    Abstract base class for a trading strategy.

    Defines the core interface for the Strategy Engine. A strategy's
    role is to receive comprehensive data from the Ingestion Engine
    and produce one or more trade signals.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        A unique name for the strategy (e.g., 'kelly_momentum_v1').
        This is used for logging and populating the
        TradeSignal.strategy_name field.

        :return: The strategy's name as a string.
        """
        pass

    @property
    def target(self) -> Optional[TargetSpec]:
        """What the strategy's model predicts (T1); its entry is the run's
        fill (F1). None for a strategy without a model."""
        return None

    @property
    def interval(self) -> Optional[str]:
        """The bar size the strategy's model was trained on (F1); with
        ``target`` it decides the run's fill. None without a model."""
        return None

    @abstractmethod
    def evaluate(self, data: IngestionEngineOutput) -> Sequence[TradeSignal]:
        """
        The core logic method. This method is called by the Strategy
        Engine on each 'tick' (e.g., new data packet, or time
        interval) with the latest available data.

        The strategy should analyze the market and external data to generate
        a sequence of trading signals.

        :param data: The IngestionEngineOutput object containing all
                     the latest market and external data.
        :return: A sequence of TradeSignal objects. Can be an empty sequence
                 if the strategy decides to do nothing.
        """
        pass
