"""Broker access (M5). Three interfaces in ``quant_broker.interfaces``:
``AccountReader`` (holdings now), ``LedgerReader`` (history) and ``Venue``
(orders). Each broker lives in its own subpackage (``quant_broker.ibkr``);
nothing outside it knows that broker's API."""
