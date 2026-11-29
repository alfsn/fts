"""Trade-level statistics. A fill on its own is neither a win nor a loss: only
closed round trips have realised PnL."""

from collections import deque
from typing import Iterable, List, Sequence

# (signed quantity: buy > 0, sell < 0; price) or the same plus the fill's fee
# (commission, >= 0, in the price currency).
Fill = Sequence[float]


def round_trip_pnls(fills: Iterable[Fill]) -> List[float]:
    """FIFO-matched realised PnL, one entry per closing fill (long and short).

    Net of fees: each fill's fee is spread over its quantity, so a closed lot
    pays its share of the opening fee and the closing fill pays its share of
    its own. A fill that opens a new position with what is left keeps the rest
    of its fee on that lot."""
    open_lots: deque = deque()  # [signed qty, price, fee per unit]
    pnls = []
    for fill in fills:
        qty, price = fill[0], fill[1]
        fee = fill[2] if len(fill) > 2 else 0.0
        fee_per_unit = fee / abs(qty) if qty else 0.0
        realised = 0.0
        closed_any = False
        while qty and open_lots and (open_lots[0][0] > 0) != (qty > 0):
            lot = open_lots[0]
            matched = min(abs(qty), abs(lot[0]))
            direction = 1.0 if lot[0] > 0 else -1.0
            realised += direction * matched * (price - lot[1])
            realised -= matched * (lot[2] + fee_per_unit)
            lot[0] -= direction * matched
            qty += direction * matched
            closed_any = True
            if abs(lot[0]) < 1e-12:
                open_lots.popleft()
        if abs(qty) > 1e-12:
            open_lots.append([qty, price, fee_per_unit])
        if closed_any:
            pnls.append(realised)
    return pnls


def compute_win_rate(pnls: List[float]) -> float:
    if not pnls:
        return float("nan")
    return sum(p > 0 for p in pnls) / len(pnls)
