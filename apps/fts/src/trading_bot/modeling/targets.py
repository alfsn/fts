"""Does the model's target match the venue's fill? (T1-D10)

The P&L of a backtest is always the venue's fill to fill; the target only
decides what the model learnt. When the target's entry is not the venue's
fill (or its exit another field), a good IC can trade badly. Every run checks
this before it starts and refuses a mismatch unless its spec marks it
deliberate (``allow_target_mismatch: true``); the result goes on the run card.
"""

from typing import Any, Dict, Iterable, Optional

from quant_core.price_points import PricePoint, TargetSpec


class TargetMismatchError(ValueError):
    """The model's target does not start at the venue's fill."""


def check_target_fill(
    target: TargetSpec, fill: PricePoint, allow: bool = False
) -> Dict[str, Any]:
    """``{target, fill, matches, allowed}`` for the run card. Matches when the
    target enters at the fill and exits at the same field. Raises
    ``TargetMismatchError`` on a mismatch unless ``allow``."""
    matches = target.entry == fill and target.exit.field == fill.field
    if not matches and not allow:
        raise TargetMismatchError(
            f"The model's target {target.label} does not match the venue's fill "
            f"{fill.label}: the model learnt a move its trades can't capture. "
            "Retrain on a target that enters at the fill, use a venue that fills "
            "at the target's entry, or set `allow_target_mismatch: true` for a "
            "deliberate venue test."
        )
    return {
        "target": target.label,
        "fill": fill.label,
        "matches": matches,
        "allowed": allow,
    }


def check_run_targets(
    strategies: Iterable[Any], fill: Optional[PricePoint], allow: bool = False
) -> Optional[Dict[str, Any]]:
    """``check_target_fill`` for the run's model. None when there is nothing
    to compare: a plugin venue (``fill`` None; fts doesn't know its fill rule)
    or no strategy with a model. Two models with different targets in one run
    are refused: the card holds one check."""
    if fill is None:
        return None
    targets = {
        s.target
        for s in strategies
        if isinstance(getattr(s, "target", None), TargetSpec)
    }
    if not targets:
        return None
    if len(targets) > 1:
        labels = sorted(t.label for t in targets)
        raise TargetMismatchError(f"The run's models have different targets: {labels}.")
    return check_target_fill(targets.pop(), fill, allow)
