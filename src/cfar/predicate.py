"""The one strict threshold operator.

cfar calibrates ``P(score > gamma | H0)`` — the false-alarm budget counts
STRICT exceedance. Every runtime, decision, validation, paired-comparison,
and reference-PFA path in the package compares through :func:`exceeds` and
nothing else. The first production integration hand-rolled ``score >=
threshold`` at one call site; on score atoms (which LLM probability
channels produce) that is a budget violation validation cannot see,
because validation counts with the strict operator. This module exists so
that mistake cannot happen again: the comparison lives in exactly one
place.

Migration note: production metrics collected with ``>=`` are not
comparable with cfar's strict-``>`` counts — recompute historical rates
with :func:`exceeds` before putting them side by side.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["exceeds"]


def exceeds(score: Any, threshold: Any) -> Any:
    """Strict exceedance under cfar's calibrated contract.

    Returns ``score > threshold`` — nothing else. ``score == threshold``
    is NOT an exceedance: the budget was calibrated for strict
    exceedance, so an "or equal" comparison fires on score atoms the
    budget never accounted for. Works on scalars (returns ``bool``) and
    on arrays (broadcasts, returns a boolean array); callers validate
    their own inputs — this function is the pure operator.

    Args:
        score: a scalar or array of scores in ``[0, 1]``.
        threshold: the calibrated cutoff (scalar, or array to broadcast).

    Returns:
        The strict comparison result.
    """
    if isinstance(score, np.ndarray) or isinstance(threshold, np.ndarray):
        return np.asarray(score) > np.asarray(threshold)
    return score > threshold
