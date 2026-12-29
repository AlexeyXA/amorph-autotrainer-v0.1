from __future__ import annotations

from statistics import NormalDist
from typing import Any


def wilson_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> dict[str, float] | None:
    """Wilson score interval for one binomial proportion.

    Returns None when the denominator is zero. This is preferable to treating
    an undefined precision/recall as a measured zero.
    """
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise ValueError("successes must be an integer")
    if isinstance(trials, bool) or not isinstance(trials, int):
        raise ValueError("trials must be an integer")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if trials == 0:
        return None

    alpha = 1.0 - confidence
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z2 = z * z
    p = successes / trials
    denominator = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denominator
    half_width = (
        z
        * ((p * (1.0 - p) / trials) + (z2 / (4.0 * trials * trials))) ** 0.5
        / denominator
    )
    raw_lower = center - half_width
    raw_upper = center + half_width
    # Floating-point round-off can leave a theoretical boundary at a tiny
    # positive value (for example 2.8e-17 for 0/n). Clamp numerical noise.
    lower = 0.0 if raw_lower < 1e-12 else max(0.0, raw_lower)
    upper = 1.0 if raw_upper > 1.0 - 1e-12 else min(1.0, raw_upper)
    return {
        "lower": float(lower),
        "upper": float(upper),
        "width": float(upper - lower),
        "confidence": float(confidence),
        "method": "wilson_score",
    }


def bernoulli_metric_summary(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
    reporting_support_floor: int = 30,
) -> dict[str, Any]:
    """Report a binomial estimate, interval and an explicit support warning.

    The reporting_support_floor is a screening convention only. Meeting it does
    not establish adequate statistical power; the interval width still matters.
    It is intentionally not an acceptance threshold.
    """
    if isinstance(reporting_support_floor, bool) or not isinstance(reporting_support_floor, int):
        raise ValueError("reporting_support_floor must be an integer")
    if reporting_support_floor < 1:
        raise ValueError("reporting_support_floor must be >= 1")
    interval = wilson_interval(successes, trials, confidence=confidence)
    rate = (successes / trials) if trials > 0 else None
    if trials == 0:
        status = "no_denominator"
    elif trials < reporting_support_floor:
        status = "below_reporting_support_floor"
    else:
        status = "reporting_floor_met_interval_width_still_matters"
    return {
        "successes": int(successes),
        "trials": int(trials),
        "estimate": None if rate is None else float(rate),
        "confidence_interval": interval,
        "reporting_support_floor": int(reporting_support_floor),
        "support_status": status,
        "interpretation": (
            "The support floor is a descriptive screening convention, not a power guarantee "
            "or a model-acceptance threshold. Inspect the interval width."
        ),
    }
