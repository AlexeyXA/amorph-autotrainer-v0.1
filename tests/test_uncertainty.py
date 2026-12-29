import pytest

from amorph_autotrainer.uncertainty import bernoulli_metric_summary, wilson_interval


def test_wilson_interval_is_defined_and_bounded_for_interior_rate():
    result = wilson_interval(5, 10)
    assert result is not None
    assert result["method"] == "wilson_score"
    assert result["lower"] == pytest.approx(0.2366, abs=0.001)
    assert result["upper"] == pytest.approx(0.7634, abs=0.001)
    assert result["lower"] <= 0.5 <= result["upper"]


def test_wilson_interval_handles_all_successes_and_no_successes():
    all_success = wilson_interval(10, 10)
    no_success = wilson_interval(0, 10)
    assert all_success is not None and no_success is not None
    assert all_success["upper"] == 1.0
    assert no_success["lower"] == 0.0
    assert all_success["lower"] < 1.0
    assert no_success["upper"] > 0.0


def test_zero_denominator_is_unknown_not_zero():
    assert wilson_interval(0, 0) is None
    summary = bernoulli_metric_summary(0, 0)
    assert summary["estimate"] is None
    assert summary["confidence_interval"] is None
    assert summary["support_status"] == "no_denominator"


def test_reporting_support_floor_is_a_warning_not_an_acceptance_claim():
    low = bernoulli_metric_summary(8, 12, reporting_support_floor=30)
    enough = bernoulli_metric_summary(24, 30, reporting_support_floor=30)
    assert low["support_status"] == "below_reporting_support_floor"
    assert enough["support_status"] == "reporting_floor_met_interval_width_still_matters"
    assert enough["confidence_interval"]["width"] > 0.0
    assert "not a power guarantee" in enough["interpretation"]


@pytest.mark.parametrize(
    "successes,trials",
    [(-1, 10), (11, 10), (0, -1), (1.5, 2), (True, 2)],
)
def test_wilson_rejects_invalid_counts(successes, trials):
    with pytest.raises(ValueError):
        wilson_interval(successes, trials)


def test_wilson_rejects_invalid_confidence():
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(1, 2, confidence=1.0)
