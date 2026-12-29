import numpy as np
import pytest

from amorph_autotrainer.benchmark_metrics import per_class_classification_metrics


def test_per_class_report_keeps_official_test_labels_without_training_support():
    rows = per_class_classification_metrics(
        y_true=np.asarray([0, 0, 1, 2]),
        y_pred=np.asarray([0, 1, 1, 1]),
        eligible_training_support_by_label={0: 10, 1: 4, 3: 7},
    )
    by_label = {row["label"]: row for row in rows}

    unsupported = by_label["2"]
    assert unsupported["eligible_training_support"] == 0
    assert unsupported["has_training_support"] is False
    assert unsupported["official_test_support"] == 1
    assert unsupported["predicted_support"] == 0
    assert unsupported["precision"] == 0.0
    assert unsupported["recall"] == 0.0
    assert unsupported["f1"] == 0.0

    absent_test_label = by_label["3"]
    assert absent_test_label["eligible_training_support"] == 7
    assert absent_test_label["official_test_support"] == 0
    assert absent_test_label["predicted_support"] == 0

    supported = by_label["1"]
    assert supported["eligible_training_support"] == 4
    assert supported["official_test_support"] == 1
    assert supported["recall"] == 1.0
    assert np.isclose(supported["precision"], 1.0 / 3.0)


def test_per_class_metrics_reject_mismatched_and_empty_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        per_class_classification_metrics(
            y_true=[0, 1],
            y_pred=[0],
            eligible_training_support_by_label={0: 1, 1: 1},
        )
    with pytest.raises(ValueError, match="at least one"):
        per_class_classification_metrics(
            y_true=[],
            y_pred=[],
            eligible_training_support_by_label={},
        )


def test_per_class_metrics_reject_negative_or_non_integer_support():
    with pytest.raises(ValueError, match="non-negative integer"):
        per_class_classification_metrics(
            y_true=[0],
            y_pred=[0],
            eligible_training_support_by_label={0: -1},
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        per_class_classification_metrics(
            y_true=[0],
            y_pred=[0],
            eligible_training_support_by_label={0: 1.5},
        )


def test_uncertainty_aware_per_class_metrics_report_wilson_intervals_and_low_support():
    from amorph_autotrainer.benchmark_metrics import per_class_classification_metrics_with_uncertainty

    rows = per_class_classification_metrics_with_uncertainty(
        y_true=np.asarray(["oos"] * 10 + ["billing"] * 10),
        y_pred=np.asarray(["oos"] * 7 + ["billing"] * 3 + ["billing"] * 10),
        train_split_support_by_label={"oos": 7, "billing": 100, "other": 50},
        reporting_support_floor=30,
    )
    by_label = {row["label"]: row for row in rows}
    assert by_label["oos"]["recall"] == pytest.approx(0.7)
    assert by_label["oos"]["train_split_support"] == 7
    assert "eligible_training_support" not in by_label["oos"]
    assert by_label["oos"]["recall_uncertainty"]["confidence_interval"]["method"] == "wilson_score"
    assert by_label["oos"]["recall_uncertainty"]["support_status"] == "below_reporting_support_floor"
    assert by_label["oos"]["precision_uncertainty"]["trials"] == 7
    assert by_label["other"]["true_support"] == 0
    assert by_label["other"]["recall"] is None
    assert by_label["other"]["recall_uncertainty"]["support_status"] == "no_denominator"


def test_uncertainty_aware_per_class_metrics_validation():
    from amorph_autotrainer.benchmark_metrics import per_class_classification_metrics_with_uncertainty

    with pytest.raises(ValueError, match="equal lengths"):
        per_class_classification_metrics_with_uncertainty(
            y_true=["a"], y_pred=[], train_split_support_by_label={"a": 1}
        )
    with pytest.raises(ValueError, match="reporting_support_floor"):
        per_class_classification_metrics_with_uncertainty(
            y_true=["a"], y_pred=["a"],
            train_split_support_by_label={"a": 1},
            reporting_support_floor=0,
        )
