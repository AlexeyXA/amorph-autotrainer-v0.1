import numpy as np
import pytest

from scripts.confirmatory_clinc_oos import (
    CONFIRMATORY_IN_SCOPE_ROWS,
    CONFIRMATORY_OOS_ROWS,
    CONFIRMATORY_SEED,
    EXPECTED_IN_SCOPE_TRAIN_ROWS,
    EXPECTED_OOS_TRAIN_ROWS,
    MIN_OOS_SUPPORT_FOR_D,
    binary_oos_metrics,
    confidence_coverage_curve,
    evaluate_confirmatory_verdict,
    extract_label_support_by_split,
    extract_oos_support_by_split,
    make_frozen_split,
    projected_precision_at_prevalence,
)


def make_synthetic_training_rows():
    in_scope = [
        {"text": f"intent-{label:03d} unique sample {index:03d}", "label": f"intent_{label:03d}"}
        for label in range(150)
        for index in range(100)
    ]
    oos = [
        {"text": f"oos unique sample {index:03d}", "label": "oos"}
        for index in range(100)
    ]
    return in_scope, oos


def test_frozen_split_is_exact_400_rows_with_20_percent_oos_and_no_leakage():
    in_scope, oos = make_synthetic_training_rows()
    fit, confirmatory, metadata = make_frozen_split(in_scope, oos)

    assert len(in_scope) == EXPECTED_IN_SCOPE_TRAIN_ROWS
    assert len(oos) == EXPECTED_OOS_TRAIN_ROWS
    assert len(confirmatory) == CONFIRMATORY_OOS_ROWS + CONFIRMATORY_IN_SCOPE_ROWS
    assert metadata["confirmatory_oos_rows"] == 80
    assert metadata["confirmatory_in_scope_rows"] == 320
    assert metadata["confirmatory_oos_fraction"] == pytest.approx(0.20)
    assert metadata["fit_oos_rows"] == 20
    assert metadata["fit_rows"] == 14700
    assert metadata["fit_confirmatory_exact_text_overlap"] == 0
    assert metadata["seed"] == CONFIRMATORY_SEED
    assert metadata["oos_support_sufficient_for_D"] is True
    assert metadata["in_scope_class_support_min"] == 2
    assert metadata["in_scope_class_support_max"] == 3
    assert len({row["text"] for row in fit}) == len(fit)
    assert len({row["text"] for row in confirmatory}) == len(confirmatory)


def test_binary_oos_metrics_include_false_positive_burden_and_intervals():
    y_true = np.asarray(["oos", "oos", "billing", "billing"])
    y_pred = np.asarray(["oos", "billing", "oos", "billing"])
    result = binary_oos_metrics(y_true, y_pred)

    assert result["oos_recall"] == pytest.approx(0.5)
    assert result["oos_precision"] == pytest.approx(0.5)
    assert result["in_scope_false_positive_rate"] == pytest.approx(0.5)
    assert result["false_oos_rejections_per_1000_in_scope"] == pytest.approx(500.0)
    assert result["confusion_counts"] == {
        "tp_oos": 1, "fn_oos": 1, "fp_oos": 1, "tn_in_scope": 1,
    }
    assert result["oos_recall_uncertainty"]["confidence_interval"]["method"] == "wilson_score"
    assert result["in_scope_false_positive_rate_uncertainty"]["trials"] == 2


def test_projected_precision_is_prevalence_standardized_not_observed():
    assert projected_precision_at_prevalence(0.5, 0.1, 0.2) == pytest.approx(0.1 / 0.18)
    assert projected_precision_at_prevalence(None, 0.1, 0.2) is None
    with pytest.raises(ValueError, match="prevalence"):
        projected_precision_at_prevalence(0.5, 0.1, 1.0)


def test_fixed_confidence_coverage_curve_reports_abstention_without_selecting_threshold():
    y_true = np.asarray(["oos", "oos", "billing", "billing"])
    y_pred = np.asarray(["oos", "billing", "oos", "billing"])
    probabilities = np.asarray([
        [0.90, 0.10],
        [0.55, 0.45],
        [0.65, 0.35],
        [0.40, 0.60],
    ])
    classes = np.asarray(["oos", "billing"])
    curve = confidence_coverage_curve(
        y_true, y_pred, probabilities, classes=classes
    )

    assert [row["confidence_threshold"] for row in curve] == [
        0.50, 0.60, 0.70, 0.80, 0.90, 0.95
    ]
    assert curve[0]["coverage"] == pytest.approx(1.0)
    assert curve[-1]["coverage"] == pytest.approx(0.0)
    assert curve[0]["abstention_rate"] == pytest.approx(0.0)
    assert all("report-only" in row["interpretation"].lower() for row in curve)


def test_confirmatory_verdict_fails_internal_business_rejection_even_if_gate_underpowered():
    result = evaluate_confirmatory_verdict(
        training_result={
            "business_requirements_passed": False,
            "acceptance_gate_sufficient": False,
            "selected_strategy": "tfidf",
        },
        model_metrics={
            "tfidf": {"primary_confirmatory_sample": {"primary_point_estimate_pass": False}},
            "e5": {"primary_confirmatory_sample": {"primary_point_estimate_pass": True}},
        },
        oos_support=80,
    )
    assert result["verdict"] == "FAIL"
    assert result["internal_business_requirements_passed"] is False
    assert result["confirmatory_primary_pass"] is False
    assert result["confirmatory_primary_assessment_status"] == "FAIL"
    assert result["failure_reasons"] == [
        "internal_validation_or_acceptance_gate_requirement_failure",
        "selected_strategy_confirmatory_primary_floor_failure",
    ]


def test_confirmatory_verdict_is_inconclusive_for_unknown_internal_gate():
    result = evaluate_confirmatory_verdict(
        training_result={
            "business_requirements_passed": None,
            "acceptance_gate_sufficient": False,
            "selected_strategy": "tfidf",
        },
        model_metrics={
            "tfidf": {"primary_confirmatory_sample": {"primary_point_estimate_pass": True}},
            "e5": {"primary_confirmatory_sample": {"primary_point_estimate_pass": True}},
        },
        oos_support=80,
    )
    assert result["verdict"] == "INCONCLUSIVE"


def test_confirmatory_verdict_fails_e5_below_frozen_recall_margin():
    result = evaluate_confirmatory_verdict(
        training_result={
            "business_requirements_passed": True,
            "acceptance_gate_sufficient": True,
            "selected_strategy": "e5",
        },
        model_metrics={
            "tfidf": {"primary_confirmatory_sample": {"primary_point_estimate_pass": True, "oos_recall": 0.70}},
            "e5": {"primary_confirmatory_sample": {"primary_point_estimate_pass": True, "oos_recall": 0.64}},
        },
        oos_support=80,
    )
    assert result["verdict"] == "FAIL"
    assert result["secondary_recall_noninferiority"]["passed"] is False


def test_confirmatory_verdict_passes_predeclared_baseline_fallback():
    result = evaluate_confirmatory_verdict(
        training_result={
            "business_requirements_passed": True,
            "acceptance_gate_sufficient": True,
            "selected_strategy": "tfidf",
        },
        model_metrics={
            "tfidf": {"primary_confirmatory_sample": {"primary_point_estimate_pass": True, "oos_recall": 0.60}},
            "e5": {"primary_confirmatory_sample": {"primary_point_estimate_pass": False, "oos_recall": 0.10}},
        },
        oos_support=MIN_OOS_SUPPORT_FOR_D,
    )
    assert result["verdict"] == "PASS"
    assert result["selected_strategy"] == "tfidf"




def test_confirmatory_primary_failure_is_fail_even_when_internal_gate_is_unknown():
    result = evaluate_confirmatory_verdict(
        training_result={
            "business_requirements_passed": None,
            "acceptance_gate_sufficient": False,
            "selected_strategy": "tfidf",
        },
        model_metrics={
            "tfidf": {
                "primary_confirmatory_sample": {
                    "primary_point_estimate_pass": False,
                    "oos_recall": 0.0,
                    "oos_precision": None,
                }
            },
            "e5": {"primary_confirmatory_sample": {"primary_point_estimate_pass": False}},
        },
        oos_support=80,
    )
    assert result["verdict"] == "FAIL"
    assert result["confirmatory_primary_pass"] is False
    assert result["confirmatory_support_sufficient"] is True
    assert result["failure_reasons"] == [
        "selected_strategy_confirmatory_primary_floor_failure"
    ]


def test_extract_label_support_by_split_uses_actual_train_partition_not_fit_pool():
    report = {
        "label_rows_by_split": {
            "train": {"oos": 7, "billing": 100},
            "validation": {"oos": 3, "billing": 30},
            "acceptance_gate": {"oos": 7, "billing": 40},
            "test": {"oos": 3, "billing": 25},
        }
    }
    assert extract_label_support_by_split(report, "train") == {
        "oos": 7,
        "billing": 100,
    }
    assert extract_label_support_by_split(report, "fit_pool") == {}



def test_extract_oos_support_by_split_reads_split_indexed_data_report():
    report = {
        "label_rows_by_split": {
            "train": {"oos": 7, "billing": 100},
            "validation": {"oos": 3, "billing": 30},
            "acceptance_gate": {"oos": 7, "billing": 40},
            "test": {"oos": 3, "billing": 25},
        }
    }
    assert extract_oos_support_by_split(report) == {
        "train": 7,
        "validation": 3,
        "acceptance_gate": 7,
        "test": 3,
    }


def test_extract_oos_support_by_split_fails_soft_for_missing_or_malformed_report():
    assert extract_oos_support_by_split({}) == {}
    assert extract_oos_support_by_split({"label_rows_by_split": None}) == {}
    assert extract_oos_support_by_split({"label_rows_by_split": ["bad"]}) == {}
