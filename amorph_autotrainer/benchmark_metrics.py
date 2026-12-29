from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Hashable

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from .uncertainty import bernoulli_metric_summary


def per_class_classification_metrics(
    *,
    y_true: Sequence[Hashable] | np.ndarray,
    y_pred: Sequence[Hashable] | np.ndarray,
    eligible_training_support_by_label: Mapping[Hashable, int],
) -> list[dict[str, Any]]:
    """Return report-only per-class metrics with explicit training/test support.

    The label universe includes eligible training labels, official-test labels,
    and predicted labels. Thus unsupported official-test labels are kept in the
    report with eligible_training_support=0 rather than silently omitted.

    eligible_training_support_by_label counts rows in the prepared official
    training partition after benchmark filters and before AMORPH's internal split.
    This report is diagnostic only and must not feed model selection or the gate.
    """
    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    if true_array.ndim != 1 or pred_array.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if len(true_array) != len(pred_array):
        raise ValueError("y_true and y_pred must have equal lengths")
    if len(true_array) == 0:
        raise ValueError("per-class metrics require at least one example")

    for label, count in eligible_training_support_by_label.items():
        if not isinstance(count, (int, np.integer)) or int(count) < 0:
            raise ValueError(
                f"eligible training support for label {label!r} must be a non-negative integer"
            )

    label_universe = (
        set(true_array.tolist())
        | set(pred_array.tolist())
        | {label for label, count in eligible_training_support_by_label.items() if int(count) > 0}
    )
    labels = sorted(label_universe, key=lambda value: (type(value).__name__, str(value)))
    precision, recall, f1, support = precision_recall_fscore_support(
        true_array,
        pred_array,
        labels=labels,
        average=None,
        zero_division=0,
    )
    predicted_counts = {label: int(np.count_nonzero(pred_array == label)) for label in labels}

    rows: list[dict[str, Any]] = []
    for index, label in enumerate(labels):
        training_support = int(eligible_training_support_by_label.get(label, 0))
        rows.append({
            "label": str(label),
            "eligible_training_support": training_support,
            "has_training_support": training_support > 0,
            "official_test_support": int(support[index]),
            "predicted_support": predicted_counts[label],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        })
    return rows



def per_class_classification_metrics_with_uncertainty(
    *,
    y_true: Sequence[Hashable] | np.ndarray,
    y_pred: Sequence[Hashable] | np.ndarray,
    train_split_support_by_label: Mapping[Hashable, int],
    reporting_support_floor: int = 30,
) -> list[dict[str, Any]]:
    """Return per-label precision/recall with Wilson intervals and support flags.

    These are descriptive estimates on the supplied holdout. The reporting
    support floor is not an acceptance rule or a guarantee of statistical power.
    train_split_support_by_label must count the actual AMORPH train partition,
    not the larger prepared fit pool before its internal split.
    """
    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    if true_array.ndim != 1 or pred_array.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if len(true_array) != len(pred_array):
        raise ValueError("y_true and y_pred must have equal lengths")
    if len(true_array) == 0:
        raise ValueError("per-class metrics require at least one example")
    if isinstance(reporting_support_floor, bool) or not isinstance(reporting_support_floor, int):
        raise ValueError("reporting_support_floor must be an integer")
    if reporting_support_floor < 1:
        raise ValueError("reporting_support_floor must be >= 1")

    for label, count in train_split_support_by_label.items():
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or int(count) < 0:
            raise ValueError(
                f"train split support for label {label!r} must be a non-negative integer"
            )

    label_universe = (
        set(true_array.tolist())
        | set(pred_array.tolist())
        | {label for label, count in train_split_support_by_label.items() if int(count) > 0}
    )
    labels = sorted(label_universe, key=lambda value: (type(value).__name__, str(value)))
    rows: list[dict[str, Any]] = []
    for label in labels:
        true_mask = true_array == label
        pred_mask = pred_array == label
        true_support = int(np.count_nonzero(true_mask))
        predicted_support = int(np.count_nonzero(pred_mask))
        true_positive = int(np.count_nonzero(true_mask & pred_mask))
        precision = true_positive / predicted_support if predicted_support else None
        recall = true_positive / true_support if true_support else None
        f1_denominator = true_support + predicted_support
        f1 = (2.0 * true_positive / f1_denominator) if f1_denominator else None
        rows.append({
            "label": str(label),
            "train_split_support": int(train_split_support_by_label.get(label, 0)),
            "true_support": true_support,
            "predicted_support": predicted_support,
            "true_positive": true_positive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "precision_uncertainty": bernoulli_metric_summary(
                true_positive, predicted_support,
                reporting_support_floor=reporting_support_floor,
            ),
            "recall_uncertainty": bernoulli_metric_summary(
                true_positive, true_support,
                reporting_support_floor=reporting_support_floor,
            ),
        })
    return rows
