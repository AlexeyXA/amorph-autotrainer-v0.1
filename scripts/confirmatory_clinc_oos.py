#!/usr/bin/env python3
"""Run the frozen CLINC OOS confirmatory protocol on official-train data only.

The already-inspected official CLINC test and official validation splits are not
read by this runner. The primary confirmatory sample is fixed at 80 OOS + 320
stratified in-scope examples (seed 42, 20% OOS). Selection and the AMORPH
validation/acceptance gate use only the remaining official-training rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

CLINC_SOURCE_URL = (
    "https://raw.githubusercontent.com/clinc/oos-eval/"
    "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"
)
CLINC_SOURCE_REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
CLINC_SOURCE_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
CLINC_DATASET_CARD = "https://archive.ics.uci.edu/dataset/570/clinc150"
EXPECTED_IN_SCOPE_TRAIN_ROWS = 15000
EXPECTED_OOS_TRAIN_ROWS = 100
CONFIRMATORY_OOS_ROWS = 80
CONFIRMATORY_IN_SCOPE_ROWS = 320
CONFIRMATORY_SEED = 42
MIN_OOS_SUPPORT_FOR_D = 50
OOS_RECALL_FLOOR = 0.50
OOS_PRECISION_FLOOR = 0.50
CHALLENGER_RECALL_NONINFERIORITY_MARGIN = 0.05
REPORTING_CLASS_SUPPORT_FLOOR = 30
ABSTENTION_CONFIDENCE_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
BOOTSTRAP_REPLICATES = 2000


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def normalize_text(text: str) -> str:
    # Match the exact-dedup normalization used by AMORPH's data loader.
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_audit_text(text: str) -> str:
    # Also record an NFKC-normalized exact-text audit for provenance.
    return re.sub(
        r"\s+", " ", unicodedata.normalize("NFKC", text).strip()
    ).casefold()


def row_set_sha256(rows: list[dict[str, str]]) -> str:
    canonical = "\n".join(sorted(
        f"{row['label']}\t{normalize_text(row['text'])}" for row in rows
    ))
    return sha256_bytes(canonical.encode("utf-8"))


def fetch_pinned_source(cache_dir: Path) -> tuple[Path, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "data_full.json"
    if not path.exists():
        request = urllib.request.Request(
            CLINC_SOURCE_URL,
            headers={"User-Agent": "AMORPH-confirmatory-research/1.0"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        actual = sha256_bytes(payload)
        if actual != CLINC_SOURCE_SHA256:
            raise RuntimeError(
                f"CLINC source checksum mismatch: expected {CLINC_SOURCE_SHA256}, got {actual}"
            )
        path.write_bytes(payload)
    actual = sha256_file(path)
    if actual != CLINC_SOURCE_SHA256:
        raise RuntimeError(
            f"Cached CLINC source checksum mismatch: expected {CLINC_SOURCE_SHA256}, got {actual}"
        )
    return path, {
        "dataset_id": "CLINC150 / UCI",
        "dataset_card_url": CLINC_DATASET_CARD,
        "source_url": CLINC_SOURCE_URL,
        "source_revision": CLINC_SOURCE_REVISION,
        "source_file": "data_full.json",
        "source_file_sha256": actual,
        "license": "CC BY 4.0 (UCI dataset card)",
    }


def read_official_training_rows(path: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read only official train and oos_train keys; do not inspect official val/test."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "train" not in payload or "oos_train" not in payload:
        raise RuntimeError(
            "Pinned CLINC source lacks required train/oos_train arrays; "
            f"found keys: {sorted(payload.keys())}"
        )

    def convert(items: list[Any], split_name: str, force_label: str | None = None):
        result: list[dict[str, str]] = []
        for index, item in enumerate(items):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise RuntimeError(
                    f"Unexpected row in {split_name} at index {index}; expected [text, label]"
                )
            text = str(item[0] or "").strip()
            label = str(force_label or item[1] or "").strip()
            if not text or not label:
                raise RuntimeError(f"Empty text/label in {split_name} at index {index}")
            result.append({"text": text, "label": label})
        return result

    in_scope = convert(payload["train"], "train")
    oos = convert(payload["oos_train"], "oos_train", force_label="oos")
    labels = {row["label"] for row in in_scope}
    if len(labels) != 150:
        raise RuntimeError(f"Expected 150 in-scope labels, found {len(labels)}")
    if any(row["label"] == "oos" for row in in_scope):
        raise RuntimeError("The in-scope train array unexpectedly contains the oos label")
    if not oos or any(row["label"] != "oos" for row in oos):
        raise RuntimeError("The oos_train array must contain only the oos label")
    return in_scope, oos


def audit_and_require_unique_texts(
    in_scope: list[dict[str, str]],
    oos: list[dict[str, str]],
) -> dict[str, Any]:
    """Fail closed on any normalized exact duplicate before constructing the split."""
    all_rows = in_scope + oos
    first_by_key: dict[str, str] = {}
    duplicate_keys: set[str] = set()
    conflicting_keys: set[str] = set()
    nfkc_keys: set[str] = set()
    for row in all_rows:
        key = normalize_text(row["text"])
        nfkc_key = normalize_audit_text(row["text"])
        nfkc_keys.add(nfkc_key)
        if key in first_by_key:
            duplicate_keys.add(key)
            if first_by_key[key] != row["label"]:
                conflicting_keys.add(key)
        else:
            first_by_key[key] = row["label"]
    audit = {
        "normalization_for_group_id": "whitespace-collapse + strip + casefold (AMORPH data.py)",
        "secondary_audit_normalization": "Unicode NFKC + whitespace-collapse + strip + casefold",
        "source_training_rows": len(all_rows),
        "unique_normalized_texts": len(first_by_key),
        "duplicate_normalized_text_keys": len(duplicate_keys),
        "conflicting_normalized_text_keys": len(conflicting_keys),
        "duplicate_key_set_sha256": sha256_bytes("\n".join(sorted(duplicate_keys)).encode("utf-8")),
        "conflicting_key_set_sha256": sha256_bytes("\n".join(sorted(conflicting_keys)).encode("utf-8")),
        "nfkc_unique_texts": len(nfkc_keys),
        "nfkc_duplicate_texts": len(all_rows) - len(nfkc_keys),
        "raw_texts_stored_in_report": False,
    }
    if duplicate_keys:
        raise RuntimeError(
            "Normalized exact duplicates exist in official training data. "
            "The frozen split was not modified to resolve them; inspect the hash-only audit."
        )
    return audit


def make_frozen_split(
    in_scope: list[dict[str, str]],
    oos: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    if len(in_scope) != EXPECTED_IN_SCOPE_TRAIN_ROWS or len(oos) != EXPECTED_OOS_TRAIN_ROWS:
        raise RuntimeError(
            "Pinned source count mismatch: expected 15,000 in-scope + 100 OOS train rows, "
            f"found {len(in_scope)} + {len(oos)}. Do not silently adapt the frozen protocol."
        )
    fit_oos, confirmatory_oos = train_test_split(
        oos, test_size=CONFIRMATORY_OOS_ROWS, random_state=CONFIRMATORY_SEED, shuffle=True
    )
    in_scope_labels = np.asarray([row["label"] for row in in_scope], dtype=object)
    fit_in_scope, confirmatory_in_scope = train_test_split(
        in_scope,
        test_size=CONFIRMATORY_IN_SCOPE_ROWS,
        random_state=CONFIRMATORY_SEED,
        shuffle=True,
        stratify=in_scope_labels,
    )
    fit_rows = list(fit_in_scope) + list(fit_oos)
    confirmatory_rows = list(confirmatory_in_scope) + list(confirmatory_oos)
    random.Random(CONFIRMATORY_SEED).shuffle(fit_rows)
    random.Random(CONFIRMATORY_SEED).shuffle(confirmatory_rows)

    fit_keys = {normalize_text(row["text"]) for row in fit_rows}
    confirmatory_keys = {normalize_text(row["text"]) for row in confirmatory_rows}
    overlap = fit_keys & confirmatory_keys
    if overlap:
        raise RuntimeError(
            f"Exact normalized text leaked across fit/confirmatory split ({len(overlap)} keys)"
        )
    if len(confirmatory_oos) < MIN_OOS_SUPPORT_FOR_D:
        raise RuntimeError(
            f"Confirmatory OOS support {len(confirmatory_oos)} is below frozen minimum "
            f"{MIN_OOS_SUPPORT_FOR_D}"
        )

    by_label = Counter(row["label"] for row in confirmatory_in_scope)
    if set(by_label) != set(in_scope_labels.tolist()):
        raise RuntimeError("The stratified confirmatory sample does not cover every in-scope class")
    return fit_rows, confirmatory_rows, {
        "seed": CONFIRMATORY_SEED,
        "method": "train_test_split(stratify=in_scope_label) + fixed OOS holdout",
        "fit_rows": len(fit_rows),
        "fit_in_scope_rows": len(fit_in_scope),
        "fit_oos_rows": len(fit_oos),
        "confirmatory_rows": len(confirmatory_rows),
        "confirmatory_in_scope_rows": len(confirmatory_in_scope),
        "confirmatory_oos_rows": len(confirmatory_oos),
        "confirmatory_oos_fraction": len(confirmatory_oos) / len(confirmatory_rows),
        "minimum_oos_support_for_D": MIN_OOS_SUPPORT_FOR_D,
        "oos_support_sufficient_for_D": len(confirmatory_oos) >= MIN_OOS_SUPPORT_FOR_D,
        "in_scope_confirmatory_support_by_label": dict(sorted(by_label.items())),
        "in_scope_class_support_min": min(by_label.values()),
        "in_scope_class_support_median": float(np.median(list(by_label.values()))),
        "in_scope_class_support_max": max(by_label.values()),
        "in_scope_classes_below_reporting_support_floor": sum(
            count < REPORTING_CLASS_SUPPORT_FLOOR for count in by_label.values()
        ),
        "fit_rows_sha256": row_set_sha256(fit_rows),
        "confirmatory_rows_sha256": row_set_sha256(confirmatory_rows),
        "fit_confirmatory_exact_text_overlap": 0,
        "official_validation_used": False,
        "official_test_used": False,
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["text", "label", "group_id"], lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "text": row["text"],
                "label": row["label"],
                "group_id": sha256_bytes(normalize_text(row["text"]).encode("utf-8")),
            })


def wilson_summary(successes: int, trials: int, *, support_floor: int = 30) -> dict[str, Any]:
    from amorph_autotrainer.uncertainty import bernoulli_metric_summary
    return bernoulli_metric_summary(
        int(successes), int(trials), confidence=0.95,
        reporting_support_floor=support_floor,
    )


def binary_oos_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    true_oos = y_true == "oos"
    pred_oos = y_pred == "oos"
    true_support = int(np.count_nonzero(true_oos))
    predicted_support = int(np.count_nonzero(pred_oos))
    true_positive = int(np.count_nonzero(true_oos & pred_oos))
    false_positive = int(np.count_nonzero((~true_oos) & pred_oos))
    in_scope_support = int(np.count_nonzero(~true_oos))
    false_negative = true_support - true_positive
    true_negative = in_scope_support - false_positive
    recall = true_positive / true_support if true_support else None
    precision = true_positive / predicted_support if predicted_support else None
    fpr = false_positive / in_scope_support if in_scope_support else None
    specificity = true_negative / in_scope_support if in_scope_support else None
    f1 = (
        2.0 * true_positive / (2 * true_positive + false_positive + false_negative)
        if (2 * true_positive + false_positive + false_negative) else None
    )
    return {
        "oos_recall": recall,
        "oos_recall_uncertainty": wilson_summary(true_positive, true_support, support_floor=MIN_OOS_SUPPORT_FOR_D),
        "oos_precision": precision,
        "oos_precision_uncertainty": wilson_summary(true_positive, predicted_support),
        "oos_f1": f1,
        "true_oos_support": true_support,
        "predicted_oos_support": predicted_support,
        "oos_true_positives": true_positive,
        "oos_false_negatives": false_negative,
        "in_scope_support": in_scope_support,
        "in_scope_false_positive_oos": false_positive,
        "in_scope_true_negative": true_negative,
        "in_scope_false_positive_rate": fpr,
        "in_scope_false_positive_rate_uncertainty": wilson_summary(
            false_positive, in_scope_support
        ),
        "in_scope_specificity": specificity,
        "false_oos_rejections_per_1000_in_scope": None if fpr is None else 1000.0 * fpr,
        "in_scope_auto_route_rate_at_zero_abstention": None if fpr is None else 1.0 - fpr,
        "confusion_counts": {
            "tp_oos": true_positive, "fn_oos": false_negative,
            "fp_oos": false_positive, "tn_in_scope": true_negative,
        },
    }


def projected_precision_at_prevalence(
    recall: float | None,
    false_positive_rate: float | None,
    prevalence: float,
) -> float | None:
    if recall is None or false_positive_rate is None:
        return None
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    numerator = recall * prevalence
    denominator = numerator + false_positive_rate * (1.0 - prevalence)
    return numerator / denominator if denominator > 0 else None


def bootstrap_projected_precision(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    prevalence: float,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = CONFIRMATORY_SEED,
) -> dict[str, Any]:
    """Stratum bootstrap of sensitivity and FPR, then standardize PPV to a prevalence.

    OOS and in-scope strata are resampled separately. This preserves the
    predeclared 20% confirmatory prevalence for the primary estimate while
    allowing a source-training-prevalence sensitivity calculation.
    """
    true_oos_indices = np.flatnonzero(y_true == "oos")
    in_scope_indices = np.flatnonzero(y_true != "oos")
    if len(true_oos_indices) == 0 or len(in_scope_indices) == 0:
        return {"estimate": None, "confidence_interval": None, "reason": "missing_stratum"}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(replicates):
        sampled_oos = rng.choice(true_oos_indices, size=len(true_oos_indices), replace=True)
        sampled_in = rng.choice(in_scope_indices, size=len(in_scope_indices), replace=True)
        oos_hits = int(np.count_nonzero(y_pred[sampled_oos] == "oos"))
        in_false_oos = int(np.count_nonzero(y_pred[sampled_in] == "oos"))
        sensitivity = oos_hits / len(sampled_oos)
        fpr = in_false_oos / len(sampled_in)
        ppv = projected_precision_at_prevalence(sensitivity, fpr, prevalence)
        if ppv is not None:
            values.append(ppv)
    if not values:
        return {"estimate": None, "confidence_interval": None, "reason": "undefined_in_all_replicates"}
    lower, upper = np.quantile(np.asarray(values), [0.025, 0.975])
    point = binary_oos_metrics(y_true, y_pred)
    estimate = projected_precision_at_prevalence(
        point["oos_recall"], point["in_scope_false_positive_rate"], prevalence
    )
    return {
        "estimate": estimate,
        "confidence_interval": {
            "lower": float(lower), "upper": float(upper),
            "confidence": 0.95, "method": "stratified_nonparametric_bootstrap",
            "replicates": int(len(values)),
        },
        "prevalence": prevalence,
        "interpretation": "Derived from estimated OOS sensitivity and in-scope FPR; not an observed deployment PPV.",
    }


def confidence_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    *,
    classes: np.ndarray,
) -> list[dict[str, Any]]:
    if probabilities.ndim != 2 or probabilities.shape != (len(y_true), len(classes)):
        raise ValueError("Probability matrix shape does not match labels/classes")
    if len(y_pred) != len(y_true):
        raise ValueError("Prediction and truth lengths differ")
    maximum_confidence = np.max(probabilities, axis=1)
    true_oos = y_true == "oos"
    in_scope = ~true_oos
    rows: list[dict[str, Any]] = []
    for threshold in ABSTENTION_CONFIDENCE_THRESHOLDS:
        covered = maximum_confidence >= threshold
        covered_count = int(np.count_nonzero(covered))
        abstained_count = len(y_true) - covered_count
        covered_correct = int(np.count_nonzero((y_pred == y_true) & covered))
        covered_oos_predictions = covered & (y_pred == "oos")
        oos_true_positives = int(np.count_nonzero(covered_oos_predictions & true_oos))
        oos_predicted = int(np.count_nonzero(covered_oos_predictions))
        in_scope_false_oos = int(np.count_nonzero(covered_oos_predictions & in_scope))
        true_oos_count = int(np.count_nonzero(true_oos))
        in_scope_count = int(np.count_nonzero(in_scope))
        rows.append({
            "confidence_threshold": threshold,
            "covered_rows": covered_count,
            "coverage": covered_count / len(y_true) if len(y_true) else None,
            "abstained_rows": abstained_count,
            "abstention_rate": abstained_count / len(y_true) if len(y_true) else None,
            "selective_accuracy": covered_correct / covered_count if covered_count else None,
            "oos_auto_reject_recall_over_all_oos": (
                oos_true_positives / true_oos_count if true_oos_count else None
            ),
            "oos_auto_reject_precision": (
                oos_true_positives / oos_predicted if oos_predicted else None
            ),
            "in_scope_false_oos_rejection_rate_over_all_in_scope": (
                in_scope_false_oos / in_scope_count if in_scope_count else None
            ),
            "in_scope_coverage": (
                int(np.count_nonzero(covered & in_scope)) / in_scope_count
                if in_scope_count else None
            ),
            "interpretation": "Report-only fixed confidence sweep; no threshold was selected or tuned on this holdout.",
        })
    return rows


def evaluate_model(
    *,
    strategy: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    train_split_support_by_label: dict[str, int],
) -> dict[str, Any]:
    from amorph_autotrainer.benchmark_metrics import (
        per_class_classification_metrics_with_uncertainty,
    )

    binary = binary_oos_metrics(y_true, y_pred)
    class_rows = per_class_classification_metrics_with_uncertainty(
        y_true=y_true,
        y_pred=y_pred,
        train_split_support_by_label=train_split_support_by_label,
        reporting_support_floor=REPORTING_CLASS_SUPPORT_FLOOR,
    )
    in_scope_class_rows = [
        row for row in class_rows if row["label"] != "oos"
    ]
    support_counts = [row["true_support"] for row in in_scope_class_rows]
    source_oos_prevalence = EXPECTED_OOS_TRAIN_ROWS / (
        EXPECTED_IN_SCOPE_TRAIN_ROWS + EXPECTED_OOS_TRAIN_ROWS
    )
    return {
        "strategy": strategy,
        "primary_confirmatory_sample": {
            **binary,
            "sample_rows": len(y_true),
            "sample_oos_prevalence": float(np.mean(y_true == "oos")),
            "frozen_oos_recall_floor": OOS_RECALL_FLOOR,
            "frozen_oos_precision_floor": OOS_PRECISION_FLOOR,
            "primary_point_estimate_pass": (
                binary["oos_recall"] is not None
                and binary["oos_precision"] is not None
                and binary["oos_recall"] >= OOS_RECALL_FLOOR
                and binary["oos_precision"] >= OOS_PRECISION_FLOOR
            ),
        },
        "prevalence_standardization": {
            "source_training_oos_prevalence": source_oos_prevalence,
            "ppv_at_20_percent_oos": bootstrap_projected_precision(
                y_true, y_pred, prevalence=0.20
            ),
            "ppv_at_source_training_oos_prevalence": bootstrap_projected_precision(
                y_true, y_pred, prevalence=source_oos_prevalence
            ),
            "warning": "These are standardized scenarios from holdout sensitivity/FPR; training prevalence is not a measured deployment prevalence.",
        },
        "per_label_metrics": class_rows,
        "per_label_support_summary": {
            "in_scope_class_count": len(in_scope_class_rows),
            "true_support_min": min(support_counts) if support_counts else None,
            "true_support_median": float(np.median(support_counts)) if support_counts else None,
            "true_support_max": max(support_counts) if support_counts else None,
            "classes_below_reporting_support_floor": sum(
                1 for count in support_counts if count < REPORTING_CLASS_SUPPORT_FLOOR
            ),
            "reporting_support_floor": REPORTING_CLASS_SUPPORT_FLOOR,
            "interpretation": (
                "The D holdout was designed for aggregate OOS inference, not 150 separate intent claims. "
                "Low per-intent supports are explicitly flagged; intervals do not become precise by averaging classes."
            ),
        },
        "coverage_abstention_curve": confidence_coverage_curve(
            y_true, y_pred, probabilities, classes=classes
        ),
        "probability_note": (
            "Logistic-regression predict_proba values are used as ranking scores for a fixed report-only "
            "abstention sweep; calibration was not independently established."
        ),
    }


def load_model_predictions(
    *,
    run_dir: Path,
    strategies: list[str],
    texts: list[str],
) -> dict[str, dict[str, Any]]:
    import joblib
    from amorph_autotrainer.strategies import E5Candidate

    output: dict[str, dict[str, Any]] = {}
    tfidf_path = run_dir / "candidates" / "tfidf" / "model.joblib"
    if "tfidf" not in strategies or not tfidf_path.is_file():
        raise RuntimeError("TF-IDF baseline model artifact is missing")
    tfidf_model = joblib.load(tfidf_path)
    tfidf_classes = np.asarray(tfidf_model.classes_, dtype=object)
    tfidf_probabilities = np.asarray(tfidf_model.predict_proba(texts), dtype=float)
    tfidf_predictions = np.asarray(tfidf_model.predict(texts), dtype=object)
    tfidf_argmax = tfidf_classes[np.argmax(tfidf_probabilities, axis=1)]
    if not np.array_equal(tfidf_predictions.astype(str), tfidf_argmax.astype(str)):
        raise RuntimeError("TF-IDF predict and predict_proba argmax disagree")
    output["tfidf"] = {
        "predictions": tfidf_predictions.astype(str),
        "probabilities": tfidf_probabilities,
        "classes": tfidf_classes.astype(str),
    }

    output["_errors"] = {}
    if "e5" in strategies:
        try:
            e5_dir = run_dir / "candidates" / "e5"
            model_path = e5_dir / "classifier.joblib"
            metadata_path = e5_dir / "strategy.json"
            if not model_path.is_file() or not metadata_path.is_file():
                raise RuntimeError("E5 classifier or strategy metadata is missing")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_id = metadata.get("model_id") or E5Candidate.model_id
            model_revision = metadata.get("model_revision") or E5Candidate.default_model_revision
            encoder = E5Candidate._load_encoder(model_id, model_revision)
            classifier = joblib.load(model_path)
            features = E5Candidate._encode(encoder, texts)
            probabilities = np.asarray(classifier.predict_proba(features), dtype=float)
            classes = np.asarray(classifier.classes_, dtype=object)
            predictions = np.asarray(classifier.predict(features), dtype=object)
            argmax = classes[np.argmax(probabilities, axis=1)]
            if not np.array_equal(predictions.astype(str), argmax.astype(str)):
                raise RuntimeError("E5 predict and predict_proba argmax disagree")
            output["e5"] = {
                "predictions": predictions.astype(str),
                "probabilities": probabilities,
                "classes": classes.astype(str),
                "model_id": model_id,
                "model_revision": model_revision,
            }
        except Exception as exc:
            # Preserve the already completed TF-IDF confirmatory evaluation.
            # Missing/failed E5 still makes D INCONCLUSIVE; it is not silently
            # treated as a completed comparison or as evidence against E5 quality.
            output["_errors"]["e5"] = f"{type(exc).__name__}: {exc}"
    return output


def evaluate_confirmatory_verdict(
    *,
    training_result: dict[str, Any],
    model_metrics: dict[str, dict[str, Any]],
    oos_support: int,
) -> dict[str, Any]:
    """Apply frozen D.3-D.5 and report internal and confirmatory evidence separately."""
    selected = training_result.get("selected_strategy")
    selected_primary = None
    if isinstance(selected, str) and selected in model_metrics:
        selected_primary = model_metrics[selected].get(
            "primary_confirmatory_sample", {}
        ).get("primary_point_estimate_pass")
        if not isinstance(selected_primary, bool):
            selected_primary = None

    internal_business = training_result.get("business_requirements_passed")
    internal_gate_powered = training_result.get("acceptance_gate_sufficient")
    evidence = {
        "selected_strategy": selected,
        "internal_business_requirements_passed": internal_business,
        "internal_acceptance_gate_sufficient": internal_gate_powered,
        "confirmatory_oos_support": int(oos_support),
        "minimum_confirmatory_oos_support": MIN_OOS_SUPPORT_FOR_D,
        "confirmatory_support_sufficient": oos_support >= MIN_OOS_SUPPORT_FOR_D,
        # This is the observed point-estimate floor result; D remains INCONCLUSIVE
        # whenever the support or full-model requirements are not met.
        "confirmatory_primary_pass": selected_primary,
        "confirmatory_primary_assessment_status": (
            "PASS" if selected_primary is True
            else "FAIL" if selected_primary is False
            else "NOT_EVALUATED"
        ),
    }

    if oos_support < MIN_OOS_SUPPORT_FOR_D:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"Confirmatory OOS support {oos_support} < {MIN_OOS_SUPPORT_FOR_D}; the point estimate is not sufficient for the frozen D claim.",
            **evidence,
        }
    if "e5" not in model_metrics:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": "E5 was not successfully fitted/evaluated; frozen D requires the full TF-IDF/E5 comparison.",
            **evidence,
        }

    if internal_business is False or selected_primary is False:
        failure_reasons = []
        if internal_business is False:
            failure_reasons.append("internal_validation_or_acceptance_gate_requirement_failure")
        if selected_primary is False:
            failure_reasons.append("selected_strategy_confirmatory_primary_floor_failure")
        return {
            "verdict": "FAIL",
            "reason": (
                "Frozen D failure evidence: " + "; ".join(failure_reasons) + ". "
                "The internal-path result and the selected strategy's confirmatory "
                "point-estimate result are reported independently."
            ),
            "failure_reasons": failure_reasons,
            **evidence,
        }

    if selected not in model_metrics:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"Selected strategy {selected!r} has no confirmatory predictions.",
            **evidence,
        }
    if internal_business is None or internal_gate_powered is not True:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": "Internal validation/acceptance-gate business result is unknown or underpowered, while the selected confirmatory point estimate does not independently establish a failure.",
            **evidence,
        }

    secondary = None
    if selected == "e5":
        e5_recall = model_metrics["e5"]["primary_confirmatory_sample"]["oos_recall"]
        tfidf_recall = model_metrics["tfidf"]["primary_confirmatory_sample"]["oos_recall"]
        if e5_recall is None or tfidf_recall is None:
            return {
                "verdict": "INCONCLUSIVE",
                "reason": "The frozen E5-vs-TF-IDF recall comparison is undefined on this confirmatory sample.",
                **evidence,
            }
        delta = e5_recall - tfidf_recall
        secondary = {
            "e5_minus_tfidf_oos_recall": delta,
            "noninferiority_margin": CHALLENGER_RECALL_NONINFERIORITY_MARGIN,
            "passed": delta >= -CHALLENGER_RECALL_NONINFERIORITY_MARGIN,
        }
        if not secondary["passed"]:
            return {
                "verdict": "FAIL",
                "reason": "E5 challenger OOS recall is more than 5 percentage points below TF-IDF on the same confirmatory sample.",
                "failure_reasons": ["e5_recall_noninferiority_margin_failed"],
                "secondary_recall_noninferiority": secondary,
                **evidence,
            }
    return {
        "verdict": "PASS",
        "reason": (
            "Final selected strategy passed the frozen primary OOS floors on internal validation, "
            "internal acceptance gate and the untouched confirmatory holdout."
        ),
        "secondary_recall_noninferiority": secondary,
        "interpretation": (
            "PASS uses the frozen point-estimate rules. Read the attached Wilson intervals and per-label "
            "support flags before making a precision claim."
        ),
        **evidence,
    }



def extract_label_support_by_split(
    data_report: dict[str, Any],
    split_name: str,
) -> dict[str, int]:
    """Return actual per-label row counts for one AMORPH internal split."""
    split_label_rows = data_report.get("label_rows_by_split", {})
    if not isinstance(split_label_rows, dict):
        return {}
    label_counts = split_label_rows.get(split_name, {})
    if not isinstance(label_counts, dict):
        return {}
    result: dict[str, int] = {}
    for label, count in label_counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return {}
        result[str(label)] = int(count)
    return result


def extract_oos_support_by_split(data_report: dict[str, Any]) -> dict[str, int]:
    """Read the actual split -> label -> row-count structure emitted by data.py."""
    split_label_rows = data_report.get("label_rows_by_split", {})
    if not isinstance(split_label_rows, dict):
        return {}
    return {
        str(split_name): int(label_counts.get("oos", 0))
        for split_name, label_counts in split_label_rows.items()
        if isinstance(label_counts, dict)
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    out = Path(args.output_dir).resolve()
    cache_dir = out / "cache"
    data_dir = out / "data"
    runs_dir = out / "runs"
    data_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, Any] = {
        "benchmark_protocol": "Grok frozen confirmatory OOS protocol D, comment 6409868145",
        "protocol_frozen_at": "2026-10-26T06:37:52Z",
        "source_revision": CLINC_SOURCE_REVISION,
        "official_test_rows_extracted_or_used": False,
        "official_validation_rows_extracted_or_used": False,
    }
    fit_csv: Path | None = None
    confirmatory_csv: Path | None = None
    try:
        source_path, source_meta = fetch_pinned_source(cache_dir)
        in_scope, oos = read_official_training_rows(source_path)
        audit = audit_and_require_unique_texts(in_scope, oos)
        fit_rows, confirmatory_rows, split_meta = make_frozen_split(in_scope, oos)
        provenance.update(source_meta)
        provenance.update({
            "source_in_scope_train_rows": len(in_scope),
            "source_oos_train_rows": len(oos),
            "source_total_official_training_rows": len(in_scope) + len(oos),
            "exact_text_audit": audit,
            "split": split_meta,
            "train_pool_csv_sha256": None,
            "confirmatory_csv_sha256": None,
            "raw_texts_stored_in_provenance": False,
        })
        fit_csv = data_dir / "fit_pool.csv"
        confirmatory_csv = data_dir / "confirmatory_holdout.csv"
        write_csv(fit_csv, fit_rows)
        write_csv(confirmatory_csv, confirmatory_rows)
        provenance["train_pool_csv_sha256"] = sha256_file(fit_csv)
        provenance["confirmatory_csv_sha256"] = sha256_file(confirmatory_csv)
        write_json(out / "dataset_provenance.json", provenance)

        from amorph_autotrainer.cost import CostConfig
        from amorph_autotrainer.pipeline import run_training
        from amorph_autotrainer.strategies import E5Candidate

        config = CostConfig(
            max_runtime_seconds=args.max_runtime_seconds,
            max_candidates=2,
            expected_queries=1000,
            compute_eur_per_hour=0.0,
            fixed_data_cost_eur=0.0,
            maintenance_cost_eur=0.0,
            human_hours=0.0,
            human_eur_per_hour=0.0,
            noninferiority_margin=0.01,
            bootstrap_samples=500,
            min_gate_examples_per_class=5,
            random_seed=42,
            min_recall_by_label={"oos": OOS_RECALL_FLOOR},
            min_precision_by_label={"oos": OOS_PRECISION_FLOOR},
        )
        training_result = run_training(
            csv_path=fit_csv,
            output_dir=runs_dir,
            text_column="text",
            label_column="label",
            group_column="group_id",
            strategies=["tfidf", "e5"],
            config=config,
            e5_model_revision=E5Candidate.default_model_revision,
            max_near_duplicate_audit_rows=1,
        )
        run_dir = Path(training_result["run_dir"])
        labels = np.asarray([row["label"] for row in confirmatory_rows], dtype=object)
        texts = [row["text"] for row in confirmatory_rows]
        predictions = load_model_predictions(
            run_dir=run_dir,
            strategies=["tfidf", "e5"],
            texts=texts,
        )
        confirmatory_evaluation_errors = predictions.pop("_errors", {})
        internal_report_path = training_result.get("report_path")
        internal_report = (
            json.loads(Path(internal_report_path).read_text(encoding="utf-8"))
            if internal_report_path and Path(internal_report_path).is_file()
            else {}
        )
        internal_data_report_path = run_dir / "data_report.json"
        internal_data_report = (
            json.loads(internal_data_report_path.read_text(encoding="utf-8"))
            if internal_data_report_path.is_file()
            else {}
        )
        train_split_support_by_label = extract_label_support_by_split(
            internal_data_report, "train"
        )
        if not train_split_support_by_label:
            raise RuntimeError(
                "AMORPH data_report lacks actual train-split label counts; "
                "refusing to report fit-pool counts as model training support."
            )
        internal_oos_support_by_split = extract_oos_support_by_split(
            internal_data_report
        )
        model_metrics: dict[str, dict[str, Any]] = {}
        for strategy, evaluated in predictions.items():
            model_metrics[strategy] = evaluate_model(
                strategy=strategy,
                y_true=labels,
                y_pred=evaluated["predictions"],
                probabilities=evaluated["probabilities"],
                classes=evaluated["classes"],
                train_split_support_by_label=train_split_support_by_label,
            )
            if strategy == "e5":
                model_metrics[strategy]["model"] = {
                    "model_id": evaluated["model_id"],
                    "model_revision": evaluated["model_revision"],
                }
        decision_inputs = dict(training_result)
        decision_inputs["acceptance_gate_sufficient"] = internal_report.get(
            "acceptance_gate_sufficient"
        )
        near_duplicate_audit = internal_data_report.get("near_duplicate_audit", {})
        if not isinstance(near_duplicate_audit, dict):
            near_duplicate_audit = {}
        group_column_used = internal_data_report.get("group_column_used")
        distinct_external_groups = internal_data_report.get("distinct_external_groups")
        internal_split_integrity = {
            "near_duplicate_similarity_audit_status": near_duplicate_audit.get("status"),
            "near_duplicate_similarity_audit_warning": near_duplicate_audit.get("warning"),
            "group_column_used": group_column_used,
            "distinct_external_groups": distinct_external_groups,
            "fit_pool_rows": len(fit_rows),
            "group_aware_split_performed": (
                isinstance(group_column_used, str)
                and bool(group_column_used)
                and isinstance(distinct_external_groups, int)
                and distinct_external_groups > 0
            ),
            "interpretation": (
                "The similarity-based near-duplicate audit was skipped above its row cap; "
                "the group-aware split nevertheless ran using the reported group column. "
                "These are separate checks."
            ),
        }
        verdict = evaluate_confirmatory_verdict(
            training_result=decision_inputs,
            model_metrics=model_metrics,
            oos_support=int(np.count_nonzero(labels == "oos")),
        )
        result = {
            "project": "AMORPH AutoTrainer",
            "benchmark_kind": "predeclared train-only confirmatory OOS benchmark",
            "created_at_utc": now_utc(),
            "protocol": {
                "name": "Frozen D.1-D.7",
                "seed": CONFIRMATORY_SEED,
                "confirmatory_rows": 400,
                "confirmatory_oos_rows": 80,
                "confirmatory_in_scope_rows": 320,
                "target_oos_prevalence": 0.20,
                "min_oos_support": MIN_OOS_SUPPORT_FOR_D,
                "min_oos_recall": OOS_RECALL_FLOOR,
                "min_oos_precision": OOS_PRECISION_FLOOR,
                "challenger_recall_noninferiority_margin": CHALLENGER_RECALL_NONINFERIORITY_MARGIN,
                "strategies": ["tfidf", "e5"],
                "model_selection_data": "fit pool internal validation + acceptance_gate only",
                "confirmatory_usage": "evaluated once after selected strategy fixed; never fed back into selection",
                "official_test_rows_used_for_selection_or_evaluation": False,
                "official_validation_rows_used_for_selection_or_evaluation": False,
                "in_scope_sample_policy": "stratified approximately equal support per in-scope label; not production intent prevalence",
            },
            "dataset_provenance": provenance,
            "internal_split_integrity": internal_split_integrity,
            "internal_amorph_run": {
                "run_id": training_result.get("run_id"),
                "status": training_result.get("status"),
                "selected_strategy": training_result.get("selected_strategy"),
                "selected_before_acceptance_gate": training_result.get("selected_before_acceptance_gate"),
                "business_requirements_passed": training_result.get("business_requirements_passed"),
                "gate_passed_for_configured_metric": training_result.get("gate_passed_for_configured_metric"),
                "overall_acceptance_passed": training_result.get("overall_acceptance_passed"),
                "acceptance_gate_sufficient": internal_report.get("acceptance_gate_sufficient"),
                "oos_support_by_internal_split": internal_oos_support_by_split,
                "fit_pool_oos_support": split_meta.get("fit_oos_rows"),
                "actual_train_split_oos_support": train_split_support_by_label.get("oos", 0),
                "proofgate": internal_report.get("proofgate"),
                "task_requirements": internal_report.get("task_requirements"),
                "candidate_errors": training_result.get("candidate_errors"),
                "report_path": str(internal_report_path) if internal_report_path else None,
            },
            "confirmatory_metrics_by_strategy": model_metrics,
            "confirmatory_evaluation_errors": confirmatory_evaluation_errors,
            "D_verdict": verdict,
            "full_path_business_requirements_passed": (
                True if verdict["verdict"] == "PASS"
                else False if verdict["verdict"] == "FAIL"
                else None
            ),
            "limitations": [
                "The D holdout was built only from official train and was never used for selection or threshold tuning.",
                "The 320 in-scope rows are stratified over 150 intents, so per-intent supports are only about 2-3; those per-label intervals are explicitly underpowered and must not be used as individual-intent claims.",
                "The in-scope sample is approximately class-balanced by design; its false-positive rate is not weighted to a measured production intent mix.",
                "Only 20 OOS examples remain in the fit pool after the frozen holdout; the internal four-way split can allocate at most 13 to model training because validation, gate and internal test also need OOS support. Exact support by split is reported.",
                "The reporting support floor of 30 is a descriptive screen, not a power guarantee or acceptance threshold.",
                "OOS is treated as a known 151st label; this is not open-world OOD detection.",
                "No native customer/session/source group identifiers are provided by CLINC; exact normalized text groups are used for internal split safety.",
                "The AMORPH near-duplicate audit is explicitly skipped above its row cap; semantic or near-duplicate leakage is not ruled out.",
                "Logistic-regression predict_proba is not independently calibrated; confidence/abstention curves are report-only.",
                "The 20% OOS prevalence is a predeclared stress scenario, not a measured production prevalence. Standardized PPV calculations are sensitivity analyses only.",
                "This public CLINC benchmark is not owner-domain evidence and does not establish production readiness or monetary savings.",
            ],
            "raw_texts_written_to_result": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_json(out / "confirmatory_metrics.json", {
            "protocol": result["protocol"],
            "metrics_by_strategy": model_metrics,
            "D_verdict": verdict,
            "per_label_support_assessment": {
                strategy: metrics["per_label_support_summary"]
                for strategy, metrics in model_metrics.items()
            },
        })
        write_json(out / "benchmark_result.json", result)
        return result
    finally:
        # Keep raw public input text out of the evidence artifact. The exact
        # source/split hashes and fixed seeds are sufficient to reconstruct it.
        for path in (fit_csv, confirmatory_csv):
            if path is not None and path.exists():
                path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-runtime-seconds", type=float, default=7200.0)
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = run(args)
        verdict = result["D_verdict"]["verdict"]
        print(json.dumps({
            "status": "completed",
            "D_verdict": verdict,
            "selected_strategy": result["internal_amorph_run"]["selected_strategy"],
            "business_requirements_passed": result["internal_amorph_run"]["business_requirements_passed"],
            "result_path": str(output_dir / "benchmark_result.json"),
        }, indent=2))
        return 0
    except Exception as exc:
        # Infrastructure/data/split failures are persisted as INCONCLUSIVE, not
        # silently converted into a model rejection or omitted from the artifact.
        error = {
            "project": "AMORPH AutoTrainer",
            "benchmark_kind": "predeclared train-only confirmatory OOS benchmark",
            "created_at_utc": now_utc(),
            "D_verdict": {
                "verdict": "INCONCLUSIVE",
                "reason": f"{type(exc).__name__}: {exc}",
            },
            "protocol": {
                "seed": CONFIRMATORY_SEED,
                "confirmatory_oos_rows": CONFIRMATORY_OOS_ROWS,
                "confirmatory_in_scope_rows": CONFIRMATORY_IN_SCOPE_ROWS,
                "minimum_oos_support": MIN_OOS_SUPPORT_FOR_D,
                "min_oos_recall": OOS_RECALL_FLOOR,
                "min_oos_precision": OOS_PRECISION_FLOOR,
                "official_test_used": False,
            },
            "error_type": type(exc).__name__,
            "error": str(exc),
            "raw_texts_written_to_result": False,
        }
        write_json(output_dir / "benchmark_result.json", error)
        write_json(output_dir / "confirmatory_metrics.json", {
            "D_verdict": error["D_verdict"],
            "metrics_by_strategy": {},
        })
        print(json.dumps(error, indent=2, ensure_ascii=False), file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
