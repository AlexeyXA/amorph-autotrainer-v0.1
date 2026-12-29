# AMORPH — CLINC150 frozen OOS confirmatory protocol

**Branch:** `research/oos-confirmatory-20261229`  
**Frozen protocol:** Grok Issue #28 comment [6409868145](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/issues/28#issuecomment-6409868145), 2026-10-26.  
**Runner:** `scripts/confirmatory_clinc_oos.py`  
**No production defaults are changed. This experiment does not close Issue #28.**

## What this run is intended to answer

Can the full AMORPH pipeline, with both TF-IDF and multilingual-E5-small available, select a final strategy that meets a predeclared OOS recall/precision contract on a holdout built only from the pinned official training data?

This is a closed-set CLINC experiment: the label `oos` is a known 151st class. It is not a demonstration of open-world OOD detection.

## Data boundary and provenance

The runner fetches the pinned monolithic `data_full.json` source file (the file itself contains multiple official splits):

- Repository revision: `clinc/oos-eval@828f8093932c8fe6ca7936c3d2e52903b1c523de`.
- Source file: `data/data_full.json`.
- Expected SHA-256: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
- Dataset card: [UCI CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150), licence stated there as CC BY 4.0.

Only the JSON arrays `train` and `oos_train` are extracted and passed into the experiment. The source JSON also contains `val`, `oos_val`, `test`, and `oos_test`; those arrays are not extracted, evaluated, or used for model selection. Because the upstream source is a single JSON file, its bytes are downloaded and parsed as one document, but only the two training arrays are indexed by the runner. The already-inspected official test remains report-only.

The runner fails closed unless the training arrays contain exactly 15,000 in-scope rows over 150 labels and 100 OOS rows. This count assertion is intentional: it prevents accidental use of the inconsistent historical split description in Grok's previous local execution report (which recorded 14,850 fit rows plus 170 fit OOS rows, numbers that do not reconcile with the frozen source count and 400-row confirmatory sample).

Exact normalized duplicates are audited before splitting. Raw utterances are not written into provenance or result JSON. The CSVs needed for the pipeline are deleted after the run. The workflow uploads hash-inventoried JSON reports only, not raw CSVs or model binary files.

## Frozen split

The primary confirmatory holdout is fixed before model fitting:

| Part | In-scope | OOS | Total |
|---|---:|---:|---:|
| Confirmatory holdout | 320 | 80 | 400 |
| Fit pool | 14,680 | 20 | 14,700 |
| Source training rows | 15,000 | 100 | 15,100 |

- Seed: **42**.
- In-scope sample: stratified across all 150 labels.
- OOS sample: 80 of the 100 `oos_train` rows.
- Target confirmatory OOS prevalence: **20%**.
- Exact normalized text must not overlap between fit pool and confirmatory holdout.
- Each normalized text hash is passed as AMORPH's `group_id` for its internal four-way split.

The 320 in-scope rows are stratified approximately evenly across 150 intents (roughly two or three per intent). This is an explicit class-balanced weighting policy, not an observed production intent mix. It supports a stress-test estimate under that policy, but it does **not** power 150 separate intent-performance claims or establish the natural in-scope false-positive rate in deployment. The report therefore provides per-label intervals and explicit support warnings; it must not present them as precise class-level evidence. A measured deployment intent mix would be needed for production-weighted FPR/PPV.

## AMORPH fit and selection

Only the 14,700-row fit pool enters AMORPH.

- Strategies: `tfidf` and `e5`.
- E5 model: `intfloat/multilingual-e5-small`, pinned to the revision recorded by AMORPH's `E5Candidate.default_model_revision`.
- Seed: 42.
- Internal split: AMORPH train / validation / acceptance-gate / internal-test.
- Internal selection and Proof Gate use validation and acceptance-gate only.
- Internal test is report-only.
- No model choice, threshold, or classifier setting is changed after confirmatory predictions are inspected.

The frozen primary OOS floors are applied internally as both `min_recall_by_label[oos]=0.50` and `min_precision_by_label[oos]=0.50`. The confirmatory holdout is evaluated once after AMORPH has fixed its final strategy.

## Frozen decision rules

1. Final selected strategy must meet OOS recall >= **0.50** and OOS precision >= **0.50** on the confirmatory holdout.
2. The same primary floors must have passed AMORPH validation and its sufficiently powered acceptance-gate sample; an unknown internal business result remains unknown.
3. E5 cannot be accepted if its confirmatory OOS recall is more than **5 percentage points below TF-IDF** on the same holdout.
4. If the final result is TF-IDF because AMORPH explicitly refused the challenger, that baseline can still pass D if it meets the frozen primary floors and the full internal/confirmatory evidence is complete.
5. The D outcome is PASS, FAIL, or INCONCLUSIVE as specified in the frozen Issue #28 comment. Missing E5, an infeasible split, or inadequate OOS support is not silently converted to a model failure or success.

These are point-estimate rules from the frozen protocol. Wilson intervals are reported alongside them; they are not used to retune or replace the frozen thresholds.

## Uncertainty and support reporting

For each label, the report includes:

- true support, predicted support, true positives;
- precision, recall and F1 (precision/recall are null when their denominators are zero);
- 95% Wilson score intervals for precision and recall;
- the number of examples available in the fit pool;
- a reporting-support flag.

The descriptive support floor **30** is a reporting convention only. It is not a power guarantee, a model acceptance threshold, or an instruction to merge/drop a class. A wide interval remains wide even when support is above 30.

For the OOS binary view, the runner reports:

- OOS recall and precision, with Wilson intervals;
- false-positive rate among in-scope examples, with a Wilson interval;
- false OOS rejections per 1,000 in-scope examples;
- confusion counts, including OOS false negatives and in-scope false positives.

## Distribution shift, prevalence and operational burden

The frozen sample has 20% OOS prevalence. That is a stress scenario, not an observed production prevalence.

To show how precision changes with prevalence, the report standardizes the measured OOS recall and in-scope false-positive rate to:
- 20% OOS prevalence; and
- the OOS share of the pinned training source (100 / 15,100).

These are prevalence scenarios derived from sensitivity and false-positive rate, not observed production precision. A deployment prevalence must be measured independently before converting them into an operational prediction.

The report also emits a fixed confidence/abstention curve at maximum predicted-probability thresholds 0.50, 0.60, 0.70, 0.80, 0.90 and 0.95. For each point it reports coverage, abstention rate, selective accuracy, OOS auto-rejection recall/precision, and in-scope false-OOS-rejection rate. These thresholds are report-only; no threshold is selected on the confirmatory holdout. Logistic-regression `predict_proba` values have not been independently calibrated, so the curve is a ranking/sensitivity diagnostic, not a calibrated selective-classification policy.

No in-scope false-positive acceptance floor is being invented here. The data report makes the burden visible; a business owner must predeclare an acceptable false-rejection rate and coverage/abstention trade-off before a later independent deployment-like evaluation.

## Near-duplicate and group limitations

CLINC has no native customer, session, or source-group ID. The runner uses hashes of normalized utterances as group IDs and prevents exact normalized-text overlap across the confirmatory/fit boundary and AMORPH's internal splits. Only 20 OOS examples remain in the fit pool after the frozen holdout; the internal four-way split can allocate at most 13 to model training because validation, gate and internal test also need OOS support. The exact support assigned to each internal split is recorded in the result.

The AMORPH near-duplicate heuristic is intentionally skipped above its row cap in this run. Semantic or high-similarity near-duplicate leakage is therefore **not** ruled out. This is recorded as a limitation, not described as group-safe semantic generalization.

## What this run cannot establish

- It is not owner-domain evidence and does not establish production readiness.
- It does not prove open-world OOD detection; OOS is a known class.
- The 320 in-scope sample is too small for 150 separate per-intent claims.
- Probability calibration is not validated.
- The 20% prevalence is a predeclared stress scenario, not measured production prevalence.
- It is not a monetary-TCO comparison or savings claim.
- The known official CLINC test cannot be used to tune or select anything in this experiment.

**A successful Actions workflow means the runner and artifact pipeline completed. It does not imply D=PASS. The scientific verdict is the `D_verdict` field inside the hash-inventoried result artifact.**
