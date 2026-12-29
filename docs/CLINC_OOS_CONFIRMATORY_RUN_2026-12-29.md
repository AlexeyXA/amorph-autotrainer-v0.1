# AMORPH — CLINC150 OOS confirmatory run #1 (2026-12-29)

**Scientific verdict: FAIL under frozen D.1–D.7.**  
**Workflow execution: SUCCESS.** A green Actions workflow means the benchmark executed and its evidence was saved; it does not override the scientific verdict.

## Immutable run identity

- GitHub Actions run: [#52488216530](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52488216530)
- Artifact: [#18130911427](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52488216530/artifacts/18130911427)
- Artifact ZIP SHA-256: `961f98d4a795736dc3e00233ab7bab6686b388747645cf857a844973066c5da3`
- Artifact size: 419,235 bytes
- Code commit used by the run: `7f65a51082e108326579d97ae937983048ef6be0`
- Runtime: approximately 88 seconds on GitHub Actions CPU runner
- Unit tests: **92 passed**
- Package/script compilation: passed
- CLI/benchmark execution: passed
- Artifact contains JSON evidence and nested AMORPH reports, not the raw input CSV or model binary weights.

Primary result inventory (SHA-256 values are also recorded in `execution_manifest.json`):

| Evidence file | SHA-256 |
|---|---|
| `benchmark_result.json` | `e2fd83f6de206bf453b63f19afba5bee92de051a9fc38d420c25074b2f9cf3a1` |
| `confirmatory_metrics.json` | `4fb3a641a66fbe7e7a4321ff780ff795c9d0c33f76beff61535d75a0e98b2224` |
| `dataset_provenance.json` | `714bec557fec73523f69ebed941338fe2f0efcc861737fac85d0b45e5aa036b3` |

## Data and split checks

Pinned source:

- CLINC150 / UCI, repository revision `828f8093932c8fe6ca7936c3d2e52903b1c523de`.
- `data_full.json` SHA-256: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
- Extracted official-training rows: 15,000 in-scope + 100 OOS = 15,100.
- Exact normalized-text audit: 15,100 unique keys, zero duplicates, zero conflicting normalized texts.
- Secondary Unicode NFKC + whitespace-collapse + strip + casefold audit: **15,100 unique texts, 0 duplicates** (`nfkc_duplicate_texts = 0`).
- The runner extracted only `train` and `oos_train` arrays. The pinned source file is a monolithic JSON that also contains official validation/test arrays, but those arrays were not extracted into the runner's train/selection/confirmatory path.
- Official validation and official test were not used for model selection, threshold tuning, or confirmatory metrics.

Frozen split (seed 42):

| Partition | In-scope | OOS | Total |
|---|---:|---:|---:|
| Fit pool | 14,680 | 20 | 14,700 |
| Confirmatory holdout | 320 | 80 | 400 |
| Source training rows | 15,000 | 100 | 15,100 |

- Confirmatory OOS prevalence: 20%.
- Minimum OOS support for D: 50; actual support: 80, so the confirmatory OOS denominator meets the frozen minimum.
- Exact normalized-text overlap between fit and confirmatory: 0.
- In-scope holdout classes: 150; each has 2–3 examples (minimum 2, median 2, maximum 3). All 150 are below the descriptive support screen of 30.

The holdout's in-scope portion is stratified approximately evenly across the 150 labels. This is a class-balanced stress sample, not the natural operational distribution of intents. Its FPR and false-rejection count must not be presented as production-weighted estimates without deployment intent weights.

The first follow-up artifact exposed an overbroad warning in AMORPH `data.py`: it said both the near-duplicate audit and grouped split were skipped. That wording was corrected at source in commit `790dffee9be6b4569567c23518d0392c21c8b749`. The current full artifact (run `52497701370`) now says only the similarity-based audit was skipped. It separately records `split_method = milp_group_assignment_with_group_column_near_duplicate_audit_skipped`, `group_column_used = group_id`, `distinct_external_groups = 14,700`, and `group_split_optimizer.solver_status = optimal`. **The group-aware split did run; the similarity audit did not.** This does not rule out semantic near-duplicates.

## Internal AMORPH result

AMORPH fitted both requested strategies, `tfidf` and `e5`, using only the 14,700-row fit pool. The selected final strategy was TF-IDF. E5 completed evaluation; it did not fail due to an infrastructure error.

Internal OOS support by split:

| Internal split | OOS rows |
|---|---:|
| Train | 7 |
| Validation | 3 |
| Acceptance gate | 7 |
| Internal test | 3 |

The fit pool contained 20 OOS rows, but that is not the classifier's actual training support. Only **7 OOS rows entered the AMORPH `train` partition**; the other 13 went to validation, acceptance gate and internal test. The uncertainty-aware per-label report now names this quantity `train_split_support` and is populated from `data_report.json`'s actual `train` split, not from the 20-row fit pool.

Both candidates returned OOS recall 0 on validation (support 3) and acceptance gate (support 7), with zero OOS predictions and undefined precision. Therefore no candidate was task-eligible under the frozen 0.50 recall/0.50 precision floors.

AMORPH result fields:

- `status = task_requirements_not_met`
- `selected_strategy = tfidf`
- `business_requirements_passed = false`
- `acceptance_gate_sufficient = true` (the acceptance gate contained 7 OOS rows, above the configured generic per-class minimum 5)
- Proof Gate aggregate verdict: `INCONCLUSIVE / SELF_COMPARISON`, because TF-IDF was the selected baseline and no challenger was accepted for comparison.
- `overall_acceptance_passed = false`

The internal gate was sample-sufficient under its generic row floor, but the OOS support in model training and validation remained very small. The split supports the conclusion that this run demonstrated a mandatory task-floor failure; it does not support a precise estimate of internal OOS generalization.

## Confirmatory results — frozen 80 OOS / 320 in-scope sample

| Metric | TF-IDF | E5 |
|---|---:|---:|
| OOS true support | 80 | 80 |
| Predicted OOS | 0 | 0 |
| OOS true positives | 0 | 0 |
| OOS false negatives | 80 | 80 |
| OOS recall | **0.000** | **0.000** |
| 95% Wilson CI for OOS recall | [0.000, 0.0458] | [0.000, 0.0458] |
| OOS precision | undefined (`null`) | undefined (`null`) |
| OOS F1 | 0.000 | 0.000 |
| In-scope false OOS predictions | 0 / 320 | 0 / 320 |
| In-scope FPR | 0.000 | 0.000 |
| 95% Wilson CI for in-scope FPR | [0.000, 0.01186] | [0.000, 0.01186] |
| False OOS rejections per 1,000 in-scope examples (observed) | 0 | 0 |
| Frozen primary recall/precision floors | FAIL | FAIL |

**Interpretation:** zero FPR here is not evidence of a good OOS detector. Both models made zero OOS predictions and missed all 80 OOS examples. They achieved zero false OOS rejections by never rejecting any input as OOS. OOS precision is undefined because no OOS labels were predicted; it is not a measured zero.

### Coverage / abstention at fixed maximum-probability thresholds

| Max confidence threshold | TF-IDF coverage | TF-IDF abstention | TF-IDF selective accuracy | E5 coverage | E5 abstention |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 34.5% | 65.5% | 97.10% | 0% | 100% |
| 0.60 | 23.0% | 77.0% | 98.91% | 0% | 100% |
| 0.70 | 15.0% | 85.0% | 100% | 0% | 100% |
| 0.80 | 9.5% | 90.5% | 100% | 0% | 100% |
| 0.90 | 1.0% | 99.0% | 100% | 0% | 100% |
| 0.95 | 0% | 100% | undefined | 0% | 100% |

OOS rejection recall remained 0 at all points. The very high selective accuracy of TF-IDF at high thresholds is accompanied by extreme abstention and is not an OOS-detection success. E5 had no examples at or above the 0.50 max-confidence threshold.

`predict_proba` has not been independently calibrated. The fixed sweep is a report-only ranking diagnostic, not a calibrated selective-classification policy; thresholds were not chosen on this confirmatory holdout.

## Decision against frozen D

**D = FAIL.**

Reason: the internal AMORPH path failed the mandatory OOS requirements, and the final selected strategy (TF-IDF) also failed the frozen confirmatory primary floors on the untouched holdout. These are separate failure observations: `business_requirements_passed = false` internally and `primary_point_estimate_pass = false` for TF-IDF on the confirmatory sample. Confirmatory OOS support was 80, above the frozen minimum of 50. E5 was fitted and evaluated; it also predicted zero OOS examples. The structured `D_verdict` reports the internal and confirmatory results independently rather than returning only the first failure reason.

This failure is evidence about the tested AMORPH training/selection path under the frozen protocol. It does not show that TF-IDF/E5 are universally incapable of OOS detection, nor does it test an open-world OOD detector.

## Scientific limitations and next experiment

1. **Train OOS support is a bottleneck.** After reserving 80 OOS examples for confirmation, only 20 remain in fit pool; the internal splitter allocated 7 to training, 3 to validation, 7 to acceptance gate, and 3 to internal test. OOS training support of 7 is insufficiently robust for model development.
2. **The holdout is not operationally representative for in-scope intents.** It is approximately class-balanced with 2–3 examples per intent. It cannot provide reliable per-intent intervals or a production-weighted in-scope FPR. A later evaluation needs a predeclared representative intent mix, with sufficient support for each operationally important class.
3. **Both models have a degenerate OOS operating point.** They never predict OOS. A useful next method must address OOS-positive recall while controlling false OOS rejections and abstention, but no threshold should be tuned on this already-used confirmatory holdout.
4. **No semantic near-duplicate guarantee.** Exact normalized duplicates were absent and split groups are hash-based, but AMORPH's near-duplicate audit was skipped above its row cap. Semantic or high-similarity leakage is not ruled out.
5. **No owner-domain evidence.** The run does not establish production readiness, user intent prevalence, acceptable false-rejection burden, or cost savings.

The next development step should not lower the frozen 0.50 floors or reuse this holdout for tuning. It should increase independent OOS training/validation material, design a representative operational in-scope sample and predeclare acceptable false-OOS burden/coverage. A fresh untouched holdout (or independent OOS dataset) is then required for the next confirmatory claim.

**No project defaults were changed, nothing was merged, and Issue #28 remains open.**


## Independent repeat on the corrected report path

A second full workflow completed on the following code commit, which corrected the report extraction for split-indexed OOS support:

- Workflow: [#52489220068](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52489220068)
- Artifact: [#18131487054](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52489220068/artifacts/18131487054)
- Artifact ZIP SHA-256: `364487a39d921d28ca6f55d455e4d96303074047f46c83b7208087502556bfc6`
- Code SHA: `ef9bae120d3ddcbeb6e62f2308039f8d6b338d61`
- Workflow execution: SUCCESS; tests and compile succeeded.

The repeat returned the same scientific result: D=FAIL, final strategy TF-IDF, `business_requirements_passed=false`, both TF-IDF and E5 with OOS recall 0/80, no predicted OOS examples, undefined OOS precision, and in-scope FPR 0/320. The corrected report now directly records internal OOS support by split: train=7, validation=3, acceptance_gate=7, internal_test=3. E5 evaluation error list is empty; it was successfully evaluated.

This is a technical repeat on the same pinned source, frozen split seed and same confirmatory holdout, **not an independent second holdout** and not additional statistical sample size. It verifies repeatability/provenance of the runner and confirms the result is not caused by the earlier report-field extraction defect. Do not count it as a new independent scientific replication.


### Final repeat with explicit split-support extraction

A third workflow execution (the second full run after the initial result) used code SHA `15e3907013a469553e86e5d80892a80b65e7c904` and verifies the corrected helper plus its tests:

- Workflow: [#52489237336](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52489237336)
- Artifact: [#18131601977](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52489237336/artifacts/18131601977)
- Artifact ZIP SHA-256: `755d8d0d0cb1e592f704c82a1822285424d93f811f200728d580b245f4de958e`
- Unit tests, compile and benchmark runner: successful.
- `oos_support_by_internal_split`: `{"train":7,"validation":3,"acceptance_gate":7,"test":3}`.
- `confirmatory_evaluation_errors`: empty (E5 prediction/evaluation succeeded).
- D: **FAIL**, selected strategy TF-IDF, internal business requirements false; both TF-IDF and E5 continue to have 0/80 OOS recall and undefined OOS precision.

This is another repeat of the same pinned source, seed and holdout, not a new independent sample. It verifies the final reporting path, not additional generalization evidence.


## Grok follow-up fixes and final exact-head verification

After the independent ACCEPT_WITH_CHANGES review, the research branch was updated to:
- report the selected strategy's confirmatory primary result independently from the internal AMORPH business result in D_verdict;
- preserve a concrete failure_reasons list and return INCONCLUSIVE when confirmatory support is insufficient or E5 is unavailable;
- populate per-label train_split_support from AMORPH's actual train partition (OOS=7), while reporting fit-pool support separately (OOS=20);
- correct the generic data.py warning so skipped similarity audit is not confused with group-aware splitting;
- add regression tests for the D verdict, actual train support, and warning/split distinction.

Final full workflow on the current research branch head 48e0657477d6b2ba29afe4b2404e6fa65a24c547:

- Workflow: [#52497701370](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52497701370)
- Artifact: [#18135401709](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52497701370/artifacts/18135401709)
- Artifact ZIP SHA-256: 28e37a6fa4858c7b8c15a244ad1fbb6c5b47a32846cb6e91f5ac7d5ccf2433d5
- Unit tests: **96 passed**; package/script compilation: passed; frozen benchmark execution and artifact upload: passed.
- Push CI: [#52497701733](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52497701733) — SUCCESS.
- PR CI: [#52497707559](https://github.com/AlexeyXA/amorph-autotrainer-v0.1/actions/runs/52497707559) — SUCCESS.

The final artifact confirms:
- Structured D_verdict = FAIL, with both internal_validation_or_acceptance_gate_requirement_failure and selected_strategy_confirmatory_primary_floor_failure.
- confirmatory_oos_support = 80 (frozen minimum 50); confirmatory_primary_pass = false.
- Internal OOS split remains train=7, validation=3, acceptance_gate=7, test=3; fit_pool_oos_support = 20, actual_train_split_oos_support = 7.
- Per-label OOS train_split_support = 7; both TF-IDF and E5 remain at OOS recall 0/80, predicted OOS 0, precision null, and FPR 0/320.
- NFKC audit: 15,100 unique texts, 0 duplicates.
- The corrected audit warning says only that similarity-based near-duplicate auditing was skipped. The group-aware MILP split is recorded as optimal across 14,700 group IDs.

This is a **code/report verification rerun on the same pinned source, seed and confirmatory holdout**, not an independent experiment or new sample size. It does not justify tuning against this holdout, a claim of open-world OOD detection, or a production-readiness claim. No thresholds, model-selection defaults, or main-branch code were changed.
