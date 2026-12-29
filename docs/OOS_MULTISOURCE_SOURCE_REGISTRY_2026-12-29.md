# Multi-source OOS source registry v0.1

Date: 2026-12-29  
Branch: research/oos-source-registry-20261229  
Status: source audit only; ingestion and training are not authorized.

## Goal

The CLINC150 confirmatory experiment in PR #33 remains a frozen D=FAIL. This registry prepares a separate multi-source evaluation. It does not change the existing protocol, tune thresholds on the exposed holdout, or authorize model training.

## Source inventory

| Source | Pinned revision | Observed inventory | License evidence | Disposition |
|---|---|---:|---|---|
| CLINC150 data_full | clinc/oos-eval@828f8093932c8fe6ca7936c3d2e52903b1c523de | 15,000 in-scope train rows, 100 OOS train rows, 150 intents | Pinned repository LICENSE says CC BY 3.0; UCI catalog says CC BY 4.0 | Frozen reference only |
| CLINC150 data_oos_plus | same revision | 15,000 in-scope train rows, 250 OOS train rows | Same artifact-level license discrepancy | Development-only same-source expansion; not independent |
| SGD | google-research-datasets/dstc8-schema-guided-dialogue@e852981ae34990f4358979625854259302feaa78 | 16,142 train dialogues; 2,482 dev; 4,201 test; 20 domains; 64 services | CC BY-SA 4.0 | Candidate; preserve dialogue grouping |
| HWU family — AnnotatedData | xliuhw/NLU-Evaluation-Data@f6071b496b17d71e6eb43f543af0707f4ff30557 | 25,716 rows; 54 observed intent labels; 18 scenarios | CC BY 4.0 | Blocked: does not match published 64-intent / 21-domain summary |
| HWU family — raw normalised file | same revision | 25,590 rows; 46 observed labels; 23 scenarios | CC BY 4.0 | Separate artifact/version; do not merge with AnnotatedData |
| Banking77 | PolyAI-LDN/task-specific-datasets@57ec275d8078af65b7731c2a98be812d844a6d6b | 10,003 train rows; 3,080 test rows; 77 labels | CC BY 4.0 | Same-domain fine-grained crosswalk; not generic OOS |
| SLURP text | pswietojanski/slurp@8eb16545762be97ace75334109d73824217311f1 | 11,514 train rows; 91 serialized intents; 18 scenarios | Text CC BY 4.0; audio CC BY-NC 4.0 | Candidate English source; use text only |
| MASSIVE | alexa/massive@f966f21846043aabef9b0f974fa7970027f43738 | >1M utterances; 51/52 languages; 18 domains; 60 intents | Dataset NOTICE says CC BY 4.0 | Multilingual track only; English is SLURP-derived |
| HINT3 v1 | hellohaptik/HINT3@99965c892ea9a6801a87083d3861b0b04c91a4e7 | 1,399 train rows; 108 bot-scoped labels across 3 bots | ODbL 1.0 / DBCL 1.0 | Candidate after license and bot-level mapping review |
| Taskmaster-2 | google-research-datasets/Taskmaster@d92cb6af3005f1dc09c39e75e7daf4a04905e00b | 17,289 dialogs; 7 domains | CC BY 4.0 | Dialogue-level candidate; preserve conversation IDs |
| Bavard NLU Meta-Dataset | bavard-ai/nlu-meta-dataset@aaf7081616bfe0e5fd1360c0122ad46802fdd99e | 84,212 utterances; 78 domains; 1,629 intents | Per-source mixed licensing in derivative pack | Lineage index only; not independent evidence |

## Targeted GPT second-pass crosswalk review (2026-12-29)

The CSV now includes four additional columns: \`gpt_secondary_review_status\`, \`gpt_secondary_recommendation\`, \`gpt_secondary_clinc_labels\`, and \`gpt_secondary_rationale\`. A targeted second pass recorded provisional recommendations for 16 rows. The original \`initial_mapping_status\` and \`candidate_clinc_labels\` fields remain unchanged.

| CSV line | Source / intent | Second-pass recommendation | Reason |
|---:|---|---|---|
| 29 | SGD / Music.LookupMusic | Move to unmapped | Song discovery/recommendation is not the same as song identification or next-track control. |
| 46 | SGD / Payment.MakePayment | Narrow to \`transfer\` | Schema says sending money to friends; \`pay_bill\` is a false additional anchor. |
| 106 | Banking77 / card_payment_wrong_exchange_rate | Narrow to \`exchange_rate\` | Remove \`international_fees\`; a rate error is not itself an international fee. |
| 114 | Banking77 / lost_or_stolen_card | Narrow to \`report_lost_card\` | Keep physical card loss/theft separate from fraud transactions. |
| 116 | Banking77 / pin_blocked | Replace with \`account_blocked\` | Locked-account examples fit better than changing/forgetting a PIN; still provisional. |
| 120 | Banking77 / cancel_transfer | Move to unmapped | Reversing a financial transfer is not initiating a transfer or a generic cancel command. |
| 123 | Banking77 / card_payment_fee_charged | Move to unmapped | Examples are generic card-use fees; CLINC \`international_fees\` is specifically international. |
| 141 | Banking77 / passcode_forgotten | Move to unmapped | App/password recovery is not CLINC factory/settings reset or card PIN change. |
| 159 | Banking77 / receiving_money | Narrow to \`direct_deposit\` | Pinned example is salary receipt; generic transfer is not the same intent. |
| 167 | Banking77 / wrong_exchange_rate_for_cash_withdrawal | Narrow to \`exchange_rate\` | Remove \`international_fees\` as a non-equivalent anchor. |
| 175 | Banking77 / cash_withdrawal_charge | Move to unmapped | Generic ATM fee is not an international transaction fee. |
| 223 | SLURP / datetime_query | Keep composite mapping quarantined for review | The source class mixes date, time and time-zone requests; inspect per-utterance labels. |
| 227 | SLURP / music_query | Narrow to \`what_song\` | Examples ask what is playing / song or artist identity; \`next_song\` is playback control. |
| 256 | SLURP / cooking_query | Keep \`recipe\` provisional; mark low support | Only four pinned training examples; do not treat as powered class. |
| 286 | HINT3 Curekart / PAYMENT_AND_BILL | Move to unmapped | Examples are e-commerce invoices/order payments and deducted funds, not bank/utility bills. |
| 300 | HINT3 Powerplay11 / CHECK_DEPOSIT_STATUS | Narrow to \`transactions\` only | This is a fantasy-sports wallet deposit, not payroll \`direct_deposit\`; \`transactions\` remains weak. |

These are **GPT second-pass recommendations only**, not an independent review. The CSV retains the first-pass mapping intact. Grok must independently confirm, reject or amend each proposal; owner adjudication remains outstanding. No row is approved for training by this section.

## Important lineage and version cautions

1. CLINC data_oos_plus is not a disjoint sample from data_full. It has the same 15,000 in-scope train rows and 250 versus 100 OOS train rows. Do not concatenate the two releases as if they were independent.
2. MASSIVE localizes SLURP. Its English en-US records retain SLURP identifiers and partition lineage. Do not double-count English examples from SLURP and MASSIVE.
3. Bavard aggregates upstream content including CLINC150, SGD, HINT3, HWU64, MultiWOZ and Taskmaster2. It is not a new independent corpus.
4. The two HWU files in the pinned repository have different observed counts. The AnnotatedData CSV has 54 labels / 18 scenarios; the raw normalised CSV has 46 / 23. Both disagree with the published 64 / 21 headline. Keep them separate until reconciled.
5. Banking77 is a detailed banking intent taxonomy, not an OOS dataset as a whole. Some labels are close to CLINC financial/card/transfer intents; others are finer-grained or ambiguous.
6. Taskmaster-2 is dialogue-level Wizard-of-Oz data, not a row-per-intent dataset. Preserve conversation_id and instruction_id. Do not split turns randomly.
7. SGD is multi-turn. Preserve dialogue and service groups. Schemas from train/dev/test were inspected only for intent inventory; official test utterances must stay untouched.

## Initial CLINC overlap rules

The companion CSV records a provisional source-intent crosswalk. Statuses mean:

- IN_SCOPE_MATCH: a plausible CLINC supported intent analogue exists. This does not claim exact annotation equivalence.
- CLEAR_OOS: the source goal is not represented in CLINC's 150 supported intents. This is still a hypothesis pending independent review.
- AMBIGUOUS_QUARANTINE: broad, fine-grained, context-dependent or uncertain labels that must not be used as verified OOS.

Candidate CLINC labels are anchors for human inspection, not automatic relabeling instructions. All rows are GPT-initial only; Grok review is pending. No row is approved for training until two independent reviews and adjudication.

## Completed pinned-file hash audit (2026-12-29)

The raw SHA-256 audit is now complete for **16 files** across SGD (3 schema files), HINT3 v1 (6 train/test bot files) and Taskmaster-2 (7 domain JSON files). Each was fetched at the exact pinned commit, decoded from the GitHub base64 content response, hashed over the raw bytes, and checked against the Git blob SHA recorded in this registry. All 16 returned Git blob SHAs matched the pre-existing pins. The manifest records each raw SHA-256 and exact byte size.

This completes file-level integrity pins for the listed assets; it does **not** make every source eligible for training. In particular, HINT3 still needs a legal/reuse review for ODbL 1.0 / DBCL 1.0, Taskmaster-2 derivative-license conflict in Bavard still needs resolution before any Bavard copy is considered, CLINC's CC BY 3.0 vs UCI CC BY 4.0 discrepancy remains unresolved, and the MASSIVE official S3 archive has not been downloaded or hashed. These 16 files were not ingested into AMORPH and no model was trained.

## Taskmaster-2 raw-hash correction log (2026-12-29)

A later manifest-only commit (\`ce90bc99c8067720636a0fd22dbfb7a7d53adaa1\`) replaced the seven Taskmaster-2 raw SHA-256 values with different digests while preserving the same pinned Git blob SHAs and byte sizes. The values in that commit did not match the previously fetched raw bytes. The earlier raw-byte SHA-256 values have therefore been restored in the manifest, and the mismatching values are retained in \`hash_audit.taskmaster_sha256_revalidation.mismatching_commit_values\` for traceability rather than silently discarded.

For \`TM-2-2020/data/movies.json\`, the file was fetched again at the exact pinned commit. The decoded byte count matched the manifest, the locally calculated Git blob SHA-1 matched GitHub's returned blob SHA, and the SHA-256 reproduced the earlier value. The SHA-256 implementation was also checked against standard single-block and multi-block test vectors. The six other Taskmaster-2 values are the raw-byte calculations from the earlier pinned-file pass; before ingestion, run an independent second implementation over all seven exact pinned files and compare with the manifest. No Taskmaster-2 rows are approved for training by this correction.

## Source-level split and leakage policy

- Keep the existing CLINC seed-42 split and artifact immutable. Never tune on its exposed confirmatory holdout.
- Do not use any official CLINC validation/test rows. data_oos_plus can be considered for development only after license/version selection.
- Group at minimum by source, domain, bot, session, conversation and source ID. A normalized-text hash alone does not control multi-turn or cross-corpus lineage.
- Run exact and near-duplicate checks before splitting, while tracking repackaging lineage (especially Bavard and MASSIVE/SLURP).
- Reserve entire source/domain/session groups for a new untouched confirmatory set.
- For dialogue data, extract user turns under a documented context policy while keeping the parent dialogue as the split group.
- Keep an independently defined in-scope sample. A class-balanced stress sample is not a production-weighted FPR estimate.
- Pre-register OOS precision/recall, false-OOS burden, coverage/abstention, interval-width and sample-size criteria before opening the new confirmatory group.

## Ingestion gate

Every derived row must preserve source_id, repository, commit, file path, Git blob SHA, raw-file SHA-256, license identifier, original split, domain, intent, conversation/group identifier and transformation identifier.

Git blob SHA-1 pins repository object identity but is not a substitute for raw-file SHA-256. Files without a computed raw SHA-256 remain not ingestion-ready.

**Current decision: no data ingestion and no model training.** Next steps are independent Grok review, source/license reconciliation, SHA-256 completion, duplicate/lineage audit and a frozen group-level split.


## Companion exact-duplicate audit

The follow-up read-only exact-text and group-identity audit is recorded in:
- `docs/OOS_MULTISOURCE_DUPLICATE_AUDIT_2026-12-29.md` — methodology, counts, blockers and split policy.
- `data/manifests/oos_duplicate_audit.v0.1.json` — machine-readable findings.
- The 384-row intent inventory has source-specific audit notes, but all labels remain provisional.

Key results: 102 SLURP train rows exactly match CLINC in-scope train; HINT3 has 19 exact normalized texts shared between its original train/test and 29 cross-bot duplicate text groups; Taskmaster-2 has 15 non-identical repeated `conversation_id` records in seven raw JSON arrays. The CLINC `data_oos_plus` OOS list shares 99 of the 100 `data_full` OOS texts and adds 151 new unique texts while omitting one base OOS text.

See the companion audit for the full limitations. Fuzzy/semantic duplicate search is not complete, SGD utterances were not scanned, and the audit does not authorize data ingestion or model training.
