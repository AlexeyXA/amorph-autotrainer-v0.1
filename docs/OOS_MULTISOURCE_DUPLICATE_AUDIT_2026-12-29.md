# Multi-source OOS exact-duplicate and group-identity audit

Date: 2026-12-29  
Branch: `research/oos-source-registry-20261229`  
Status: read-only audit; no training, model selection, data ingestion into the project, or split assignment.

Machine-readable results: `data/manifests/oos_duplicate_audit.v0.1.json`.

## Method

All comparisons used one exact normalization: Unicode NFKC, lowercase, collapse consecutive whitespace, trim; punctuation is retained. The audit compares exact normalized strings and source group identifiers only. It does **not** test paraphrases, semantic near-duplicates, embeddings, translations, or intent equivalence.

The source files were read at the pinned commits listed in `oos_source_registry.v0.1.json`. HINT3's upstream test files were accessed solely to check cross-split leakage; that test partition must no longer be described as a blind, untouched holdout.

## Findings

### CLINC `data_full` vs `data_oos_plus`

Both artifacts contain exactly the same 15,000 in-scope training utterances in the same order. Their OOS training portions are not independent and `data_oos_plus` is not a strict superset:

- `data_full`: 100 unique OOS training texts.
- `data_oos_plus`: 250 unique OOS training texts.
- 99 OOS texts occur in both.
- 151 are new in `data_oos_plus`.
- One `data_full` OOS text is absent from `data_oos_plus`.

**Disposition:** never concatenate the two artifacts or count them as separate evidence. Select one explicitly versioned source for development, after resolving the license discrepancy already recorded in the source registry.

### SLURP train vs CLINC

SLURP train has 11,514 rows and 11,502 unique normalized utterances (12 duplicate rows beyond the unique set).

There are **102 exact row-level matches** with CLINC's 15,000 in-scope training utterances, spanning 26 SLURP intent strings. No exact matches were found against CLINC's 100 `oos_train` examples.

The largest collision groups by SLURP intent are `datetime_query` (26), `weather_query` (9), `general_joke` (8), `music_query` (7), and `general_greet` (6). The full per-intent counts are in the JSON audit and the companion intent inventory.

**Disposition:** the 102 collided rows must be excluded from any OOS pool or mapped to an in-scope analogue. This is row-level evidence, not proof that all remaining SLURP intents are semantically OOS. Absence of exact string collision is not semantic independence.

### HINT3 v1 train/test and bot identity

Observed normalized-text counts:

| Partition | Rows | Unique texts | Duplicate rows beyond unique |
|---|---:|---:|---:|
| Train | 1,399 | 1,371 | 28 |
| Test | 2,371 | 2,306 | 65 |

There are **19 distinct exact normalized texts shared between the original train and test partitions**. Across all six files, 29 duplicate-text groups occur across more than one bot. An independent second pass found 12 HINT3 train rows matching CLINC in-scope, 11 rows matching SLURP train, and zero matching CLINC OOS. Four HINT3 row identities match both CLINC and SLURP; therefore the union is **19 distinct HINT3 train rows** across 18 distinct normalized text strings. The HINT3 test files had four exact matches to SLURP train and one to CLINC in-scope.

#### HINT3 train cross-source overlap correction

The original machine audit incorrectly reported zero HINT3 train rows matching CLINC/SLURP. A separate raw-file check at the exact pinned revisions found:

| HINT3 bot | Rows matching CLINC in-scope | Rows matching SLURP train | Rows matching both | Distinct affected rows |
|---|---:|---:|---:|---:|
| curekart | 0 | 1 | 0 | 1 |
| powerplay11 | 9 | 8 | 3 | 14 |
| sofmattress | 3 | 2 | 1 | 4 |
| **Total** | **12** | **11** | **4** | **19** |

There are 18 distinct normalized strings across these 19 rows because the phrase 'order status' appears twice in HINT3 train. Exact row references below use the 1-based CSV line number including the header:

| Bot | Pinned train CSV | CSV lines | Match |
|---|---|---:|---|
| curekart | dataset/v1/train/curekart_train.csv | 151 | SLURP train |
| powerplay11 | dataset/v1/train/powerplay11_train.csv | 94, 399, 402, 404, 415, 449 | CLINC in-scope |
| powerplay11 | dataset/v1/train/powerplay11_train.csv | 446, 447, 450, 451, 455 | SLURP train |
| powerplay11 | dataset/v1/train/powerplay11_train.csv | 452, 453, 454 | Both CLINC in-scope and SLURP |
| sofmattress | dataset/v1/train/sofmattress_train.csv | 265, 278 | CLINC in-scope |
| sofmattress | dataset/v1/train/sofmattress_train.csv | 213 | SLURP train |
| sofmattress | dataset/v1/train/sofmattress_train.csv | 271 | Both CLINC in-scope and SLURP |

Most rows are short generic greetings/acknowledgements/negation (for example 'hello', 'hi', 'thanks', 'yes', 'good morning'). The remaining rows include generic or domain-specific phrases such as 'price', 'order status', 'where is my order', and 'where do you live'. These exact matches **must be retained in the lexical overlap audit**, but they do not by themselves prove data copying, shared lineage, semantic-equivalent labels, or a train/test leak. They require source/intent-level adjudication rather than automatic quarantine.

The initial reported value '0' is superseded. An intermediate 22-row estimate was also corrected: the row-level category counts are 12 CLINC matches + 11 SLURP matches - 4 row identities present in both = **19 distinct HINT3 rows**.

Some cross-split repetitions cross bot boundaries and even labels, for example:
- `powerplay11` train `CHAT_WITH_AN_AGENT` vs `curekart` test `CHAT_WITH_AGENT`;
- `powerplay11` train `CHAT_WITH_AN_AGENT` vs `sofmattress` test `LEAD_GEN`;
- `sofmattress` train `LEAD_GEN` vs `curekart` test `ORDER_TAKING`.

All 19 source file/row/label references are stored in the machine-readable audit or can be re-derived from the pinned CSV files. These examples show why bot identity and original partition must remain explicit.

**Disposition:** do not mix the official HINT3 train/test partitions. The test partition is exposed to this leakage audit and is not a blind confirmatory holdout. For any later custom split, deduplicate normalized text globally and preserve bot identity; quarantine all train/test text collisions. Keep label decisions bot-scoped unless independent adjudication supports a cross-bot mapping.

### Taskmaster-2 conversation identity

The seven pinned JSON arrays contain **17,304 records but only 17,289 unique `conversation_id` values**. Fifteen identifiers occur twice: two in hotels, nine in movies, one in music, and three in sports. Each repeated pair shares an `instruction_id`, but the two records are not identical; they should be treated as conflicting/variant records for one group, not as 30 independent dialogues.

| Domain file | JSON records | Unique conversation IDs | Repeated-ID records |
|---|---:|---:|---:|
| flights | 2,481 | 2,481 | 0 |
| food-ordering | 1,050 | 1,050 | 0 |
| hotels | 2,357 | 2,355 | 2 |
| movies | 3,056 | 3,047 | 9 |
| music | 1,603 | 1,602 | 1 |
| restaurant-search | 3,276 | 3,276 | 0 |
| sports | 3,481 | 3,478 | 3 |
| **Total** | **17,304** | **17,289** | **15** |

The audit extracted 157,516 USER turns. There are 101,676 unique normalized user-turn strings; 55,840 rows repeat an already-seen text, across 7,179 repeated text groups. These repeated turns include generic utterances and must not be interpreted as duplicated dialogues by themselves.

No exact normalized USER-turn matches were found between Taskmaster-2 and CLINC train/OOS, SLURP train, or HINT3 train.

**Disposition:** resolve the 15 repeated `conversation_id` variants before counting or splitting. Keep each conversation ID indivisible. Do not randomly split individual user turns.

## Ingestion and holdout rules derived from the audit

1. Preserve all upstream source splits and source-specific grouping keys. The parent dialogue, not an extracted turn, is the split unit for SGD/Taskmaster.
2. Build a global exact-text collision graph after normalization. A normalized text that appears in more than one intended split must remain in one split or be quarantined; it cannot silently cross train/validation/confirmatory boundaries.
3. Preserve bot identity for HINT3. Cross-bot text or label matches do not establish equivalent intent semantics.
4. Remove or adjudicate the 102 SLURP rows that exactly collide with CLINC in-scope train before assigning any SLURP sample to OOS.
5. Never infer OOS solely from a source or domain name. Confirm the intent mapping against CLINC's supported-intent taxonomy.
6. Do not use any of the exposed CLINC confirmatory material for threshold selection. A new confirmatory group must be frozen from independent source/domain groups before model evaluation.

## Audit limitations and remaining blockers

- Exact normalized matching only; fuzzy/semantic duplicates and paraphrases remain untested.
- SGD utterance files were not fetched or compared; only schemas were pinned and inspected.
- HWU and Banking77 cross-source exact/near-duplicate scans remain outstanding.
- The MASSIVE official archive was not downloaded; its English en-US lineage is SLURP-derived.
- Bavard remains a lineage index, not independent evidence; upstream derivative subset and license conflicts remain unresolved.
- HINT3 ODbL/DBCL and CLINC license/version issues remain legal/provenance gates.

**Decision:** this audit improves provenance and identifies concrete quarantine/grouping requirements. It does not authorize ingestion, training, or a new confirmatory run. The 384-row intent inventory remains provisional; Grok's independent review and owner adjudication are still required.
