# Pinned-source exact duplicate audit v1.0

Status: research utility only. It does not download data, ingest data into AMORPH, change model defaults or train a model.

## Purpose

The multi-source OOS experiment must not treat a copied, repackaged or re-labelled utterance as an independent example. It must also keep dialogue/session groups intact when a new experiment split is assigned. The audit utility checks those constraints on a canonical JSONL export and verifies that every row points to a file and license entry pinned in \`data/manifests/oos_source_registry.v0.1.json\`.

The source registry may also contain an explicitly marked metadata-only lineage record (currently Bavard, role `lineage_index_only_not_independent`) without a `files` array. The duplicate auditor skips that record when building raw-file pins: it cannot authorize a canonical row, and it is not treated as an independent export source. All other source records must have a valid `files` list; missing or malformed lists fail closed.

## Canonical JSONL contract

One JSON object per utterance/turn. Required keys:

| Field | Meaning |
|---|---|
| \`source_id\` | Exact \`source_records[].id\` from the registry |
| \`repository\`, \`commit\` | Exact source repository and immutable commit |
| \`file_path\` | Exact path in the pinned source commit |
| \`raw_file_sha256\` | SHA-256 of raw bytes, matching the registry |
| \`license\` | Exact license statement copied from the registry |
| \`original_split\` | Original dataset partition, never overwritten |
| \`domain\`, \`intent\` | Original source taxonomy; empty string only when absent |
| \`row_id\` | Stable row/utterance identifier, unique within the pinned file |
| \`group_id\` | Stable, namespaced parent group (dialogue, conversation, session, bot/source group, or row for ungrouped records) |
| \`lineage_id\` | Stable identifier for the upstream source lineage |
| \`text\` | Utterance text used only in-memory to derive hashes |

Optional \`experiment_split\` records the new proposed split assignment (for example \`train\`, \`validation\`, \`acceptance_gate\`, \`confirmatory\`). If it is absent, exact duplicates are still audited but group isolation is reported as unproven and the gate remains blocked.

Taskmaster-2 exports additionally preserve `instruction_id` as optional source metadata. It references conversation-level user/agent scenario-instruction files; it is not an utterance-level intent label, so Taskmaster rows use an empty `intent`. This metadata is not a required canonical JSONL field.

The \`group_id\` must be stable and namespaced within its lineage. For dialogue corpora, all turns from a conversation share the same group ID. For HINT3, bot identity must be retained; whether bot-level grouping is feasible for a four-way split is a separate design decision, not something this tool invents. For ungrouped single-utterance corpora, use a stable row-level group ID rather than a random split assignment.

## Source-split and parent-group safeguards

The audit fails closed on two additional boundary mistakes:

- A row from an original source \`test\` partition may only be assigned to \`confirmatory\`, \`holdout\`, \`reserved\`, \`source_test\`, \`official_test\` or \`test\`. It cannot be reassigned to fit, validation or the acceptance gate.
- Original \`dev\` / \`devel\` / \`validation\` / \`eval\` / \`holdout\` partitions cannot be mapped into experiment \`train\` / \`training\` / \`fit\`.
- A parent group identified by \`(lineage_id, group_id)\` may not span more than one original source split, even where all rows are assigned to the same experiment split.
- Unicode NFKC-only compatibility collisions are separately counted and block the gate pending review; they are not silently merged into primary exact duplicates.

These rules preserve the original source partition and parent-dialogue boundary. They do not decide whether a source's dev or test partition is legally or scientifically eligible as a new confirmatory cohort; that source-specific decision must be pre-registered.

## Authorization and CLI exit codes

The audit separately reads `ingestion_authorized` from the source manifest. Unless it is explicitly `true`, the report includes `source_manifest_ingestion_not_authorized` and the gate remains `BLOCKED`. A successful exact-duplicate/group-isolation audit is not permission to ingest or train.

A non-empty `experiment_split` must use a recognized value: `train`, `training`, `fit`, `validation`, `valid`, `dev`, `devel`, `acceptance_gate`, `gate`, `confirmatory`, `holdout`, `reserved`, `source_test`, `official_test`, `test`, or `internal_test`. An unknown spelling is invalid input and fails closed.

CLI exit codes:
- `0`: audit completed and `gate_status == PASS`.
- `2`: invalid, malformed or unpinned input.
- `3`: audit completed, but `gate_status == BLOCKED`.

The JSON report is still emitted for exit code 3 so blockers can be inspected. Automation must not treat a completed audit as a passing gate.

## What is checked

1. Every row must match an exact source ID, repository, commit, file path, raw SHA-256 and license statement in the pinned manifest. Unhashed files are rejected.
2. Required provenance fields, row IDs and non-empty text are validated. Duplicate row IDs fail closed.
3. Primary exact duplicates use the same conservative normalization as AMORPH: whitespace collapse, strip and casefold.
4. A secondary Unicode NFKC normalization flags compatibility-character collisions separately; it does not silently replace the primary result.
5. Duplicate groups are classified by source, lineage, original split, experiment split and per-source intent disagreement.
6. A lineage/group identity appearing in more than one experiment split is flagged as group leakage.
7. Reports contain SHA-256 keys and bounded provenance samples, never raw utterance text.

## Canonical exporter and duplicate-audit adversarial checks

The canonical SGD exporter now parses the pinned \`train/schema.json\` into an explicit service and service-intent inventory before reading the dialogue shards. It rejects malformed schema entries, duplicate service/intent definitions, any dialogue service absent from the schema, any frame service absent from the schema or the parent dialogue's declared service list, and any \`INFORM_INTENT\` pair absent from that service's schema. It also tracks all train-shard \`dialogue_id\` values globally and rejects duplicates across shard boundaries.

The duplicate auditor independently reconstructs group identities from canonical row provenance for the six supported adapters:
- CLINC150: row-level group derived from \`train/oos_train\` row ID.
- Banking77: row-level group derived from train CSV row ID.
- SLURP: row-level group derived from source \`slurp_id\`, retaining the shared SLURP/HWU lineage namespace.
- HINT3: bot-level parent group reconstructed from the train CSV filename; rows cannot silently be assigned to different bot groups.
- SGD: indivisible \`dialogue_id\` reconstructed from row ID; a forged per-turn group ID is rejected.
- Taskmaster-2: indivisible \`conversation_id\` reconstructed from row ID; a forged per-turn group ID is rejected.

These checks run in addition to raw file pin/provenance checks, duplicate-row identity validation and parent group split isolation. They do not prove semantic independence or intent-taxonomy correctness.

Atomic export publication now uses a same-directory hard link from the completed temporary file to the final target. This fails atomically if another process creates the target after the initial existence check, rather than allowing a replacement operation to overwrite a concurrently-created file. The temporary file is removed on failure.

Adversarial CI at PR #35 HEAD \`7094ef73e16c46350139fb96fa6d040ff3080c8b\` passed **174 tests** (3 warnings); package compilation, CLI smoke and read-only export preflight also passed. Synthetic regression cases cover schema/intent mismatch, duplicate dialogue IDs across SGD shards, forged SGD/Taskmaster parent groups, malformed manifest roots and concurrent output creation.

## What is not checked

- No semantic or near-duplicate detection. Character/embedding similarity requires a separately pre-registered method and human adjudication; it must not be silently treated as a duplicate label.
- No automatic row deletion, relabelling or split assignment.
- No proof of semantic independence merely because exact texts differ.
- No guarantee that the selected in-scope/OOS taxonomy is correct.
- No license interpretation; the registry license decision must be resolved by the project owner/legal review.
- No training or benchmark execution.

## Hash-only cross-source fingerprint manifest

The machine-readable file data/manifests/sgd_train_comparison_hashes.v0.1.json stores SHA-256 fingerprints of unique normalized text values, not the utterance strings themselves. It contains 15,000 CLINC in-scope train fingerprints, 100 CLINC OOS train fingerprints, 11,502 unique SLURP train fingerprints, and 1,371 unique HINT3 v1 train fingerprints. Its 127 SGD train-shard entries now include raw SHA-256, Git blob SHA-1 and byte size. The corresponding source-file revisions, licenses and authoritative raw-SHA pins remain defined by oos_source_registry.v0.1.json.

A set-level recomputation from this hash manifest gives: CLINC in-scope intersect SLURP = 102; CLINC in-scope intersect HINT3 = 11; SLURP intersect HINT3 = 11; CLINC OOS intersects none of those train sets; and CLINC in-scope intersect SLURP intersect HINT3 = 4. Thus, the union of HINT3's unique texts appearing in CLINC in-scope or SLURP is 18. This matches the earlier row-level HINT3 audit's 18 distinct normalized texts across 19 affected train rows (four row identities matched both CLINC and SLURP). These set intersections independently corroborate the source-lineage findings without re-publishing raw text.

SHA-256 fingerprints are not anonymization: short public utterances may be recovered by dictionary matching. This manifest is appropriate only for these already-public source corpora and should not be used to publish hashes of private or user-generated utterances.

`amorph_autotrainer/fingerprint_audit.py` and `scripts/audit_fingerprint_manifest.py` validate the hash-only manifest before the large source download. They require 127 contiguous SGD train shard entries, valid sorted unique SHA-256 sets, valid schema inventories, and exact agreement between the manifest's SGD commit/tree and all 127 shard paths, Git blob SHAs, raw SHA-256 values and byte sizes in `oos_source_registry.v0.1.json`, plus each comparison dataset's pinned commit, license and source file integrity pins. The report contains only cardinalities and set-intersection counts; it does not print individual fingerprints. The latest preflight cross-check matched 127/127 SGD dialogue-shard raw SHA-256, Git blob and byte-size pins; the train schema pin; and all six dataset file references (five unique source files) against the authoritative source registry. Synthetic tests cover valid intersections, malformed hashes, duplicate/unsorted fingerprints, missing shards, schema inconsistencies, missing raw-SHA pins, and cross-manifest pin drift.

## Raw-source fingerprint recomputation (2026-12-29)

The fingerprint manifest is no longer accepted on schema and registry cross-checks alone. The train-only runner passes the same manifest into \`audit_sgd_train\`; after downloading and verifying the pinned CLINC, SLURP and HINT3 train files, the parser independently recomputes all four SHA-256 text sets from raw bytes and requires exact set equality with the hash-only manifest. A mismatch in even one fingerprint fails the source audit. The same raw-derived sets are used to recalculate pairwise, triple and union intersections; no individual fingerprints are emitted.

The first successful raw-source recomputation was workflow run **#52524384504**, artifact **#18145742058**, code HEAD \`027d950d15c3ea0145ee28792cc68abfe1a11798\`. All four sets matched exactly:

| Dataset | Unique normalized texts recomputed | Exact manifest match |
|---|---:|---|
| CLINC in-scope train | 15,000 | Yes |
| CLINC OOS train | 100 | Yes |
| SLURP train | 11,502 | Yes |
| HINT3 v1 train | 1,371 | Yes |

The intersections independently recomputed from those raw-derived sets were: CLINC in-scope–SLURP 102; CLINC in-scope–HINT3 11; SLURP–HINT3 11; triple intersection 4; HINT3 in CLINC in-scope ∪ SLURP 18; all CLINC OOS intersections 0. These equal the separate hash-only preflight output. Thus the manifest's set contents and intersection counts are content-verified against the pinned raw files, not merely syntactically valid.

The workflow artifact ZIP contained exactly two JSON reports: \`sgd-train-only-audit.json\` and \`sgd-fingerprint-audit.json\`. It contained no source payloads, raw utterances or individual text fingerprints. The raw sources remained in the ephemeral GitHub runner directory.

## Reproducible SGD train-only download and audit

\`amorph_autotrainer/pinned_source_download.py\` and \`scripts/audit_sgd_train_only.py\` provide a single bounded runner:

1. Validate the registry's SGD source record, exact \`train/schema.json\` pin, all 127 contiguous \`train/dialogues_001.json\` through \`dialogues_127.json\` pins, the aggregate byte total and the pinned train tree SHA.
2. Materialize only SGD train payloads plus the exact pinned comparison inputs: CLINC \`data_full.json\`, SLURP \`train.jsonl\`, and the three HINT3 v1 train CSVs.
3. Stream each file from its immutable repository commit, verify byte size, Git blob SHA-1 and raw SHA-256, and delete partial/mismatching files.
4. Parse the source in memory and emit only counts, hashes, source IDs, dialogue references and overlap metadata. No raw utterances or source payload files are written to the report or uploaded as workflow artifacts.

The dedicated workflow \`.github/workflows/sgd-source-audit.yml\` runs on PRs into the research source-registry branch or via manual dispatch. The raw source files live only in the ephemeral runner temp directory. The uploaded workflow artifact ZIP contains exactly two aggregate JSON reports, \`sgd-train-only-audit.json\` and \`sgd-fingerprint-audit.json\`, retained for seven days. The workflow does not download SGD official dev/test dialogue payloads and does not ingest rows into AMORPH or train a model.

The latest verified train-only run #52523903758 (artifact #18144569230, code HEAD `a828b7a0b0654a3f91c9939ddc42c16d4b81f00b`) processed 127 dialogue shards plus schema and three pinned comparison families (133 files, 454,669,100 bytes total). All 127 SGD shard downloads were checked against pre-existing raw-SHA pins, Git blob SHA-1 and byte size. It parsed 16,142 dialogues and 164,982 USER turns, found 118,261 unique normalized USER texts and 9,297 exact duplicate-text groups. All 16,142 dialogue IDs were unique. The audit found 9,212 duplicate-text groups spanning multiple dialogues and 1,410 repeat rows within dialogues. These are source-text statistics, not an instruction to delete repeated turns.

The corrected train-only run found exact overlaps with CLINC in-scope, HINT3 train and SLURP train, but no CLINC OOS train text matches. These are exact normalized-string matches only; they do not prove semantic leakage, source copying, or intent equivalence. **Service-level attribution from the first report is superseded**: its fallback assigned turns without an INFORM_INTENT to every service in their parent dialogue. The corrected parser uses only frame.service values on that specific USER turn and separately reports un-attributed and multi-service rows.

Corrected overlap results:

| Comparison set | Matching USER-turn rows | Unique normalized texts | Affected SGD dialogues | Generic-phrase rows | Non-generic rows | Rows with multiple frame services |
|---|---:|---:|---:|---:|---:|---:|
| CLINC in-scope train | 1,094 | 49 | 938 | 930 | 164 | 19 |
| CLINC OOS train | 0 | 0 | 0 | 0 | 0 | 0 |
| HINT3 v1 train | 446 | 7 | 408 | 445 | 1 | 18 |
| SLURP train | 19 | 8 | 19 | 18 | 1 | 1 |

No matched row was missing its USER-turn frame service. The generic-phrase heuristic is only a descriptive screen (normalised text length at most 20 characters and at most three whitespace-delimited tokens), not a semantic classifier. In particular, 930/1,094 CLINC matches, 445/446 HINT3 matches and 18/19 SLURP matches satisfy that heuristic. The non-generic matches should be reviewed individually before any OOS use.

The run parsed 16,142 dialogues and 164,982 USER turns. All 16,142 dialogue IDs were unique. It found 118,261 unique normalized USER texts, 9,297 exact duplicate-text groups, 9,212 groups crossing dialogue boundaries and 1,410 repeat rows within dialogues. The total 46,721 repeated excess USER-turn rows equal 45,311 extra dialogue appearances across cross-dialogue duplicate groups plus 1,410 within-dialogue repeats. These are source-text statistics, not an instruction to delete repeated turns.

The train partition included 26/26 schema services and 16/16 schema domains. It observed 52 of the 53 declared service-intent pairs and 37 of the 38 declared domain-intent pairs. The schema pair Movies_1::BuyMovieTickets was not observed in the train USER-turn INFORM_INTENT actions; this is a train-partition observation, not proof that the intent is absent from dev/test. The report contains no raw utterance text.

## Canonical source-row exporter (authorization-gated)

\`amorph_autotrainer/canonical_export.py\`, \`scripts/export_canonical_rows.py\` and \`tests/test_canonical_export.py\` add the next controlled export stage. This is a utility implementation only; it has **not** been run against the real datasets and no canonical utterance JSONL has been generated.

The exporter fails closed before touching source files or creating an output directory unless all of the following hold:

1. Top-level \`ingestion_authorized\` is explicitly \`true\`.
2. Top-level \`training_started\` is explicitly \`false\`.
3. Every requested source record has \`export_authorized: true\` and \`license_review_status: "approved"\`.
4. Each selected file is pinned by exact repository commit, Git blob SHA-1, raw SHA-256 and byte size; all four are verified before parsing.
5. The selected source has a reviewed adapter and explicit train/source-partition policy.

Supported adapter contracts are deliberately limited: CLINC150 \`data_full\` train + \`oos_train\`; Banking77 train only; SLURP text train only; HINT3 v1 train CSVs with bot identity kept as the indivisible parent group; SGD train only with \`dialogue_id\` as parent group and USER turns only; Taskmaster-2 domain files with \`conversation_id\` as parent group and USER turns only. Taskmaster-2 `instruction_id` is preserved as optional scenario metadata and `intent` is left empty: the upstream TM-2 README defines `instruction_id` as a reference to user/agent instruction files, not a per-utterance intent annotation. Do not treat it as a supervised class label. HWU is intentionally withheld pending reconciliation of the two pinned file variants and its shared lineage with SLURP. CLINC \`data_oos_plus\` is not exported because it overlaps \`data_full\`; MASSIVE has no pinned official payload; Bavard is a derivative lineage index rather than an independent source.

The canonical JSONL carries source ID/repository/commit/file hash/license, original source partition, source domain and intent, optional source-specific metadata (including Taskmaster-2 `instruction_id`), unique row ID, namespaced group ID, lineage ID and utterance text. Grouping policy: SGD = dialogue; Taskmaster-2 = conversation; HINT3 = bot; CLINC, Banking77 and SLURP use stable row/sample IDs, with SLURP and future HWU rows sharing the same lineage namespace. An export is written to a temporary file then atomically renamed; existing output paths are never overwritten. Raw text is necessarily present in an authorized canonical export, so such files must remain controlled and must not be published as audit artifacts.

Before any real source export, run the read-only preflight:

\`\`\`bash
python scripts/export_canonical_rows.py \\
  --manifest data/manifests/oos_source_registry.v0.1.json \\
  --source clinc150_data_full \\
  --source banking77 \\
  --preflight
\`\`\`

The preflight reports global and per-source blockers, verifies that the registry contains complete integrity pins for the selected adapters, and returns exit code 3 while blocked. The live CI preflight on the current registry returns BLOCKED only because global ingestion authorization is false and per-source export/license approvals are absent; all selected adapter file-pin checks pass. It does not open source payload files, create the output directory, or write JSONL. The actual export additionally requires \`--source-root\` and \`--output\`.

**Current authorization remains blocked.** The authoritative registry still has \`ingestion_authorized: false\`; selected source records also lack explicit per-source export approval and approved license-review status. The latest standard CI passed 160 tests (3 warnings), package compile, CLI smoke and the live registry preflight; the latest pin-aware source audit also passed on the same HEAD. The exporter itself has only synthetic test coverage and has not read real source payloads or written a canonical JSONL. Do not change authorization flags merely to run it: license adjudication and owner approval must precede any real export.

## Run

\`\`\`bash
python scripts/audit_source_duplicates.py \\
  --manifest data/manifests/oos_source_registry.v0.1.json \\
  --rows /path/to/canonical_source_rows.jsonl \\
  --report /path/to/source_duplicate_audit.json
\`\`\`

The script exits non-zero for invalid or unpinned input. A completed report can still have \`gate_status: BLOCKED\`: duplicates require quarantine/adjudication, and a missing or partial experiment split does not prove group isolation. Do not treat successful script execution as permission to train.

## Current status

The canonical multi-source row export does not yet exist. The source registry records 25 rechecked source assets plus 127 SGD train dialogue shards with raw SHA-256, exact byte-size and Git blob SHA-1 pins. The train-only runner verifies all three values for every SGD shard on each execution. The MASSIVE official release archive remains unhashed. The canonical multi-source row export and full duplicate/group audit remain outstanding.

## SGD train-payload audit

`amorph_autotrainer/sgd_audit.py` and `scripts/audit_sgd_source.py` provide a read-only audit for the 127 pinned SGD train dialogue shards. They:

- read only `train/schema.json` and `train/dialogues_*.json` from the exact pinned source revision;
- verify each shard's Git blob SHA-1 and byte size, and calculate raw SHA-256;
- preserve `dialogue_id` as the parent group; report repeated IDs, multi-service dialogues, service/domain/intent counts, and within-/cross-dialogue exact text repeats;
- extract USER turns only for cross-source text comparison; SYSTEM turns are not included;
- optionally compare against CLINC `data_full` train/oos_train, SLURP train, and all pinned HINT3 v1 train CSVs after independently checking each comparison file against the registry's raw SHA-256 and Git blob pin;
- write only counts, hashes, service/group references and file pins to the report; raw utterance text is not emitted.

Example (after checking out the exact pinned SGD revision and materializing the other exact pinned train files):

```bash
python scripts/audit_sgd_source.py \
  --manifest data/manifests/oos_source_registry.v0.1.json \
  --source-root /path/to/dstc8-schema-guided-dialogue \
  --clinc-full /path/to/oos-eval/data/data_full.json \
  --slurp-train /path/to/slurp/dataset/slurp/train.jsonl \
  --hint3-train-dir /path/to/HINT3/dataset/v1/train \
  --report reports/sgd_train_exact_audit.json
```

The tool rejects any mismatch against source pins. It does not update the manifest automatically; computed raw SHA-256 values must be reviewed and then explicitly recorded. The pinned SGD train payload is about 439 MB. Official SGD dev/test utterance payloads must not be fetched or used by this train-only task. No data are copied into the repository, and no training, tuning, or split assignment is performed.
