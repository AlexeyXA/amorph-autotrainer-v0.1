# Pinned-source exact duplicate audit v1.0

Status: research utility only. It does not download data, ingest data into AMORPH, change model defaults or train a model.

## Purpose

The multi-source OOS experiment must not treat a copied, repackaged or re-labelled utterance as an independent example. It must also keep dialogue/session groups intact when a new experiment split is assigned. The audit utility checks those constraints on a canonical JSONL export and verifies that every row points to a file and license entry pinned in \`data/manifests/oos_source_registry.v0.1.json\`.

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

## What is not checked

- No semantic or near-duplicate detection. Character/embedding similarity requires a separately pre-registered method and human adjudication; it must not be silently treated as a duplicate label.
- No automatic row deletion, relabelling or split assignment.
- No proof of semantic independence merely because exact texts differ.
- No guarantee that the selected in-scope/OOS taxonomy is correct.
- No license interpretation; the registry license decision must be resolved by the project owner/legal review.
- No training or benchmark execution.

## Reproducible SGD train-only download and audit

\`amorph_autotrainer/pinned_source_download.py\` and \`scripts/audit_sgd_train_only.py\` provide a single bounded runner:

1. Validate the registry's SGD source record, exact \`train/schema.json\` pin, all 127 contiguous \`train/dialogues_001.json\` through \`dialogues_127.json\` pins, the aggregate byte total and the pinned train tree SHA.
2. Materialize only SGD train payloads plus the exact pinned comparison inputs: CLINC \`data_full.json\`, SLURP \`train.jsonl\`, and the three HINT3 v1 train CSVs.
3. Stream each file from its immutable repository commit, verify byte size, Git blob SHA-1 and raw SHA-256, and delete partial/mismatching files.
4. Parse the source in memory and emit only counts, hashes, source IDs, dialogue references and overlap metadata. No raw utterances or source payload files are written to the report or uploaded as workflow artifacts.

The dedicated workflow \`.github/workflows/sgd-source-audit.yml\` runs on PRs into the research source-registry branch or via manual dispatch. The raw source files live only in the ephemeral runner temp directory. The sole uploaded artifact is \`sgd-train-only-audit.json\`, retained for seven days. The workflow does not download SGD official dev/test dialogue payloads and does not ingest rows into AMORPH or train a model.

The first real run against the exact pinned revision processed 127 dialogue shards plus schema and three pinned comparison families (133 files, 454,669,100 bytes total). It parsed 16,142 dialogues and 164,982 USER turns, found 118,261 unique normalized USER texts and 9,297 exact duplicate-text groups. All 16,142 dialogue IDs were unique. The audit found 9,212 duplicate-text groups spanning multiple dialogues and 1,410 repeat rows within dialogues. These are source-text statistics, not an instruction to delete repeated turns.

The first run also found exact overlaps with CLINC in-scope, HINT3 train and SLURP train, but no CLINC OOS train text matches. Those totals remain exact-string counts only. **Service-level attribution from the first report is superseded**: the initial fallback assigned turns without an \`INFORM_INTENT\` to every service in their parent dialogue, which can over-attribute multi-service dialogues. The parser now attributes overlaps only to \`frame.service\` values on that particular USER turn and separately counts rows with no service frame. The corrected report must be used for all service-specific overlap conclusions.

The first report's summary: 26 observed services / 16 domains; 52 observed service-intent pairs vs 53 declared in the train schema; 37 observed domain-intent pairs vs 38 declared. These counts should be rechecked against the rerun after the frame-service attribution correction. The report contains no utterance text.

## Run

\`\`\`bash
python scripts/audit_source_duplicates.py \\
  --manifest data/manifests/oos_source_registry.v0.1.json \\
  --rows /path/to/canonical_source_rows.jsonl \\
  --report /path/to/source_duplicate_audit.json
\`\`\`

The script exits non-zero for invalid or unpinned input. A completed report can still have \`gate_status: BLOCKED\`: duplicates require quarantine/adjudication, and a missing or partial experiment split does not prove group isolation. Do not treat successful script execution as permission to train.

## Current status

The canonical multi-source row export does not yet exist. The source registry currently records 25 files with raw SHA-256, exact byte-size and Git blob SHA-1 rechecks. The SGD train dialogue payloads are separately pinned by Git blob and byte size across 127 shards; the train-only runner computes their raw SHA-256 during each execution. The MASSIVE official release archive remains unhashed. The canonical multi-source row export and full duplicate/group audit remain outstanding.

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
