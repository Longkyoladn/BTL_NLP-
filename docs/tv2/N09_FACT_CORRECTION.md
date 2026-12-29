# N09 — Canonical fact correction (draft)

Base: `main@7aa31b5`. E4/M3a/M3b checkpoints, scoring, thresholds, split, and source records unchanged.
Only TV2 canonical fact construction is changed; no TV1, TV3, TV4 or common contract edits.

## Compact project map

Static Python import inspection of the available source snapshot (not Graphify output):
TV1 `data` (14 modules) and `preprocess` (12) → TV2 `models/extractor` (19)
→ TV3 `models/generator` (7) → TV4 `verifier` (4) / `evaluation` (8).
TV5 `pipeline` (3) orchestrates extractor, generator and verifier; consumers use
`schemas/contracts.py`. TV2's evidence/export code also imports TV3's renderer to
enforce the input budget. N09 touches only `evidence.py`, this note and regression tests.

## Changes in order

1. Distinguish aggregate short/long receivables from individual receivable rows.
2. Derive receivables and total debt only when both components share period and unit;
   keep original evidence IDs and Decimal values. Do not assume missing components are zero.
3. Prefer explicit VND alternatives to USD/EUR (no exchange-rate estimation). Recover
   split balance-sheet labels from same-row labels/account codes and explicit unit headers.
   Repair the observed OCR spelling of thousand VND only in two matching year headers.
4. Recover CFO only from an explicit year/VND table header and row code 20 with source
   sentence anchors. Missing/ambiguous facts remain absent.

## Source audit — 205 train + 32 validation

Compared old M3b canonical facts with new facts on the same records; the other three
methods had identical old canonical facts. Exact **value and unit** match for the
current-year reference facts covered by either old or new output (plus targeted
metrics even if absent in both). Ratios excluded from monetary aggregate. Candidate
reference labels are evaluation-only, not used to construct facts. No gold-test
content read. Reference labels are not independent audit truth.

| Metric | Train before → after | Validation before → after |
|---|---:|---:|
| All included monetary comparisons | 1602/2668 → 2549/2668 | 257/438 → 430/438 |
| Receivables | 0/178 → 162/178 | 0/29 → 27/29 |
| Receivables short | 0/200 → 194/200 | 0/30 → 29/30 |
| Total debt | 0/175 → 155/175 | 0/32 → 31/32 |
| CFO | 176/205 → 190/205 | 23/32 → 31/32 |

No previously exact current-year comparison regressed in this audit. Remaining
ambiguous source rows and missing units must not be guessed. No gain in BARTpho
metrics has been measured. Not a claim about the sealed test set.

Candidate refresh: 948 train/validation bundle rows (4 methods × 237 documents).
All source evidence IDs valid, no duplicate metric-period, schemas validated, and
selected sentence text/page verified against the source; add source_fingerprint.
Retain existing selected sentences / token counts, remove stale input_audit. This is
**not** a full model re-export, and the changed facts require a fresh compact
renderer audit with the real BARTpho tokenizer. No checkpoint or dataset in Git.

## Gates before ready/merge

- Run `pytest tests/extractor/test_fact_correction.py tests/extractor/test_export.py`
  and full CI (including Ruff/format/type where configured). Six new focused tests and
  the standalone existing YoY/margin test pass directly; local environment lacks
  pytest/torch/transformers and cannot establish complete regression.
- Nam: run the exact same stored M1/M2/M3 checkpoint on 32 validation examples with
  the corrected bundles and the same renderer/decode settings; compare factual
  claims, verification rate, ROUGE, omitted IDs and actual token lengths <=1024.
- If fixed-checkpoint results improve, train BARTpho from the same starting checkpoint
  on corrected Train only; compare validation again. E4 extractor remains frozen.
- TV1/TV4: review remaining missing or unit-conflicting source cases, and TV5:
  check bundle reuse/source fingerprint and numeric provenance. Keep gold test sealed.
