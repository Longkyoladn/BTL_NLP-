# TV3 merge readiness fixes

Base TV3: `nem@1d0425551933a40371ad553fda1c5b45322a8cb2`.
TV2 dependency: `feat/tv2-n09-fact-correction@0e7aba61e39f6ccca836b771f7afe8cec4c93b81`.

The exact N09-FIX versions of `src/models/extractor/evidence.py`,
`tests/extractor/test_fact_correction.py` and `docs/tv2/N09_FACT_CORRECTION.md`
are included. No extractor checkpoint, ranking configuration, common schema,
raw dataset, frozen annotation or published experiment score is changed.

## Fixed code paths

- Frozen-test prediction accepts the selected slot checkpoints. Pilot mode still
  excludes test, training still uses its original readiness gate, and annotated
  manifest prediction still validates split isolation and frozen checksums.
- The source-only Gold inference adapter is part of the repository and shares
  generation with manifest prediction. Its input package contains source pages,
  frozen identities and checksummed code, without reference summaries or weights.
- M3 exports an envelope for every sample, including invalid outputs. M4 uses an
  invalid first draft as an attempt, permits only the configured retry, and the
  batch runner records final generation failures with zero overlap and rejection.
  Missing files, changed fingerprints and source-fact mismatches still fail closed.
- Exporting a checkpoint again excludes `SHA256SUMS.json` from its own receipt.
- CI lint/format scope includes the TV3 packaging and TV5 batch scripts.

## Verification and remaining acceptance

Regression tests cover resumed export integrity, frozen-slot prediction gates,
source-only ZIP contents, invalid M3 replay and retry denominators, and N09 totals
passing M4 provenance checks while tampered facts/fingerprints are rejected.
These are synthetic/offline code checks, not a rerun of the published experiments.

Local verification on Python 3.13.9: **409 tests and 16 subtests passed**; Ruff lint,
CI-scope format checks and Mypy passed; the strict demo pipeline returned VERIFIED.
The notebook's Python cells also parse successfully. The repository's GitHub CI
targets Python 3.12 and still needs to run on the proposed PR revision.

Before integrating into `main`, review the combined TV2/TV3/TV5 diff and obtain CI
results for that exact revision. The TV2 PR's fixed-checkpoint validation gate,
checkpoint archive handoff and final Gold/M4 experiments remain separate acceptance
items; this patch does not claim those runs or human data approvals are complete.
