# TV4 Verification & Evaluation Report

- **Generated at:** `2026-12-12T15:26:35.625983+00:00`

## 1. 24-Report VN100 Corpus Readiness
- **Manifest version:** `corpus-24-v1`
- **Readiness report (`reports/corpus_24_readiness.json`):** 24/24 built, training_ready=24, leakage=`clean`
- **Split breakdown:** `{"test": 4, "train": 16, "validation": 4}`
- **Local `data/corpus-24/` present:** `True` (processed=24/24, packets=24/24)

## 2. Gold-30 Numerical Verifier Benchmark
- **Total cases:** 30
- **Passed:** 30/30 (100.0%)
- **Failed IDs:** `[]`

## 3. VN100 Corpus-24 End-to-End Ablation & Error Breakdown
- **Total VN100 reports tested:** 24
- **Clean drafts VERIFIED:** 24/24
- **Corrupted drafts REJECTED (Safety Gate):** 24/24
- **Recovered after 1-step Retry:** 24/24
- **Error Breakdown:** `{"value_mismatch": 8, "period_mismatch": 8, "unit_mismatch": 8}`
