# TV1 Corpus V2 Official Train & Validation Release Handoff

## 1. Official Expanded Dataset Summary (`tv1-v2-fe90287adcf47561-expanded`)

- **Train (Official Exported)**: **205** records (`processing_status="success"`, Automatic QC PASS: 213/277, 100% VERIFIED numerical claims: 5,285/5,285).
- **Validation (Official Exported)**: **32 / 32 (100%)** records (AI Review PASS, 100% VERIFIED numerical claims: 833/833).
- **Official AI Audit (15% Train)**: **32 / 32 PASS** (`15.02%` of 213 QC-passed, `15.61%` of 205 exported, `seed=42`, 0 errors, truthful AI provenance).
- **Company-Level Split Isolation**: **PASS** (54 Train / 7 Validation / 10 Test companies, 0 overlaps).
- **Gold Test**: TV1's 12 Gold annotations (6 A + 6 B) are preserved separately (`tv1-gold-private.zip`, `sha256: 381f18ef6a0fb45fbaf2f3bc3c283e39b7434ba489fae3df87b6c59a2f7cfd47`); Test data is NOT included in the Train/Validation package.

## 2. Release Artifacts & Checksums (Distributed Off-Git)

- **Expanded Official Train + Validation ZIP (205 Train / 32 Val)**:
  - `tv1-v2-fe90287adcf47561-expanded-official-train-validation.zip`
  - `SHA-256`: `69b3e9b2b967999ce560d6413e5d3d583e667c751d84b829d00d39e0671ba665`
  - TV2 Loader Fingerprint: `dd9645662b96f9c0eb99c0e70df79d1a61840059ac140628e45ba0b889691efd` (`237` docs, `299,941` sentence labels, `3,254` positives)
  - TV3 Train JSONL `SHA-256`: `2a7d4788a45909928d337d92c96fa728ff857c17e7326e0f8fbe57c375bccf39`
  - TV3 Validation JSONL `SHA-256`: `16e7146eac8a0ab173fdb691e2b19655e27972308345120cd1012bdbd04cb9fb`
- **Preserved Baseline Release ZIP (200 Train / 31 Val)**:
  - `tv1-v2-fe90287adcf47561-official-train-validation.zip`
  - `SHA-256`: `59d83b5e75dfccf8da1fbd3f0577fe35a9a5c556c95537260001b39d85d47b05`

## 3. Integrated TV3 Compact Renderer (`src/models/generator/inputs.py`)

- Replaces verbose per-fact JSON keys with grouped Vietnamese compact financial fact lines (`METRIC_VI`, pure inference-time priority ordering, zero target-label leakage).
- Strictly preserves `EvidenceBundleV1Contract`, `FactItemV1` validation, `RenderedEvidence` schema, `[verifier_feedback]` retry support, and the official 1,024-token BARTpho budget.
- Verified across all 237 exported records:
  - Train claim support: **5,285 / 5,285 (100%, 205/205 records)** (up from 460 / 5,285).
  - Validation claim support: **833 / 833 (100%, 32/32 records)** (up from 67 / 833).
  - Mandatory core retention: **205 / 205 Train** & **32 / 32 Validation**.

## 4. Verification Reports in Repo

- `reports/tv1/expanded_official_release_manifest.json`
- `reports/tv1/expanded_compatibility_verification.json`
- `reports/tv1/tv3_compatibility_report.json`
- `reports/tv1/acceptance_gates_v2.json`
