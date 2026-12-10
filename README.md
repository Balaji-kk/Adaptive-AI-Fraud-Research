# Adaptive AI Fraud Research

**When Should Adaptive AI Retrain? Resource-Bounded Financial Fraud Detection Under Distribution Shifts and Delayed Supervision**

Private pre-submission research archive. The included E11-inclusive manuscript is a review candidate, not an announced arXiv preprint. The experiment designs E09–E11 are exploratory follow-ups on the same benchmark and do not establish general adaptive superiority.

## Contents

- `experiments/`: four original Python scripts and four original Kaggle notebooks (E01–E11).
- `results/`: unmodified experiment output CSVs, manifests, summaries and logs, organized by stage.
- `figures/`: original experiment figures and derived manuscript figures.
- `validation/`: offline audits, recorded output, and score-level verification utilities.
- `manuscript/`: revised E11-inclusive TeX, Markdown, and PDF/Word review copies.
- `.github/workflows/validate.yml`: manual archive validation, which fails on missing inputs. It does not retrain or verify external predictions.

## Reproduction

Obtain the BAF Base dataset from https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 under its applicable terms; raw dataset and prediction arrays are not redistributed. Dataset checksum and settings are recorded in each stage manifest. Attach Base.csv to the Kaggle CPU notebook or set BAF_PATH and run the matching Python script using the core dependencies in requirements.txt. Original scripts and notebooks are retained as executed; do not edit them in place to change reported results.

Offline verification (no new training):

```bash
python validation/audit_archives.py
python validation/audit_e11.py
python validation/verify_e10_predictions_full.py /path/to/adaptive_ai_e10_predictions
```

The first two audits passed on the complete local archive. A score-level spot audit verified four E10 prediction files (16 monthly records; 96 metric comparisons); full 168-file/672-record verification is still pending. The full verifier intentionally fails if any expected prediction is missing or a metric differs. It checks metric arithmetic from scores, not external model replication or upstream feature provenance. E11 does not supply raw prediction arrays.

Do not claim public code availability until publication clearance and distribution rights have been confirmed. The complete local package can reproduce the offline archive audits; the remote repository is not complete until all files have been committed.
