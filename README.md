# Adaptive AI Fraud Research

Private research archive for *When Should Adaptive AI Retrain? Resource-Bounded Financial Fraud Detection Under Distribution Shifts and Delayed Supervision*. The manuscript revision incorporating E11 is pending.

## Repository status

- `experiments/`: all four original Python scripts and four Kaggle notebooks (E01–E11), verified against original Git blob hashes.
- `results/E09/` and `results/E10/`: archived metric tables, decision logs, validation logs and manifests.
- `results/E11/`: aggregate results and retrospective best fixed schedule.
- `validation/verify_e10_predictions.py`: independent E10 prediction-level verification script. Run from the root with `python validation/verify_e10_predictions.py /path/to/adaptive_ai_e10_predictions`. Full prediction verification remains pending.

The E01–E08 result files, remaining E11 detailed outputs, figures and additional audit utilities are pending transfer. This is not yet a complete reproducibility release.

## Reproduction

Obtain BAF Base.csv from https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 . Attach the dataset to a Kaggle CPU notebook, or set BAF_PATH and run the corresponding Python script using requirements.txt.

Raw dataset and large prediction arrays are intentionally excluded. E09–E11 are exploratory follow-ups on the same benchmark. No final arXiv submission is claimed.
