# Adaptive AI Fraud Research

Private research archive for *When Should Adaptive AI Retrain? Resource-Bounded Financial Fraud Detection Under Distribution Shifts and Delayed Supervision*. Manuscript revision incorporating E11 is pending.

## Repository status

- `experiments/`: original Python scripts and Kaggle notebooks for E01–E08, E09, E10 and E11; all eight files checked against the original Git blob hashes.
- `results/E09/` and `results/E10/`: archived metric tables, decision logs, validation logs and manifests.
- Other archived outputs, figures and independent validation are pending transfer or verification. Do not treat this repository as a complete reproducibility release yet.

## Reproduction

Obtain BAF Base.csv from https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 . Attach the dataset to a Kaggle CPU notebook, or set BAF_PATH and run the corresponding Python script with the dependencies in requirements.txt.

Raw dataset and large prediction arrays are intentionally excluded. E09–E11 are exploratory follow-ups on the same benchmark. The project has not yet been submitted to arXiv as a final E11-inclusive manuscript.
