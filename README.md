# Prevalence Masking and Resource-Bounded Retraining in Fraud Detection

Private author-review archive for the two-benchmark temporal replay study, E01–E15. The current manuscript is in `manuscript/` and is not yet an announced arXiv preprint.

## Experimental stages

- E01–E11: original BAF chronological replay, simulated feature outages, alternative triggers, timing and regret.
- E12: reanalysis of 168 E10 score files with prevalence-standardized AP; no model training.
- E13: PAAR and ablations, reusing E11 fixed-schedule outcomes after initial model regeneration and verification.
- E14: frozen controller evaluated on the independent synthetic FDH transaction benchmark; 69 unique cached fits.
- E15: four adapted cost-threshold proxies and five hypothetical AP-equivalent cost levels. This is not a full implementation of CARA or an estimate of operational monetary savings.

## Reproduction and validation

Obtain BAF Base.csv from https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022. E14 pins the FDH official raw benchmark repository in its source code. Datasets and raw prediction files are not redistributed. All stage-level code, notebook inputs, CSVs, calibration parameters, manifests and logs are organized in `experiments/` and `results/`; full E10 score verification evidence is in `validation/`.

From repository root, install numpy and pandas, then run:

```bash
python validation/audit_archives.py
python validation/audit_e11.py
python validation/audit_e12_e15.py
```

The extended audit checks archived hashes, aggregate arithmetic, label eligibility, decision logs and E15 replay. The separate `validation/verify_e10_predictions_full.py` requires all 168 E10 scores and the label archive; its completed report `validation/e10_prediction_verification.json` records 672 monthly records and 4,032 passing comparisons. Raw E11/E14 predictions were not provided, and post-update E13 outcomes are cached. Archive checks are not independent refitting or feature-provenance certification. GitHub Actions executes archive checks, not model training.

Both datasets are synthetic. E09–E13 reuse BAF test months and are exploratory; E15 is post-hoc across both datasets. A published-algorithm replication and external similarity-database screening remain outside the completed scope. Final author review, rights and disclosure confirmation, and submission remain pending. Do not claim public availability while this repository is private.
