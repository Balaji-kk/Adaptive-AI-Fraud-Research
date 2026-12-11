# E12 results (exploratory)

M3 prevalence 0.00922245 (1392/150936). 672 monthly records processed.

Primary first triggers across 24 static paths: raw AP 0, standardized AP 17, ROC-AUC 24.
Masked flags (standardized below threshold but raw not) across 60 eligible feedback events: 22.

Monitoring evidence only; no retraining outcome claims.

```
 tolerance  severity  delay  paths  raw_ap_paths_triggered  standardized_ap_paths_triggered  roc_auc_paths_triggered  eligible_feedback_events  masked_flags
       0.1       0.0      0      3                       0                                3                        3                         9             3
       0.1       0.0      1      3                       0                                0                        3                         6             0
       0.1       0.1      0      3                       0                                3                        3                         9             3
       0.1       0.1      1      3                       0                                0                        3                         6             0
       0.1       0.3      0      3                       0                                3                        3                         9             5
       0.1       0.3      1      3                       0                                2                        3                         6             2
       0.1       0.5      0      3                       0                                3                        3                         9             6
       0.1       0.5      1      3                       0                                3                        3                         6             3
```
