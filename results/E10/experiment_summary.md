# E10: Exploratory alternative decision triggers

Post-hoc supplementary experiment. ROC-AUC floor uses M3 development data only; AP/ROC-AUC combined trigger uses logical OR. All budget policies have at most one update. Original E01–E09 remain unchanged. Same benchmark and stress masks reused; not an independent confirmatory test.

Selected features: credit_risk_score, name_email_similarity, current_address_months_count, intended_balcon_amount, days_since_request

Mean AP over months 5–7, averaged across seeds; updates over months 4–7.

```text
 severity  delay            policy  average_precision_mean  roc_auc_mean  updates_mean  retraining_seconds_mean
  0.00000      0        adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      0 budget_adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      0        budget_auc                 0.19120       0.89487       1.00000                 22.63578
  0.00000      0   budget_combined                 0.19120       0.89487       1.00000                 22.46756
  0.00000      0   budget_fixed_m6                 0.19120       0.89487       1.00000                 22.46886
  0.00000      0          periodic                 0.19452       0.89606       3.00000                 66.86818
  0.00000      0            static                 0.18577       0.89234       0.00000                  0.00000
  0.00000      1        adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      1 budget_adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      1        budget_auc                 0.18866       0.89347       1.00000                 22.31674
  0.00000      1   budget_combined                 0.18866       0.89347       1.00000                 22.13602
  0.00000      1   budget_fixed_m6                 0.18970       0.89403       1.00000                 18.55469
  0.00000      1          periodic                 0.19313       0.89508       3.00000                 57.55794
  0.00000      1            static                 0.18577       0.89234       0.00000                  0.00000
  0.10000      0        adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      0 budget_adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      0        budget_auc                 0.18543       0.89301       1.00000                 23.30077
  0.10000      0   budget_combined                 0.18543       0.89301       1.00000                 30.91784
  0.10000      0   budget_fixed_m6                 0.18543       0.89301       1.00000                 22.36581
  0.10000      0          periodic                 0.18981       0.89412       3.00000                 66.27176
  0.10000      0            static                 0.17977       0.89022       0.00000                  0.00000
  0.10000      1        adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      1 budget_adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      1        budget_auc                 0.18232       0.89162       1.00000                 22.40745
  0.10000      1   budget_combined                 0.18232       0.89162       1.00000                 22.39012
  0.10000      1   budget_fixed_m6                 0.18378       0.89200       1.00000                 18.54541
  0.10000      1          periodic                 0.18650       0.89304       3.00000                 61.06258
  0.10000      1            static                 0.17977       0.89022       0.00000                  0.00000
  0.30000      0        adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      0 budget_adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      0        budget_auc                 0.17958       0.88931       1.00000                 22.59556
  0.30000      0   budget_combined                 0.17958       0.88931       1.00000                 22.56889
  0.30000      0   budget_fixed_m6                 0.17958       0.88931       1.00000                 22.59242
  0.30000      0          periodic                 0.18440       0.89078       3.00000                 66.89820
  0.30000      0            static                 0.16982       0.88616       0.00000                  0.00000
  0.30000      1        adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      1 budget_adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      1        budget_auc                 0.17412       0.88761       1.00000                 22.79294
  0.30000      1   budget_combined                 0.17412       0.88761       1.00000                 22.68445
  0.30000      1   budget_fixed_m6                 0.17505       0.88794       1.00000                 19.61724
  0.30000      1          periodic                 0.17923       0.88890       3.00000                 55.59923
  0.30000      1            static                 0.16982       0.88616       0.00000                  0.00000
  0.50000      0        adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      0 budget_adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      0        budget_auc                 0.17448       0.88542       1.00000                 23.04819
  0.50000      0   budget_combined                 0.17448       0.88542       1.00000                 23.71796
  0.50000      0   budget_fixed_m6                 0.17448       0.88542       1.00000                 22.47932
  0.50000      0          periodic                 0.17954       0.88713       3.00000                 67.22356
  0.50000      0            static                 0.16338       0.88180       0.00000                  0.00000
  0.50000      1        adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      1 budget_adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      1        budget_auc                 0.16920       0.88355       1.00000                 22.93332
  0.50000      1   budget_combined                 0.16920       0.88355       1.00000                 22.68713
  0.50000      1   budget_fixed_m6                 0.16901       0.88397       1.00000                 18.61009
  0.50000      1          periodic                 0.17399       0.88502       3.00000                 57.61530
  0.50000      1            static                 0.16338       0.88180       0.00000                  0.00000
```

Interpretation: examine the paired comparison and decision log. No adaptive superiority is assumed. A trigger may never fire, or updates may not improve detection. With one-month additional label delay, month 5 feedback first becomes eligible at month 7.
