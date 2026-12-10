# E09: Controlled feature-availability stress test

Post-hoc supplementary experiment. Original E01–E08 remain unchanged.

Selected features: credit_risk_score, name_email_similarity, current_address_months_count, intended_balcon_amount, days_since_request

Mean AP over months 5–7, averaged across seeds; updates over months 4–7.

```text
 severity  delay            policy  average_precision_mean  roc_auc_mean  updates_mean  retraining_seconds_mean
  0.00000      0        adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      0 budget_adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      0   budget_fixed_m6                 0.19120       0.89487       1.00000                 22.27973
  0.00000      0          periodic                 0.19452       0.89606       3.00000                 66.83013
  0.00000      0            static                 0.18577       0.89234       0.00000                  0.00000
  0.00000      1        adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      1 budget_adaptive10                 0.18577       0.89234       0.00000                  0.00000
  0.00000      1   budget_fixed_m6                 0.18970       0.89403       1.00000                 18.38637
  0.00000      1          periodic                 0.19313       0.89508       3.00000                 56.07899
  0.00000      1            static                 0.18577       0.89234       0.00000                  0.00000
  0.10000      0        adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      0 budget_adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      0   budget_fixed_m6                 0.18543       0.89301       1.00000                 22.69647
  0.10000      0          periodic                 0.18981       0.89412       3.00000                 67.88852
  0.10000      0            static                 0.17977       0.89022       0.00000                  0.00000
  0.10000      1        adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      1 budget_adaptive10                 0.17977       0.89022       0.00000                  0.00000
  0.10000      1   budget_fixed_m6                 0.18378       0.89200       1.00000                 18.83504
  0.10000      1          periodic                 0.18650       0.89304       3.00000                 56.28853
  0.10000      1            static                 0.17977       0.89022       0.00000                  0.00000
  0.30000      0        adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      0 budget_adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      0   budget_fixed_m6                 0.17958       0.88931       1.00000                 22.72618
  0.30000      0          periodic                 0.18440       0.89078       3.00000                 67.05558
  0.30000      0            static                 0.16982       0.88616       0.00000                  0.00000
  0.30000      1        adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      1 budget_adaptive10                 0.16982       0.88616       0.00000                  0.00000
  0.30000      1   budget_fixed_m6                 0.17505       0.88794       1.00000                 18.52885
  0.30000      1          periodic                 0.17923       0.88890       3.00000                 55.92734
  0.30000      1            static                 0.16982       0.88616       0.00000                  0.00000
  0.50000      0        adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      0 budget_adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      0   budget_fixed_m6                 0.17448       0.88542       1.00000                 23.20037
  0.50000      0          periodic                 0.17954       0.88713       3.00000                 67.34265
  0.50000      0            static                 0.16338       0.88180       0.00000                  0.00000
  0.50000      1        adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      1 budget_adaptive10                 0.16338       0.88180       0.00000                  0.00000
  0.50000      1   budget_fixed_m6                 0.16901       0.88397       1.00000                 18.80090
  0.50000      1          periodic                 0.17399       0.88502       3.00000                 56.48390
  0.50000      1            static                 0.16338       0.88180       0.00000                  0.00000
```

Interpretation: examine the paired comparison and decision log. No adaptive superiority is assumed. A trigger may never fire, or updates may not improve detection. With one-month additional label delay, month 5 feedback first becomes eligible at month 7.
