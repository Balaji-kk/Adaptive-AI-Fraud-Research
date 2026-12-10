# Experiment results — Resource-Bounded Adaptive AI

Actual outputs from protocol v2.0. No guarantee of adaptive superiority.

## Dataset
```text
 month  applications  fraud_cases  prevalence
     0        132440         1500     0.01133
     1        127620         1198     0.00939
     2        136979         1198     0.00875
     3        150936         1392     0.00922
     4        127691         1452     0.01137
     5        119323         1411     0.01183
     6        108168         1450     0.01341
     7         96843         1428     0.01475
```

SHA256: `7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809`.

## RQ1 — static monthly performance
```text
 delay  month  average_precision
     0      4            0.17080
     0      5            0.17999
     0      6            0.17050
     0      7            0.20682
     1      4            0.17080
     1      5            0.17999
     1      6            0.17050
     1      7            0.20682
```

## RQ2 — adaptive versus periodic
```text
 seed  delay  ap_ratio  ap_difference  count_reduction  time_reduction  meets_descriptive_goal
   42      0   0.97086       -0.00549          1.00000         1.00000                    True
   42      1   0.98008       -0.00372          1.00000         1.00000                    True
  123      0   0.96745       -0.00610          1.00000         1.00000                    True
  123      1   0.97570       -0.00452          1.00000         1.00000                    True
 2026      0   0.95732       -0.00810          1.00000         1.00000                    True
 2026      1   0.95623       -0.00832          1.00000         1.00000                    True
```

## RQ3 — label delay
```text
 seed            policy  delay0_ap  delay1_ap  ap_change
   42        adaptive05    0.18302    0.18302    0.00000
   42        adaptive10    0.18302    0.18302    0.00000
   42        adaptive15    0.18302    0.18302    0.00000
   42 budget_adaptive10    0.18302    0.18302    0.00000
   42   budget_fixed_m6    0.18493    0.18404   -0.00089
   42          periodic    0.18852    0.18674   -0.00177
   42           rolling    0.18460    0.18390   -0.00070
   42            static    0.18302    0.18302    0.00000
  123        adaptive05    0.18142    0.18142    0.00000
  123        adaptive10    0.18142    0.18142    0.00000
  123        adaptive15    0.18142    0.18142    0.00000
  123 budget_adaptive10    0.18142    0.18142    0.00000
  123   budget_fixed_m6    0.18481    0.18477   -0.00004
  123          periodic    0.18752    0.18594   -0.00158
  123           rolling    0.18303    0.18314    0.00012
  123            static    0.18142    0.18142    0.00000
 2026        adaptive05    0.18164    0.18164    0.00000
 2026        adaptive10    0.18164    0.18164    0.00000
 2026        adaptive15    0.18164    0.18164    0.00000
 2026 budget_adaptive10    0.18164    0.18164    0.00000
 2026   budget_fixed_m6    0.18857    0.18612   -0.00245
 2026          periodic    0.18974    0.18996    0.00022
 2026           rolling    0.18403    0.18656    0.00254
 2026            static    0.18164    0.18164    0.00000
```

## RQ4 — one-update budget
```text
 seed  delay            policy  mean_average_precision  retraining_count  total_retraining_seconds  unused_allowance
   42      0 budget_adaptive10                 0.18302                 0                   0.00000                 1
   42      0   budget_fixed_m6                 0.18493                 1                  21.12771                 0
   42      1 budget_adaptive10                 0.18302                 0                   0.00000                 1
   42      1   budget_fixed_m6                 0.18404                 1                  17.53960                 0
  123      0 budget_adaptive10                 0.18142                 0                   0.00000                 1
  123      0   budget_fixed_m6                 0.18481                 1                  21.45692                 0
  123      1 budget_adaptive10                 0.18142                 0                   0.00000                 1
  123      1   budget_fixed_m6                 0.18477                 1                  18.76150                 0
 2026      0 budget_adaptive10                 0.18164                 0                   0.00000                 1
 2026      0   budget_fixed_m6                 0.18857                 1                  22.05280                 0
 2026      1 budget_adaptive10                 0.18164                 0                   0.00000                 1
 2026      1   budget_fixed_m6                 0.18612                 1                  18.01894                 0
```

## Main aggregate metrics
```text
 delay            policy  mean_average_precision_mean  mean_average_precision_std  retraining_count_mean  total_retraining_seconds_mean
     0        adaptive05                      0.18203                     0.00087                0.00000                        0.00000
     0        adaptive10                      0.18203                     0.00087                0.00000                        0.00000
     0        adaptive15                      0.18203                     0.00087                0.00000                        0.00000
     0 budget_adaptive10                      0.18203                     0.00087                0.00000                        0.00000
     0   budget_fixed_m6                      0.18610                     0.00214                1.00000                       21.54581
     0          periodic                      0.18859                     0.00111                3.00000                       64.22046
     0           rolling                      0.18389                     0.00080                3.00000                       30.99327
     0            static                      0.18203                     0.00087                0.00000                        0.00000
     1        adaptive05                      0.18203                     0.00087                0.00000                        0.00000
     1        adaptive10                      0.18203                     0.00087                0.00000                        0.00000
     1        adaptive15                      0.18203                     0.00087                0.00000                        0.00000
     1 budget_adaptive10                      0.18203                     0.00087                0.00000                        0.00000
     1   budget_fixed_m6                      0.18498                     0.00105                1.00000                       18.10668
     1          periodic                      0.18755                     0.00213                3.00000                       55.34828
     1           rolling                      0.18454                     0.00180                3.00000                       33.82984
     1            static                      0.18203                     0.00087                0.00000                        0.00000
```

## Uncertainty
```text
Empty DataFrame
Columns: []
Index: []
```

## Limitations
BAF is synthetic, month-level, with four evaluation months. Label delays are simulated. AP changes do not prove concept drift. Bootstrap intervals are conditional on rows, fixed prevalence and fitted models; seeds are not independent temporal replications. No actual monetary fraud prevention is measured. Review feature provenance and dataset terms before submission.

## Reproduction
Attach BAF Base.csv to a Kaggle CPU notebook and run all cells in order. See experiment_manifest.json and requirements.lock.txt.
