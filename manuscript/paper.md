---
title: "When Should Adaptive AI Retrain? Resource-Bounded Financial Fraud Detection Under Distribution Shifts and Delayed Supervision"
author: "Balaji Kothandaraman"
date: ""
lang: en-US
geometry: margin=0.85in
fontsize: 11pt
papersize: letter
---

# Abstract {.unnumbered}

Maintaining a fraud detection model under delayed supervision requires deciding whether the expected benefit of retraining justifies consuming a limited update budget. We study this meta-level decision by chronological replay of one million synthetic bank-account applications from the Bank Account Fraud Base benchmark, holding the LightGBM predictor and initial training protocol fixed. In the original evaluation, a fixed-reference average precision (AP) trigger never updates, even under subsequent simulated feature unavailability. A ROC-AUC trigger improves AP relative to no update but is also active in clean conditions and often reproduces a predetermined schedule. An exploratory timing study evaluates seven one-update-or-no-update policies across thirteen clean, temporary and persistent missingness scenarios, two label-delay settings and three seeds. It introduces an availability-aware rule that requires evidence of elevated missingness in both the current batch and the newly eligible training cohort, and evaluates the regret of each policy relative to the best feasible schedule in hindsight. Compared with the retrospectively best constant schedule (month 5), the rule retains 98.38% and 98.06% of fixed-schedule mean AP while avoiding 53.85% and 69.23% of updates at zero and one additional month of label delay, respectively. It has higher predictive regret than that schedule; a descriptive cost-sensitivity analysis identifies when its lower update frequency could justify this loss. All follow-ups reuse the same temporal benchmark and are exploratory. These results characterize the trade-off between information readiness, update timing and resource conservation without establishing general adaptive superiority.

**Keywords:** adaptive decision-making; resource-bounded AI; financial fraud detection; delayed supervision; distribution shift; model maintenance; average precision.

# Introduction

A fraud detection system is useful only insofar as its risk scores remain useful for future applications. In a changing environment, a previously effective classifier may become less discriminative, the fraction of fraudulent applications may change, or upstream features may become unavailable. Yet a new model requires labeled observations, computation and operational effort. A system that updates at every opportunity may waste resources; a system that waits for evidence of degradation may respond too late or fail to respond at all. These competing pressures are particularly relevant for account-opening fraud, where positive outcomes are rare and confirmation may arrive after scoring.

We formulate model maintenance as a constrained choice between retaining a deployed predictor and spending computation on a replacement. This separates the meta-level decision from the underlying classification algorithm. The idea is related to resource-sensitive metareasoning [10], but the controller evaluated here is a deterministic heuristic, not an optimal value-of-computation solver, reinforcement learning agent or novel classifier. Its effectiveness must be measured against simple schedules with the same update allowance.

The empirical question is whether an observable performance signal can allocate model updates usefully under delayed supervision. We use a public temporal benchmark [5], identical initial classifiers and explicit restrictions on which labels may be used at each decision boundary. First, we compare AP-based adaptive maintenance with periodic, rolling and static alternatives. After observing that the AP controller does not update, we conduct three explicitly exploratory follow-ups: controlled feature unavailability (E09), alternative feedback signals (E10), and a variable-onset timing study with all feasible one-update schedules (E11). We retain the original results; the follow-ups are not independent confirmation.

We investigate six questions: (RQ1) how static ranking quality changes across future months; (RQ2) whether performance-triggered updates provide competitive ranking quality at lower maintenance cost; (RQ3) how additional label delay changes the comparison; (RQ4) whether feedback-driven timing outperforms a fixed schedule under a one-update allowance; and (RQ5) whether the choice of monitoring signal changes the controller's behavior under controlled input degradation. RQ5 arose from the original results. RQ6 asks whether an availability-aware rule can selectively allocate a single update under varying outage duration and onset, and how its predictive regret and resource use compare with all feasible fixed schedules. RQ5 and RQ6 are exploratory, not independent preregistered hypotheses.

The contributions are (i) a chronological replay protocol separating scoring, observation and label eligibility; (ii) an empirical characterization of inactive AP and non-outage-specific AUC triggers; (iii) an availability-aware one-update rule, evaluated against the complete finite set of eligible update schedules and a retrospective oracle; and (iv) a cost-sensitivity analysis of predictive regret versus update conservation. The contribution is the controlled comparison and analysis of a bounded meta-level decision, not a novel classifier, optimal planner, first adaptive fraud detector or production-ready system.

# Related work

## Temporal change and monitoring

Concept drift adaptation concerns learning when the statistical relationship between inputs and outcomes evolves [1]. Distribution monitoring can also identify changes in input characteristics without using labels [6]. Performance-aware detectors instead focus on changes in a deployed predictor's quality [4]. These are related but distinct objectives: a change in the input distribution need not imply a change in conditional fraud risk, and a performance change need not identify a unique cause. Our replay examines descriptive distribution diagnostics, supervised feedback and, in E11, a direct feature-availability signal.

## Fraud detection with delayed supervision

Dal Pozzolo et al. investigate fraud detection with concept drift and delayed supervisory information [2], and emphasize realistic verification latency and evaluation protocols [3]. These studies predate the present work and establish the importance of separating predictions from label acquisition. Continual fraud learning also entails a stability–plasticity trade-off: recent data may improve adaptation while forgetting earlier patterns can be harmful [7]. The expanding and rolling training windows in our study serve as simple alternatives in that tradition. Unlike selective investigator-feedback models, our protocol assumes eventual access to all outcomes at specified monthly boundaries; it is a controlled comparison rather than a realistic model of investigation capacity. Simonetto et al. [11] investigate the effect of industrial delays between drift detection and model deployment in financial systems; Sethi et al. [12] study proactive degradation detection for financial fraud with delayed outcomes. These works establish substantial prior art for delay-aware maintenance. Our narrower comparison concerns one-use update timing across temporary and persistent input missingness, with a complete finite schedule baseline and explicit predictive regret. We do not claim that delayed-feedback adaptation or proactive monitoring is new.

## Resource-sensitive maintenance and evaluation

The decision-theoretic literature on metareasoning relates computational actions to their expected benefit [10]. Our retain/retrain formulation is inspired by that distinction, but uses an observed metric threshold rather than predicting the value of a future fit. In rare-event classification, precision–recall evaluation is especially informative [9]. ROC-AUC captures ranking discrimination and is useful as a complementary signal; it is not sufficient alone to characterize operational precision or alert burden. LightGBM [8] provides an efficient tabular predictor held constant across the comparison. The BAF dataset [5] offers temporal and class-imbalance characteristics appropriate for this bounded evaluation. The gap addressed is empirical: the behavior of these inexpensive feedback policies under delayed monthly outcomes and equal update budgets, not a claim of an exhaustive literature search or unprecedented combination of concepts.

# Dataset and temporal replay

## Benchmark and feature handling

The BAF suite was generated from an anonymized bank-account-opening fraud dataset using synthetic tabular data generation [5]. We use only its Base CSV, containing 1,000,000 applications, 32 columns, 11,029 positive outcomes (1.1029%) and 988,971 negative outcomes. This is account-opening fraud classification, not card transaction classification. The recorded audit found no exact duplicate records and no feature-tuple hashes shared across months. The SHA-256 digest of the 213,427,735-byte input is recorded in Appendix A and matches all four run manifests. The dataset's temporal index comprises months 0–7; no actual label-confirmation timestamps are supplied by the experiment.

The target `fraud_bool` and temporal index `month` are excluded from predictors. The implementation excludes `device_fraud_count` conservatively because the feature is outcome-related, as well as any `row_id` field (the original CSV has no such predictor). The excluded device fraud count has only one distinct value in this benchmark. This yields 29 inputs. Object/string/categorical columns are encoded using categories learned from the eligible fitting rows; unseen categories become missing. Existing numerical sentinel values are preserved; no oversampling, class reweighting or normalization is applied. Missing values introduced by the stress test are handled natively by LightGBM. Retained engineered inputs, including the risk score and historical counts, are treated as available at application scoring time under the benchmark assumption. The split and exclusion checks do not independently establish the upstream causal provenance of every feature. The official datasheet [13] describes credit risk score as an internal application risk score, proposed credit limit as an applicant-related proposed limit, and velocity features as historical application aggregates. It also defines days_since_request relative to the application and describes the duration of a banking session. These descriptions support interpretation but do not specify the exact original extraction boundary, fitting history of the risk score, or point-in-time construction of every feature. The study therefore concerns retrospective benchmark scoring, not certified application-time prediction. The datasheet also describes selection bias and delayed label maturity; the replay delays are modeled rather than recorded.

**Table 1.** Observed sample composition and chronological split.

| Month | Applications | Fraud cases | Prevalence (%) | Role |
| --- | --- | --- | --- | --- |
| 0 | 132,440 | 1,500 | 1.133 | Fit |
| 1 | 127,620 | 1,198 | 0.939 | Fit |
| 2 | 136,979 | 1,198 | 0.875 | Fit |
| 3 | 150,936 | 1,392 | 0.922 | Validation |
| 4 | 127,691 | 1,452 | 1.137 | Deployment |
| 5 | 119,323 | 1,411 | 1.183 | Deployment |
| 6 | 108,168 | 1,450 | 1.341 | Deployment |
| 7 | 96,843 | 1,428 | 1.475 | Deployment |


![Observed monthly fraud prevalence. Shaded region denotes deployment months. The increasing prevalence after validation is relevant to interpreting AP.](figures/prevalence.png){width=88%}

## Label eligibility and scoring

Let $D_s=\{(x_i,y_i):m_i=s\}$ denote applications in month $s$, with $y_i\in\{0,1\}$. Fit an initial model $f^{(0)}$ on $D_0,D_1,D_2$ and select its reference metrics and decision threshold using $D_3$. For deployment months $t\in\{4,5,6,7\}$, all policies share the same initial model for a given seed. Development labels are assumed available before deployment. For a deployment month $s\geq4$, labels become eligible at the start of month $t$ precisely when

$$s+1+d\leq t, \qquad d\in\{0,1\}. \tag{1}$$

The eligible history is

$$E_t(d)=\{0,1,2,3\}\cup\{s:4\leq s<t,\ s+1+d\leq t\}. \tag{2}$$

A model update may use only these labeled months. At the beginning of $t$, the controller monitors the latest newly eligible deployment batch, if any, by comparing its originally issued scores with its now available outcomes. If it requests an update, a replacement is fitted before scoring $D_t$. Otherwise the previous model scores $D_t$. Predictions are stored unchanged, so later monitoring cannot use retrospectively improved predictions. The current month's labels are not inputs to its decision or score. Retrospective metrics are computed only after replay. Under $d=0$, feedback from M4, M5 and M6 can influence M5, M6 and M7; under $d=1$, M4 and M5 can influence M6 and M7. M7 outcomes cannot influence any evaluated prediction. The delay is a simulated additional month relative to next-boundary feedback, not an observed verification time.

# Resource-bounded maintenance policies

## Decision problem

At each boundary the observed state comprises the current model version, eligible labeled history, newly matured feedback metrics, remaining update allowance $b_t$, and (in E11) batch-level availability summaries. Future data and outcomes are not observed by a deployable policy. Let $a_t\in\{0,1\}$ denote RETAIN or RETRAIN, respectively. For a one-update policy,

$$b_4=1,\qquad b_{t+1}=b_t-a_t,\qquad 0\leq a_t\leq b_t. \tag{3}$$

A retrospective decision objective can be expressed as maximizing mean monthly AP subject to $\sum_{t=5}^{7}a_t\leq B$. An alternative scalarization would subtract a weighted maintenance cost from AP. Neither objective is solved prospectively here: the future benefit of a fit is unknown. E11 evaluates both predictive regret and a retrospective update-cost sensitivity without optimizing a policy on test outcomes. The evaluated policies are fixed heuristics, and the objective explains the comparison rather than implying that the controller optimizes it. The budget counts fits, not seconds; time and processed rows are measured separately because fits can differ in cost.

## Original policies and equal-budget comparator

The static policy never updates. Expanding-window periodic retraining fits from scratch at each boundary M5–M7 using all eligible months. Rolling retraining uses the most recent three eligible months. Both may fit at M5 under $d=1$ because M3 is already eligible but was not part of the initial fit. Hence periodic is not contingent on newly matured deployment feedback. AP-triggered policies retain until a newly matured cohort has AP below $(1-\delta)A_0$, where $A_0$ is M3 AP and $\delta$ is 0.10 (primary), 0.05 or 0.15 (sensitivity). If no valid newly matured feedback exists, retain. The fixed-budget policy updates once at M6 irrespective of performance; the budget AP policy uses the same 10% rule with one update allowed. All policies skip a requested fit if the selected training history is unchanged, and no policy updates before M4 scoring.

## Exploratory alternative feedback signals (E10)

The AP criterion can be affected by fraud prevalence. At a given score threshold, precision is related to true-positive rate (TPR), false-positive rate (FPR) and prevalence $\pi$ by

$$\mathrm{Precision}=\frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR}+(1-\pi)\,\mathrm{FPR}}. \tag{4}$$

Thus a higher prevalence can raise precision at unchanged conditional discrimination. AP integrates precision across recall increments; the same baseline AP floor may therefore be crossed later than a degradation in ranking discrimination. This is a plausible explanation, not a causal attribution to prevalence alone. ROC-AUC instead measures the probability that a random positive outranks a random negative (half credit for ties); it is invariant to changes in class proportions when the class-conditional score distributions are held fixed. It can still change with cohort composition, noise or true discrimination.

E10 calibrates an AUC floor on the original M3 validation cohort separately for each seed. Let $U_0$ be M3 AUC and $q_{.05}$ the fifth percentile from 200 stratified bootstrap resamples of the validation scores, resampling positives and negatives separately with replacement. The floor is

$$L_U=\min(q_{.05},U_0-0.01). \tag{5}$$

A budget AUC controller updates if the latest newly matured cohort has $U_s<L_U$ and the allowance remains; budget OR updates if this condition or $A_s<0.90A_0$ holds. The floor is a heuristic, not a sequential significance test or a validated false-alarm rate. The metric and rule were selected after inspecting E09, even though their numerical calibration uses development data only. This distinction prevents treating E10 as an independent test of a prespecified discovery.

**Table 2.** Maintenance policies. The 3-update cap arises from the three post-initialization boundaries; the one-update cap is explicit. AP sensitivity variants use the same algorithm with different tolerances.

| Policy | Rule after M4 | Training months | Update cap |
| --- | --- | --- | --- |
| Static | Retain | 0–2 | 0 |
| Periodic | Every boundary | All eligible | 3 |
| Rolling | Every boundary | Last 3 eligible | 3 |
| AP-triggered | AP below reference floor | All eligible | 3 |
| Fixed M6 | Update at M6 | All eligible | 1 |
| Budget AP | AP below reference floor | All eligible | 1 |
| Budget AUC | AUC below floor | All eligible | 1 |
| Budget OR | AP or AUC below floor | All eligible | 1 |


The replay algorithm is as follows:

1. Fit and freeze the common initial model using M0–M2; compute reference metrics and the frozen alert threshold on M3.
2. At each deployment boundary, construct the eligible label dictionary using (1), identify newly matured score batches, and compute the monitoring metrics from original scores.
3. Apply the policy and budget; if a new eligible training history is requested, fit a fresh model and decrement the finite allowance.
4. Score the current batch using the selected model, record the immutable scores and model version, and log the feedback month, action, reason, eligible history, training history, and measured durations.
5. After the replay, join predictions with retrospective labels for evaluation.

## Availability-aware update timing and retrospective oracle (E11)

A single available fit is an irreversible resource decision over the evaluation horizon. Let $z_t$ be the fraction of applications in batch $t$ for which at least one of the five monitored features is NaN. Define $L_z=z_3+0.10$, using the development cohort only. The recorded value is 0.10. At decision boundary $t$, the latest newly eligible deployment cohort is $h=t-1-d$. The availability-ready policy spends its single update at the first $t\in\{5,6,7\}$ satisfying

$$b_t=1,\qquad h\geq4,\qquad z_t>L_z,\qquad z_h>L_z. \tag{6}$$

Otherwise it retains. This rule uses current covariates before batch scoring and historical covariate summaries; it does not observe current outcomes, the injected mask or the scenario's onset/duration label. The historical cohort is selected by label eligibility, not simply calendar adjacency. Thus the rule tests whether missingness is still present and a labeled affected cohort is available for retraining. It does not infer future persistence or estimate the causal benefit of fitting. As a practical limitation, observing the whole current batch before scoring is an assumption specific to batch deployment.

With at most one fit and no update before M4, the feasible schedule set is $\mathcal S=\{\varnothing,5,6,7\}$. Let $J_{c,s,d}(u)$ be mean AP over M4--M7 for schedule $u$, scenario $c$, seed $s$ and delay $d$. Retrospective schedule regret for a policy selecting $u_\pi$ is

$$R_{c,s,d}(\pi)=\max_{u\in\mathcal S}J_{c,s,d}(u)-J_{c,s,d}(u_\pi). \tag{7}$$

This oracle is a hindsight reference, not a deployable policy; it uses future outcomes only for evaluation. All four schedules are fitted using eligible training cohorts, then their paths are cached. Since each adaptive policy can update at most once, its decision before its first update can be reconstructed from the initial model's issued predictions and eligible outcomes (or the availability signals). Its selected path is exactly one of the four cached schedules. Cached fit durations are the costs of the selected schedule, not end-to-end execution times for the controller. The other E11 comparators are fixed M5, M6 and M7, static, one-update AP and one-update AUC. The best constant schedule across the entire scenario grid is selected retrospectively as a reference; it is not tuned on a separate development set.

# Experimental design

## Original study (E01–E08)

E01 audits the data and computes descriptive population stability index (PSI) for five numerical features (credit risk score, name/email similarity, 24-hour velocity, income and session length), using training quantile bins, a nonfinite-value bin and smoothing of $10^{-6}$. PSI is a marginal distribution diagnostic, not a test of concept drift. E02 fits the initial model; E03 evaluates the static model across months; E04 compares the core four policies; E05 varies delay; E06 records maintenance overhead; E07 varies AP tolerance; E08 contrasts fixed versus feedback-driven one-update policies. The original matrix contains eight policies (counting AP sensitivity variants), two delays and three seeds, totaling 48 paths and 192 monthly metric records.

The common LightGBM GBDT uses binary objective, 300 estimators, learning rate 0.05, 31 leaves, unrestricted maximum depth, minimum 50 samples per leaf, row and column subsampling 0.8 (row subsample frequency 1), L1 regularization 0.1, L2 regularization 1.0, deterministic and forced column-wise settings, and four threads. Seeds are 42, 123 and 2026. Hyperparameters are held fixed across the study. Runs used Kaggle CPU notebooks: the original manifest records Python 3.13.18, LightGBM 4.6.0, scikit-learn 1.6.1, pandas 2.3.3, NumPy 2.1.3, Matplotlib 3.10.0, four logical CPUs, Intel Xeon 2.20 GHz and approximately 33.66 GB RAM. Follow-up manifests report the same core package versions; exact hardware identity across sessions is not established. Timing comparisons are made within a stage.

## Controlled feature-unavailability stress (E09)

To test the inactive AP controller under input degradation, we introduce missingness starting in M5. The five highest-gain numerical predictors of the initial seed-42 model are credit risk score, name/email similarity, current address months, intended balance amount, and days since request (exact column identifiers are recorded in the manifests). Ranking uses training model gain, with alphabetical tie-breaking; no deployment labels are used for feature selection. In each of M5–M7, a deterministic permutation generated from seed 9017 and month selects the first $\lfloor hn_s\rfloor$ rows, where $h\in\{0,0.1,0.3,0.5\}$ and $n_s$ is that month's size. The selected rows have all five features set to NaN, and masks are nested across severities and identical across policies, delays and model seeds. No labels are changed. Eligible corrupted observations remain corrupted when used for retraining. M4 and development data are clean. This experiment simulates input unavailability, not an attack, genuine conditional concept drift or observed operational outages. It comprises 5 policies × 4 severities × 2 delays × 3 seeds = 120 paths (480 monthly records).

## Alternative decision signals (E10)

E10 retains the E09 stress masks, dataset, hyperparameters and five policies and adds budget AUC and budget OR. The seven-policy matrix yields 168 paths (672 monthly records). E01–E10 together produce 336 policy paths and 1,344 monthly records. E11 adds 546 paths and 2,184 monthly records (882 and 3,528 in total). These counts include overlapping and cached evaluations on the same data and are not counts of independent datasets, unique fits or temporal replications. All E09/E10 comparisons of primary AP use M5–M7, whereas E01–E08 use M4–M7. Update counts and timing cover M4–M7 in every stage. The 0% stress control thus has a different averaging window from the original main table.

## Variable timing and persistence (E11)

E11 was designed after inspecting E10. The scenario grid consists of one clean control and twelve scenarios formed by onset month (4, 5 or 6), severity (30% or 50% of rows) and duration (one month or persistent through M7). The same five training-selected features and deterministic mask construction are retained. Training months 0–3 remain clean; future eligible corrupted cohorts are used as observed. Each scenario is crossed with three seeds and two delays. Seven policies are evaluated in each of the 78 scenario/seed/delay combinations, yielding 546 policy paths and 2,184 monthly records. Every E11 path is averaged over M4–M7, not the E09/E10 M5–M7 window. The retrospective oracle chooses among no update, M5, M6 and M7 separately for each combination. The reported averages equally weight the scenario grid and seeds, not the frequency of outages in actual production.

## Metrics and uncertainty

Average precision (AP) is the primary ranking metric, computed as $\sum_k (R_k-R_{k-1})P_k$ at ordered score thresholds, not trapezoidal PR-AUC. Secondary metrics are ROC-AUC, precision, recall, FPR and recall among the top $\lceil 0.01n_t\rceil$ scores (ties broken by original row index). The operational threshold is the lowest observed M3 score with at most 5% of validation negatives at or above it, then frozen per seed for all future models and policies; realized FPR can vary. AP, AUC and threshold metrics are first averaged equally over the designated months within each seed, then equally across seeds. This differs from pooling scores across months. No actual financial savings or prevented losses are measured.

Computational metrics include subsequent fit count, wall-clock preprocessing plus training time, and cumulative training rows; initial fitting, inference and monitoring are separately recorded. A descriptive criterion set for the original study is AP of at least 95% of periodic AP with fewer fits and less fit time. It is not a formal noninferiority test. For the original AP10 versus periodic contrast, seed 42 is evaluated using 1,000 paired stratified bootstrap draws per month and delay (8,000 total), resampling positives and negatives separately with both policies evaluated on the same row indices. The percentile intervals condition on the cohort, prevalence and fitted models; they do not account for temporal dependence, training variability or multiple comparisons. Follow-ups report descriptive seed means and paired comparisons, not independent significance tests.

# Results

## Original temporal and policy evaluation (RQ1–RQ3)

The M3 validation AP averages 0.15406 and AUC 0.91222. Fraud prevalence rises from 0.922% at M3 to 1.475% at M7 (about 60% relative increase). Static deployment AP averages 0.18203, while deployment AUC is 0.89632. AP therefore increases relative to the validation reference while ranking discrimination measured by AUC declines. The benchmark does not isolate the cause of this divergence; prevalence, score distributions and population composition can all contribute. The AP trajectory and floor are shown in Figure 2. Marginal PSI relative to the initial training cohort also increases: 24-hour velocity changes from 0.690 at M4 to 2.989 at M7, and credit risk score from 0.225 to 0.507. These are distribution diagnostics only; they do not identify a change in the conditional fraud mechanism. The complete five-feature, eight-month PSI matrix is included in the ancillary outputs.

![Original zero-additional-delay monthly AP, averaged across three seeds. The AP-triggered policy matches static. Reference and trigger lines show seed-mean values for illustration; actual decisions use seed-specific floors.](figures/base_monthly.png){width=90%}

**Table 3.** Original M4–M7 mean monthly metrics (three-seed averages). Fit seconds exclude initialization. AP05 and AP15 coincide with AP10; the table reports AP10 only. Recall, FPR and recall@1% are fractions.

| Delay | Policy | AP | AUC | Recall | FPR | R@1% | Updates | Fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Static | 0.18203 | 0.8963 | 0.491 | 0.039 | 0.215 | 0 | 0.00 |
| 0 | Periodic | 0.18859 | 0.8991 | 0.481 | 0.036 | 0.219 | 3 | 64.22 |
| 0 | Rolling | 0.18389 | 0.8967 | 0.484 | 0.037 | 0.214 | 3 | 30.99 |
| 0 | AP-triggered | 0.18203 | 0.8963 | 0.491 | 0.039 | 0.215 | 0 | 0.00 |
| 0 | Fixed M6 | 0.18610 | 0.8982 | 0.497 | 0.039 | 0.216 | 1 | 21.55 |
| 0 | Budget AP | 0.18203 | 0.8963 | 0.491 | 0.039 | 0.215 | 0 | 0.00 |
| 1 | Static | 0.18203 | 0.8963 | 0.491 | 0.039 | 0.215 | 0 | 0.00 |
| 1 | Periodic | 0.18755 | 0.8984 | 0.473 | 0.034 | 0.218 | 3 | 55.35 |
| 1 | Rolling | 0.18454 | 0.8964 | 0.459 | 0.033 | 0.216 | 3 | 33.83 |
| 1 | AP-triggered | 0.18203 | 0.8963 | 0.491 | 0.039 | 0.215 | 0 | 0.00 |
| 1 | Fixed M6 | 0.18498 | 0.8976 | 0.475 | 0.035 | 0.217 | 1 | 18.11 |
| 1 | Budget AP | 0.18203 | 0.8963 | 0.491 | 0.039 | 0.215 | 0 | 0.00 |


Periodic expansion has the highest mean AP for both delay regimes (0.18859 and 0.18755); rolling updates attain 0.18389 and 0.18454. AP10, AP05 and AP15 never request a fit across all evaluated seeds and delays. Consequently their predictive metrics equal static. AP10 achieves 96.52% and 97.06% of periodic AP in the original study and meets the descriptive 95% criterion, but static achieves the same quality with no monitoring-dependent update. No incremental benefit from adaptivity is established. At d=0 periodic uses 2,373,812 cumulative training rows and 64.22 seconds, versus 1,168,738 rows and 30.99 seconds for rolling. Under d=1 the corresponding figures are 2,018,630 rows and 55.35 seconds versus 1,229,091 rows and 33.83 seconds. These timings describe one execution environment, not a universal computational speedup.

At the frozen threshold, the static/AP policy has slightly higher recall than periodic at d=0 (0.4907 versus 0.4811) but also higher FPR (0.03884 versus 0.03586). Periodic has the higher precision (0.1555 versus 0.1443) and recall among the top 1% (0.2190 versus 0.2149). Monitoring took about 0.084 s per replay and inference about 3.6–3.7 s for these policies, excluding initialization. Thus the relative ranking depends on the operational criterion and no blanket claim of better fraud detection follows from one metric.

**Table 4.** Seed-42 paired bootstrap AP difference (AP10 minus periodic), original experiment, by delay and month. Each interval is a conditional percentile interval from 1,000 draws, not a cross-regime uncertainty estimate.

| Delay | Month | AP difference | 95% interval |
| --- | --- | --- | --- |
| 0 | 4 | +0.00000 | [+0.00000, +0.00000] |
| 0 | 5 | -0.00865 | [-0.01529, -0.00117] |
| 0 | 6 | -0.00212 | [-0.01022, +0.00527] |
| 0 | 7 | -0.01120 | [-0.02009, -0.00323] |
| 1 | 4 | +0.00000 | [+0.00000, +0.00000] |
| 1 | 5 | -0.01103 | [-0.01854, -0.00383] |
| 1 | 6 | +0.00166 | [-0.00578, +0.00891] |
| 1 | 7 | -0.00551 | [-0.01285, +0.00250] |


M4 differences are zero because all policies share the initial model. Three intervals exclude zero in favor of periodic; the others overlap zero. These observations do not establish equivalence, and the descriptive tolerance is not statistical noninferiority.

## One-update maintenance budget (RQ4)

The M6 fixed schedule attains AP of 0.18610 (d=0) and 0.18498 (d=1), versus 0.18203 for the budget AP controller. The schedule consumes one update, while budget AP consumes none. Under d=0 the fixed update requires 21.55 s and under d=1 18.11 s. The difference in data maturity changes the training window: M0–M5 without extra delay, M0–M4 with extra delay. Budget AP avoids maintenance expense but does not improve on a static predictor. The equal-cap comparison establishes a trade-off rather than a superiority claim.

## Stress test (E09; exploratory)

Under 0%, 10%, 30% and 50% feature unavailability, the AP-based controller never updates, including its budgeted version. The largest eligible observed AP decline relative to the seed-specific M3 reference is approximately 1.97%, well short of the 10% trigger. This contrasts with the reduction in AP relative to clean deployment: static AP over M5–M7 decreases from 0.18577 to 0.16338 (12.05%) at 50% stress. In the same condition periodic AP is 0.17954 without additional delay and 0.17399 with delay. Under d=0 the static/AP deficit versus periodic is about 9.00%, outside the original descriptive 5% tolerance. Fixed-budget updating reaches 0.17448 and 0.16901, respectively. The input perturbation produces a loss relative to the clean counterfactual, yet the AP criterion is anchored to the older, lower M3 reference. This is a documented blind spot of the particular rule, not proof that AP is generally unsuitable.

## Alternative feedback triggers (E10; exploratory, RQ5)

**Table 5.** E10 mean monthly AP (M5–M7) averaged over seeds. Static, AP10 and budget AP are identical; AUC and OR are identical in predictive metrics. The five common E09 policies reproduce the same monthly AP in E10.

| Delay | Stress (%) | Static / AP | Periodic | Fixed M6 | Budget AUC / OR |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.18577 | 0.19452 | 0.19120 | 0.19120 |
| 0 | 10 | 0.17977 | 0.18981 | 0.18543 | 0.18543 |
| 0 | 30 | 0.16982 | 0.18440 | 0.17958 | 0.17958 |
| 0 | 50 | 0.16338 | 0.17954 | 0.17448 | 0.17448 |
| 1 | 0 | 0.18577 | 0.19313 | 0.18970 | 0.18866 |
| 1 | 10 | 0.17977 | 0.18650 | 0.18378 | 0.18232 |
| 1 | 30 | 0.16982 | 0.17923 | 0.17505 | 0.17412 |
| 1 | 50 | 0.16338 | 0.17399 | 0.16901 | 0.16920 |


![Stress severity versus mean AP over months 5–7. Under d=0 the ROC-AUC and fixed-M6 curves overlap; under d=1 the two schedules differ.](figures/stress_comparison.png){width=100%}

The AUC and OR policies consume exactly one update in each of 24 configurations per policy (4 severities × 2 delays × 3 seeds); AP10 and budget AP update in none. Both alternative controllers update in M6 when d=0 and M7 when d=1, always on M5 feedback. All OR triggers are attributed to AUC decline. Because d=0 AUC uses exactly the same update month and eligible history as the M6 schedule, their prediction-derived metrics are identical. Under d=1 the AUC policy updates one boundary later and can use M5 data, whereas the fixed schedule uses data through M4. The later schedule is worse in mean AP at 0%, 10% and 30% stress and slightly better at 50% stress (0.16920 versus 0.16901, a difference of about 0.00020). This small difference does not establish a reliable adaptive advantage. AUC and OR also update in the clean condition; thus their response is not specific to the simulated outage and could be replicated by a delay-aware predetermined schedule in this replay.

**Table 6.** M3 development-only calibration for E10. AP floor is 90% of M3 AP; AUC floor is the minimum of the fifth bootstrap percentile and M3 AUC minus 0.01. In each seed, the latter quantity determines the actual floor.

| Seed | M3 AP | M3 AUC | AUC bootstrap p05 | AUC floor |
| --- | --- | --- | --- | --- |
| 42 | 0.15418 | 0.91115 | 0.90507 | 0.90115 |
| 123 | 0.15415 | 0.91290 | 0.90729 | 0.90290 |
| 2026 | 0.15384 | 0.91259 | 0.90793 | 0.90259 |


![Example of monitored AUC with 50% input stress and zero additional delay. Dotted horizontal lines are seed-specific floors. M5 feedback determines the single update at M6; M6 feedback is observed after the budget is exhausted.](figures/auc_feedback.png){width=90%}

**Table 7.** Severe stress (50%) secondary metrics, M5–M7; fit time is summed across the full replay and averaged over seeds. Static also represents both AP-triggered policies; AUC has the same predictive metrics as OR. Static, periodic, fixed and AUC consume 0, 3, 1 and 1 fits, respectively.

| Delay | Policy | AP | AUC | Recall | FPR | R@1% | Fit s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Static | 0.16338 | 0.8818 | 0.389 | 0.027 | 0.196 | 0.00 |
| 0 | Periodic | 0.17954 | 0.8871 | 0.424 | 0.031 | 0.209 | 67.22 |
| 0 | Fixed M6 | 0.17448 | 0.8854 | 0.447 | 0.036 | 0.204 | 22.48 |
| 0 | Budget AUC | 0.17448 | 0.8854 | 0.447 | 0.036 | 0.204 | 23.05 |
| 1 | Static | 0.16338 | 0.8818 | 0.389 | 0.027 | 0.196 | 0.00 |
| 1 | Periodic | 0.17399 | 0.8850 | 0.391 | 0.027 | 0.205 | 57.62 |
| 1 | Fixed M6 | 0.16901 | 0.8840 | 0.368 | 0.023 | 0.200 | 18.61 |
| 1 | Budget AUC | 0.16920 | 0.8836 | 0.423 | 0.032 | 0.200 | 22.93 |


Under 50% stress and d=0, budget AUC increases AP by 0.01110 absolute (6.79% relative) over static/AP and retains 97.19% of periodic AP using one rather than three updates. Its measured fit time is 23.05 s versus 67.22 s for periodic (65.71% less), and it processes 794,989 versus 2,373,812 cumulative training rows. However, the fixed M6 policy attains identical AP with 22.48 s fit time, so the gain is attributable to the update relative to no update, not to superior timing. Under d=1 budget AUC attains 0.16920 (97.25% of periodic AP), and the fixed M6 policy attains 0.16901. The absolute AP benefit over static falls from about 0.01110 to 0.00582 under the additional delay. At the same frozen threshold, AUC achieves higher recall than periodic at 50% stress in both regimes but also higher FPR. Recall@1% is lower than periodic. These observations support explicitly multi-metric evaluation rather than an unconditional performance claim.

## Variable timing, one-update regret and resource trade-off (E11; exploratory, RQ6)

Table 8 summarizes the complete 13-scenario grid, using the common four-month AP objective. Fixed M5 has the largest mean AP among the feasible constant schedules at both delays, with the smallest mean regret. Its advantage must be interpreted in light of the retrospective selection and equal scenario weighting. The AUC trigger updates in every E11 path, including clean cases. AP remains inactive. The availability-aware rule updates in 18/39 paths without additional delay and 12/39 with one extra month of delay: all six persistent scenarios at d=0 and four of six at d=1, across the three seeds. It never updates on clean or single-month outages. For persistent onset M6 under d=1, the first affected labels would mature after M7, outside the evaluation horizon. This establishes selectivity under the designed scenarios, not a general guarantee of useful updates.

**Table 8.** E11 mean AP, hindsight regret and update count per path. D0 and D1 denote no and one additional month of label delay. All averages equally weight 13 scenarios and three seeds.

| Policy | AP D0 | AP D1 | Regret D0 | Regret D1 | Updates D0 | Updates D1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static / AP | 0.17317 | 0.17317 | 0.007018 | 0.005598 | 0.000 | 0.000 |
| Fixed M5 | 0.17989 | 0.17834 | 0.000297 | 0.000426 | 1.000 | 1.000 |
| Fixed M6 | 0.17916 | 0.17725 | 0.001031 | 0.001521 | 1.000 | 1.000 |
| Fixed M7 | 0.17675 | 0.17614 | 0.003439 | 0.002627 | 1.000 | 1.000 |
| AUC trigger | 0.17969 | 0.17666 | 0.000501 | 0.002109 | 1.000 | 1.000 |
| Availability | 0.17697 | 0.17489 | 0.003219 | 0.003877 | 0.462 | 0.308 |

Mean hindsight oracle AP is 0.18019 (D0) and 0.17877 (D1). The availability-aware policy (Availability in Table 8) has AP of 0.17697 and 0.17489 versus 0.17989 and 0.17834 for fixed M5; the relative AP retained is 98.38% and 98.06%, respectively. Its mean fit count falls by 53.85% and 69.23%. Mean cached fit time falls from 19.19 to 10.71 s and from 15.45 to 6.48 s (44.19% and 58.08%). These timing savings exclude initial training, inference and monitoring. On persistent scenarios alone without additional delay, the availability-aware rule has AP 0.17589 versus 0.17600 for fixed M5, both with one update. On clean and transient scenarios the rule retains the initial model, forgoing possible gains from fitting on the newly eligible clean or partly affected history. Thus outage selectivity is not equivalent to predictive superiority.

![E11 scenario-stratified fraction of paths with an availability-aware update. Each persistent scenario has 3 seeds per delay.](figures/e11_update_behavior.png){width=86%}

![E11 nondominated policies under the mean AP and update-count objectives. Each point is the mean over the same 39 scenario/seed combinations at the indicated delay. Static and AP overlap; other always-update policies have lower mean AP than fixed M5 (Table 8).](figures/e11_tradeoff.png){width=95%}

### Cost-sensitive decision comparison

A policy with lower predictive utility can still be useful if its saved updates have sufficient value. To make the trade-off explicit, define the descriptive utility $V_\lambda(\pi)=\bar J(\pi)-\lambda\bar N(\pi)$, where $\bar J$ and $\bar N$ are grid-average AP and subsequent update count, and $\lambda\geq0$ denotes the AP-equivalent cost of one fit. This is a sensitivity calculation using existing results, not a fitted reward function or monetary estimate. Fixed M5 dominates the other always-update policies in mean AP at identical update counts. Static/AP, availability-aware and fixed M5 form the three nondominated mean points in the two-dimensional AP/update-count comparison. The crossover between availability-aware and fixed M5 occurs at $(\bar J_{M5}-\bar J_A)/(1-\bar N_A)$; the crossover with static occurs at $(\bar J_A-\bar J_{static})/\bar N_A$.

**Table 9.** AP-equivalent cost per fit at the two utility crossovers, derived from the archived E11 averages.

| Additional delay | Fixed M5 / availability-aware | Availability-aware / static |
| --- | ---: | ---: |
| 0 | 0.005427 | 0.008231 |
| 1 | 0.004986 | 0.005592 |

For costs below the first crossover, fixed M5 has the largest grid-average scalarized utility. Between the crossovers, the availability-aware policy has the largest utility among evaluated policies. Beyond the second, static/AP is preferred (ties at the boundaries). The interval narrows with additional label delay. These are conditional break-even values for the chosen scenario weights, mean AP objective and per-fit cost assumption; they are not estimated economic values and were not used to tune or select policies prospectively. A different mixture of clean, transient and persistent conditions can change the frontier.

## Integrity checks

The four archives contain 192, 480, 672 and 2,184 monthly metric rows. Separate executable CSV audits confirmed unique stage-specific keys, matching decision records, eligible recorded training histories and finite budgets. The shared 480 E09/E10 records and 120 original/E10 clean-control records match on all six predictive metrics. The manifests report a common dataset digest and the E09/E10 mask audits match. The E11 audit additionally reconstructs all 234 adaptive schedule choices from the archived static metrics and observed missingness, checks mask counts and SHA-256 digests, verifies the selected path's metrics against its fixed schedule, and recomputes means, fit counts, fit costs, oracle AP and regret. Synthetic test logs report temporal and budget checks. Independent E10 score-level spot verification retrieved labels and IDs and four exported prediction files (seed 42, 50% stress: static, periodic and budget AUC at D0, and budget AUC at D1). All six predictive metrics for the 16 monthly records matched the archived metrics at absolute tolerance $10^{-10}$. The other 164 E10 prediction files were inventoried but not independently recomputed in this review; no E11 raw prediction arrays were supplied. These audits are not a rerun of model training or proof of upstream causal feature availability.

# Discussion

## What the results establish

The original AP-based heuristic avoids retraining but is indistinguishable from the static baseline. The stress experiment reveals that a reference-based trigger can fail to activate even when a controlled perturbation measurably degrades scores relative to clean deployment. The prevalence increase and AUC decline relative to M3 make this a particularly important example of why AP should not be interpreted as a pure discrimination measure. Equation (4) explains a possible mechanism, but a counterfactual that holds class-conditional score distributions fixed was not performed. We therefore cannot attribute the AP trigger's failure solely to prevalence.

The exploratory AUC floor is more responsive in this particular cohort sequence. It uses one update in all tested configurations and delivers more AP than not updating. The evidence nevertheless does not distinguish useful feedback-driven timing from a schedule that happens to choose the same boundary. The OR controller supplies no measurable added predictive benefit because the AUC condition dominates. Periodic retraining remains the highest-AP policy in the E01–E10 aggregate comparisons where it is evaluated. A one-update schedule offers an attractive reference for the cost–quality compromise; a more complex controller requires evidence of added value against that reference, not simply a reduction in fit count relative to an unconstrained baseline.

## Implications for resource-bounded AI

A practical model-maintenance controller must distinguish two questions: whether current predictions show evidence of degradation, and whether spending the next unit of computation will improve future decisions enough to justify its cost. A threshold answers only the first, imperfectly. In this study the AP threshold is too insensitive relative to an early reference; the AUC threshold is active even without imposed stress. With delayed labels, a decision cannot respond immediately to current data deterioration. The one-update allowance also makes premature updates consequential because later evidence cannot trigger another fit. E11 demonstrates that a direct availability signal and readiness gate can distinguish the simulated persistent and transient conditions, yet a fixed early update achieves higher AP and smaller predictive regret. The cost analysis quantifies conditions under which conserving an update can outweigh the observed AP loss. This does not establish that missingness is an adequate proxy for true model-update benefit. Future work should evaluate independently chosen scenario distributions, adaptive reference windows, and learned estimates of the value of computation.

## Operational and ethical considerations

The benchmark is synthetic, and we evaluate scores rather than automatic application rejection. In actual high-stakes financial decisions, false positives may cause legitimate customers to be rejected or investigated. Threshold policy, human oversight, feature timing, subgroup performance and compliance constraints require separate validation. BAF includes demographic-related variables and was developed in part to support fairness evaluations; this study uses the Base variant and does not measure group fairness. The proposed controllers should not be taken as evidence of fair, lawful or effective production deployment. No internal company data or operational fraud-prevention outcomes are used.

# Limitations and threats to validity

**Internal validity.** Chronological gating, frozen predictions and explicit label eligibility reduce temporal leakage in the replay. However, the experiment assumes that retained engineered features are available at scoring and does not audit upstream feature generation. The benchmark is synthetic; even a perfect split cannot establish that its generating process preserves all temporal dependencies. All outcomes are assumed eventually known, unlike selective investigation or policy-dependent label acquisition. The corruption is uniform row selection with simultaneous missingness in five features, and retraining sees corrupted rows once labels mature; other outage mechanisms or recovery patterns may behave differently.

**Construct validity.** ROC-AUC and AP summarize ranking, not actual monetary prevention or calibrated probabilities. Increased fraud prevalence can affect AP, and ROC-AUC may mask changes at operational thresholds. The bootstrap calibration is heuristic and does not control repeated-testing false alarms. The resource constraint counts updates rather than elapsed compute, money, or analyst effort. Timing includes preprocessing and fitting but excludes initial training, inference and monitoring, so savings do not represent total system cost. Timing varies with CPU allocation and runtime load. The simulated stress is not genuine adversarial or conditional concept drift, and no event-level detection latency is measured.

**External and statistical validity.** Only one benchmark variant, one model family and four deployment months are evaluated; E09/E10 stress spans three of these months, and E11 includes onsets as early as M4. Three model seeds do not provide independent temporal replications. E09–E11 follow observed preceding results and reuse the same evaluation months; the scenario stress mechanisms also overlap. The findings are exploratory and subject to selection effects. The conditional bootstrap intervals do not account for future regimes, multiple comparisons or fitting uncertainty. Neither the 5% descriptive tolerance nor a small AP difference demonstrates statistical equivalence. Although E11 exhausts the four feasible one-update schedules within this short horizon, the hindsight best constant schedule is not independently selected. The cost frontier depends on synthetic scenario weights and a hypothetical AP-equivalent per-fit cost. Batch availability is visible before scoring and its threshold was not externally calibrated. External validation on longer and independently collected cohorts is required before claiming general benefits of adaptive timing.

# Conclusion

This study evaluates resource-bounded decisions about retaining or retraining a common fraud predictor. On the BAF benchmark, fixed-reference AP monitoring remains inactive despite simulated input missingness, whereas a development-calibrated ROC-AUC floor prompts updates even under clean conditions. The exploratory E11 comparison extends the analysis to all feasible single-update schedules under variable onset and duration. An availability-aware rule saves 53.85–69.23% of subsequent fits relative to fixed M5 while retaining 98.06–98.38% of its AP under the equally weighted scenario grid, but it has higher predictive regret. The retrospective cost sensitivity shows when this conservation could be valuable. These results support matched resource baselines and explicit information-readiness and utility trade-offs when evaluating adaptive maintenance; they do not establish general adaptive superiority. Independent temporal cohorts, actual confirmation times, causal feature provenance and operational costs are needed for external validation.

# Data, code and reproducibility

The public BAF Base CSV is available from [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022); the authors' documentation and original experiments are available at [Feedzai's BAF repository](https://github.com/feedzai/bank-account-fraud). The dataset is not redistributed. The accompanying reproducibility materials contain the original four notebook and Python implementations, environment information, result CSVs, manifests, tests and audit scripts. The notebooks can be executed on CPU with the same Base CSV and seed settings. The source package includes the original experiment code, aggregate and detailed CSVs, manifests and validation utilities as ancillary files; raw dataset rows and prediction arrays are not redistributed. The GitHub repository (https://github.com/Balaji-kk/Adaptive-AI-Fraud-Research) is private during author review and is not claimed as an accessible public reproducibility resource. Reproduction requires obtaining the original dataset under its applicable terms. The provided analysis uses the archived aggregate metrics, not invented or simulated numerical results beyond the specified experimental perturbations.

# AI assistance disclosure

Generative AI tools (ChatGPT and Jenni AI) assisted with research planning, code generation, manuscript drafting and editing. The experiments were executed in Kaggle by the author using the accompanying implementations. The author is responsible for verifying the methodology, data provenance, source references, code and final claims. No AI tool is an author.

# Appendix A. Reproduction details {.unnumbered}

Input SHA-256 (shown in two 32-character segments, concatenate without whitespace):

`7bf10a37ce07e72e14c1b09e5efee3d2`

`7261baff4facc7da767b0474dcf9b809`

The complete digest in the manifests is authoritative. The first stage retains the following 29 predictors: income; name/email similarity; previous and current address months; customer age; days since request; intended balance amount; payment type; ZIP count (4 weeks); velocity (6 hours, 24 hours and 4 weeks); bank branch count (8 weeks); date-of-birth distinct emails (4 weeks); employment status; credit risk score; free email indicator; housing status; home and mobile phone validity; bank months; other cards indicator; proposed credit limit; foreign request; source; session length; device OS; keep-alive session; device distinct emails (8 weeks). Exact column names are in the archived `feature_audit.csv` and `dataset_summary.json`. The four manifests specify run parameters; their shared checksum identifies the same input. Original fit times averaged across the three seeds are about 10.50 s before deployment. The E10 model floors, stress seed and per-month mask digests allow the follow-ups to be replayed without numerical threshold tuning on deployment labels. E11 uses the same floor calibration and an availability margin of 0.10 over development missingness; its full scenario specification and detailed decision records are archived. The original AP bootstrap file contains eight intervals even though its auto-generated summary markdown displayed an empty uncertainty table; Table 4 uses the CSV directly.

# References {.unnumbered}

\[1] Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys. <https://doi.org/10.1145/2523813>

\[2] Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., and Bontempi, G. (2015). Credit card fraud detection and concept-drift adaptation with delayed supervised information. IJCNN. <https://doi.org/10.1109/IJCNN.2015.7280527>

\[3] Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., and Bontempi, G. (2018). Credit card fraud detection: A realistic modeling and a novel learning strategy. IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784–3797. <https://doi.org/10.1109/TNNLS.2017.2736643>

\[4] Bayram, F., Ahmed, B. S., and Kassler, A. (2022). From concept drift to model degradation: An overview on performance-aware drift detectors. Knowledge-Based Systems, 245, 108632. <https://doi.org/10.1016/j.knosys.2022.108632>

\[5] Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R., Gama, J., and Bizarro, P. (2022). Turning the tables: Biased, imbalanced, dynamic tabular datasets for ML evaluation. NeurIPS Datasets and Benchmarks. <https://doi.org/10.52202/068431-2432>

\[6] Hinder, F., Vaquet, V., and Hammer, B. (2024). One or two things we know about concept drift—a survey on monitoring in evolving environments. Part A: detecting concept drift. Frontiers in Artificial Intelligence. <https://doi.org/10.3389/frai.2024.1330257>

\[7] Lebichot, B., Siblini, W., Paldino, G. M., Le Borgne, Y.-A., Oblé, F., and Bontempi, G. (2024). Assessment of catastrophic forgetting in continual credit card fraud detection. Expert Systems with Applications, 249, 123445. https://doi.org/10.1016/j.eswa.2024.123445 

\[8] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30. https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html 

\[9] Saito, T., and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. <https://doi.org/10.1371/journal.pone.0118432>

\[10] Russell, S., and Wefald, E. (1991). Principles of metareasoning. Artificial Intelligence, 49(1–3), 361–395. <https://doi.org/10.1016/0004-3702(91)90015-C>


\[11] Simonetto, T., Cordy, M., Ghamizi, S., Le Traon, Y., Lefebvre, C., Boystov, A., and Goujon, A. (2025). On the impact of industrial delays when mitigating distribution drifts: An empirical study on real-world financial systems. Discovering Drift Phenomena in Evolving Landscapes, DELTA 2024 post-conference proceedings. <https://doi.org/10.1007/978-3-031-82346-6_4>

\[12] Sethi, A., Gupta, P., Kansotia, S., Kant, K., and Srivasatava, N. (2025). Proactive detection of model degradation in financial fraud prediction with delayed labels. Machine Learning and Knowledge Discovery in Databases, Applied Data Science Track. <https://doi.org/10.1007/978-3-032-06118-8_16>

\[13] Feedzai Research (2022). Bank Account Fraud Dataset Suite: Datasheet. <https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf>
