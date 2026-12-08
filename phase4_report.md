# Phase 4 — Model Training and Validation: Kestrel Home Warranty Claim Review (Variant C)

Work done locally only. random_state=42 everywhere. All validation numbers carry a bootstrap 95% CI (1,000 resamples). No test labels exist; nothing was tuned on test. Partner identities are anonymised in this report (P-indices in local CSVs only); aggregates only, no partner-level fraud tables.

## 4.0 Setup

- Features: the 28-feature final list from Phase 3 (25 numeric + description, family, partner_type as categoricals).
- Folds: A — fit ≤2026-04-30 (9,720 labelled, 105 frauds), validate May–Jun 2026 (1,422, 36 frauds); J — fit ≤2026-05-31 (10,429, 119 frauds), validate Jun 2026 (713, 22 frauds). Fold J is primary, fold A secondary.
- Fit-row label history uses a 30-day lag (Phase 3 addendum); validation rows use labels frozen at the cutoff.

## 4.1 Models trained (exactly these three)

1. **M0 baseline rule:** score = auto_approved × partner_shrunk_rate + 1e-6 × small_30d_count. No training, no calibration.
2. **M1 logistic regression:** standardised numeric features, one-hot categoricals, L2, class_weight=None. C chosen from {0.01, 0.1, 1} on fold J.
3. **M2 gradient boosting:** HistGradientBoostingClassifier, learning_rate 0.05, min_samples_leaf 40, L2 0.1, early stopping replaced by config selection on an inner time split (see 4.2). 4 configurations: (max_depth, max_iter) = (2,100), (3,100), (2,300), (3,300).

## 4.2 Calibration — design, and the diagnostic that forced it

Calibration is Platt scaling on an inner time-ordered slice of the fit set (the last 2 months of fit rows), never on the validation window. Two diagnostics shaped the exact design:

- **The base model must be trained on all fit rows.** A base model trained only on fit rows before the calibration slice cannot learn the May regime: M1 C=0.1 trained on fit rows <2026-04-01 scores ROC 0.44, PR-AUC 0.029 on June; trained on all fit rows to 2026-05-31 it scores ROC 0.82, PR-AUC 0.60. Pre-May signals invert in June, so excluding the last 2 months of fit data removes the only data that resembles the validation window.
- **Platt must be fitted on the logit (decision values), not on raw probabilities.** Platt on raw probabilities compresses scores badly: on June the maximum calibrated score was 0.058 and Brier was 0.029, with the top bin observing 77% fraud at a mean score of 0.065. Platt on the logit (temperature scaling) preserves spread: June Brier 0.018, top-bin mean score 0.31 against 0.41 observed. The calibrator is fitted only on the inner slice, never on validation.

For fold J the calibration slice is Apr–May 2026 (1,418 fit rows, 23 frauds); for fold A it is Mar–Apr 2026; for the final fit it is May–Jun 2026 (1,422 rows, 36 frauds).

## 4.3 Metrics — fold J (primary) and fold A (secondary)

Fold J validation, June 2026 (n=713, 22 frauds, rate 3.09%):

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier [95% CI] | Recall@40 | Precision@40 | TP / FP / FN |
|---|---|---|---|---|---|---|
| M0 rule | 0.217 [0.130, 0.352] | 0.888 [0.796, 0.958] | 0.029 [0.019, 0.041] | 0.591 [0.333, 0.786] | 0.325 [0.150, 0.450] | 13 / 27 / 9 |
| M1 (C=0.01) | **0.616 [0.403, 0.798]** | 0.839 [0.713, 0.951] | 0.018 [0.011, 0.027] | 0.682 [0.474, 0.857] | 0.375 [0.200, 0.526] | 15 / 25 / 7 |
| M2 (depth 2, 100 trees) | 0.367 [0.197, 0.575] | 0.875 [0.767, 0.959] | 0.028 [0.017, 0.039] | 0.682 [0.435, 0.867] | 0.375 [0.200, 0.500] | 15 / 25 / 7 |

Fold A validation, May–Jun 2026 (n=1,422, 36 frauds, rate 2.53%):

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier [95% CI] | Recall@40 May | Recall@40 Jun |
|---|---|---|---|---|---|
| M0 rule | 0.043 [0.030, 0.062] | 0.708 [0.650, 0.764] | 0.026 [0.018, 0.034] | 0.000 (0/14) | 0.000 (0/22) |
| M1 (C=0.01) | 0.015 [0.011, 0.022] | 0.209 [0.131, 0.297] | 0.029 [0.021, 0.037] | 0.000 (0/14) | 0.000 (0/22) |
| M2 (depth 2, 100 trees) | 0.015 [0.011, 0.021] | 0.193 [0.133, 0.258] | 0.029 [0.021, 0.038] | 0.000 (0/14) | 0.000 (0/22) |

**Fold A does not generalise — and that is the finding, verified independently.** A model fit only to April ranks May–Jun frauds at the bottom: M1 ROC 0.209 (inverted ROC 0.791), PR-AUC 0.015, below the 0.025 base rate. Every model's top 40 in May and in June catches 0 frauds. The reason, checked directly: the top-40 claims in June are dominated by partners with high frozen (pre-May) fraud rates (mean shrunk rate 0.109), while June fraud claims have a mean shrunk rate of 0.007 — essentially the prior, because those partners had no pre-May fraud — and shorter tenure (mean log-tenure 4.93 vs 7.14 for the top 40). The pre-May regime is not just uninformative for May–Jun, it is inverted. Fold A therefore measures regime generalisation and the answer is that it fails; fold J is the only fold that measures performance on the current regime, which is why it is primary. This also means test performance depends on the May–Jun regime persisting into Jul–Sep — if it shifts again, scores will degrade, and that risk is carried into the submission form.

### C / configuration selection on fold J

| M1 C | PR-AUC J | ROC-AUC J | Brier J |
|---|---|---|---|
| 0.01 | 0.616 | 0.839 | 0.018 |
| 0.1 | 0.601 | 0.820 | 0.019 |
| 1.0 | 0.572 | 0.805 | 0.020 |

| M2 (depth, trees) | PR-AUC J | ROC-AUC J | Brier J |
|---|---|---|---|
| (2, 100) | 0.367 | 0.875 | 0.028 |
| (3, 100) | 0.187 | 0.805 | 0.029 |
| (2, 300) | 0.352 | 0.829 | 0.027 |
| (3, 300) | 0.174 | 0.743 | 0.031 |

Heavier regularisation wins for M1 (C=0.01); shallower trees win for M2 (depth 2 beats depth 3 by a wide margin). Both point the same way: with 105–119 fit frauds, the model must be kept simple.

## 4.4 Calibration tables (fold J, 5 bins)

M1 (C=0.01), Brier 0.018:

| Score bin | n | Frauds | Mean score | Observed rate |
|---|---|---|---|---|
| ≤0.01 | 281 | 3 | 0.007 | 0.011 |
| 0.01–0.02 | 242 | 2 | 0.014 | 0.008 |
| 0.02–0.05 | 125 | 1 | 0.030 | 0.008 |
| 0.05–0.10 | 28 | 1 | 0.074 | 0.036 |
| 0.10–1.00 | 37 | 15 | 0.311 | 0.405 |

M2 (depth 2, 100 trees), Brier 0.028:

| Score bin | n | Frauds | Mean score | Observed rate |
|---|---|---|---|---|
| ≤0.01 | 446 | 2 | 0.005 | 0.004 |
| 0.01–0.02 | 171 | 4 | 0.014 | 0.023 |
| 0.02–0.05 | 54 | 1 | 0.030 | 0.019 |
| 0.05–0.10 | 25 | 7 | 0.071 | 0.280 |
| 0.10–1.00 | 17 | 8 | 0.404 | 0.471 |

M1 is the better-calibrated model; M2 is under-confident in the 0.05–0.10 bin (7 of 25 claims are fraud, mean score 0.071). Both concentrate fraud in the top bin: M1's top bin holds 15 of 22 June frauds in 37 claims.

## 4.5 Choosing the model

**Chosen model: M1 logistic regression, C=0.01.** It has the best fold J PR-AUC (0.616 vs 0.367 for M2 and 0.217 for M0). Its CI (0.403–0.798) overlaps M2's (0.197–0.575), so by the stated rule the simpler model is chosen — and M1 is both the best and the simpler of the two fitted models. M0's ROC-AUC on fold J (0.888) is higher than M1's (0.839), but its PR-AUC is far lower (0.217 vs 0.616): M0 ranks many frauds highly in aggregate but its top-40 precision is worse, and on fold A it catches nothing. PR-AUC is the selection metric because the review cap makes the top of the ranking the only part that matters.

## 4.6 Extra checks

### (a) Partner-grouped CV (May–Jun, GroupKFold by partner, 5 folds, label features frozen at 2026-04-30)

360 distinct partners in May–Jun; 1,422 rows, 36 frauds. One fold (fold 3) contains 0 frauds in its test set, so no per-fold PR-AUC is reported for it.

| Fold | Test n | Test frauds | M0 PR-AUC | M1 PR-AUC | M2 PR-AUC |
|---|---|---|---|---|---|
| 0 | 285 | 11 | 0.104 | 0.343 | 0.317 |
| 1 | 285 | 11 | 0.066 | 0.913 | 0.914 |
| 2 | 284 | 7 | 0.036 | 0.782 | 0.787 |
| 3 | 284 | 0 | — | — | — |
| 4 | 284 | 7 | 0.065 | 0.184 | 0.176 |

Pooled out-of-fold PR-AUC (base rate 0.0253): M0 0.043, **M1 0.553**, M2 0.474. Pooled ROC-AUC: M0 0.708, M1 0.908, M2 0.928. **PR-AUC does not collapse to the base rate**, so the model does not mostly memorise partners — the label-free behaviour features (claim velocity, small-claim volume) carry signal on partners the model has never seen fraud from. But per-fold PR-AUC varies from 0.18 to 0.91: performance on unseen partners is unstable and depends on whether the held-out fold contains a fraud partner whose behaviour resembles the training partners. That variance is a real limitation for test, where new fraud partners may appear.

### (b) CRM-only sensitivity (chosen model M1)

CRM-only fit (fold J): 5,823 rows, 73 frauds (vs 10,429 / 119 for all sources). Fold J metrics on the same June validation set: PR-AUC 0.622, ROC-AUC 0.810, Brier 0.018, recall@40 0.682, precision@40 0.375 (TP 15) — essentially identical to the primary model (PR-AUC 0.616, ROC 0.839, Brier 0.018, same top-40). The legacy Zoho labels are not driving the result. Spearman correlation between the primary and CRM-only test scores: **0.969** (p < 0.001). Mean CRM-only test score 0.0429 vs primary 0.0426.

### (c) Feature importance

M1 coefficients, top 10 by |coefficient| (standardised features):

| Feature | Coefficient |
|---|---|
| ratio | +0.445 |
| prior_claims_capped | +0.323 |
| partner_shrunk_rate | +0.248 |
| claims_per_day_onboarding | +0.222 |
| partner_fraud_60d | +0.183 |
| auto_approved | +0.181 |
| log_amount | +0.169 |
| partner_labelled_count | −0.158 |
| mean_prior_claims_90d | +0.153 |
| count_7d | −0.100 |

M2 permutation importance on fold J (average_precision, top 10): claims_per_day_onboarding 0.218, count_90d 0.062, log_amount 0.024, partner_fraud_60d 0.014, mean_prior_claims_90d 0.011, prior_claims_capped 0.007, auto_approved 0.006, days_since_purchase 0.002, ratio 0.002, log_tenure_days 0.001. Both models agree that partner claim velocity (claims per day, 90-day count) and frozen partner history are the main drivers; M1 additionally leans on ratio and prior claims, which were strong pre-May signals and are weak in May–Jun univariately — a reminder that the M1 coefficients are a blend of the old and new regimes.

## 4.7 Leakage alarm

Not triggered. Fold J PR-AUC is 0.616 for the chosen model (alarm threshold 0.8), and recall@40 is 0.682 with precision@40 0.375 (alarm requires 100% recall with precision >70%). No BLOCKERS.md entry was needed.

## 4.8 Final fit for test

Chosen model (M1, C=0.01) refit on all fit rows ≤2026-06-30 (11,142 labelled, 141 frauds), calibrated on the May–Jun slice (1,422 rows, 36 frauds) using the logit-Platt design in 4.2. Saved: `chosen_model.pkl` and `test_scores_raw.csv`.

- Mean test score: **0.0426** — inside the 0.01–0.06 gate. Min 0.0014, max 0.9999. Share of test claims with score >0.1: 4.8%; >0.2: 4.4%; >0.5: 3.3%.
- Sanity check against Phase 2 bounds: mean test score 0.0426 against a June fraud rate of 3.09% is plausible (the model scores the May–Jun fraud partners' test claims highly); it is not far above the base rate, and no metric is near the alarm thresholds.

## Gate 4

- [x] All 3 models have fold J and fold A metrics with CIs.
- [x] The calibration table is reported (4.4).
- [x] The grouped-CV and CRM-only results are reported (4.6).
- [x] The leakage alarm is not triggered, or is explained (4.7).
- [x] Mean test score is 0.0426, between 0.01 and 0.06.

Files: `phase4_train.py`, `phase4_extra.py`, `phase4_results.pkl`, `phase4_models.pkl`, `phase4_importance.pkl`, `phase4_grouped_cv.pkl`, `chosen_model.pkl`, `test_scores_raw.csv`, `test_scores_crm.csv`.
