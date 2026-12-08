# Submission Form — Kestrel Home Warranty Claim Review (Variant C)

## 1. Summary

A logistic-regression model scores every claim for fraud risk from claim, product and partner-behaviour features. The chosen policy reviews claims with calibrated probability ≥ 0.2, up to 40 per month. Expected result: 98 reviews over Jul–Sep (31/30/37), 70.9 frauds caught, net saving Rs 83,700 (Rs 854 per review) in the base case, Rs 19,807 in the conservative decay case. In the decay case, expected accuracy is 0.972 in July (above 97% but below do-nothing 0.977), 0.969 in August and 0.963 in September (below 97% and below do-nothing 0.975 and 0.970 respectively). Flag-policy accuracy in June validation is 0.980, above the 97% board KPI.

## 2. Why accuracy alone is the wrong target

Predicting "not fraud" for everything scored 98.77% accuracy on pooled labelled training data (fraud rate 1.23%) while catching zero fraud — already above the 97% KPI. Accuracy is therefore a weak target: it rewards doing nothing. At the June fraud rate of 3.09%, doing nothing scores only 96.91% accuracy — it now **fails** the KPI. The chosen policy is judged on both axes: in June validation it catches 13 of 22 frauds, saves a net Rs 12,519, and reaches 0.980 accuracy, beating do-nothing (0.969) on accuracy and on rupees. Both goals are met in June validation and in the base case; in the decay case the KPI is at risk in Aug–Sep, and the safer fallback is fixed threshold p ≥ 0.5, which keeps expected accuracy at or above do-nothing in all three test months with positive net (Rs 11,661 total), while P3 (EV + accuracy guard) falls below do-nothing in July and August. Neither goal is met by accuracy alone.

## 3. Data and traps handled

- **Duplicate resubmissions:** 681 claim numbers appear twice in training (1,362 rows, 0–5 days apart); deduped to the earliest submission, leaving 11,348 unique claims.
- **Blank labels and legacy Zoho 0s:** 215 blank labels, all CRM, were excluded. Like-for-like (older partners, pre-May), CRM fraud rate 1.19% [0.93%, 1.52%] vs legacy Zoho 0.96% [0.73%, 1.28%] — CIs overlap, so legacy rows were kept, with a CRM-only sensitivity model confirming the result.
- **May 2026 auto-approval break:** inspection of claims under Rs 2,000 fell from 92.84% pre-May to 0.5% after, and 0% in test; their share of claims rose to ~77%. Only an `auto_approved` flag carries the regime; no month feature was used.
- **Inspector fields banned:** inspection and note fields are post-payout and absent exactly where fraud concentrates, so both were banned as features.
- **Naive partner history leak:** a full-period partner fraud rate scores AUC 0.968 on May–Jun but uses future labels; the honest frozen version scores 0.612 and the 30-day-lagged version 0.740. Only frozen/lagged history was used.
- **claim_id as a time proxy:** IDs run sequentially with time (train WC700000–WC711347, test WC711348–WC713599); claim_id was banned.
- **Messy serials:** 30.3% of training serials have spaces, hyphens or case variation; serials were normalised for counting only and never used as an identity key (repeat-serial fraud rate 1.20% vs 1.28% for single-use).
- **UTC/IST note:** the pack contains no resolution timestamps, so the legacy UTC/IST difference could not be checked and does not apply.
- **4 anomalous text rows excluded:** 4 unique claims (5 rows) with long free text (138–250 characters vs a 24-character standard maximum), all labelled genuine, were excluded everywhere; their text is not quoted here.
- **Cold-start partners:** 14 test partners never appear in training (81 test claims, 3.6%); they receive the global prior rate with a `has_history = 0` flag.

## 4. Model

**Features (28):** claim level — log amount, amount/list-price ratio, days since purchase, days/warranty fraction, prior claims capped at 2+, photo, fault description, product family, auto-approved flag, near-threshold flag (Rs 1,500–1,999); partner static — partner type, shrunk city fraud rate, log tenure; partner behaviour, label-free, from past claims only — claim counts over 7/30/90 days, small-claim count and share over 30 days, near-threshold share, growth ratio, photo rate, mean prior claims, share of early claims, claims per day since onboarding; partner label history, frozen — labelled count, shrunk fraud rate, frauds in the 60 days before the cutoff, has-history flag.

**Model chosen:** logistic regression (L2, C=0.01), chosen for the best fold-J PR-AUC among a simple rule, logistic regression and gradient boosting; where confidence intervals overlapped, the simpler model won.

**Validation design:** fold J (fit to 31 May, validate June, n=713, 22 frauds) is primary; fold A (fit to 30 Apr, validate May–Jun, n=1,422, 36 frauds) is a regime-generalisation check; partner-grouped cross-validation (5 folds by partner) measures performance on unseen partners.

**Metrics (bootstrap 95% CIs, 1,000 resamples):** fold J — PR-AUC 0.616 [0.403, 0.798], ROC-AUC 0.839 [0.713, 0.951], Brier 0.018, recall@40 0.682, precision@40 0.375 (15 of 22 frauds in the top 40). Fold A — PR-AUC 0.015, ROC-AUC 0.209 [0.131, 0.297]. Partner-grouped CV pooled PR-AUC 0.553 (base rate 0.025), so the model does not collapse to partner memorisation. CRM-only model: PR-AUC 0.622, test-score Spearman correlation with the primary model 0.969.

**Calibration:** Platt scaling on the logit, fitted on out-of-sample June logits (slope 1.072, intercept 0.111); scores clipped to [0.001, 0.95]. This replaced a calibrator fitted on rows the model had trained on (slope 1.002, intercept 0.050). The recalibration barely moved the totals (test sum of probabilities 96.0 → 91.2), because the extreme scores come from the model itself, not the calibrator — see Limitations.

## 5. Threshold and economics

**Cost model (primary):** a fraud claim paid out loses the full claim amount; a genuine claim held costs Rs 380 goodwill; every reviewed claim costs Rs 260. Sensitivity case: same without the Rs 260. A claim is worth reviewing only when p × A − (1 − p) × 380 − 260 > 0, i.e. p > 640 / (A + 380) — for a Rs 1,500 claim p must exceed 34.0%, for Rs 2,000 it is 26.9%, for Rs 5,000 it is 11.9%.

**Policy comparison, June validation (n=713, 22 frauds, do-nothing accuracy 0.969):**

| Policy | Reviews | TP | FP | Net Rs | Net Rs 95% CI | Flag accuracy |
|---|---|---|---|---|---|---|
| Top 40 every month | 40 | 15 | 25 | 1,140 | — | 0.955 |
| Expected value > 0 | 21 | 11 | 10 | 7,071 | — | 0.971 |
| EV + accuracy guard | 11 | 9 | 2 | 9,168 | [977, 16,840] | 0.979 |
| Fixed p ≥ 0.2 | 18 | 13 | 5 | 12,519 | [3,141, 22,570] | 0.980 |
| Fixed p ≥ 0.3 | 14 | 10 | 4 | 9,176 | [1,979, 17,065] | 0.978 |
| Fixed p ≥ 0.4 | 12 | 10 | 2 | 10,456 | [3,285, 19,672] | 0.980 |
| Fixed p ≥ 0.5 | 8 | 8 | 0 | 8,713 | [2,653, 15,399] | 0.980 |

**Chosen policy: fixed threshold p ≥ 0.2, capped at 40 reviews per month.** It has the highest mean net saving among policies keeping accuracy ≥ 97%, but the confidence intervals overlap heavily — the gap to p ≥ 0.4 is Rs 2,063, roughly one average fraud claim, so the threshold choice is within noise (about 2–3 frauds) and is a mean-based choice, not a statistically separated one. Reviewing all 40 slots every month is the worst policy on both axes (net Rs 1,140, accuracy 0.955).

**Expected test outcome (model-based estimates, labels unknown):** Jul 31 reviews, 20.8 frauds caught, net Rs 22,670; Aug 30, 21.5, Rs 29,158; Sep 37, 28.6, Rs 31,872 — total 98 reviews, 70.9 frauds caught, **net Rs 83,700 primary (Rs 109,180 sensitivity), Rs 854 per review**, expected accuracy ≈ 0.979 per month.

**Conservative (decay) case:** the known fraud partners' scores were scaled so their expected fraud rate equals the June persistence rate of 51.6%, and a third of them were assumed to stop. Expected outcome then falls to 87 reviews, 36.7 frauds caught, **net Rs 19,807 primary (Rs 42,427 sensitivity), Rs 228 per review**, and expected accuracy drops below 97% in August (0.969) and September (0.963). The base case is conditional on the May–Jun pattern continuing; the decay case is what to plan on.

Operating rule: start July at p >= 0.2. At month end, compare the known partners' confirmed fraud rate with the June persistence rate (51.6%). If it falls below about 35%, switch to p >= 0.5 for the next month.

## 6. New partners

Fraud is concentrated in a few outlets, not spread across new partners. The 10 partners with fraud in May–Jun account for 112 of the 2,252 test claims (5.0%). The 6 partners with May fraud had 16 frauds in 31 June claims (51.6%) against 0.88% for all other partners. The chosen policy's 98 test flags fall on 8 distinct partners, all onboarded in the last 12 months (tenure 9–298 days, mean 176), and **0 flags fall on the 38 clean new partners** (218 test claims, zero fraud in training). New partners are **not** flagged as a group: the flags are driven by frozen partner history and claim velocity (flagged claims average 4.40 frauds in the prior 60 days vs 0.007 for unflagged), not by tenure. The 38 clean new partners are the fairness check for this — if a future policy starts flagging them, it is flagging the wrong thing.

## 7. Limitations and risks

- **Small fraud counts, wide intervals.** June validation has 22 frauds; PR-AUC 0.616 has a CI of [0.403, 0.798] and June net Rs a CI of [3,141, 22,570]. Every number above should be read with that width in mind.
- **Regime shift — fold A failed.** A model fit only to April scores ROC-AUC 0.209 on May–Jun: inverted, pointing at the wrong partners. When the fraud pattern shifts, the model points at the wrong partners. All test value depends on the May–Jun pattern continuing into Jul–Sep.
- **Dependence on partner history.** The frozen history feature is strong in fold J (AUC 0.864) but was near-useless in fold A (0.611), because the May–Jun fraud partners had no pre-May fraud. If those partners stop, or new fraud partners appear with no history, only the weaker behaviour features (grouped-CV PR-AUC 0.553) can catch them.
- **Recalibration did not tame the scores.** The out-of-sample Platt refit barely changed test totals, and September's implied fraud count (35.4) sits above the 18–30/month sanity band because September holds 44 known-partner claims. The September figure is a persistence assumption, not a measured rate.
- **Label noise.** About 2 frauds are estimated to be hidden among legacy Zoho zeros; 215 CRM labels are blank and excluded. Neither changes the conclusions, but both widen the uncertainty.

## 8. Recommendations

1. **Act at partner level, not claim by claim.** About 112 test claims come from about 10 partners. Auditing those partners, or removing them from auto-approval under Rs 2,000, is cheaper than reviewing their claims one by one. Once those partners are handled directly, use review slots only for claims that pass the break-even p > 640/(A+380). Do not fill the 40 slots by default: a review of a low-risk claim loses about Rs 640.
2. **Retrain monthly with fresh labels.** Partner history goes stale fast — the May fraud partners had no history at all in April, and two of the six May-fraud partners had already stopped by June.
3. **Restore sampled inspection for auto-approved claims from high-velocity partners.** The Rs 2,000 auto-approval rule created the blind spot the fraud moved into (118 claims at Rs 1,900–1,999 in May–Jun with 8.7% fraud, vs 15 claims just above Rs 2,000 with none); a small random sample from fast-growing outlets closes it without re-inspecting everything.
4. **Review the 97% KPI definition with the board.** Accuracy alone rewards doing nothing (98.77% on pooled training data, 0 frauds caught), and at the June fraud rate doing nothing scores 96.9% — it fails the KPI while catching nothing. Report rupees saved and frauds caught alongside accuracy, or the KPI will keep rewarding inaction.

## 9. Data handling

Everything was processed locally in the engagement workspace. No customer or operational data was published, uploaded to a public repository, or shared beyond the engagement team. No text from the anomalous rows is quoted anywhere in this form. Partner identities are anonymised throughout; only aggregates are reported.
