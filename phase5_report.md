# Phase 5 — Threshold and Economics under the 40/Month Cap: Kestrel Home Warranty Claim Review (Variant C)

Work done locally only. Chosen model is M1 logistic regression (C=0.01) from Phase 4, with calibrated scores. Fold J (June 2026) is the main evaluation; fold A (May and June separately) is a second view. Partner identities are anonymised in this report; aggregates only, no partner-level fraud tables. All rupee figures use the primary cost model (fraud paid = full claim amount, genuine held = Rs 380, every review = Rs 260); the sensitivity case (without Rs 260) is reported alongside.

## 5.0 Policies compared

- **P1 top 40:** the 40 highest-scored claims each month.
- **P2 expected value:** EV = p×A − (1−p)×380 − 260; review claims with EV > 0 in descending EV order, up to 40/month.
- **P3 EV + accuracy guard:** like P2, but a claim is added only if p ≥ 0.5 or the month's projected accuracy stays ≥ 97% after adding it. Projected accuracy = 1 − (expected FP + expected FN)/N, using calibrated p.
- **P4 fixed probability threshold:** review claims with p ≥ t, capped at 40/month, for t in {0.2, 0.3, 0.4, 0.5}, chosen on fold J.

## 5.1 Policy comparison — fold J, June 2026 (n=713, 22 frauds, do-nothing accuracy 0.9691)

| Policy | R | TP | FP | FN | Recall | Precision | Gross Rs | Net Rs (primary) | Net Rs (sensitivity) | Net Rs / review | Flag accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 top 40 | 40 | 15 | 25 | 7 | 0.682 | 0.375 | 21,040 | 1,140 | 11,540 | 28 | 0.955 |
| P2 EV > 0 | 21 | 11 | 10 | 11 | 0.500 | 0.524 | 16,331 | 7,071 | 12,531 | 337 | 0.971 |
| P3 EV + guard | 11 | 9 | 2 | 13 | 0.409 | 0.818 | 12,788 | 9,168 | 12,028 | 833 | 0.979 |
| **P4 t=0.2** | **18** | **13** | **5** | **9** | **0.591** | **0.722** | **19,099** | **12,519** | **17,199** | **696** | **0.980** |
| P4 t=0.3 | 14 | 10 | 4 | 12 | 0.455 | 0.714 | 14,336 | 9,176 | 12,816 | 655 | 0.978 |
| P4 t=0.4 | 12 | 10 | 2 | 12 | 0.455 | 0.833 | 14,336 | 10,456 | 13,576 | 871 | 0.980 |
| P4 t=0.5 | 8 | 8 | 0 | 14 | 0.364 | 1.000 | 10,793 | 8,713 | 10,793 | 1,089 | 0.980 |

## 5.2 Policy comparison — fold A (second view)

May 2026 (n=709, 14 frauds, do-nothing accuracy 0.9803) and June 2026 (n=713, 22 frauds, do-nothing 0.9691). The fold A model is fit only to April, so it is the inverted model from Phase 4 (ROC 0.209).

| Policy | May: R / TP / FP | May net Rs | May accuracy | Jun: R / TP / FP | Jun net Rs | Jun accuracy |
|---|---|---|---|---|---|---|
| P1 top 40 | 40 / 0 / 40 | −25,600 | 0.924 | 40 / 0 / 40 | −25,600 | 0.913 |
| P2 EV > 0 | 8 / 0 / 8 | −5,120 | 0.969 | 9 / 0 / 9 | −5,760 | 0.957 |
| P3 EV + guard | 8 / 0 / 8 | −5,120 | 0.969 | 9 / 0 / 9 | −5,760 | 0.957 |
| P4 t=0.2 | 7 / 0 / 7 | −4,480 | 0.970 | 11 / 0 / 11 | −7,040 | 0.954 |
| P4 t=0.3 | 4 / 0 / 4 | −2,560 | 0.975 | 7 / 0 / 7 | −4,480 | 0.959 |
| P4 t=0.4 | 4 / 0 / 4 | −2,560 | 0.975 | 7 / 0 / 7 | −4,480 | 0.959 |
| P4 t=0.5 | 3 / 0 / 3 | −1,920 | 0.976 | 4 / 0 / 4 | −2,560 | 0.964 |

Every policy loses Rs 640 per review in fold A (each review costs Rs 260 + Rs 380 and catches nothing), and every policy's accuracy is below do-nothing in both months. The economics in fold A are negative across the board — the same regime story as Phase 4. The chosen policy's value depends entirely on the model having seen May data (fold J). If the regime shifts again in test, the realised net will fall toward the fold A outcome, not the fold J outcome.

## 5.3 Choosing the policy

**Chosen policy: P4, fixed probability threshold t = 0.2, capped at 40/month.** Among the policies that keep flag-policy accuracy ≥ 97% in fold J (P2, P3, and all four P4 thresholds — P1 at 0.955 does not qualify), P4 t=0.2 has the highest net Rs per month (Rs 12,519, vs Rs 10,456 for t=0.4, Rs 9,176 for t=0.3, Rs 9,168 for P3, Rs 7,071 for P2). It reviews 18 claims in June, catches 13 of 22 frauds, and its flag accuracy of 0.980 beats do-nothing (0.969). The threshold was chosen on fold J among {0.2, 0.3, 0.4, 0.5} by the same rule (highest net subject to accuracy ≥ 97%).

Why not P1: reviewing all 40 slots is the worst policy on both axes — net Rs 1,140 (Rs 28/review) and accuracy 0.955, below do-nothing. As the Phase 2 review predicted, "always review the top 40" holds precision at ~37% and pushes accuracy down. Why not P3: it is the most accurate per review (Rs 833/review, precision 0.818) but it reviews only 11 claims and leaves Rs 3,351/month on the table versus P4 t=0.2. Why not t=0.5: perfect precision (8/8) and the highest net per review (Rs 1,089), but it catches only 8 frauds and nets Rs 8,713 — less than t=0.2.

## 5.4 Sanity bounds

Phase 2 bounds: May–Jun frauds average Rs 1,865; about 20 frauds/month maximum; at 50% precision a review nets about Rs 480; maximum gross catch about Rs 37,000/month. Fold J, P4 t=0.2: gross Rs 19,099 (below Rs 37,000), net Rs 12,519, net per review Rs 696. Net per review above the Rs 480 estimate is explained by precision, not a leak: at 72% precision with an average caught amount of Rs 1,469, expected net per review is 0.72×1,469 − 0.28×380 − 260 ≈ Rs 692, matching the observed Rs 696. Nothing in fold J is far above either bound.

## 5.5 Fairness check — chosen policy (P4 t=0.2)

| View | Flagged | Tenure < 365 days | Tenure ≥ 365 days | Distinct partners flagged | Flags on clean new partners | Clean share |
|---|---|---|---|---|---|---|
| Fold J, Jun 2026 | 18 | 18 | 0 | 4 | 0 | 0.0% |
| Fold A, May 2026 | 7 | 0 | 7 | 5 | 0 | 0.0% |
| Fold A, Jun 2026 | 11 | 0 | 11 | 5 | 0 | 0.0% |
| Test, Jul 2026 (est.) | 31 | 31 | 0 | 7 | 0 | 0.0% |
| Test, Aug 2026 (est.) | 30 | 30 | 0 | 8 | 0 | 0.0% |
| Test, Sep 2026 (est.) | 38 | 38 | 0 | 8 | 0 | 0.0% |

**Clean-new-partner share is 0% everywhere — well below the 25% trigger — so no tenure-weight reduction was made.** The 100% tenure-<365-days concentration in fold J and test needs stating plainly, though: every flagged claim is from a partner onboarded in the last 12 months. That is not a rule that flags new partners as a group — the flags fall on 4 distinct partners in June and 7–8 per test month, and none of them is one of the 38 clean new partners. What drives the flags is frozen partner history and claim velocity, not tenure: on test, flagged claims have mean partner_shrunk_rate 0.111 vs 0.011 for unflagged, mean partner_fraud_60d 4.40 vs 0.007, mean claims-per-day 0.147 vs 0.039, and mean 90-day claim count 11.8 vs 5.8; ratio and log_amount are essentially identical between flagged and unflagged. Tenure's own coefficient in the chosen model is small (log_tenure_days is not in the top 10 coefficients), so reducing its weight would not change the flags — the concentration comes from the fact that the current fraud is concentrated in a few recently-onboarded outlets, and the model flags those outlets specifically. The fold A contrast is instructive: the April-fit model flags only older partners (all 18 fold A flags are tenure ≥ 365 days), because it learned the old regime. If a new fraud partner appears in test with no history, the behaviour features (velocity, small-claim volume) are the only thing that can catch it — that is the grouped-CV result from Phase 4, and it is weaker (pooled PR-AUC 0.553) than the history-driven performance.

## 5.6 Apply to test — ESTIMATES (model-based, labels unknown)

Chosen policy P4 t=0.2 applied to calibrated test scores:

| Month | N | Reviews (≤40) | Expected frauds caught | Expected net Rs (primary) | Expected net Rs (sensitivity) | Expected net / review | Expected accuracy |
|---|---|---|---|---|---|---|---|
| Jul 2026 | 786 | 31 | 20.7 | 22,413 | 30,473 | 723 | 0.976 |
| Aug 2026 | 730 | 30 | 21.7 | 29,847 | 37,647 | 995 | 0.977 |
| Sep 2026 | 736 | 38 | 28.5 | 31,013 | 40,893 | 816 | 0.976 |
| **Total** | **2,252** | **99** | **71.0** | **83,273** | **108,013** | **841** | — |

Expected frauds caught = sum of calibrated p over flagged claims; expected accuracy = 1 − (expected FP + expected FN)/N per month.

**These estimates exceed the Phase 2 sanity bounds, and the reason was investigated rather than assumed away.** The model's implied fraud count in test is 29.0 (Jul), 30.3 (Aug) and 36.8 (Sep) — above June's observed 22 — and the expected gross catch in September is above the Rs 37,000/month bound. The cause is concentration, not a leak: the 112 test claims from the 10 partners with fraud in May–Jun carry a mean score of 0.634 (sum of p = 71.0), while the other 2,140 test claims carry a mean score of 0.0117 (sum of p = 25.0). All 75 test claims with p > 0.5 belong to those partners. On June validation the model is well calibrated in aggregate (sum of p = 22.7 against 22 actual frauds), so the model is not systematically overconfident — the test estimates are what you get if those partners keep frauding at June rates (June persistence was 51.6% for the May-fraud core). If they stop — 2 of the 6 May-fraud partners stopped in June — the realised catch and net will be far lower, toward the fold A outcome. Treat the test numbers as conditional on persistence, not as a forecast.

## Gate 5

- [x] The policy comparison table is complete for folds J and A.
- [x] The chosen policy is stated with its reason (5.3).
- [x] Every test month has ≤ 40 flagged claims (31, 30, 38).
- [x] The fairness check is reported (5.5); clean-new-partner share is 0%, below the 25% trigger.
- [x] Both cost cases (with and without Rs 260) are reported.

Files: `phase5.py`, `phase5_results.pkl`, `phase5_choice.pkl`, `review_list.csv` (99 flagged test claims; not the submission).

---

## Addendum — Lead-review fixes (Phase 6b, 2026-12-08)

**Recalibration (Fix 1).** The final model's Platt calibrator was refitted on the fold-J model's out-of-sample June logits (slope 1.0717, intercept 0.1105) instead of the in-sample May–Jun slice (slope 1.0015, intercept 0.0502), and test scores were clipped to [0.001, 0.95]. The change is small: test sum of p falls from 96.0 to 91.2 (Jul 27.4, Aug 28.4, Sep 35.4 per month), mean score from 0.0426 to 0.0405, max from 0.9999 to 0.95. September remains above the 18–30/month sanity band because it holds 44 known-partner claims vs 34 in July and August. Full detail in `phase6b_report.md`.

**Bootstrap CIs (Fix 3, fold J June, 1,000 resamples).** P4 t=0.2: net Rs 12,519 [3,141, 22,570], accuracy 0.9804 [0.9691, 0.9902], net/review Rs 696 [240, 1,087]. P4 t=0.3: 9,176 [1,979, 17,065], 0.9776 [0.9677, 0.9874], 655 [164, 1,125]. P4 t=0.4: 10,456 [3,285, 19,672], 0.9804 [0.9705, 0.9902], 871 [398, 1,308]. P4 t=0.5: 8,713 [2,653, 15,399], 0.9804 [0.9691, 0.9902], 1,089 [779, 1,403]. P3: 9,168 [977, 16,840], 0.9790 [0.9691, 0.9888], 833 [117, 1,281]. All CIs overlap on all three metrics; t=0.2 is kept because it is highest on mean net Rs, and the differences are within noise (about 2–3 frauds).

**Recalibrated test numbers (Fix 4, replacing §5.6).** Chosen policy P4 t=0.2 on recalibrated scores: Jul 31 reviews, 20.8 expected frauds caught, net Rs 22,670; Aug 30, 21.5, Rs 29,158; Sep 37, 28.6, Rs 31,872; total 98 reviews, 70.9 expected frauds, net Rs 83,700 primary / Rs 109,180 sensitivity. **Decay scenario (Fix 2, conservative case):** 87 reviews, 36.7 expected frauds, net Rs 19,807 primary / Rs 42,427 sensitivity; expected accuracy under decay falls below 97% in Aug (0.9692) and Sep (0.9625). `predictions.csv` now holds the recalibrated clipped scores (old version kept as `predictions_v1.csv`); Phase 6 check prints OK, mean 0.0405.
