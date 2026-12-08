# Phase 6b — Lead-Review Fixes (Recalibration, Decay Scenario, CIs, Redo) and Phase 7 Inputs

Work done locally only. random_state=42 everywhere. The fold-J and final base models were retrained here from the feature parquet files using the same M1 design (logistic regression, C=0.01, standardised numerics, one-hot categoricals) documented in Phase 4; prior agents' scripts were not executed and no pickle model file was loaded. Partner identities are anonymised (P-indices); aggregates only, no partner-level fraud tables.

## Fix 1 — Recalibrate

**Problem as stated by the lead:** the final model was calibrated on May–Jun rows it had already trained on, so the scores are too extreme (test sum of p ≈ 96 over 3 months vs 22 actual frauds in June; max 0.9999).

**Method.** (a) The fold-J base model (M1, C=0.01, trained on fit rows ≤2026-05-31, 10,429 rows, 119 frauds) was applied to June validation (713 rows, 22 frauds) to get out-of-sample logits. A Platt calibrator (logistic regression on the logit, C=1.0) was fitted on those June logits only. (b) That calibrator was applied to the final model's test logits (final base model retrained on all labelled train ≤2026-06-30, 11,142 rows, 141 frauds). (d) Final scores were clipped to [0.001, 0.95].

**Reconstruction check.** The old Platt was also reconstructed exactly as Phase 4 did it (base on all fit rows; Platt on the May–Jun slice, n=1,422, 36 frauds). It reproduces the shipped scores exactly: mean 0.0426 vs 0.0426, max 0.9999 vs 0.9999, correlation 1.0000 with `test_scores_raw.csv`. The comparison below is therefore apples-to-apples.

### (c) Old vs new Platt

| Calibrator | Fitted on | n / frauds | Slope | Intercept |
|---|---|---|---|---|
| Old | May–Jun slice, in-sample (rows also in training) | 1,422 / 36 | 1.0015 | 0.0502 |
| New | June out-of-sample logits (fold-J model) | 713 / 22 | 1.0717 | 0.1105 |

June check with the new Platt: sum of p = 22.0 against 22 actual frauds; max 0.9496; 12 scores > 0.5.

| Test scores | Total sum p | Jul sum p | Aug sum p | Sep sum p | Mean | Max | Count > 0.5 | Count > 0.2 |
|---|---|---|---|---|---|---|---|---|
| Old (shipped) | 96.0 | 29.0 | 30.3 | 36.8 | 0.0426 | 0.9999 | 75 | 99 |
| New, unclipped | 92.3 | 27.7 | 28.9 | 35.7 | 0.0410 | 0.9999 | 76 | 98 |
| New, clipped [0.001, 0.95] | **91.2** | **27.4** | **28.4** | **35.4** | **0.0405** | **0.95** | **76** | **98** |

Clipping capped 27 scores above 0.95 and floored 1 score below 0.001. Order preserved except 27 claims tied at 0.95.

### (e) Sanity check — and an honest failure to meet it in September

The target was a test sum of p of roughly 18–30 per month. July (27.4) and August (28.4) meet it; **September (35.4) does not**. The reason is exposure, not calibration: September contains 44 claims from the 10 known May–Jun fraud partners, against 34 in July and 34 in August, and that group carries a mean score of 0.635 — the extra 10 known-partner claims add roughly 6 expected frauds to September.

The more important finding is that the recalibration barely moved the totals (96.0 → 91.2). The old and new Platt parameters are nearly identical (slope 1.00 vs 1.07), so the in-sample calibration was **not** the source of the extreme scores. The source is the final base model itself: trained on the June frauds, it gives the known partners' test claims very high raw logits, and the June out-of-sample Platt (slope > 1) does not shrink them. Two further cautions: the new Platt is fitted on only 22 frauds, so its slope and intercept are themselves noisy; and no calibrator fitted on June can correct a persistence assumption — that is what Fix 2 is for. The recalibrated, clipped scores are the submission scores, but the September excess is carried into the decay scenario rather than calibrated away.

## Fix 2 — Persistence-adjusted (decay) estimate

**Definition, precisely.** Known-fraud partners = the 10 partners with at least one fraud in May–Jun 2026, with 112 test claims. Their mean recalibrated (clipped) score is r_k = 0.6346, sum of p = 71.1; the other 2,140 test claims have mean 0.0094, sum of p = 20.1.

- Scale factor s = 0.516 / r_k = 0.516 / 0.6346 = **0.8131**, where 0.516 is the June persistence rate (16 frauds in 31 labelled June claims from the 6 May-fraud partners; verified from train.csv: 16/31 = 51.6%).
- Stop assumption: about 1/3 of those partners stop frauding. Which partners stop is not identifiable from the data, so the stop is applied as a uniform factor of 2/3 on the group's expected frauds, not by picking partners.
- Decay score for a known-partner test claim = clip(score × s × 2/3, 0.001, 0.95) = clip(score × **0.5421**, 0.001, 0.95). All other claims keep their recalibrated score.
- Working: known-group expected frauds are 71.1 (base) → 112 × 0.516 = 57.8 (persistence-scaled) → 57.8 × 2/3 = **38.5** (decay). The actual decay sum of p for the group is 38.5, so clipping did not bind materially. Known-group mean decay score is 0.3440.

**Test economics, chosen policy P4 t=0.2, capped at 40/month (expected values, labels unknown):**

| Scenario | Month | Reviews | Expected frauds caught | Expected net Rs (primary) | Expected net Rs (sensitivity) | Net / review | Expected accuracy |
|---|---|---|---|---|---|---|---|
| Base | Jul 2026 | 31 | 20.8 | 22,670 | 30,730 | 731 | 0.9786 |
| Base | Aug 2026 | 30 | 21.5 | 29,158 | 36,958 | 972 | 0.9789 |
| Base | Sep 2026 | 37 | 28.6 | 31,872 | 41,492 | 861 | 0.9793 |
| **Base total** | **Jul–Sep** | **98** | **70.9** | **83,700** | **109,180** | **854** | — |
| Decay | Jul 2026 | 25 | 10.3 | 5,360 | 11,860 | 214 | 0.9717 |
| Decay | Aug 2026 | 26 | 11.1 | 8,020 | 14,780 | 308 | 0.9692 |
| Decay | Sep 2026 | 36 | 15.3 | 6,427 | 15,787 | 179 | 0.9625 |
| **Decay total** | **Jul–Sep** | **87** | **36.7** | **19,807** | **42,427** | **228** | — |

The decay scenario is the conservative case for Phase 7: net Rs 19,807 over three months (Rs 6,602/month) instead of Rs 83,700 (Rs 27,900/month), and expected frauds caught fall from 70.9 to 36.7. Note also that under decay the expected flag-policy accuracy falls below 97% in August (0.9692) and September (0.9625): if a third of the known partners stop, the policy still saves money but would not meet the KPI on expected accuracy. That is stated plainly in the submission form.

## Fix 3 — Bootstrap CIs for Phase 5 (fold J, June 2026, n=713, 22 frauds)

1,000 bootstrap resamples of the June validation rows, recomputing each policy on every resample. Scores are the Phase 5 fold-J calibrated scores (base on fitJ, Platt on the Apr–May slice: slope 0.8627, intercept −0.3686). The Fix 1 recalibration applies to test scores only, not to June policy evaluation — fitting a calibrator on June and applying it to June would be in-sample.

| Policy | R | TP | FP | Net Rs (primary) | Net Rs 95% CI | Accuracy | Accuracy 95% CI | Net / review | Net / review 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| P4 t=0.2 | 18 | 13 | 5 | 12,519 | [3,141, 22,570] | 0.9804 | [0.9691, 0.9902] | 696 | [240, 1,087] |
| P4 t=0.3 | 14 | 10 | 4 | 9,176 | [1,979, 17,065] | 0.9776 | [0.9677, 0.9874] | 655 | [164, 1,125] |
| P4 t=0.4 | 12 | 10 | 2 | 10,456 | [3,285, 19,672] | 0.9804 | [0.9705, 0.9902] | 871 | [398, 1,308] |
| P4 t=0.5 | 8 | 8 | 0 | 8,713 | [2,653, 15,399] | 0.9804 | [0.9691, 0.9902] | 1,089 | [779, 1,403] |
| P3 | 11 | 9 | 2 | 9,168 | [977, 16,840] | 0.9790 | [0.9691, 0.9888] | 833 | [117, 1,281] |

**Verdict: t=0.2 is kept, but only because it is highest on the mean.** Every CI overlaps every other CI on all three metrics. The net-Rs gap between t=0.2 and t=0.4 is Rs 2,063 — roughly one average fraud claim — while the CI widths are Rs 9,000–19,000. The accuracy CIs all span roughly 0.969–0.990, so no threshold is demonstrably more accurate than any other. The differences are within noise, about 2–3 frauds: moving 2–3 frauds between TP and FN swings net Rs by several thousand. The choice of t=0.2 is therefore a mean-based choice, not a statistically separated one, and the submission form says so.

## Fix 4 — Redo of Phase 5 §5.6 and Phase 6 with recalibrated scores

Chosen policy P4, t=0.2, capped at 40/month, applied to the recalibrated clipped scores:

| Month | N | Reviews (≤40) | Expected frauds caught | Expected net Rs (primary) | Expected net Rs (sensitivity) | Net / review | Expected accuracy | Sum of p (all claims) |
|---|---|---|---|---|---|---|---|---|
| Jul 2026 | 786 | 31 | 20.8 | 22,670 | 30,730 | 731 | 0.9786 | 27.4 |
| Aug 2026 | 730 | 30 | 21.5 | 29,158 | 36,958 | 972 | 0.9789 | 28.4 |
| Sep 2026 | 736 | 37 | 28.6 | 31,872 | 41,492 | 861 | 0.9793 | 35.4 |
| **Total** | **2,252** | **98** | **70.9** | **83,700** | **109,180** | **854** | — | **91.2** |

New flags per month: **Jul 31, Aug 30, Sep 37 (total 98)** — vs 31/30/38 (total 99) before recalibration; one September claim fell below 0.2. Fairness with the new flags: 8 distinct partners flagged overall (P119, P130, P161, P233, P287, P301, P319, P320), 7–8 per month; all 98 flagged claims are from partners with tenure < 365 days (tenure 9–298 days, mean 176); **0 flags fall on clean new partners**; 97 of 98 flagged claims are from the known May–Jun fraud partners. Flagged claims have mean score 0.723 and mean amount Rs 1,690.

**Phase 6 check on the new `predictions.csv` (output pasted verbatim):**

```
OK {'count': 2252.0, 'mean': 0.04048878108348135, 'std': 0.15406210958340116, 'min': 0.001, '25%': 0.003452, '50%': 0.00598, '75%': 0.0113905, 'max': 0.95}
```

Mean score 0.0405 (gate 0.01–0.06), max 0.95 after clipping, 76 scores > 0.5, distinct values > 100, row order identical to `sample_submission.csv`. Spearman correlation with the CRM-only test scores: **0.9685** (was 0.969). The old predictions were saved first as `predictions_v1.csv` (mean 0.0426, max 0.9999); `predictions.csv` now holds the recalibrated clipped scores, and `review_list.csv` was updated with the new scores, EVs and flags (98 flagged).

## Addendum — Final review (2026-12-08): decay do-nothing accuracy, P3 vs P4 t=0.5 under decay, fallback

Method, stated explicitly. The decay scenario is reused exactly as defined in Fix 2 above: known-fraud-partner scores (the 10 May–Jun fraud partners, 112 test claims) scaled by 0.5421 (= 0.516/0.6346 × 2/3), all other claims unchanged, recomputed here from the data (r_k = 0.6346, decay factor 0.5421, known-group decay sum of p = 38.5, matching 112 × 0.516 × 2/3). **The decay-adjusted p is used for both flagging and expectations**: each policy is applied to the decay scores, and expected TP/FP/FN, net Rs and accuracy are computed from those same decay scores. This is the consistent choice — flags chosen under the decay world, judged under the decay world. (The alternative, flags from the recalibrated scores with expectations under decay p, would mix two worlds and was not used.) P3 is EV + accuracy guard exactly as in Phase 5: EV under decay p, candidates with EV > 0 in descending EV order, a claim added only if p ≥ 0.5 or the month's projected accuracy stays ≥ 97% (projected accuracy = 1 − (expected FP + expected FN)/N, using decay p), capped at 40/month. Expected net uses primary costs (Rs 380 goodwill per expected FP, Rs 260 per review); sensitivity is the same without the Rs 260. Code: `phase7_fixes.py` (fresh code; reads CSV data only; predictions.csv and the model were not changed).

### Per-month decay do-nothing accuracy (1 − sum of decay p / N)

| Month | N | Sum of decay p | Expected fraud rate | Do-nothing accuracy |
|---|---|---|---|---|
| Jul 2026 | 786 | 17.8 | 2.27% | **0.9773** |
| Aug 2026 | 730 | 18.6 | 2.54% | **0.9746** |
| Sep 2026 | 736 | 22.3 | 3.03% | **0.9698** |
| Total | 2,252 | 58.7 | 2.61% | — |

### P3 and P4 t=0.5 under decay (expected values, labels unknown)

| Policy | Month | Reviews | Expected frauds caught | Expected net Rs (primary) | Expected accuracy | Do-nothing accuracy | Accuracy vs do-nothing |
|---|---|---|---|---|---|---|---|
| P4 t=0.5 | Jul 2026 | 7 | 3.6 | 2,483 | 0.9776 | 0.9773 | +0.0003 |
| P4 t=0.5 | Aug 2026 | 12 | 6.2 | 7,533 | 0.9750 | 0.9746 | +0.0004 |
| P4 t=0.5 | Sep 2026 | 9 | 4.6 | 1,645 | 0.9701 | 0.9698 | +0.0003 |
| **P4 t=0.5 total** | **Jul–Sep** | **28** | **14.4** | **11,661** | — | — | **≥ do-nothing every month** |
| P3 | Jul 2026 | 16 | 7.5 | 6,815 | 0.9762 | 0.9773 | −0.0011 |
| P3 | Aug 2026 | 22 | 9.8 | 9,854 | 0.9712 | 0.9746 | −0.0034 |
| P3 | Sep 2026 | 5 | 2.6 | 1,823 | 0.9700 | 0.9698 | +0.0002 |
| **P3 total** | **Jul–Sep** | **43** | **19.9** | **18,492** | — | — | **below do-nothing in Jul and Aug** |

For reference, the chosen policy P4 t=0.2 under decay (from Fix 2): Jul 25 reviews, net Rs 5,360, accuracy 0.9717 vs do-nothing 0.9773; Aug 26 reviews, net Rs 8,020, accuracy 0.9692 vs 0.9746; Sep 36 reviews, net Rs 6,427, accuracy 0.9625 vs 0.9698. So under decay the chosen policy saves money (Rs 19,807 total) but is **below do-nothing on expected accuracy in all three months**, and below 97% in Aug and Sep.

### Fallback choice: P4 t=0.5

**P4 t=0.5 is the safer fallback.** It is the only one of the two that keeps expected accuracy at or above do-nothing in all three months with positive net in every month (Rs 11,661 total, 28 reviews, 14.4 expected frauds caught). P3 nets more in total (Rs 18,492, 43 reviews) but falls below do-nothing on accuracy in July (−0.0011) and August (−0.0034), so it fails the stated criterion. The P4 t=0.5 margins are tiny (+0.0003 to +0.0004, i.e. a fraction of one claim per month) — it is at do-nothing, not clearly above it — and its net is Rs 8,146 lower than P3's. The fallback is therefore a "do no accuracy harm" choice, not a money-maximising one. This is what submission-form.md §2 now says.

### Item 6 — Recommendation 3 figures verified

The Rs 1,900–1,999 figures **do appear** in a phase report: `phase3_report.md`, §4.3 (Threshold bunching), histogram table and text. May–Jun: 118 claims in the 1900–2000 bin with fraud rate 8.70% (10/115 labelled); 15 claims in 2000–2100 with 0 frauds. The same section also gives the pre-May comparison (154 claims, 0 frauds) and the test pile-up (176 vs 16). No new computation was needed, and no figures were added.

## Files

- `phase6b_fix.py`, `phase6b_fix2.py` — fresh code for Fixes 1–4
- `phase6b_test_scores.csv` — test scores old / new raw / new clipped, with month
- `predictions_v1.csv` — the pre-recalibration predictions, kept for audit
- `predictions.csv` — recalibrated, clipped, Phase 6 check OK
- `review_list.csv` — updated, 98 flagged test claims
- `phase6b_report.md` — this report
- `submission-form.md` — Phase 7 (see Fix 5)
