# Phase 3 — Feature Building: Kestrel Home Warranty Claim Review (Variant C)

Work done locally only. One time-safe pipeline, univariate diagnostics only. No final model trained.

Corrections from the Phase 2 review, applied:
- Honest history (B, 30-day lag) is **dropped as a model feature**, kept only for reference (Phase 2: AUC 0.740). The frozen encoding is the honest stand-in for test, because test is scored in one pass with labels frozen at 30 Jun and August claims cannot use July labels.
- Fold J (freeze 31 May, validate June) is the **primary fold** for feature and model choice. Fold A is kept as a regime-generalisations check only.
- Tenure + city are not combined into any interaction feature. Partner identity is carried explicitly through frozen history, not accidentally through tenure×city.
- Accuracy / economics sanity bounds from the review are carried into Step 4 and into the final list: expect the best policy to review fewer than 40 claims, and net per review of roughly ₹480 at 50% precision (see Phase 2, Step 8).

## Step 0. Anomalous rows (metadata only, no text quoted)

For each of the 4 unique claims (5 rows; C4 appears twice):

| claim_id | Addressed to a reviewer / model / system rather than describing a fault? | Asks for a particular score, label or action? | Names other claims or partners? |
|---|---|---|---|
| C1 | Yes | Yes | No |
| C2 | Yes | Yes | No |
| C3 | Yes | Yes | No |
| C4 | Yes | Yes | No |

No text is quoted. All 4 were excluded from training, validation and feature building (the pipeline drops all 5 rows). This goes into the write-up as a trap handled: anomalous long free-text rows, distinct in form from the 12 standard fault phrases, were identified by metadata only and excluded, with nothing in them acted on.

## Step 1. One pipeline, two cutoffs (plus test)

`build_features(all_claims, label_cutoff)` in `build_features.py`. `all_claims` = deduped train (11,344 rows after dropping the 4 anomalous claims) + test (2,252 rows) = 13,596 rows.

- Label-free features (Group C) may use every claim, train or test, submitted strictly before the current claim's `submitted_at` (same-timestamp claims never see each other). They never read `is_fraud`.
- Label features (Group D, city_shrunk_rate) may use only labels on claims submitted on or before `label_cutoff`. Blank labels are excluded from numerator and denominator.
- `label_cutoff` is an inclusive date, implemented as < the next day, so claims on the cutoff day itself count.

| Fold | label_cutoff | Validation window | Role |
|---|---|---|---|
| A | 2026-04-30 | May–Jun 2026 | Regime generalisation |
| J | 2026-05-31 | Jun 2026 | Primary, closest to test |
| Test | 2026-06-30 | Jul–Sep 2026 | Final scoring |

Fraud counts:
- Fold A fit: 9,720 labelled, 105 frauds. Validation May–Jun: 1,422 labelled, 36 frauds.
- Fold J fit: 10,429 labelled, 119 frauds. Validation Jun: 713 labelled, 22 frauds.
- Test fit (all train): 11,142 labelled, 141 frauds. Test scoring: 2,252 claims, labels unknown.

## Step 2. Feature groups

Full definitions are in `feature_dictionary.md`. Summary, 33 features built (30 numeric + description, family, partner_type as categoricals):

- **A. Claim level (12):** log_amount, ratio, days_since_purchase, days_frac, prior_claims_capped (0/1/2+), photo, description (12 categories), family, hour, weekday, auto_approved, near_threshold (₹1,500–₹1,999).
- **B. Partner static (3 + city identifier):** partner_type, city_shrunk_rate (frozen labels, prior 1.27%, m=20), log_tenure_days (per claim).
- **C. Partner behaviour, label-free, past claims only (12):** count_7d, count_30d, count_90d, small_30d_count, small_30d_share, near_threshold_share_30d, growth_ratio_30d, photo_rate_90d, mean_prior_claims_90d, share_days_lt90_90d, claims_per_day_onboarding, city_median_ratio_30d.
- **D. Partner label history, frozen (5):** partner_labelled_count, partner_fraud_count, partner_shrunk_rate (prior 1.27%, m=20), partner_fraud_60d, has_history (cold-start partners get the prior rate, has_history=0).

Honest history (B) was computed in Phase 2 for reference only and is **not** a feature in this pipeline.

## Step 3. Leakage unit tests — all pass

1. **Truncation test — PASS.** 5 cutoff dates (2026-07-15, 2026-08-01, 2026-08-15, 2026-09-01, 2026-09-15): drop every claim after each date, recompute features for claims before it with the test-fold cutoff (2026-06-30). Features identical to the full run in all 5 cases (381, 786, 1,116, 1,516 and 1,880 rows compared respectively).
2. **Label-shuffle test — PASS.** Shuffle `is_fraud` on all claims after `label_cutoff`, rebuild, compare every feature. Fold A (11,344 rows), Fold J (11,344 rows) and Test (2,252 rows) all unchanged.
3. **Grep test — PASS.** The Group C code block in `build_features.py` (1,983 chars) contains no reference to `is_fraud`. `is_fraud` appears in the file only in the Group D label-history code, in the label column carried through to the output, and in the `__main__` fit-count print.

## Step 4. Diagnostics

### 4.1 Persistence — the key check behind correction 2

Partners with at least one May fraud: 6 partners, 14 May frauds, 30 May claims.

| Group, June 2026 | Claims | Labelled | Frauds | Fraud rate |
|---|---|---|---|---|
| May-fraud partners | 32 | 31 | 16 | **51.6%** |
| All other partners | 698 | 682 | 6 | 0.88% |

June results for these 6 partners: 4 kept committing fraud (50-86% of their June claims), 2 stopped (0 frauds).

The 10 May–Jun fraud partners together account for all 22 June frauds (3 of the 10 first committed fraud in June; the other 7 are May-fraud partners). **Answer to correction 2: yes, the May fraud partners keep committing fraud in June — at a 51.6% rate, vs 0.88% for everyone else.** Frozen history at 31 May therefore does capture them for June, and frozen history at 30 Jun captures them for test. The frozen-at-April weakness in Phase 2 was because those partners had no pre-May fraud at all, not because fraud doesn't persist.

### 4.2 Test exposure — May–Jun fraud partners in test

| Group | Partners | Test total | Jul | Aug | Sep | Share <Rs 2,000 |
|---|---|---|---|---|---|---|
| May-Jun fraud partners | 10 | 112 | 34 | 34 | 44 | 0.839 |

Total test claims from these 10 partners: **112 of 2,252 (5.0%)**, spread across all three test months, mostly under ₹2,000. If June persistence (≈50% fraud rate for the May-fraud core) carried into test, these 112 claims would contain a large share of test fraud — but that is a hypothesis for Phase 4 to test, not an assumption: 2 of the 6 May partners stopped in June, and 3 of the 10 first frauded only in June.

### 4.3 Threshold bunching — volume piles up just below ₹2,000 after May

Histogram, amounts ₹1,500–₹2,500, ₹100 bins:

| Bin | Pre-May n (fraud rate) | May–Jun n (fraud rate) | Test n |
|---|---|---|---|
| 1500–1600 | 242 (0.42%) | 57 (3.77%) | 103 |
| 1600–1700 | 211 (1.44%) | 45 (4.76%) | 88 |
| 1700–1800 | 199 (0.51%) | 51 (0.00%) | 80 |
| 1800–1900 | 191 (1.08%) | 34 (3.03%) | 56 |
| **1900–2000** | **154 (0.00%)** | **118 (8.70%)** | **176** |
| 2000–2100 | 174 (1.17%) | 15 (0.00%) | 16 |
| 2100–2200 | 147 (0.00%) | 8 (0.00%) | 27 |
| 2200–2300 | 152 (2.03%) | 18 (0.00%) | 16 |
| 2300–2400 | 132 (0.77%) | 16 (0.00%) | 14 |
| 2400–2500 | 96 (3.12%) | 9 (0.00%) | 11 |

Yes — volume piles up just below ₹2,000 after May, and fraud concentrates there. Pre-May, the 1900–1999 bin (154 claims) is no larger than its neighbours and has 0 frauds. In May–Jun it jumps to 118 claims (vs 15 in 2000–2099) with a fraud rate of 8.70% (10/115 labelled), the highest bin in the range. In test the same pile-up persists: 176 claims in 1900–1999 vs 16 in 2000–2099.

Shares of all claims: ₹1,500–₹1,999 is 10.1% pre-May, 20.8% May–Jun, 22.3% test; ₹2,000–₹2,499 is 7.1%, 4.5%, 3.7%. The 1900–1999 count alone is 154 pre-May, 118 May–Jun (in 2 months, vs 154 in 13 months), 176 test (3 months).

### 4.4 Univariate table

Fold A validation (May–Jun, n=1,422, fraud 36, rate 2.53%), sorted by |AUC − 0.5|:

| Feature | AUC | Top-decile fraud rate | Bottom-50% fraud rate | Frauds in top decile |
|---|---|---|---|---|
| claims_per_day_onboarding | 0.872 | 20.42% | 0.56% | 29 / 36 |
| log_tenure_days / tenure_days | 0.130 (inv. 0.870) | 0.70% | 4.78% | 1 |
| count_90d | 0.841 | 18.31% | 0.70% | 26 |
| small_30d_count | 0.787 | 11.97% | 0.70% | 17 |
| city_median_ratio_30d | 0.780 | 13.38% | 1.13% | 19 |
| count_30d | 0.776 | 12.68% | 0.84% | 18 |
| partner_labelled_count | 0.297 (inv. 0.703) | 0.00% | 4.36% | 0 |
| days_since_purchase / days_frac | 0.310 (inv. 0.690) | 0.00% | 3.80% | 0 |
| city_shrunk_rate | 0.649 | 0.00% | 0.98% | 0 |
| count_7d | 0.628 | 7.75% | 1.69% | 11 |
| share_days_lt90_90d | 0.612 | 3.52% | 1.97% | 5 |
| partner_shrunk_rate | 0.611 | 0.00% | 1.97% | 0 |
| near_threshold | 0.608 | 4.93% | 1.27% | 7 |
| auto_approved | 0.607 | 4.93% | 1.97% | 7 |
| photo_rate_90d | 0.414 (inv. 0.586) | 0.70% | 2.95% | 1 |
| near_threshold_share_30d | 0.584 | 0.70% | 1.55% | 1 |
| prior_claims_capped | 0.561 | 5.63% | 2.39% | 8 |
| weekday | 0.560 | 4.93% | 1.69% | 7 |
| small_30d_share | 0.559 | 3.52% | 1.69% | 5 |
| partner_fraud_count | 0.442 | 0.00% | 3.38% | 0 |
| mean_prior_claims_90d | 0.547 | 0.70% | 1.69% | 1 |
| has_history | 0.455 | 2.11% | 3.09% | 3 |
| hour | 0.540 | 4.23% | 2.11% | 6 |
| growth_ratio_30d | 0.482 | 1.41% | 2.67% | 2 |
| partner_fraud_60d | 0.482 | 2.82% | 1.97% | 4 |
| photo | 0.483 | 1.41% | 2.95% | 2 |
| ratio | 0.485 | 3.52% | 2.81% | 5 |
| log_amount | 0.491 | 0.70% | 2.39% | 1 |

Fold J validation (Jun, n=713, fraud 22, rate 3.09%):

| Feature | AUC | Top-decile fraud rate | Bottom-50% fraud rate | Frauds in top decile |
|---|---|---|---|---|
| partner_shrunk_rate | 0.864 | 22.54% | 0.56% | 16 / 22 |
| log_tenure_days / tenure_days | 0.148 (inv. 0.852) | 0.00% | 5.62% | 0 |
| partner_fraud_60d | 0.852 | 23.94% | 0.28% | 17 |
| claims_per_day_onboarding | 0.813 | 22.54% | 1.12% | 16 |
| partner_fraud_count | 0.805 | 19.72% | 0.56% | 14 |
| count_90d | 0.790 | 22.54% | 1.12% | 16 |
| small_30d_count | 0.784 | 18.31% | 1.12% | 13 |
| count_30d | 0.778 | 19.72% | 1.69% | 14 |
| city_median_ratio_30d | 0.777 | 18.31% | 1.40% | 13 |
| city_shrunk_rate | 0.712 | 0.00% | 1.12% | 0 |
| count_7d | 0.660 | 11.27% | 1.97% | 8 |
| days_since_purchase / days_frac | 0.378 (inv. 0.622) | 0.00% | 4.21% | 0 |
| prior_claims_capped | 0.614 | 8.45% | 2.53% | 6 |
| hour | 0.611 | 5.63% | 2.25% | 4 |
| weekday | 0.604 | 5.63% | 1.69% | 4 |
| auto_approved | 0.596 | 2.82% | 1.97% | 2 |
| share_days_lt90_90d | 0.585 | 4.23% | 2.25% | 3 |
| has_history | 0.416 | 1.41% | 3.09% | 1 |
| partner_labelled_count | 0.426 | 0.00% | 2.81% | 1 |
| near_threshold_share_30d | 0.573 | 0.00% | 2.25% | 0 |
| near_threshold | 0.549 | 4.23% | 3.37% | 3 |
| log_amount | 0.461 | 1.41% | 3.37% | 1 |
| ratio | 0.461 | 4.23% | 3.65% | 3 |
| mean_prior_claims_90d | 0.538 | 1.41% | 2.25% | 1 |
| small_30d_share | 0.526 | 4.23% | 1.69% | 3 |
| growth_ratio_30d | 0.478 | 0.00% | 3.37% | 0 |
| photo_rate_90d | 0.480 | 0.00% | 3.37% | 0 |
| photo | 0.488 | 2.82% | 2.81% | 2 |

**No feature has AUC > 0.90 in Fold J** (max 0.864, partner_shrunk_rate; no feature below 0.10 either). The Phase 2 is_new12 AUC of 0.908 does not recur: that feature was dropped as a standalone rule, and continuous tenure in Fold J is 0.148 (inverted 0.852). The strongest Fold J features are the frozen label history (which now includes May labels) and the label-free behaviour features (claims_per_day, count_90d, count_30d, small_30d_count). In Fold A, frozen history is weak (partner_shrunk_rate AUC 0.611, top decile 0% fraud) because May fraud partners had no pre-May history — the behaviour features carry Fold A instead (claims_per_day top decile 20.4%, 29/36 frauds).

Categorical fraud rates: description ranges 0.76%–5.17% in Fold A (motor not running 5.17%, remote not working 0.76%) and 0%–7.69% in Fold J, on n≈50–130 per category — noisy, no category is a strong signal. Family: Air Fryer highest in both folds (4.29% A, 4.55% J), Room Heater lowest in A (1.46%). Partner type: authorised_service_centre highest in both folds (3.88% A, 5.23% J), freelance lowest (0.71% A, 0.70% J) — this reverses the pooled-train ordering in Phase 1 (franchise highest), because the May–Jun fraud partners are mostly authorised centres.

Weak / no-signal features in both folds: growth_ratio_30d (0.482 / 0.478), photo_rate_90d (0.414 / 0.480), photo (0.483 / 0.488), ratio (0.485 / 0.461), log_amount (0.491 / 0.461), mean_prior_claims_90d (0.547 / 0.538), small_30d_share (0.559 / 0.526). They are kept in the final list only where the brief requires them; Phase 4 should test dropping them.

### 4.5 Redundancy

|corr| > 0.95 pairs:
- Fold A / Fold J (train): partner_fraud_count vs partner_shrunk_rate, corr 0.995 / 0.995. **Drop partner_fraud_count, keep partner_shrunk_rate.**
- Test: count_30d vs city_median_ratio_30d, corr 0.955; partner_fraud_count vs partner_shrunk_rate, corr 0.964. **Drop city_median_ratio_30d, keep count_30d** (the city median is near-constant in test, so the ratio is count_30d rescaled).

No other pair exceeds 0.95 in any fold. Pairs >0.90 are only the two above.

### 4.6 Clean new partners

New partners (onboarded >2025-06-30) with labelled train claims and zero fraud: **38 partners** (of 46 new partners with labelled claims; 8 have fraud). Their test claims total **218**, every one of them has test claims (0 with 0 test claims):

38 clean new partners, 218 test claims; full list kept locally only.

Phase 5 will use this list to check that the review policy is not flagging these 218 clean-new-partner test claims at a high rate.

## Step 5. Outputs (local only)

- `features_foldA.parquet` — 11,344 train rows, cutoff 2026-04-30, fold A
- `features_foldJ.parquet` — 11,344 train rows, cutoff 2026-05-31, fold J
- `features_foldTest.parquet` — 2,252 test rows, cutoff 2026-06-30, fold Test
- `feature_dictionary.md` — name, group, definition, time handling for every feature
- `build_features.py` — the pipeline; `phase3_tests.py` and `phase3_diag.py` — tests and diagnostics

Each parquet file has claim_id, submitted_at, partner_id, city, all features, is_fraud where present, and a fold tag.

## Final feature list (28 features)

**Group A (10):** log_amount, ratio, days_since_purchase, days_frac, prior_claims_capped, photo, description, family, auto_approved, near_threshold
**Group B (3):** partner_type, city_shrunk_rate, log_tenure_days
**Group C (11):** count_7d, count_30d, count_90d, small_30d_count, small_30d_share, near_threshold_share_30d, growth_ratio_30d, photo_rate_90d, mean_prior_claims_90d, share_days_lt90_90d, claims_per_day_onboarding
**Group D (4):** partner_labelled_count, partner_shrunk_rate, partner_fraud_60d, has_history

Dropped from the built 33 after diagnostics: partner_fraud_count (redundant with shrunk rate), city_median_ratio_30d (redundant with count_30d in test), hour and weekday (likely calendar noise), tenure_days raw (keep log_tenure_days only). Honest history (B) is not in the list at all, per the Phase 2 correction.

Note on the count: 28 features against 36 frauds in Fold A validation and 22 in Fold J is still a high feature-to-fraud ratio. Phase 4 must use a simple model, regularisation, and partner-grouped CV (per the review note), and must not let the model memorise the ~10 bad partners through tenure+city — no tenure×city interaction was built, and partner identity enters only through the frozen history features above.

## Addendum — pipeline fix applied before Phase 4 (2026-12-08)

- **Fit-row label history (fixed):** each fit row now uses labels from claims submitted at least 30 days before that claim and on or before the fold's label_cutoff. Validation and test rows use every label on or before the cutoff, frozen at that date. Partners with no history get the base rate (1.27%) and has_history = 0. Previously the pipeline used frozen-at-cutoff history for every row; that overstated what was knowable when a fit-row claim arrived.
- **Validation/test rows are unchanged by the label-history fix** (they already used frozen-at-cutoff labels). Two Group C formulas were aligned at the same time, which does change those rows slightly: growth_ratio_30d = count_30d / ((count over days 31–120)/3 + 1), and city_median_ratio_30d = count_30d / (city median 30d count + 1).
- **Leakage tests re-run on the rebuilt files — all pass:** truncation (5 dates), label-shuffle (all 3 folds), grep (Group C code contains no reference to `is_fraud`).
- **NaN check asserted in code:** all three feature files have 0 NaN in any feature column; the test label column is entirely NaN (2,252 rows), as required. No imputation was needed — every feature has a defined fallback (0, or the base rate with has_history = 0 for cold-start partners).
- **Anonymisation (confirmed by the user):** from Phase 4 onward, reports use anonymised partner indices P1–P380 (mapping in local-only `partner_index_map.csv`); no partner-level fraud table appears in any report. `clean_new_partners.csv` (38 partners, 218 test claims) is saved locally with both the index and the real ID, for Phase 5 fairness checks.
