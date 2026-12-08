# Feature Dictionary — Phase 3

Pipeline: `build_features(all_claims, label_cutoff)` in `build_features.py`.
`all_claims` = deduped train (11,344 rows after dropping 4 anomalous claims) + test (2,252 rows) = 13,596 rows.
Global prior for shrinkage: 1.27% (141/11,142 deduped labelled frauds). Shrinkage strength m=20.

Time handling, general rules:
- Label-free features (Group C) use only claims submitted **strictly before** the current claim's `submitted_at`. Claims with the same timestamp never see each other (processed in timestamp batches). Test rows may use earlier test rows. They never read `is_fraud`.
- Label features (Group D, and city_shrunk_rate in Group B): **fit rows** (submitted_at ≤ label_cutoff) use only labels on claims submitted at least 30 days before the current claim and on or before `label_cutoff`; **validation/test rows** use every label on or before `label_cutoff`, frozen at that date. Blank labels are excluded from numerator and denominator. Cold-start partners get the base rate with has_history = 0.
- No feature uses a claim's own label, its own inspection outcome, or any claim submitted after it.

## Group A — Claim level

| Name | Definition | Time handling |
|---|---|---|
| log_amount | log(claim_amount_inr) | Instantaneous, known at payout |
| ratio | claim_amount_inr / list_price_inr | Instantaneous |
| days_since_purchase | As given | Instantaneous |
| days_frac | days_since_purchase / (warranty_months × 30) | Instantaneous; always <1 in this data (days are capped at warranty end) |
| prior_claims_capped | customer_prior_claims capped at 2 (0, 1, 2+) | As given at payout |
| photo | 1 if photo_attached = Y, else 0 | Instantaneous |
| description | claim_description, 12 standard categories (string) | Instantaneous |
| family | Product family from products.csv (string) | Instantaneous |
| hour | Hour of submitted_at (0–23) | Instantaneous; kept in parquet, dropped from final modelling list (noise, §4.4) |
| weekday | Weekday of submitted_at (Mon=0) | Instantaneous; kept in parquet, dropped from final modelling list (noise) |
| auto_approved | 1 if amount < ₹2,000 and submitted_at ≥ 2026-05-01, else 0 | Instantaneous; only this flag carries the regime, no month feature |
| near_threshold | 1 if ₹1,500 ≤ amount < ₹2,000, else 0 | Instantaneous |

## Group B — Partner static

| Name | Definition | Time handling |
|---|---|---|
| partner_type | authorised_service_centre / franchise / freelance_technician (string) | Static per partner |
| city | Partner city (string, identifier only; used to look up city_shrunk_rate) | Static per partner |
| city_shrunk_rate | City fraud rate shrunk toward the global prior: (city frauds + 20×0.0127) / (city labelled claims + 20), using frozen labels only (≤ label_cutoff). Falls back to 0.0127 if the city has no labelled claims. | Frozen at label_cutoff |
| log_tenure_days | log1p(submitted_at − onboarded_date in days), per claim | Computed per claim at payout; tenure ≥1 day for every claim |
| tenure_days | Raw tenure in days (auxiliary; in parquet, dropped from final list in favour of log_tenure_days) | Per claim |

## Group C — Partner behaviour, label-free, past claims only

All windows are strictly before the current claim's submitted_at. "Past" means claims from the same partner_id, train or test.

| Name | Definition | Time handling |
|---|---|---|
| count_7d | Partner claims in the last 7 days | Past only |
| count_30d | Partner claims in the last 30 days | Past only |
| count_90d | Partner claims in the last 90 days | Past only |
| small_30d_count | Partner claims < ₹2,000 in the last 30 days | Past only |
| small_30d_share | small_30d_count / count_30d; 0 if count_30d = 0 | Past only |
| near_threshold_share_30d | Share of last-30-day claims with ₹1,500 ≤ amount < ₹2,000; 0 if count_30d = 0 | Past only |
| growth_ratio_30d | count_30d / (count in days 31–120 ÷ 3); if the prior-90-day count is 0, growth = count_30d | Past only |
| photo_rate_90d | Share of last-90-day claims with a photo; 0 if no past 90-day claims | Past only |
| mean_prior_claims_90d | Mean customer_prior_claims over last-90-day claims; 0 if none | Past only |
| share_days_lt90_90d | Share of last-90-day claims with days_since_purchase < 90; 0 if none | Past only |
| claims_per_day_onboarding | Total past claims for the partner / tenure_days at this claim | Past only, denominator is tenure at this claim |
| city_median_ratio_30d | count_30d / median count_30d for the partner's city, where the median is computed at the start of the current month from partners' 30-day counts as of that month start (claims strictly before month start). Median is over partners with ≥1 claim in that window; falls back to count_30d if no median. Kept in parquet, dropped from final list (redundant with count_30d in test, corr 0.955) | Past only (month-start) |

## Group D — Partner label history, frozen at label_cutoff

| Name | Definition | Time handling |
|---|---|---|
| partner_labelled_count | Labelled claims for the partner with submitted_at ≤ label_cutoff (blanks excluded) | Frozen at label_cutoff |
| partner_fraud_count | Fraud claims among those; kept in parquet, dropped from final list (corr 0.995 with partner_shrunk_rate) | Frozen at label_cutoff |
| partner_shrunk_rate | (fraud count + 20×0.0127) / (labelled count + 20); global prior 0.0127 for partners with no history | Frozen at label_cutoff |
| partner_fraud_60d | Fraud claims for the partner in the 60 days before label_cutoff (submitted_at > cutoff−60d and ≤ cutoff) | Frozen at label_cutoff |
| has_history | 1 if partner_labelled_count > 0, else 0; cold-start partners get the prior rate with has_history = 0 | Frozen at label_cutoff |

## Dropped from the final modelling list (still in the parquet files)

- partner_fraud_count — corr 0.995 with partner_shrunk_rate; keep the shrunk rate.
- city_median_ratio_30d — corr 0.955 with count_30d in test; keep count_30d.
- hour, weekday — AUC ~0.54–0.61 on 22–36 frauds, likely calendar noise; no stable signal.
- tenure_days (raw) — keep log_tenure_days only.

## Files

- `features_foldA.parquet` — train claims (11,344 rows), label_cutoff 2026-04-30, fold tag A
- `features_foldJ.parquet` — train claims (11,344 rows), label_cutoff 2026-05-31, fold tag J
- `features_foldTest.parquet` — test claims (2,252 rows), label_cutoff 2026-06-30, fold tag Test (note: file is named features_foldTest.parquet, fold tag "Test")
- Each file: claim_id, submitted_at, partner_id, city, the features above, is_fraud where present (NaN for test / blank), fold tag.
