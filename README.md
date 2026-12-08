# Kestrel Home – Warranty Claim Fraud Flag

Scores warranty claims for fraud before payout and picks which to review under a 40-claims-a-month investigation cap.

## Result

- June 2026 validation (713 claims, 22 frauds): 18 reviews caught 13 frauds, net Rs 12,519, flag accuracy 98.0% vs 96.9% doing nothing.
- Reviewing all 40 slots every month nets only Rs 1,140.
- Jul–Sep 2026 estimate: Rs 83,700 base case, Rs 19,807 conservative.
- Policy: review if fraud probability >= 0.2, max 40 a month. Switch to >= 0.5 if the known fraud partners' rate falls below about 35%.

![Net rupees by policy](docs/money_by_policy.png)

## What I found

- Fraud comes from about 10 outlets, not from new partners as a group. 0 flags fall on the 38 new partners with clean history.
- Fraud bunches just under the Rs 2,000 auto-approval limit: 118 claims at Rs 1,900–1,999 in May–Jun (8.7% fraud) vs 15 just above Rs 2,000 (none).
- The 97% accuracy KPI rewards doing nothing: predicting "not fraud" for everything scores 98.77% on training data and catches zero fraud.

## Traps handled

- 681 duplicate resubmissions.
- 215 blank labels.
- Legacy Zoho zeros (checked like-for-like).
- May 2026 auto-approval regime change.
- Inspector fields banned (filled after payout).
- Leaky full-period partner history (AUC 0.968, removed).
- claim_id banned (time proxy).
- Messy serials (not an identity key).
- 4 planted text rows excluded.
- 14 cold-start partners.

## Limitations

- Only 22 frauds in validation; confidence intervals are wide.
- Value depends on the current fraud partners continuing. A model trained only to April ranked the wrong partners (ROC 0.209).
- Threshold choice (0.2 vs 0.4) is within noise.

## Repository

| File | Description |
|---|---|
| `feature_dictionary.md` | Feature dictionary: name, group, definition and time handling for every feature |
| `phase3_report.md` | Phase 3 feature building report (partner IDs replaced with P-indices, claim IDs with C1-C4, city names removed) |
| `phase4_report.md` | Phase 4 model training and validation report |
| `phase5_report.md` | Phase 5 threshold and economics report under the 40/month review cap |
| `phase6_report.md` | Phase 6 predictions.csv build and verification report |
| `phase6b_report.md` | Phase 6b review fixes: recalibration, decay scenario, bootstrap CIs, redo |
| `phase7_report.md` | Phase 7 submission-form summary and final hand-off checklist |
| `predictions.csv` | Final submission scores, 2,252 rows, claim_id and calibrated score in sample order |
| `submission-form.md` | Submission write-up, 9 sections: model, policy, economics, traps, recommendations |
| `docs/money_by_policy.png` | Bar chart: June net Rs by review policy, chosen p >= 0.2 highlighted |
| `src/build_features.py` | Phase 3 time-safe feature pipeline (data paths point to ./data/, anomalous IDs redacted) |
| `src/phase3_diag.py` | Phase 3 diagnostics: persistence, test exposure, threshold bunching, univariate table |
| `src/phase3_tests.py` | Phase 3 leakage unit tests: truncation, label-shuffle, grep on Group C code |
| `src/phase4_extra.py` | Phase 4 extra checks: partner-grouped CV, CRM-only sensitivity, feature importance |
| `src/phase4_train.py` | Phase 4 model training: M0 rule, M1 logistic regression, M2 gradient boosting, calibration |
| `src/phase5.py` | Phase 5 policy comparison and test application under the 40/month cap |
| `src/phase6b_fix.py` | Phase 6b recalibration fix: out-of-sample Platt on June logits, clipping, redo |
| `src/phase6b_fix2.py` | Phase 6b decay scenario and bootstrap CI computation |
| `src/phase7_fixes.py` | Final review fixes: decay per-month accuracy, P3 vs P4 t=0.5, form edits |

## Reproduce

Put the original task files in ./data/ (not included). Run the scripts in src/ in phase order, 3 to 7. Python 3, pandas, numpy, scikit-learn, matplotlib.

## Data handling

Raw and derived data are not included, by client policy. Partner identities in reports are anonymised (P1, P2, ...).
