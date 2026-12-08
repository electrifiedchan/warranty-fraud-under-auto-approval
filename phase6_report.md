# Phase 6 — predictions.csv: Kestrel Home Warranty Claim Review (Variant C)

Work done locally only. `predictions.csv` was built from `sample_submission.csv` by left-joining the calibrated test scores from the chosen model (M1 logistic regression, C=0.01, final fit on all train ≤2026-06-30) on claim_id, keeping the sample's row order exactly. Columns are `claim_id, score`, with score a float in [0, 1] rounded to 6 decimals.

## Verification check (output pasted verbatim)

```python
import pandas as pd
s = pd.read_csv("sample_submission.csv"); p = pd.read_csv("predictions.csv")
assert list(p.columns) == ["claim_id", "score"]
assert len(p) == len(s) == 2252
assert (p["claim_id"].values == s["claim_id"].values).all()
assert p["claim_id"].is_unique
assert p["score"].notna().all() and p["score"].between(0, 1).all()
assert p["score"].nunique() > 100            # not a constant / placeholder
print("OK", p["score"].describe().to_dict())
```

Output:

```
OK {'count': 2252.0, 'mean': 0.04263829529307283, 'std': 0.15419267272127313, 'min': 0.001448, '25%': 0.00474, '50%': 0.0079145, '75%': 0.014429750000000002, 'max': 0.999863}
```

## Score summary

- Rows: 2,252; claim_ids match `sample_submission.csv` exactly, in the same order; unique; no missing scores.
- Mean score: **0.0426** — inside the 0.01–0.06 gate. Median 0.0079; 75th percentile 0.0144; standard deviation 0.154.
- Distribution is heavily right-skewed, as expected: most claims score near the base rate, while a small set scores very highly — 75 claims score above 0.5, all of them from the partners with fraud in May–Jun (see Phase 5, section 5.6). The maximum score is 0.9999.
- Distinct score values: well above 100 (not a constant / placeholder).

## CRM-only agreement

Spearman correlation between the primary test scores and the CRM-only model's test scores (Phase 4): **0.969** (p < 0.001). Mean CRM-only test score 0.0429 vs primary 0.0426. The submission does not depend on the legacy Zoho labels.

## review_list.csv (local only — NOT the submission)

`review_list.csv` (2,252 rows: claim_id, score, EV, month, flagged 0/1) records the chosen policy (P4, threshold t=0.2, capped at 40/month) applied to test: 99 flagged claims — 31 in Jul 2026, 30 in Aug, 38 in Sep. Expected values from Phase 5, section 5.6: 71.0 frauds caught, expected net Rs 83,273 (primary) / Rs 108,013 (sensitivity) over the three months, conditional on the May–Jun fraud partners continuing to fraud at June rates.

## Gate 6

- [x] The check prints OK.
- [x] Mean score is 0.0426, in 0.01–0.06.
- [x] Spearman correlation with the CRM-only model's test scores is reported: 0.969.

Files: `predictions.csv` (2,252 rows), `review_list.csv` (2,252 rows, 99 flagged), `test_scores_raw.csv`, `test_scores_crm.csv`, `chosen_model.pkl`.
