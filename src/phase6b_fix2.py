"""Fix 2 (decay scenario) + Fix 4 (redo 5.6 and Phase 6 with recalibrated scores).
Fresh code for this task. Local only. random_state=42."""
import pandas as pd, numpy as np, shutil, warnings
warnings.filterwarnings('ignore')
D = './data/'

FT2 = pd.read_csv(D+'phase6b_test_scores.csv', parse_dates=['submitted_at'])
test_amt = pd.read_csv(D+'test_unlabelled.csv', usecols=['claim_id','claim_amount_inr'])
FT2 = FT2.merge(test_amt, on='claim_id', how='left')
FT2['amount'] = FT2.claim_amount_inr
FT2['month'] = FT2.submitted_at.dt.to_period('M').astype(str)

train = pd.read_csv(D+'train.csv', parse_dates=['submitted_at'])
train = train.sort_values('submitted_at').drop_duplicates('claim_id', keep='first')
mj = train[train.submitted_at >= '2026-05-01']
known = set(mj[mj.is_fraud == 1].partner_id)
print("Known May-Jun fraud partners:", len(known), "| test claims from them:", int(FT2.partner_id.isin(known).sum()))
known_mask = FT2.partner_id.isin(known)
r_k = FT2.loc[known_mask, 'score_new'].mean()
s_k = FT2.loc[known_mask, 'score_new'].sum()
print(f"Known partners: n={int(known_mask.sum())} mean new score r_k={r_k:.4f} sum p={s_k:.1f} | "
      f"others: n={int((~known_mask).sum())} mean={FT2.loc[~known_mask,'score_new'].mean():.4f} sum p={FT2.loc[~known_mask,'score_new'].sum():.1f}")

# ---- FIX 2 definition ----
# Target expected fraud rate for the known group = June persistence rate 0.516.
# Scale factor s = 0.516 / r_k applied to known-group scores.
# Stop assumption: about 1/3 of those partners stop frauding. Which partners stop is
# not identifiable from the data, so the stop is applied as a uniform factor 2/3 on
# the group's expected frauds (not by picking partners). Decay score for a known-
# partner claim = clip(score_new * s * (2/3), 0.001, 0.95); other claims unchanged.
# By construction, expected frauds from the known group under decay = 112 * 0.516 * 2/3.
s = 0.516 / r_k
decay_factor = s * (2/3)
FT2['score_decay'] = FT2['score_new']
FT2.loc[known_mask, 'score_decay'] = np.clip(FT2.loc[known_mask, 'score_new'] * decay_factor, 0.001, 0.95)
print(f"Scale s = 0.516/{r_k:.4f} = {s:.4f}; decay factor = s x 2/3 = {decay_factor:.4f}")
print(f"Known group expected frauds: base {s_k:.1f} -> persistence-scaled {112*0.516:.1f} -> decay {112*0.516*2/3:.1f} "
      f"(actual decay sum p = {FT2.loc[known_mask,'score_decay'].sum():.1f}; difference is clipping)")
print(f"Known group mean decay score: {FT2.loc[known_mask,'score_decay'].mean():.4f}")

def apply_p4(df, score_col, t=0.2):
    out = []
    for m, g in df.groupby('month'):
        fl = g[g[score_col] >= t].sort_values(score_col, ascending=False).head(40)
        exp_fraud = float(fl[score_col].sum())
        exp_fp = float((1 - fl[score_col]).sum())
        exp_fn = float(g[score_col].sum() - fl[score_col].sum())
        exp_net = float((fl[score_col]*fl.amount - (1-fl[score_col])*380 - 260).sum())
        exp_net_sens = float((fl[score_col]*fl.amount - (1-fl[score_col])*380).sum())
        exp_acc = 1 - (exp_fp + exp_fn)/len(g)
        out.append({'month': m, 'N': len(g), 'reviews': len(fl),
                    'expected_frauds_caught': round(exp_fraud, 2),
                    'expected_net_primary': round(exp_net, 0),
                    'expected_net_sensitivity': round(exp_net_sens, 0),
                    'expected_net_per_review': round(exp_net/len(fl), 0) if len(fl) else None,
                    'expected_accuracy': round(exp_acc, 4),
                    'distinct_partners': int(fl.partner_id.nunique()),
                    'sum_p_all': round(float(g[score_col].sum()), 1)})
    return out

base_rows = apply_p4(FT2, 'score_new')
decay_rows = apply_p4(FT2, 'score_decay')
print("\nBASE scenario (recalibrated scores, P4 t=0.2):")
for r in base_rows: print(r)
print("TOTAL base: reviews", sum(r['reviews'] for r in base_rows),
      "frauds", round(sum(r['expected_frauds_caught'] for r in base_rows),1),
      "net", sum(r['expected_net_primary'] for r in base_rows),
      "net_sens", sum(r['expected_net_sensitivity'] for r in base_rows))
print("\nDECAY scenario (persistence-scaled, 1/3 stop, P4 t=0.2):")
for r in decay_rows: print(r)
print("TOTAL decay: reviews", sum(r['reviews'] for r in decay_rows),
      "frauds", round(sum(r['expected_frauds_caught'] for r in decay_rows),1),
      "net", sum(r['expected_net_primary'] for r in decay_rows),
      "net_sens", sum(r['expected_net_sensitivity'] for r in decay_rows))

# ---- Fairness + flagged-partner identity with NEW scores ----
pmap = pd.read_csv(D+'partner_index_map.csv')
pidx = dict(zip(pmap.partner_id, pmap.partner_index))
clean = pd.read_csv(D+'clean_new_partners.csv')
clean_ids = set(clean.partner_id)
FT2['flagged'] = 0
for m, g in FT2.groupby('month'):
    fl_idx = g[g.score_new >= 0.2].sort_values('score_new', ascending=False).head(40).index
    FT2.loc[fl_idx, 'flagged'] = 1
fl = FT2[FT2.flagged == 1]
print(f"\nNEW flags: total {len(fl)}; per month {fl.groupby('month').size().to_dict()}")
print(f"Distinct partners flagged overall: {fl.partner_id.nunique()} -> {[pidx[p] for p in sorted(fl.partner_id.unique())]}")
for m, g in fl.groupby('month'):
    print(f"  {m}: {len(g)} flags, partners {[pidx[p] for p in sorted(g.partner_id.unique())]}, "
          f"tenure<365: {int((g.tenure_days<365).sum())}, tenure>=365: {int((g.tenure_days>=365).sum())}, "
          f"clean-new flags: {int(g.partner_id.isin(clean_ids).sum())}")
print(f"All flagged claims from known May-Jun fraud partners: {int(fl.partner_id.isin(known).sum())} of {len(fl)}")
print(f"Flagged mean score_new: {fl.score_new.mean():.3f}; flagged mean amount: {fl.amount.mean():.0f}")
print(f"Flagged tenure_days: min {int(fl.tenure_days.min())}, max {int(fl.tenure_days.max())}, mean {fl.tenure_days.mean():.0f} days")

# ---- FIX 4: overwrite predictions.csv (keep old as predictions_v1.csv) ----
sample = pd.read_csv(D+'sample_submission.csv')
shutil.copy(D+'predictions.csv', D+'predictions_v1.csv')
new_pred = sample[['claim_id']].merge(FT2[['claim_id','score_new']], on='claim_id', how='left')
assert len(new_pred) == 2252 and (new_pred.claim_id.values == sample.claim_id.values).all()
new_pred = new_pred.rename(columns={'score_new': 'score'})
new_pred['score'] = new_pred['score'].round(6)
new_pred.to_csv(D+'predictions.csv', index=False)
FT2['EV'] = FT2.score_new*FT2.amount - (1-FT2.score_new)*380 - 260
FT2[['claim_id','score_new','EV','month','flagged']].rename(columns={'score_new':'score'}).to_csv(D+'review_list.csv', index=False)
print("\npredictions.csv overwritten with recalibrated clipped scores; old copy saved as predictions_v1.csv")
print("review_list.csv updated with new scores/flags")

# ---- Phase 6 check script on the new predictions.csv ----
s = pd.read_csv(D+'sample_submission.csv'); p = pd.read_csv(D+'predictions.csv')
assert list(p.columns) == ["claim_id", "score"]
assert len(p) == len(s) == 2252
assert (p["claim_id"].values == s["claim_id"].values).all()
assert p["claim_id"].is_unique
assert p["score"].notna().all() and p["score"].between(0, 1).all()
assert p["score"].nunique() > 100
print("OK", p["score"].describe().to_dict())
print("Mean score:", round(float(p.score.mean()), 4), "| max:", float(p.score.max()), "| >0.5:", int((p.score>0.5).sum()))
# Spearman with CRM-only scores (unchanged reference)
crm = pd.read_csv(D+'test_scores_crm.csv')
from scipy.stats import spearmanr
sp = spearmanr(p.score, crm.score)
print(f"Spearman(new test scores, CRM-only test scores): {sp.correlation:.4f} p={sp.pvalue:.2g}")
import pickle
with open(D+'phase6b_fix2.pkl','wb') as f:
    pickle.dump({'base_rows': base_rows, 'decay_rows': decay_rows,
                 'r_k': float(r_k), 's': float(s), 'decay_factor': float(decay_factor),
                 'known_n': int(known_mask.sum())}, f)
print("phase6b_fix2 done")
