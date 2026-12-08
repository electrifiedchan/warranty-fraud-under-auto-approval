"""Final-review fixes (phase7_fixes). Fresh code; reads CSV data only.
Do NOT change the model or predictions.csv."""
import pandas as pd, numpy as np
D = './data/'

# --- load test scores (recalibrated, clipped) + amounts ---
sc = pd.read_csv(D + 'phase6b_test_scores.csv', parse_dates=['submitted_at'])
amt = pd.read_csv(D + 'test_unlabelled.csv', usecols=['claim_id', 'claim_amount_inr'])
sc = sc.merge(amt, on='claim_id', how='left')
sc['amount'] = sc.claim_amount_inr
sc['month'] = sc.submitted_at.dt.to_period('M').astype(str)

# --- known May-Jun fraud partners, recomputed from train data ---
train = pd.read_csv(D + 'train.csv', parse_dates=['submitted_at'])
train = train.sort_values('submitted_at').drop_duplicates('claim_id', keep='first')
mj = train[train.submitted_at >= '2026-05-01']
known = set(mj[mj.is_fraud == 1].partner_id)
known_mask = sc.partner_id.isin(known)
print("Known May-Jun fraud partners:", len(known), "| test claims:", int(known_mask.sum()))

# --- decay definition, exactly as in phase6b_report.md ---
r_k = sc.loc[known_mask, 'score_new'].mean()
s = 0.516 / r_k
decay_factor = s * (2 / 3)
print(f"r_k={r_k:.4f} s={s:.4f} decay_factor={decay_factor:.4f}")
sc['score_decay'] = sc['score_new']
sc.loc[known_mask, 'score_decay'] = np.clip(sc.loc[known_mask, 'score_new'] * decay_factor, 0.001, 0.95)
print("Known-group decay sum p:", round(float(sc.loc[known_mask, 'score_decay'].sum()), 1),
      "expected 112*0.516*2/3 =", round(112 * 0.516 * 2 / 3, 1))

# --- policy application under decay p (decay p used for BOTH flagging and expectations) ---
def expected_month(g, fl):
    p = fl['score_decay']
    exp_fraud = float(p.sum())
    exp_fp = float((1 - p).sum())
    exp_fn = float(g['score_decay'].sum() - p.sum())
    exp_net = float((p * fl.amount - (1 - p) * 380 - 260).sum())
    exp_net_sens = float((p * fl.amount - (1 - p) * 380).sum())
    exp_acc = 1 - (exp_fp + exp_fn) / len(g)
    return exp_fraud, exp_net, exp_net_sens, exp_acc

def apply_p4_decay(g, t):
    return g[g.score_decay >= t].sort_values('score_decay', ascending=False).head(40)

def apply_p3_decay(g):
    # EV under decay p; guard exactly as Phase 5: p>=0.5 or projected accuracy stays >=97%
    d = g.copy()
    d['EV'] = d.score_decay * d.amount - (1 - d.score_decay) * 380 - 260
    cand = d[d.EV > 0].sort_values('EV', ascending=False)
    N = len(d)
    errors = float(d.score_decay.sum())  # expected FN with no reviews
    keep = []
    for idx, row in cand.iterrows():
        p = float(row.score_decay)
        new_errors = errors + 1 - 2 * p
        proj_acc = 1 - new_errors / N
        if p >= 0.5 or proj_acc >= 0.97:
            keep.append(idx)
            errors = new_errors
            if len(keep) >= 40:
                break
    return d.loc[keep]

rows = []
for m, g in sc.groupby('month'):
    n = len(g)
    sum_decay = float(g.score_decay.sum())
    do_nothing = 1 - sum_decay / n
    rec = {'month': m, 'N': n, 'sum_decay_p': round(sum_decay, 1), 'do_nothing_acc': round(do_nothing, 4)}
    for name, fl in [('P4 t=0.2', apply_p4_decay(g, 0.2)),
                     ('P4 t=0.5', apply_p4_decay(g, 0.5)),
                     ('P3', apply_p3_decay(g))]:
        ef, en, ens, ea = expected_month(g, fl)
        rec[f'{name} R'] = len(fl)
        rec[f'{name} exp_frauds'] = round(ef, 1)
        rec[f'{name} net'] = round(en, 0)
        rec[f'{name} net_sens'] = round(ens, 0)
        rec[f'{name} acc'] = round(ea, 4)
    rows.append(rec)
    print(rec)

tot = {}
for name in ['P4 t=0.2', 'P4 t=0.5', 'P3']:
    tot[name] = {'R': sum(r[f'{name} R'] for r in rows),
                 'net': sum(r[f'{name} net'] for r in rows),
                 'net_sens': sum(r[f'{name} net_sens'] for r in rows),
                 'frauds': round(sum(r[f'{name} exp_frauds'] for r in rows), 1)}
print("TOTALS:", tot)
print("Decay do-nothing accuracy per month:", {r['month']: r['do_nothing_acc'] for r in rows})

# --- verify predictions.csv unchanged / Phase 6 check (fresh assertions, data only) ---
sample = pd.read_csv(D + 'sample_submission.csv')
p = pd.read_csv(D + 'predictions.csv')
assert list(p.columns) == ["claim_id", "score"]
assert len(p) == len(sample) == 2252
assert (p["claim_id"].values == sample["claim_id"].values).all()
assert p["claim_id"].is_unique
assert p["score"].notna().all() and p["score"].between(0, 1).all()
assert p["score"].nunique() > 100
print("OK predictions.csv", p["score"].describe().to_dict())
# predictions.csv must equal recalibrated clipped scores
chk = p.merge(sc[['claim_id', 'score_new']], on='claim_id')
print("predictions.csv vs score_new: max abs diff =",
      float(np.abs(chk.score - chk.score_new.round(6)).max()))
