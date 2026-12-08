"""Lead-review fixes 1-4 + inputs for Phase 7. Fresh code, written for this task.
Local only. random_state=42. Does not execute prior .py files or load .pkl files:
the fold-J and final base models are retrained here from the feature parquet files
using the same M1 design (logistic regression, C=0.01, standardised numerics,
one-hot categoricals) documented in phase4_report.md."""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

D = './data/'
RS = 42
NUM = ['log_amount','ratio','days_since_purchase','days_frac','prior_claims_capped','photo',
       'auto_approved','near_threshold','city_shrunk_rate','log_tenure_days',
       'count_7d','count_30d','count_90d','small_30d_count','small_30d_share',
       'near_threshold_share_30d','growth_ratio_30d','photo_rate_90d','mean_prior_claims_90d',
       'share_days_lt90_90d','claims_per_day_onboarding',
       'partner_labelled_count','partner_shrunk_rate','partner_fraud_60d','has_history']
CAT = ['description','family','partner_type']
FEATS = NUM + CAT

def prep():
    return ColumnTransformer([('num', StandardScaler(), NUM),
                              ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)])
def m1(C=0.01):
    return Pipeline([('prep', prep()),
                     ('clf', LogisticRegression(C=C, penalty='l2', class_weight=None,
                                                solver='lbfgs', max_iter=2000, random_state=RS))])
def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def platt_fit(logits, y):
    pl = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    pl.fit(np.asarray(logits).reshape(-1, 1), np.asarray(y).astype(int))
    return pl
def platt_apply(pl, logits):
    return pl.predict_proba(np.asarray(logits).reshape(-1, 1))[:, 1]

FJ = pd.read_parquet(D+'features_foldJ.parquet')
FT = pd.read_parquet(D+'features_foldTest.parquet')
fitJ = FJ[(FJ.submitted_at < '2026-06-01') & (FJ.is_fraud.notna())].copy()
valJ = FJ[(FJ.submitted_at >= '2026-06-01') & (FJ.is_fraud.notna())].copy()
fit_all = pd.concat([fitJ, valJ], ignore_index=True)
print(f"fitJ {len(fitJ)} fraud {int(fitJ.is_fraud.sum())} | valJ {len(valJ)} fraud {int(valJ.is_fraud.sum())} | fit_all {len(fit_all)} fraud {int(fit_all.is_fraud.sum())} | test {len(FT)}")

# ---- FIX 1a: fold-J base model, out-of-sample logits on June ----
baseJ = m1(); baseJ.fit(fitJ[FEATS], fitJ.is_fraud)
rawJ_june = baseJ.predict_proba(valJ[FEATS])[:, 1]
logitJ_june = logit(rawJ_june)
new_platt = platt_fit(logitJ_june, valJ.is_fraud.values)
print(f"NEW Platt (fit on June OOS logits, n={len(valJ)}, frauds={int(valJ.is_fraud.sum())}): "
      f"slope={new_platt.coef_[0][0]:.4f} intercept={new_platt.intercept_[0]:.4f}")
# June calibration check with new Platt (in-sample for the calibrator itself, reported as such)
pJ_new = platt_apply(new_platt, logitJ_june)
print(f"June sum p with new Platt: {pJ_new.sum():.1f} vs actual {int(valJ.is_fraud.sum())} | max {pJ_new.max():.4f} | >0.5: {(pJ_new>0.5).sum()}")

# ---- Old Platt, reconstructed exactly as Phase 4 did it ----
# final base on ALL fit_all rows; Platt on the May-Jun slice (in-sample: those rows were trained on)
baseF = m1(); baseF.fit(fit_all[FEATS], fit_all.is_fraud)
cal_slice = fit_all[fit_all.submitted_at >= '2026-05-01']
raw_cal = baseF.predict_proba(cal_slice[FEATS])[:, 1]
old_platt = platt_fit(logit(raw_cal), cal_slice.is_fraud.values)
print(f"OLD Platt (fit on May-Jun slice, in-sample, n={len(cal_slice)}, frauds={int(cal_slice.is_fraud.sum())}): "
      f"slope={old_platt.coef_[0][0]:.4f} intercept={old_platt.intercept_[0]:.4f}")

# ---- FIX 1b: apply both calibrators to final test logits ----
raw_test = baseF.predict_proba(FT[FEATS])[:, 1]
logit_test = logit(raw_test)
old_test = platt_apply(old_platt, logit_test)
new_test = platt_apply(new_platt, logit_test)
# verify reconstruction against the shipped test_scores_raw.csv
shipped = pd.read_csv(D+'test_scores_raw.csv')
print(f"Old-Platt reconstruction vs shipped test_scores_raw.csv: mean old {old_test.mean():.4f} vs shipped {shipped.score.mean():.4f} | "
      f"max old {old_test.max():.4f} vs shipped {shipped.score.max():.4f} | corr {np.corrcoef(old_test, shipped.score)[0,1]:.4f}")

FT2 = FT.copy(); FT2['score_old'] = old_test; FT2['score_new_raw'] = new_test
FT2['score_new'] = np.clip(new_test, 0.001, 0.95)
FT2['month'] = FT2.submitted_at.dt.to_period('M').astype(str)
for col in ['score_old', 'score_new_raw', 'score_new']:
    s = FT2.groupby('month')[col].agg(['sum', 'count', 'max'])
    print(f"\n{col}: total sum {FT2[col].sum():.1f} mean {FT2[col].mean():.4f} max {FT2[col].max():.4f} count>0.5 {(FT2[col]>0.5).sum()} count>0.2 {(FT2[col]>0.2).sum()}")
    print(s.round(2).to_string())
print(f"\nClipping effect: raw new scores >0.95: {(new_test>0.95).sum()}, <0.001: {(new_test<0.001).sum()}")
FT2.to_csv(D+'phase6b_test_scores.csv', index=False)

# ---- June persistence verification (for Fix 2) ----
train = pd.read_csv(D+'train.csv', parse_dates=['submitted_at'])
train = train.sort_values('submitted_at').drop_duplicates('claim_id', keep='first')
may = train[(train.submitted_at >= '2026-05-01') & (train.submitted_at < '2026-06-01')]
may_fp = set(may[may.is_fraud == 1].partner_id)
jun = train[(train.submitted_at >= '2026-06-01') & (train.submitted_at < '2026-07-01')]
jun_mayfp = jun[jun.partner_id.isin(may_fp)].dropna(subset=['is_fraud'])
print(f"\nPersistence check: May-fraud partners {len(may_fp)}; June claims {len(jun_mayfp)}, frauds {int(jun_mayfp.is_fraud.sum())}, rate {jun_mayfp.is_fraud.mean():.4f}")
mj = train[train.submitted_at >= '2026-05-01']
mj_fp = set(mj[mj.is_fraud == 1].partner_id)
print(f"May-Jun fraud partners: {len(mj_fp)}; their test claims: {int(FT.partner_id.isin(mj_fp).sum())}")

# ---- FIX 3: bootstrap CIs on fold J (June) for P4 t and P3 ----
# Fold-J calibrated scores as in Phase 5: base on fitJ, Platt on Apr-May slice logits
calJ_slice = fitJ[fitJ.submitted_at >= '2026-04-01']
raw_calJ = baseJ.predict_proba(calJ_slice[FEATS])[:, 1]
plattJ = platt_fit(logit(raw_calJ), calJ_slice.is_fraud.values)
print(f"\nFold-J Platt (Apr-May slice, as Phase 5): slope={plattJ.coef_[0][0]:.4f} intercept={plattJ.intercept_[0]:.4f}")
valJ2 = valJ.copy()
valJ2['score'] = platt_apply(plattJ, logitJ_june)
test_amt = pd.read_csv(D+'test_unlabelled.csv', usecols=['claim_id','claim_amount_inr'])
train_amt = dict(zip(pd.read_csv(D+'train.csv', usecols=['claim_id','claim_amount_inr']).claim_id,
                     pd.read_csv(D+'train.csv', usecols=['claim_id','claim_amount_inr']).claim_amount_inr))
valJ2['amount'] = valJ2.claim_id.map(train_amt)
valJ2['EV'] = valJ2.score*valJ2.amount - (1-valJ2.score)*380 - 260

def apply_policy(df, policy, t=None):
    d = df.copy()
    if policy == 'P3':
        cand = d[d.EV > 0].sort_values('EV', ascending=False)
        N = len(d); errors = float(d.score.sum()); flagged = []
        for idx, row in cand.iterrows():
            p = float(row.score); ne = errors + 1 - 2*p; proj = 1 - ne/N
            if p >= 0.5 or proj >= 0.97:
                flagged.append(idx); errors = ne
                if len(flagged) >= 40: break
        return pd.Index(flagged)
    if policy == 'P4':
        return d[d.score >= t].sort_values('score', ascending=False).head(40).index
    raise ValueError(policy)

def policy_metrics(df, flagged_idx):
    lab = df.dropna(subset=['is_fraud'])
    fl = lab.loc[lab.index.isin(flagged_idx)]
    tp = int(fl.is_fraud.sum()); fp = len(fl) - tp; fn = int(lab.is_fraud.sum()) - tp
    n = len(lab)
    gross = float(fl[fl.is_fraud == 1].amount.sum())
    net = gross - fp*380 - len(fl)*260
    acc = (n - fp - fn)/n if n else np.nan
    return {'R': len(fl), 'TP': tp, 'FP': fp, 'FN': fn, 'net': net,
            'accuracy': acc, 'net_per_review': net/len(fl) if len(fl) else np.nan}

rng = np.random.RandomState(RS)
boot_results = {}
for label, policy, t in [('P4 t=0.2','P4',0.2), ('P4 t=0.3','P4',0.3), ('P4 t=0.4','P4',0.4),
                         ('P4 t=0.5','P4',0.5), ('P3','P3',None)]:
    base_idx = apply_policy(valJ2, policy, t)
    base = policy_metrics(valJ2, base_idx)
    boots = {'net': [], 'accuracy': [], 'net_per_review': []}
    for _ in range(1000):
        samp = valJ2.sample(n=len(valJ2), replace=True, random_state=rng.randint(0, 2**31-1)).reset_index(drop=True)
        # recompute EV on the resample (score/amount unchanged per row)
        samp['EV'] = samp.score*samp.amount - (1-samp.score)*380 - 260
        fi = apply_policy(samp, policy, t)
        m = policy_metrics(samp, fi)
        for k in boots:
            if not np.isnan(m[k]): boots[k].append(m[k])
    ci = {k: (round(float(np.percentile(v, 2.5)), 1) if k == 'net' else round(float(np.percentile(v, 2.5)), 4),
               round(float(np.percentile(v, 97.5)), 1) if k == 'net' else round(float(np.percentile(v, 97.5)), 4))
          for k, v in boots.items()}
    boot_results[label] = {'base': base, 'ci': ci}
    print(f"{label}: R={base['R']} TP={base['TP']} FP={base['FP']} net={base['net']:.0f} CI {ci['net']} | "
          f"acc={base['accuracy']:.4f} CI {ci['accuracy']} | net/review={base['net_per_review']:.0f} CI {ci['net_per_review']}")
import pickle
with open(D+'phase6b_boot.pkl','wb') as f:
    pickle.dump(boot_results, f)
print("phase6b_fix part 1 done")
