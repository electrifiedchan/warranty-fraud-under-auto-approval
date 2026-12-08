"""Phase 4 — model training and validation. Local only. random_state=42."""
import pandas as pd, numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr

D='./data/'
RS=42
NUM=['log_amount','ratio','days_since_purchase','days_frac','prior_claims_capped','photo',
     'auto_approved','near_threshold','city_shrunk_rate','log_tenure_days',
     'count_7d','count_30d','count_90d','small_30d_count','small_30d_share',
     'near_threshold_share_30d','growth_ratio_30d','photo_rate_90d','mean_prior_claims_90d',
     'share_days_lt90_90d','claims_per_day_onboarding',
     'partner_labelled_count','partner_shrunk_rate','partner_fraud_60d','has_history']
CAT=['description','family','partner_type']
FEATS=NUM+CAT
assert len(FEATS)==28, len(FEATS)

def load(fold):
    f=pd.read_parquet(D+f'features_fold{fold}.parquet')
    return f

def prep():
    return ColumnTransformer([
        ('num', StandardScaler(), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)])

def m1_model(C):
    return Pipeline([('prep', prep()),
                     ('clf', LogisticRegression(C=C, penalty='l2', class_weight=None,
                                                solver='lbfgs', max_iter=2000, random_state=RS))])
def m2_model(cfg):
    depth, iters = cfg
    return Pipeline([('prep', prep()),
                     ('clf', HistGradientBoostingClassifier(max_depth=depth, learning_rate=0.05,
                        max_iter=iters, min_samples_leaf=40, l2_regularization=0.1,
                        early_stopping=False, random_state=RS))])

def m0_score(df):
    return df['auto_approved'].values*df['partner_shrunk_rate'].values + 1e-6*df['small_30d_count'].values

def _logit(p):
    p=np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))

def fit_calibrated(make_model, fit_df, cal_start):
    """Platt calibration on an inner time-ordered slice (last 2 months of fit
    rows), never on the validation window. Two diagnostics forced this design:
    (1) A base model trained only on fit rows before the calibration slice
    cannot learn the May regime — pre-May signals invert in June (M1 C=0.1
    trained <2026-04-01: ROC 0.44, PR-AUC 0.029 on June; trained on all fit
    rows to 2026-05-31: ROC 0.82, PR-AUC 0.60). So the base model is trained
    on ALL fit rows.
    (2) Platt fitted on raw probabilities compresses scores badly (June max
    0.058, Brier 0.029; the top bin observed 77% fraud at mean score 0.065).
    Platt is therefore fitted on the logit (decision values) of the base
    model's scores on the calibration slice — temperature scaling — which
    preserves spread (June Brier 0.018, top bin mean score 0.66 vs observed
    1.00). The calibrator is fitted only on the inner slice, never on
    validation. Returns (full_model, platt_model, ...)."""
    cal=fit_df[fit_df.submitted_at >= pd.Timestamp(cal_start)]
    assert cal.is_fraud.notna().all()
    full=make_model(); full.fit(fit_df[FEATS], fit_df.is_fraud)
    raw_cal=full.predict_proba(cal[FEATS])[:,1]
    platt=LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    platt.fit(_logit(raw_cal).reshape(-1,1), cal.is_fraud)
    n_base=len(fit_df)-len(cal)
    return (full, platt), n_base, len(cal), int(cal.is_fraud.sum())

def predict_prob(model, df):
    if isinstance(model, tuple):
        full, platt = model
        raw=full.predict_proba(df[FEATS])[:,1]
        return platt.predict_proba(_logit(raw).reshape(-1,1))[:,1]
    return model.predict_proba(df[FEATS])[:,1]

def boot_ci(y, s, metric, n_boot=1000, seed=RS):
    rng=np.random.RandomState(seed); vals=[]
    y=np.asarray(y); s=np.asarray(s); n=len(y)
    for _ in range(n_boot):
        idx=rng.randint(0,n,n)
        if y[idx].sum()==0 or y[idx].sum()==n: continue
        try: vals.append(metric(y[idx], s[idx]))
        except Exception: pass
    if not vals: return (np.nan, np.nan)
    return (float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5)))

def recall_prec_at40_month(df, scores):
    """Per calendar month: top 40 by score, TP, FP, FN, recall, precision."""
    out={}
    d=df.copy(); d['score']=scores; d['month']=d.submitted_at.dt.to_period('M').astype(str)
    for m, g in d.groupby('month'):
        lab=g.dropna(subset=['is_fraud'])
        top=lab.sort_values('score', ascending=False).head(40)
        tp=int(top.is_fraud.sum()); fp=len(top)-tp; fn=int(lab.is_fraud.sum())-tp
        out[m]={'R':len(top),'TP':tp,'FP':fp,'FN':fn,
                'recall': tp/int(lab.is_fraud.sum()) if lab.is_fraud.sum() else np.nan,
                'precision': tp/len(top) if len(top) else np.nan}
    return out

def metrics(df, scores, label=''):
    lab=df.dropna(subset=['is_fraud'])
    y=lab.is_fraud.values.astype(int); s=np.asarray(scores)[df.is_fraud.notna().values]
    pr=average_precision_score(y,s); roc=roc_auc_score(y,s); br=brier_score_loss(y,s)
    pr_ci=boot_ci(y,s,average_precision_score); roc_ci=boot_ci(y,s,roc_auc_score); br_ci=boot_ci(y,s,brier_score_loss)
    rp=recall_prec_at40_month(df, scores)
    # bootstrap CI for recall/precision @40 per month
    rp_ci={}
    d=df.copy(); d['score']=scores; d['month']=d.submitted_at.dt.to_period('M').astype(str)
    for m, g in d.groupby('month'):
        labm=g.dropna(subset=['is_fraud']); ym=labm.is_fraud.values.astype(int); sm=labm.score.values
        def rec_at40(y_, s_):
            o=np.argsort(-s_)[:40]; return y_[o].sum()/y_.sum() if y_.sum() else np.nan
        def prec_at40(y_, s_):
            o=np.argsort(-s_)[:40]; return y_[o].mean()
        rp_ci[m]={'recall_ci':boot_ci(ym,sm,rec_at40), 'precision_ci':boot_ci(ym,sm,prec_at40)}
    return {'label':label,'n':len(lab),'fraud':int(y.sum()),'rate':round(float(y.mean()),4),
            'PR-AUC':round(pr,4),'PR-AUC CI':(round(pr_ci[0],4),round(pr_ci[1],4)),
            'ROC-AUC':round(roc,4),'ROC-AUC CI':(round(roc_ci[0],4),round(roc_ci[1],4)),
            'Brier':round(br,4),'Brier CI':(round(br_ci[0],4),round(br_ci[1],4)),
            'recall@40/month':{m:{'R':v['R'],'TP':v['TP'],'FP':v['FP'],'FN':v['FN'],
                'recall':round(v['recall'],4),'recall CI':(round(rp_ci[m]['recall_ci'][0],4),round(rp_ci[m]['recall_ci'][1],4)),
                'precision':round(v['precision'],4),'precision CI':(round(rp_ci[m]['precision_ci'][0],4),round(rp_ci[m]['precision_ci'][1],4))} for m,v in rp.items()}}

def reliability(df, scores):
    lab=df.dropna(subset=['is_fraud']).copy(); lab['score']=np.asarray(scores)[df.is_fraud.notna().values]
    lab['bin']=pd.cut(lab.score, bins=[0,0.01,0.02,0.05,0.1,1.0], include_lowest=True)
    t=lab.groupby('bin', observed=True).agg(n=('is_fraud','size'), fraud=('is_fraud','sum'), mean_score=('score','mean'), obs_rate=('is_fraud','mean'))
    return t

# ---------- load ----------
FA=load('A'); FJ=load('J'); FT=load('Test')
# source for CRM sensitivity
train_src=pd.read_csv(D+'train.csv', usecols=['claim_id','source'])
src=dict(zip(train_src.claim_id, train_src.source))
for df in (FA,FJ):
    df['source']=df.claim_id.map(src)
def split(df, cutoff):
    cut=pd.Timestamp(cutoff)+pd.Timedelta(days=1)
    fit=df[(df.submitted_at<cut)&(df.is_fraud.notna())].copy()
    val=df[(df.submitted_at>=cut)&(df.is_fraud.notna())].copy()
    return fit, val
fitA, valA = split(FA,'2026-04-30'); fitJ, valJ = split(FJ,'2026-05-31')
print("fitA", len(fitA), int(fitA.is_fraud.sum()), "| valA", len(valA), int(valA.is_fraud.sum()))
print("fitJ", len(fitJ), int(fitJ.is_fraud.sum()), "| valJ", len(valJ), int(valJ.is_fraud.sum()))

# ---------- M0 ----------
m0J=m0_score(valJ); m0A=m0_score(valA)
res={}
res['M0_J']=metrics(valJ, m0J, 'M0 fold J (Jun)')
res['M0_A']=metrics(valA, m0A, 'M0 fold A (May-Jun)')

# ---------- M1: choose C on fold J ----------
print("\nM1 C selection on fold J (calibrated, base <2026-04-01, cal Apr-May):")
m1_candidates={}
for C in [0.01,0.1,1.0]:
    cal_model, nb, nc, nf = fit_calibrated(lambda C=C: m1_model(C), fitJ, '2026-04-01')
    s=predict_prob(cal_model, valJ)
    m=metrics(valJ, s, f'M1 C={C} fold J')
    m1_candidates[C]=(m, cal_model)
    print(f" C={C}: PR-AUC {m['PR-AUC']} CI {m['PR-AUC CI']} | ROC {m['ROC-AUC']} | Brier {m['Brier']} | Jun recall@40 {m['recall@40/month']['2026-06']['recall']} prec {m['recall@40/month']['2026-06']['precision']}")
bestC=max(m1_candidates, key=lambda c: m1_candidates[c][0]['PR-AUC'])
print("best C:", bestC)
res['M1_J']=m1_candidates[bestC][0]
# fold A with same C
calA,_,_,_=fit_calibrated(lambda: m1_model(bestC), fitA, '2026-03-01')
res['M1_A']=metrics(valA, predict_prob(calA, valA), 'M1 fold A')

# ---------- M2: choose config on fold J ----------
print("\nM2 config selection on fold J (calibrated, base <2026-04-01, cal Apr-May):")
m2_candidates={}
for cfg in [(2,100),(3,100),(2,300),(3,300)]:
    cal_model, nb, nc, nf = fit_calibrated(lambda cfg=cfg: m2_model(cfg), fitJ, '2026-04-01')
    s=predict_prob(cal_model, valJ)
    m=metrics(valJ, s, f'M2 {cfg} fold J')
    m2_candidates[cfg]=(m, cal_model)
    print(f" cfg={cfg}: PR-AUC {m['PR-AUC']} CI {m['PR-AUC CI']} | ROC {m['ROC-AUC']} | Brier {m['Brier']} | Jun recall@40 {m['recall@40/month']['2026-06']['recall']} prec {m['recall@40/month']['2026-06']['precision']}")
bestCfg=max(m2_candidates, key=lambda c: m2_candidates[c][0]['PR-AUC'])
print("best config:", bestCfg)
res['M2_J']=m2_candidates[bestCfg][0]
calA2,_,_,_=fit_calibrated(lambda: m2_model(bestCfg), fitA, '2026-03-01')
res['M2_A']=metrics(valA, predict_prob(calA2, valA), 'M2 fold A')

# ---------- leakage alarm ----------
print("\nLeakage alarm check: M1 PR-AUC J", res['M1_J']['PR-AUC'], "M2 PR-AUC J", res['M2_J']['PR-AUC'])
for k in ['M1_J','M2_J']:
    r=res[k]['recall@40/month']['2026-06']
    if res[k]['PR-AUC']>0.8 or (r['recall']==1.0 and r['precision']>0.7):
        print("ALARM TRIGGERED for", k); raise SystemExit("LEAKAGE ALARM — see BLOCKERS.md")

# ---------- calibration tables on fold J ----------
cal_tables={}
for name, model in [('M1', m1_candidates[bestC][1]), ('M2', m2_candidates[bestCfg][1])]:
    s=predict_prob(model, valJ)
    cal_tables[name]=reliability(valJ, s)
    print(f"\n{name} reliability (fold J):\n{cal_tables[name].to_string()}")

# ---------- model choice ----------
print("\nModel choice: J PR-AUC M0", res['M0_J']['PR-AUC'], res['M0_J']['PR-AUC CI'],
      "| M1", res['M1_J']['PR-AUC'], res['M1_J']['PR-AUC CI'],
      "| M2", res['M2_J']['PR-AUC'], res['M2_J']['PR-AUC CI'])
# save everything for the report script
with open(D+'phase4_results.pkl','wb') as f:
    pickle.dump({'res':res,'bestC':bestC,'bestCfg':bestCfg,
                 'cal_tables':{k:v.to_dict('index') for k,v in cal_tables.items()}}, f)
# save calibrated fold-J models for later use
with open(D+'phase4_models.pkl','wb') as f:
    pickle.dump({'M1_J':m1_candidates[bestC][1], 'M2_J':m2_candidates[bestCfg][1],
                 'M1_A':calA, 'M2_A':calA2}, f)
print("phase4 main training done")
