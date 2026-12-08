"""Phase 4 extra checks + final fit. Local only. random_state=42."""
import pandas as pd, numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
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
CAT=['description','family','partner_type']; FEATS=NUM+CAT

def prep():
    return ColumnTransformer([('num', StandardScaler(), NUM),('cat', OneHotEncoder(handle_unknown='ignore'), CAT)])
def m1_model(C):
    return Pipeline([('prep', prep()),('clf', LogisticRegression(C=C, penalty='l2', class_weight=None, solver='lbfgs', max_iter=2000, random_state=RS))])
def m2_model(cfg):
    d,it=cfg
    return Pipeline([('prep', prep()),('clf', HistGradientBoostingClassifier(max_depth=d, learning_rate=0.05, max_iter=it, min_samples_leaf=40, l2_regularization=0.1, early_stopping=False, random_state=RS))])
def m0_score(df):
    return df['auto_approved'].values*df['partner_shrunk_rate'].values + 1e-6*df['small_30d_count'].values

def _logit(p):
    p=np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def fit_calibrated(make_model, fit_df, cal_start):
    # Same design as phase4_train.py: base on ALL fit rows; Platt (logit /
    # temperature scaling) fitted on the inner time-ordered calibration slice.
    cal=fit_df[fit_df.submitted_at >= pd.Timestamp(cal_start)]
    full=make_model(); full.fit(fit_df[FEATS], fit_df.is_fraud)
    raw_cal=full.predict_proba(cal[FEATS])[:,1]
    platt=LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    platt.fit(_logit(raw_cal).reshape(-1,1), cal.is_fraud)
    return (full, platt)
def predict_prob(model, df):
    if isinstance(model, tuple):
        full, platt=model; raw=full.predict_proba(df[FEATS])[:,1]
        return platt.predict_proba(_logit(raw).reshape(-1,1))[:,1]
    return model.predict_proba(df[FEATS])[:,1]

with open(D+'phase4_results.pkl','rb') as f: saved=pickle.load(f)
bestC=saved['bestC']; bestCfg=saved['bestCfg']
print("bestC", bestC, "bestCfg", bestCfg)
FA=pd.read_parquet(D+'features_foldA.parquet'); FJ=pd.read_parquet(D+'features_foldJ.parquet'); FT=pd.read_parquet(D+'features_foldTest.parquet')
train_src=pd.read_csv(D+'train.csv', usecols=['claim_id','source'])
src=dict(zip(train_src.claim_id, train_src.source))
for df in (FA,FJ): df['source']=df.claim_id.map(src)
def split(df, cutoff):
    cut=pd.Timestamp(cutoff)+pd.Timedelta(days=1)
    return df[(df.submitted_at<cut)&(df.is_fraud.notna())].copy(), df[(df.submitted_at>=cut)&(df.is_fraud.notna())].copy()
fitA, valA=split(FA,'2026-04-30'); fitJ, valJ=split(FJ,'2026-05-31')

# ---------- (a) Partner-grouped CV within May-Jun, cutoff 2026-04-30 ----------
print("\n=== (a) Partner-grouped CV, May-Jun, GroupKFold by partner_id, 5 folds ===")
mj=valA.copy()  # 1,422 labelled May-Jun rows, features frozen at 2026-04-30
print("May-Jun rows:", len(mj), "frauds:", int(mj.is_fraud.sum()), "distinct partners:", mj.partner_id.nunique())
gkf=GroupKFold(n_splits=5)
oof={'M0':np.zeros(len(mj)), 'M1':np.zeros(len(mj)), 'M2':np.zeros(len(mj))}
fold_rows=[]
for k,(tr,te) in enumerate(gkf.split(mj, mj.is_fraud, mj.partner_id)):
    trd, ted=mj.iloc[tr], mj.iloc[te]
    oof['M0'][te]=m0_score(ted)
    m1=m1_model(bestC); m1.fit(trd[FEATS], trd.is_fraud); oof['M1'][te]=m1.predict_proba(ted[FEATS])[:,1]
    m2=m2_model(bestCfg); m2.fit(trd[FEATS], trd.is_fraud); oof['M2'][te]=m2.predict_proba(ted[FEATS])[:,1]
    fr=int(ted.is_fraud.sum())
    row={'fold':k,'test_n':len(ted),'test_fraud':fr,'partners':ted.partner_id.nunique()}
    for name in oof:
        row[name+'_PR-AUC']=round(average_precision_score(ted.is_fraud, oof[name][te]),4) if fr>0 and fr<len(ted) else None
    fold_rows.append(row)
    print(" fold",k,"test n",len(ted),"fraud",fr,"partners",ted.partner_id.nunique(),
          {name: fold_rows[-1][name+'_PR-AUC'] for name in oof})
y=mj.is_fraud.values.astype(int)
print("Pooled OOF PR-AUC (base rate %.4f):"%y.mean())
for name in oof:
    print(" ",name,"PR-AUC",round(average_precision_score(y,oof[name]),4),"ROC-AUC",round(roc_auc_score(y,oof[name]),4))
with open(D+'phase4_grouped_cv.pkl','wb') as f:
    pickle.dump({'oof':oof,'y':y,'fold_rows':fold_rows,'mj_index':mj.index.tolist()}, f)

# ---------- (b) CRM-only sensitivity ----------
print("\n=== (b) CRM-only sensitivity (chosen model M1) ===")
fitJ_crm=fitJ[fitJ.source=='crm']; fitJ_crm_all=fitJ_crm.copy()
print("CRM fitJ rows:", len(fitJ_crm), "frauds:", int(fitJ_crm.is_fraud.sum()), "| all fitJ:", len(fitJ), int(fitJ.is_fraud.sum()))
crm_model=fit_calibrated(lambda: m1_model(bestC), fitJ_crm, '2026-04-01')
s_crm=predict_prob(crm_model, valJ)
print("CRM-only M1 on fold J (Jun, all sources): PR-AUC", round(average_precision_score(valJ.is_fraud, s_crm),4),
      "ROC-AUC", round(roc_auc_score(valJ.is_fraud, s_crm),4), "Brier", round(brier_score_loss(valJ.is_fraud, s_crm),4))
top40=valJ.assign(score=s_crm).sort_values('score',ascending=False).head(40)
print(" recall@40 Jun:", round(top40.is_fraud.sum()/valJ.is_fraud.sum(),4), "precision@40:", round(top40.is_fraud.mean(),4), "TP:", int(top40.is_fraud.sum()))

# ---------- (c) Feature importance ----------
print("\n=== (c) Feature importance ===")
with open(D+'phase4_models.pkl','rb') as f: models=pickle.load(f)
m1_full, m1_platt = models['M1_J']
prep_fitted=m1_full.named_steps['prep']
cat_names=list(prep_fitted.named_transformers_['cat'].get_feature_names_out(CAT))
all_names=NUM+cat_names
coef=m1_full.named_steps['clf'].coef_[0]
imp=pd.DataFrame({'feature':all_names,'coef':coef,'abs':np.abs(coef)}).sort_values('abs',ascending=False)
print("M1 coefficients, top 10 by |coef|:")
print(imp.head(10).to_string(index=False))
print("M1 coefficients, bottom 5:")
print(imp.tail(5).to_string(index=False))
m2_full, m2_platt = models['M2_J']
# permutation importance on fold J, using the calibrated M2 pipeline (tuple wrapper)
class Wrap:
    def __init__(self, model): self.model=model
    def fit(self, X, y): return self
    def predict_proba(self, X):
        # X here is a DataFrame passed by permutation_importance? It passes arrays; rebuild via valJ columns
        raise RuntimeError("unused")
# permutation_importance needs an estimator with predict on the same X format; use the raw pipeline on valJ features
perm=permutation_importance(m2_full, valJ[FEATS], valJ.is_fraud, scoring='average_precision', n_repeats=10, random_state=RS)
pimp=pd.DataFrame({'feature':FEATS,'importance':perm.importances_mean,'sd':perm.importances_std}).sort_values('importance',ascending=False)
print("\nM2 permutation importance on fold J (average_precision), top 10:")
print(pimp.head(10).to_string(index=False))
with open(D+'phase4_importance.pkl','wb') as f:
    pickle.dump({'m1_coef':imp.to_dict('records'),'m2_perm':pimp.to_dict('records')}, f)

# ---------- Final fit for test ----------
print("\n=== Final fit (chosen M1, C=%.2f) on all train <=2026-06-30 ==="%bestC)
fit_all=pd.concat([fitJ, valJ], ignore_index=True)  # all labelled train <=2026-06-30
print("fit_all rows:", len(fit_all), "frauds:", int(fit_all.is_fraud.sum()))
final_model=fit_calibrated(lambda: m1_model(bestC), fit_all, '2026-05-01')
test_scores=predict_prob(final_model, FT)
print("mean test score:", round(float(np.mean(test_scores)),4), "| min", round(float(np.min(test_scores)),4), "| max", round(float(np.max(test_scores)),4))
assert 0.01 <= float(np.mean(test_scores)) <= 0.06, "mean test score outside 0.01-0.06 — recheck calibration"
pd.DataFrame({'claim_id':FT.claim_id,'score':np.round(test_scores,6)}).to_csv(D+'test_scores_raw.csv', index=False)
with open(D+'chosen_model.pkl','wb') as f:
    pickle.dump({'model':final_model,'bestC':bestC,'features':FEATS}, f)
# CRM-only final fit for Spearman
fit_all_crm=fit_all[fit_all.source=='crm']
print("CRM fit_all rows:", len(fit_all_crm), "frauds:", int(fit_all_crm.is_fraud.sum()))
crm_final=fit_calibrated(lambda: m1_model(bestC), fit_all_crm, '2026-05-01')
crm_scores=predict_prob(crm_final, FT)
pd.DataFrame({'claim_id':FT.claim_id,'score':np.round(crm_scores,6)}).to_csv(D+'test_scores_crm.csv', index=False)
sp=spearmanr(test_scores, crm_scores)
print("Spearman(primary test scores, CRM-only test scores):", round(float(sp.correlation),4), "p:", float(sp.pvalue))
print("mean CRM test score:", round(float(np.mean(crm_scores)),4))
with open(D+'phase4_extra_results.pkl','wb') as f:
    pickle.dump({'crm_J_PR-AUC':round(float(average_precision_score(valJ.is_fraud, s_crm)),4),
                 'crm_J_ROC':round(float(roc_auc_score(valJ.is_fraud, s_crm)),4),
                 'crm_J_Brier':round(float(brier_score_loss(valJ.is_fraud, s_crm)),4),
                 'crm_J_recall40':round(float(top40.is_fraud.sum()/valJ.is_fraud.sum()),4),
                 'crm_J_prec40':round(float(top40.is_fraud.mean()),4),
                 'spearman_test':round(float(sp.correlation),4),
                 'mean_test_score':round(float(np.mean(test_scores)),4),
                 'mean_crm_test_score':round(float(np.mean(crm_scores)),4)}, f)
print("phase4 extra + final fit done")
