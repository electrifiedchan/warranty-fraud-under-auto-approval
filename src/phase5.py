"""Phase 5 — threshold and economics under the 40/month cap. Local only."""
import pandas as pd, numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
D='./data/'
RS=42

def _logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def predict_prob(model, df):
    full, platt=model; raw=full.predict_proba(df[[c for c in df.columns if c in FEATS]])[:,1]
    return platt.predict_proba(_logit(raw).reshape(-1,1))[:,1]

FEATS=['log_amount','ratio','days_since_purchase','days_frac','prior_claims_capped','photo',
 'auto_approved','near_threshold','city_shrunk_rate','log_tenure_days',
 'count_7d','count_30d','count_90d','small_30d_count','small_30d_share',
 'near_threshold_share_30d','growth_ratio_30d','photo_rate_90d','mean_prior_claims_90d',
 'share_days_lt90_90d','claims_per_day_onboarding',
 'partner_labelled_count','partner_shrunk_rate','partner_fraud_60d','has_history',
 'description','family','partner_type']

with open(D+'phase4_models.pkl','rb') as f: models=pickle.load(f)
FA=pd.read_parquet(D+'features_foldA.parquet'); FJ=pd.read_parquet(D+'features_foldJ.parquet'); FT=pd.read_parquet(D+'features_foldTest.parquet')
train=pd.read_csv(D+'train.csv', usecols=['claim_id','claim_amount_inr'])
amt=dict(zip(train.claim_id, train.claim_amount_inr))
test_raw=pd.read_csv(D+'test_unlabelled.csv', usecols=['claim_id','claim_amount_inr'])
amt_test=dict(zip(test_raw.claim_id, test_raw.claim_amount_inr))

def add_scores(df, model):
    d=df.copy(); d['score']=predict_prob(model, d); d['amount']=d.claim_id.map(amt)
    d['month']=d.submitted_at.dt.to_period('M').astype(str)
    return d
valJ=add_scores(FJ[(FJ.submitted_at>='2026-06-01')&(FJ.is_fraud.notna())].copy(), models['M1_J'])
valA=add_scores(FA[(FA.submitted_at>='2026-05-01')&(FA.is_fraud.notna())].copy(), models['M1_A'])

def policy_rows(month_df, flagged_idx):
    """flagged_idx: index labels of reviewed claims in month_df."""
    lab=month_df.dropna(subset=['is_fraud'])
    fl=lab.loc[lab.index.isin(flagged_idx)]
    tp=int(fl.is_fraud.sum()); fp=len(fl)-tp; fn=int(lab.is_fraud.sum())-tp
    n=len(lab)
    gross=float(fl[fl.is_fraud==1].amount.sum())
    net=gross - fp*380 - len(fl)*260
    net_sens=gross - fp*380
    acc=(n-fp-fn)/n if n else np.nan
    do_nothing=1-lab.is_fraud.mean()
    return {'R':len(fl),'TP':tp,'FP':fp,'FN':fn,'n':n,
            'recall':round(tp/int(lab.is_fraud.sum()),4) if lab.is_fraud.sum() else None,
            'precision':round(tp/len(fl),4) if len(fl) else None,
            'gross':round(gross,0),'net':round(net,0),'net_sens':round(net_sens,0),
            'net_per_review':round(net/len(fl),0) if len(fl) else None,
            'accuracy':round(acc,4),'do_nothing_acc':round(do_nothing,4)}

def apply_policy(month_df, policy, t=None):
    """Return flagged index labels for one month."""
    d=month_df.copy()
    d['EV']=d.score*d.amount - (1-d.score)*380 - 260
    if policy=='P1':
        return d.sort_values('score',ascending=False).head(40).index
    if policy=='P2':
        cand=d[d.EV>0].sort_values('EV',ascending=False).head(40)
        return cand.index
    if policy=='P3':
        cand=d[d.EV>0].sort_values('EV',ascending=False)
        N=len(d); errors=float(d.score.sum())  # expected FN with no reviews
        flagged=[]
        for idx,row in cand.iterrows():
            p=float(row.score)
            new_errors=errors + 1 - 2*p
            proj_acc=1 - new_errors/N
            if p>=0.5 or proj_acc>=0.97:
                flagged.append(idx); errors=new_errors
                if len(flagged)>=40: break
        return pd.Index(flagged)
    if policy=='P4':
        cand=d[d.score>=t].sort_values('score',ascending=False).head(40)
        return cand.index
    raise ValueError(policy)

def evaluate(df, policy, t=None):
    out={}
    for m, g in df.groupby('month'):
        out[m]=policy_rows(g, apply_policy(g, policy, t))
    return out

policies={}
for pol in ['P1','P2','P3']:
    policies[('J',pol)]=evaluate(valJ, pol)
    policies[('A',pol)]=evaluate(valA, pol)
for t in [0.2,0.3,0.4,0.5]:
    policies[('J',f'P4 t={t}')]=evaluate(valJ, 'P4', t)
    policies[('A',f'P4 t={t}')]=evaluate(valA, 'P4', t)

for k,v in policies.items():
    print(k, v)

with open(D+'phase5_results.pkl','wb') as f:
    pickle.dump({'policies':policies}, f)

# ---------- choose policy on fold J ----------
print("\n=== Choice on fold J (June) ===")
june={}
for pol in ['P1','P2','P3']+[f'P4 t={t}' for t in [0.2,0.3,0.4,0.5]]:
    r=policies[('J',pol)]['2026-06']
    june[pol]=r
    print(pol, "R",r['R'],"TP",r['TP'],"FP",r['FP'],"net",r['net'],"net/review",r['net_per_review'],"acc",r['accuracy'],"do-nothing",r['do_nothing_acc'])
eligible=[p for p,r in june.items() if r['accuracy']>=0.97]
if eligible:
    chosen=max(eligible, key=lambda p: june[p]['net'])
    print("Chosen (highest net among accuracy>=97%):", chosen)
else:
    pos=[p for p,r in june.items() if r['net']>0]
    chosen=max(pos, key=lambda p: june[p]['accuracy']) if pos else max(june, key=lambda p: june[p]['accuracy'])
    print("No policy reaches 97% accuracy in fold J. Chosen (highest accuracy among positive-net):", chosen)
with open(D+'phase5_choice.pkl','wb') as f: pickle.dump({'chosen':chosen}, f)

# ---------- fairness check for chosen policy ----------
clean=pd.read_csv(D+'clean_new_partners.csv')
clean_ids=set(clean.partner_id)
def fairness(df, policy, t=None):
    rows=[]
    for m,g in df.groupby('month'):
        fl=g.loc[g.index.isin(apply_policy(g, policy, t))]
        ten_new=len(fl[fl.tenure_days<365]); ten_old=len(fl[fl.tenure_days>=365])
        rows.append({'month':m,'flagged':len(fl),'tenure<365':ten_new,'tenure>=365':ten_old,
                     'distinct_partners':int(fl.partner_id.nunique()),
                     'clean_new_partner_flags':int(fl.partner_id.isin(clean_ids).sum()),
                     'clean_share':round(float(fl.partner_id.isin(clean_ids).mean()),4) if len(fl) else None})
    return rows
print("\nFairness (fold J):", fairness(valJ, chosen if not chosen.startswith('P4') else 'P4', float(chosen.split('=')[1]) if chosen.startswith('P4') else None))
print("Fairness (fold A):", fairness(valA, chosen if not chosen.startswith('P4') else 'P4', float(chosen.split('=')[1]) if chosen.startswith('P4') else None))

# ---------- apply chosen policy to test (estimates) ----------
ts=pd.read_csv(D+'test_scores_raw.csv')
test=FT.copy(); test=test.merge(ts, on='claim_id', how='left')
test['amount']=test.claim_id.map(amt_test)
test['month']=test.submitted_at.dt.to_period('M').astype(str)
test['EV']=test.score*test.amount - (1-test.score)*380 - 260
t_chosen=float(chosen.split('=')[1]) if chosen.startswith('P4') else None
pol_chosen='P4' if chosen.startswith('P4') else chosen
test_rows=[]
for m,g in test.groupby('month'):
    fl_idx=apply_policy(g.assign(is_fraud=np.nan), pol_chosen, t_chosen) if False else None
    # apply_policy expects a month df with score/amount/EV; reuse by building a temp frame
    tmp=g.copy()
    if pol_chosen=='P1':
        fl=tmp.sort_values('score',ascending=False).head(40)
    elif pol_chosen=='P2':
        fl=tmp[tmp.EV>0].sort_values('EV',ascending=False).head(40)
    elif pol_chosen=='P3':
        cand=tmp[tmp.EV>0].sort_values('EV',ascending=False)
        N=len(tmp); errors=float(tmp.score.sum()); keep=[]
        for idx,row in cand.iterrows():
            p=float(row.score); new_errors=errors+1-2*p; proj=1-new_errors/N
            if p>=0.5 or proj>=0.97:
                keep.append(idx); errors=new_errors
                if len(keep)>=40: break
        fl=tmp.loc[keep]
    elif pol_chosen=='P4':
        fl=tmp[tmp.score>=t_chosen].sort_values('score',ascending=False).head(40)
    exp_fraud=float(fl.score.sum())
    exp_fp=float((1-fl.score).sum()); exp_fn=float(tmp.score.sum()-fl.score.sum())
    exp_net=float((fl.EV).sum()); exp_net_sens=float((fl.score*fl.amount-(1-fl.score)*380).sum())
    exp_acc=1-(exp_fp+exp_fn)/len(tmp)
    test_rows.append({'month':m,'N':len(tmp),'reviews':len(fl),'expected_frauds_caught':round(exp_fraud,2),
                      'expected_net_primary':round(exp_net,0),'expected_net_sensitivity':round(exp_net_sens,0),
                      'expected_net_per_review':round(exp_net/len(fl),0) if len(fl) else None,
                      'expected_accuracy':round(exp_acc,4),
                      'distinct_partners':int(fl.partner_id.nunique()),
                      'clean_new_partner_flags':int(fl.partner_id.isin(clean_ids).sum()),
                      'clean_share':round(float(fl.partner_id.isin(clean_ids).mean()),4) if len(fl) else None,
                      'tenure<365':int((fl.tenure_days<365).sum()),'tenure>=365':int((fl.tenure_days>=365).sum())})
    # save flagged test claims for review_list (Phase 6)
    if m==test_rows[-1]['month']:
        pass
print("\nTest application (ESTIMATES):")
for r in test_rows: print(r)
# flagged test claim_ids for review_list.csv
flagged_ids=[]
for m,g in test.groupby('month'):
    tmp=g.copy()
    if pol_chosen=='P1': fl=tmp.sort_values('score',ascending=False).head(40)
    elif pol_chosen=='P2': fl=tmp[tmp.EV>0].sort_values('EV',ascending=False).head(40)
    elif pol_chosen=='P3':
        cand=tmp[tmp.EV>0].sort_values('EV',ascending=False); N=len(tmp); errors=float(tmp.score.sum()); keep=[]
        for idx,row in cand.iterrows():
            p=float(row.score); ne=errors+1-2*p; proj=1-ne/N
            if p>=0.5 or proj>=0.97:
                keep.append(idx); errors=ne
                if len(keep)>=40: break
        fl=tmp.loc[keep]
    else: fl=tmp[tmp.score>=t_chosen].sort_values('score',ascending=False).head(40)
    flagged_ids.extend(fl.claim_id.tolist())
test['flagged']=[1 if c in set(flagged_ids) else 0 for c in test.claim_id]
test[['claim_id','score','EV','month','flagged']].to_csv(D+'review_list.csv', index=False)
print("review_list.csv flagged test claims:", int(test.flagged.sum()))
with open(D+'phase5_test_rows.pkl','wb') as f: pickle.dump({'test_rows':test_rows,'chosen':chosen}, f)
print("phase5 done")
