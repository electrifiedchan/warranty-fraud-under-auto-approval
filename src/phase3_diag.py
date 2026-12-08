import pandas as pd, numpy as np
pd.set_option('display.max_columns',50); pd.set_option('display.width',220); pd.set_option('display.max_rows',400)
D='./data/'
train=pd.read_csv(D+'train.csv', parse_dates=['submitted_at']); test=pd.read_csv(D+'test_unlabelled.csv', parse_dates=['submitted_at'])
partners=pd.read_csv(D+'partners.csv', parse_dates=['onboarded_date']); products=pd.read_csv(D+'products.csv')
train=train.sort_values('submitted_at').drop_duplicates('claim_id',keep='first')
train=train.merge(partners,on='partner_id').merge(products,on='sku')
test=test.merge(partners,on='partner_id').merge(products,on='sku')
FA=pd.read_parquet(D+'features_foldA.parquet'); FJ=pd.read_parquet(D+'features_foldJ.parquet'); FT=pd.read_parquet(D+'features_foldTest.parquet')
def auc(y,s):
    y=np.asarray(y); s=np.asarray(s); m=~np.isnan(s)
    y=y[m]; s=s[m]; r=pd.Series(s).rank(method='average').values; n1=(y==1).sum(); n0=(y==0).sum()
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0) if n1 and n0 else np.nan

print("=== 4.1 Persistence: May fraud partners in June ===")
may=train[(train.submitted_at>='2026-05-01')&(train.submitted_at<'2026-06-01')]
may_fraud_partners=set(may[may.is_fraud==1].partner_id)
print("May fraud partners:", len(may_fraud_partners), sorted(may_fraud_partners))
print("May frauds:", int(may.is_fraud.sum()), "May claims from those partners:", len(may[may.partner_id.isin(may_fraud_partners)]))
jun=train[(train.submitted_at>='2026-06-01')&(train.submitted_at<'2026-07-01')]
for name, g in [('May-fraud partners, June', jun[jun.partner_id.isin(may_fraud_partners)]), ('All other partners, June', jun[~jun.partner_id.isin(may_fraud_partners)])]:
    lab=g.dropna(subset=['is_fraud'])
    print(name, "claims:", len(g), "labelled:", len(lab), "frauds:", int(lab.is_fraud.sum()), "rate:", round(lab.is_fraud.mean(),4) if len(lab) else None)
    print("  under2000 claims:", len(g[g.claim_amount_inr<2000]), "frauds under2000:", int(lab[lab.claim_amount_inr<2000].is_fraud.sum()))
print("\nPer May-fraud partner, June:")
print(jun[jun.partner_id.isin(may_fraud_partners)].groupby('partner_id').agg(n=('is_fraud','size'), fraud=('is_fraud','sum')).to_string())
print("\nMay-Jun fraud partners (10): June claims/frauds:")
mj=train[(train.submitted_at>='2026-05-01')]
mjfp=set(mj[mj.is_fraud==1].partner_id)
print("distinct:", len(mjfp))
print(jun[jun.partner_id.isin(mjfp)].groupby('partner_id').agg(n=('is_fraud','size'), fraud=('is_fraud','sum')).to_string())

print("\n=== 4.2 Test exposure: May-Jun fraud partners in test ===")
test2=test.copy(); test2['month']=test2.submitted_at.dt.to_period('M').astype(str)
for pid in sorted(mjfp):
    g=test2[test2.partner_id==pid]
    print(pid, "city", g.city.iloc[0] if len(g) else "?", "onboarded", str(g.onboarded_date.iloc[0].date()) if len(g) else "?",
          "test total:", len(g),
          "Jul:", len(g[g.month=='2026-07']), "Aug:", len(g[g.month=='2026-08']), "Sep:", len(g[g.month=='2026-09']),
          "under2000 share:", round((g.claim_amount_inr<2000).mean(),3) if len(g) else None)
print("Total test claims from May-Jun fraud partners:", len(test2[test2.partner_id.isin(mjfp)]), "of", len(test2))

print("\n=== 4.3 Threshold bunching: amounts 1500-2500, 100 bins ===")
alld=pd.concat([train.assign(src='train'), test.assign(src='test')], ignore_index=True)
alld=alld[(alld.claim_amount_inr>=1500)&(alld.claim_amount_inr<2500)].copy()
alld['bin']=pd.cut(alld.claim_amount_inr, bins=list(range(1500,2600,100)), right=False)
alld['period']=np.where(alld.submitted_at<'2026-05-01','pre-May', np.where(alld.submitted_at<'2026-07-01','May-Jun','test'))
for per in ['pre-May','May-Jun','test']:
    g=alld[alld.period==per]
    print(f"\n{per} n in 1500-2500:", len(g))
    t=g.groupby('bin', observed=True).agg(n=('claim_id','size'))
    if per!='test':
        lab=g.dropna(subset=['is_fraud']); t2=lab.groupby('bin', observed=True).is_fraud.agg(['count','sum','mean']); t['labelled_n']=t2['count']; t['fraud']=t2['sum']; t['fraud_rate']=t2['mean'].round(4)
    print(t.to_string())
print("\nShare of all claims in 1500-1999 vs 2000-2499:")
for per, g in alld.groupby('period'):
    pass
for name, df in [('train pre-May', train[train.submitted_at<'2026-05-01']), ('train May-Jun', train[train.submitted_at>='2026-05-01']), ('test', test)]:
    print(name, "n:", len(df), "1500-1999:", len(df[(df.claim_amount_inr>=1500)&(df.claim_amount_inr<2000)]), f"{(df.claim_amount_inr>=1500).mean() and ((df.claim_amount_inr>=1500)&(df.claim_amount_inr<2000)).mean():.3f}",
          "2000-2499:", len(df[(df.claim_amount_inr>=2000)&(df.claim_amount_inr<2500)]), f"{((df.claim_amount_inr>=2000)&(df.claim_amount_inr<2500)).mean():.3f}",
          "1900-1999:", len(df[(df.claim_amount_inr>=1900)&(df.claim_amount_inr<2000)]), "2000-2099:", len(df[(df.claim_amount_inr>=2000)&(df.claim_amount_inr<2100)]))

print("\n=== 4.4 Univariate table ===")
num_cols=['log_amount','ratio','days_since_purchase','days_frac','prior_claims_capped','photo','hour','weekday','auto_approved','near_threshold','city_shrunk_rate','log_tenure_days','tenure_days','count_7d','count_30d','count_90d','small_30d_count','small_30d_share','near_threshold_share_30d','growth_ratio_30d','photo_rate_90d','mean_prior_claims_90d','share_days_lt90_90d','claims_per_day_onboarding','city_median_ratio_30d','partner_labelled_count','partner_fraud_count','partner_shrunk_rate','partner_fraud_60d','has_history']
def uni(df, name):
    val=df[df.is_fraud.notna()].copy()
    print(f"\n--- {name}: n={len(val)} fraud={int(val.is_fraud.sum())} rate={val.is_fraud.mean():.4f} ---")
    rows=[]
    for c in num_cols:
        a=auc(val.is_fraud, val[c])
        # top decile by feature value
        s=val.sort_values(c, ascending=False); top=s.head(max(1,int(len(s)*0.1))); bot=s.tail(int(len(s)*0.5))
        rows.append((c, round(a,3), round(top.is_fraud.mean(),4), round(bot.is_fraud.mean(),4), int(top.is_fraud.sum()), len(top)))
    r=pd.DataFrame(rows, columns=['feature','AUC','top_decile_fraud_rate','bottom50_fraud_rate','fraud_in_top_decile','top_n']).sort_values('AUC', key=lambda x: abs(x-0.5), ascending=False)
    print(r.to_string(index=False))
    return r
valA=FA[(FA.submitted_at>='2026-05-01')&(FA.submitted_at<'2026-07-01')]
valJ=FJ[(FJ.submitted_at>='2026-06-01')&(FJ.submitted_at<'2026-07-01')]
rA=uni(valA, "Fold A validation May-Jun")
rJ=uni(valJ, "Fold J validation Jun")
print("\nCategorical fraud rates (Fold A validation):")
for c in ['description','family','partner_type']:
    print(c, "\n", valA.groupby(c).is_fraud.agg(['count','sum','mean']).round(4).to_string())
print("\nCategorical fraud rates (Fold J validation):")
for c in ['description','family','partner_type']:
    print(c, "\n", valJ.groupby(c).is_fraud.agg(['count','sum','mean']).round(4).to_string())
print("\nFeatures with AUC>0.90 in Fold J:", rJ[rJ.AUC>0.90].feature.tolist(), " AUC<0.10 (inverted >0.90):", rJ[rJ.AUC<0.10].feature.tolist())

print("\n=== 4.5 Redundancy |corr|>0.95 ===")
for name, df in [('Fold A (all train)', FA), ('Fold J (all train)', FJ), ('Test', FT)]:
    corr=df[num_cols].corr().abs()
    pairs=[]
    for i in range(len(num_cols)):
        for j in range(i+1, len(num_cols)):
            if corr.iloc[i,j]>0.95: pairs.append((num_cols[i], num_cols[j], round(float(corr.iloc[i,j]),4)))
    print(name, "pairs >0.95:", pairs)
    # also >0.90 for context
    pairs90=[]
    for i in range(len(num_cols)):
        for j in range(i+1, len(num_cols)):
            if corr.iloc[i,j]>0.90: pairs90.append((num_cols[i], num_cols[j], round(float(corr.iloc[i,j]),3)))
    print(name, "pairs >0.90:", pairs90)

print("\n=== 4.6 Clean new partners ===")
# new partners: onboarded >2025-06-30, with labelled train claims, zero fraud
lab=train.dropna(subset=['is_fraud'])
per=lab.groupby('partner_id').is_fraud.agg(['count','sum'])
newp=partners[partners.onboarded_date>'2025-06-30'].partner_id
clean=[p for p in newp if p in per.index and per.loc[p,'sum']==0]
print("new partners (onboarded >2025-06-30) with labelled claims:", len([p for p in newp if p in per.index]), "zero fraud:", len(clean), "with fraud:", len([p for p in newp if p in per.index and per.loc[p,'sum']>0]))
test_counts=test.groupby('partner_id').size()
for pid in sorted(clean):
    row=partners[partners.partner_id==pid].iloc[0]
    print(pid, row.city, str(row.onboarded_date.date()), row.partner_type, "labelled train claims:", int(per.loc[pid,'count']), "test claims:", int(test_counts.get(pid,0)))
print("\nTotal test claims from clean new partners:", int(sum(test_counts.get(p,0) for p in clean)))
print("Clean new partners with 0 test claims:", sum(1 for p in clean if test_counts.get(p,0)==0))
