"""Phase 3 feature pipeline — time-safe, one pipeline, three cutoffs.
Group C (label-free) code never references is_fraud — see grep test.
Label features:
- fit rows (submitted_at <= label_cutoff): labels from claims submitted at
  least 30 days before the current claim AND on/before label_cutoff.
- valid/test rows (submitted_at > label_cutoff): labels frozen at label_cutoff.
Blank labels are excluded from numerator and denominator everywhere.
"""
import pandas as pd, numpy as np, re, bisect
from collections import defaultdict

GLOBAL_PRIOR = 141/11146  # 0.01265, deduped labelled fraud rate
SHRINK_M = 20
# The 4 planted rows are the only claims whose description is longer
# than 40 characters (standard phrases are at most 24). Excluded
# everywhere; their text is never printed.

def norm_serial(s):
    if pd.isna(s): return np.nan
    s=str(s).upper().strip(); s=re.sub(r'[\s\-/]','',s); s=s.replace('O','0').replace('I','1').replace('L','1'); return s

def load_all():
    D='./data/'
    train=pd.read_csv(D+'train.csv', parse_dates=['submitted_at'])
    test=pd.read_csv(D+'test_unlabelled.csv', parse_dates=['submitted_at'])
    partners=pd.read_csv(D+'partners.csv', parse_dates=['onboarded_date'])
    products=pd.read_csv(D+'products.csv')
    train=train.sort_values('submitted_at').drop_duplicates('claim_id', keep='first')
    allc=pd.concat([train.assign(_is_test=0), test.assign(_is_test=1)], ignore_index=True)
    allc=allc[~(allc.claim_description.str.len() > 40)].copy()
    allc=allc.merge(partners, on='partner_id', how='left').merge(products, on='sku', how='left')
    allc=allc.sort_values('submitted_at').reset_index(drop=True)
    return allc

def _city_median_map(allc):
    """Month-start city median of partner 30d claim counts. Uses only claims
    strictly before each month start (label-free, past claims only)."""
    months=sorted(allc.submitted_at.dt.to_period('M').unique())
    out={}
    for per in months:
        ms=pd.Timestamp(per.start_time)
        window=allc[(allc.submitted_at>=ms-pd.Timedelta(days=30))&(allc.submitted_at<ms)]
        cnt=window.groupby(['city','partner_id']).size().reset_index(name='c30')
        med=cnt.groupby('city').c30.median()
        out[str(per)]=med.to_dict()
    return out

def _lab_index(df, key_col):
    lab=df[df.is_fraud.notna()].sort_values('submitted_at')
    out={}
    for key, g in lab.groupby(key_col):
        times=g.submitted_at.values.astype('datetime64[ns]').astype(np.int64).tolist()
        fraud=g.is_fraud.values.astype(int)
        prefix=[0]
        for f in fraud: prefix.append(prefix[-1]+int(f))
        out[key]=(times, prefix)
    return out

def _stats_upto(index, key, ref_ns):
    """(n, k, fraud_in_last_60d) for labelled claims with time <= ref_ns."""
    entry=index.get(key)
    if entry is None: return (0, 0, 0)
    times, prefix=entry
    i=bisect.bisect_right(times, ref_ns)
    k=prefix[i]
    lo=bisect.bisect_right(times, ref_ns-60*24*3600*10**9)
    f60=prefix[i]-prefix[lo]
    return (i, k, f60)

def build_features(all_claims, label_cutoff):
    # label_cutoff is an inclusive date (e.g. 2026-04-30); internally use
    # the exclusive bound < 2026-05-01 so claims on the cutoff day itself count.
    cutoff=pd.Timestamp(label_cutoff)
    if cutoff.hour==0 and cutoff.minute==0 and cutoff.second==0:
        cutoff=cutoff+pd.Timedelta(days=1)
    cutoff_ns=cutoff.value
    df=all_claims.copy()
    # --- Group D: label-history index (sorted labelled claims per partner/city) ---
    partner_lab=_lab_index(df, 'partner_id')
    city_lab=_lab_index(df, 'city')
    city_med=_city_median_map(df)
    # --- Group C: label-free partner behaviour, past claims only ---
    # history: partner_id -> list of past claim dicts (submitted < current timestamp)
    hist=defaultdict(list)
    rows=[]
    # process in timestamp batches so same-timestamp claims never see each other
    df=df.sort_values('submitted_at')
    for ts, group in df.groupby('submitted_at', sort=True):
        ts_ns=ts.value
        # reference time for label history: fit rows use ts-30d, valid/test use cutoff
        if ts_ns < cutoff_ns:
            ref_ns=ts_ns-30*24*3600*10**9
        else:
            ref_ns=cutoff_ns-1  # labels with submitted_at < cutoff (i.e. <= cutoff date)
        for _,r in group.iterrows():
            pid=r.partner_id; past=hist[pid]
            # windows, strictly before ts
            w7=[p for p in past if ts-pd.Timedelta(days=7)<=p['t']<ts]
            w30=[p for p in past if ts-pd.Timedelta(days=30)<=p['t']<ts]
            w90=[p for p in past if ts-pd.Timedelta(days=90)<=p['t']<ts]
            w31_120=[p for p in past if ts-pd.Timedelta(days=120)<=p['t']<ts-pd.Timedelta(days=30)]
            c7=len(w7); c30=len(w30); c90=len(w90)
            small30=sum(1 for p in w30 if p['amt']<2000)
            near30=sum(1 for p in w30 if 1500<=p['amt']<2000)
            small_share=small30/c30 if c30 else 0.0
            near_share=near30/c30 if c30 else 0.0
            prior90=len(w31_120)
            growth=c30/((prior90/3)+1)
            photo90=np.mean([p['photo'] for p in w90]) if w90 else 0.0
            mean_prior90=np.mean([p['prior'] for p in w90]) if w90 else 0.0
            share_lt90=np.mean([1 if p['days']<90 else 0 for p in w90]) if w90 else 0.0
            tenure_days=max((ts-r.onboarded_date).days,1)
            cpd=len(past)/tenure_days if tenure_days else 0.0
            med=city_med.get(str(ts.to_period('M')),{}).get(r.city, np.nan)
            med_val=0.0 if (med is None or pd.isna(med)) else float(med)
            city_ratio=c30/(med_val+1)
            # --- Group A: claim level ---
            amt=float(r.claim_amount_inr); ratio=amt/float(r.list_price_inr)
            # --- Group B: partner static ---
            # label stats at the reference time (fit: ts-30d; valid/test: cutoff)
            pn, pk, pf60=_stats_upto(partner_lab, pid, ref_ns)
            cn, ck, _=_stats_upto(city_lab, r.city, ref_ns)
            ps_rate=(pk+SHRINK_M*GLOBAL_PRIOR)/(pn+SHRINK_M)
            cs_rate=(ck+SHRINK_M*GLOBAL_PRIOR)/(cn+SHRINK_M)
            rows.append({
                'claim_id': r.claim_id, 'submitted_at': ts, 'partner_id': pid, 'city': r.city,
                'is_fraud': r.is_fraud if '_is_test' in r and r._is_test==0 else (r.is_fraud if pd.notna(r.is_fraud) else np.nan),
                'log_amount': np.log(amt), 'ratio': ratio,
                'days_since_purchase': int(r.days_since_purchase),
                'days_frac': float(r.days_since_purchase)/(float(r.warranty_months)*30),
                'prior_claims_capped': min(int(r.customer_prior_claims),2),
                'photo': 1 if r.photo_attached=='Y' else 0,
                'description': r.claim_description, 'family': r.family,
                'hour': int(ts.hour), 'weekday': int(ts.weekday()),
                'auto_approved': 1 if (amt<2000 and ts>=pd.Timestamp('2026-05-01')) else 0,
                'near_threshold': 1 if (1500<=amt<2000) else 0,
                'partner_type': r.partner_type, 'city_shrunk_rate': float(cs_rate),
                'log_tenure_days': float(np.log1p(tenure_days)),
                'tenure_days': int(tenure_days),
                # Group C
                'count_7d': c7, 'count_30d': c30, 'count_90d': c90,
                'small_30d_count': small30, 'small_30d_share': float(small_share),
                'near_threshold_share_30d': float(near_share),
                'growth_ratio_30d': float(growth),
                'photo_rate_90d': float(photo90), 'mean_prior_claims_90d': float(mean_prior90),
                'share_days_lt90_90d': float(share_lt90),
                'claims_per_day_onboarding': float(cpd),
                'city_median_ratio_30d': float(city_ratio),
                # Group D
                'partner_labelled_count': int(pn), 'partner_fraud_count': int(pk),
                'partner_shrunk_rate': float(ps_rate), 'partner_fraud_60d': int(pf60),
                'has_history': int(1 if pn>0 else 0),
            })
        # add this timestamp batch to history after processing it
        for _,r in group.iterrows():
            hist[r.partner_id].append({'t':ts,'amt':float(r.claim_amount_inr),'photo':1 if r.photo_attached=='Y' else 0,'prior':int(r.customer_prior_claims),'days':int(r.days_since_purchase)})
    out=pd.DataFrame(rows)
    return out

if __name__=='__main__':
    allc=load_all()
    print("all_claims deduped+test, anomalous dropped:", len(allc), "train rows:", (allc._is_test==0).sum(), "test rows:", (allc._is_test==1).sum())
    for name, cutoff in [('A','2026-04-30'),('J','2026-05-31'),('Test','2026-06-30')]:
        f=build_features(allc, cutoff)
        f['fold']=name
        if name=='A':
            sub=f[f.submitted_at<'2026-07-01']  # train only, fit+val
        elif name=='J':
            sub=f[f.submitted_at<'2026-07-01']
        else:
            sub=f[f.submitted_at>='2026-07-01']  # test only
        sub.to_parquet(f'./data/features_fold{name}.parquet', index=False)
        print(name, "cutoff", cutoff, "rows saved:", len(sub), "cols:", len(sub.columns))
        _cut=pd.Timestamp(cutoff)+pd.Timedelta(days=1)
        _fit=sub[(sub.submitted_at<_cut)&(sub.is_fraud.notna())]
        print("  fit labelled:", len(_fit), "fraud fit:", int(_fit.is_fraud.sum()))
