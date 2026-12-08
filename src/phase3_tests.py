import pandas as pd, numpy as np, sys
sys.path.insert(0, '.')
from build_features import build_features, load_all
D='./data/'
allc=load_all()
feat_cols=[c for c in pd.read_parquet(D+'features_foldTest.parquet').columns if c not in ('claim_id','submitted_at','partner_id','city','is_fraud','fold','description','family','partner_type')]
print("feat_cols:", len(feat_cols), feat_cols)

# --- Truncation test (test fold, cutoff 2026-06-30) ---
full=pd.read_parquet(D+'features_foldTest.parquet')
full=full.set_index('claim_id')
print("\n=== Truncation test ===")
for d in ['2026-07-15','2026-08-01','2026-08-15','2026-09-01','2026-09-15']:
    trunc=allc[allc.submitted_at < pd.Timestamp(d)].copy()
    f=build_features(trunc, '2026-06-30')
    f=f[f.submitted_at < pd.Timestamp(d)].set_index('claim_id')
    # compare to full rows with submitted_at < d
    ref=full[full.submitted_at < pd.Timestamp(d)]
    common=ref.index.intersection(f.index)
    print(d, "truncated rows:", len(trunc), "compare rows:", len(common), end=' ')
    ok=True; diffs=[]
    for c in feat_cols:
        a=ref.loc[common, c].values; b=f.loc[common, c].values
        if not np.allclose(a, b, equal_nan=True, rtol=0, atol=0):
            ok=False; diffs.append(c)
    print("PASS" if ok and len(common)==len(ref) else f"FAIL diffs={diffs} n_ref={len(ref)} n_common={len(common)}")

# --- Label-shuffle test ---
print("\n=== Label-shuffle test ===")
rng=np.random.RandomState(7)
for fold, cutoff in [('A','2026-04-30'),('J','2026-05-31'),('Test','2026-06-30')]:
    ref=pd.read_parquet(D+f'features_fold{fold}.parquet').set_index('claim_id')
    shuffled=allc.copy()
    mask=shuffled.submitted_at > pd.Timestamp(cutoff)+pd.Timedelta(days=1)
    # shuffle is_fraud among rows after cutoff (train rows only have labels; test rows are NaN)
    vals=shuffled.loc[mask, 'is_fraud'].values
    rng.shuffle(vals)
    shuffled.loc[mask, 'is_fraud']=vals
    f=build_features(shuffled, cutoff)
    # restrict to same rows as ref
    f=f.set_index('claim_id')
    common=ref.index.intersection(f.index)
    ok=True; diffs=[]
    for c in feat_cols:
        a=ref.loc[common, c].values; b=f.loc[common, c].values
        if not np.allclose(a, b, equal_nan=True, rtol=0, atol=0):
            ok=False; diffs.append(c)
    print(fold, "cutoff", cutoff, "compare rows:", len(common), "PASS" if ok else f"FAIL diffs={diffs}")

# --- Grep test ---
print("\n=== Grep test ===")
src=open('src/build_features.py').read()
start=src.find('# --- Group C:')
end=src.find('# --- Group A:', start)
block=src[start:end] if start!=-1 and end!=-1 else ''
print("Group C block chars:", len(block), "contains is_fraud:", 'is_fraud' in block)
print("PASS" if ('is_fraud' not in block and len(block)>0) else "FAIL")
print("is_fraud occurrences in whole file (line numbers):")
for i,line in enumerate(src.splitlines(),1):
    if 'is_fraud' in line: print(i, line.strip()[:120])
