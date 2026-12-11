"""Progress-report extra analyses: already-high vs below-threshold subsets and grouped permutation importance (B RF, 3 days).
Run from repo root after `run --name main`. Writes results/extra/."""
import os; os.makedirs("results/extra", exist_ok=True)
import numpy as np, pandas as pd, json
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from conjunctions.models import make_model
from conjunctions.features import feature_columns
P=pd.read_csv('results/runs/main/predictions.csv'); out={}
rows=[]
for k in (2,3,4):
    d=P[P.cutoff==k]
    for name,mask in [('already_high',d.latest_risk>=-6),('below_threshold',d.latest_risk<-6)]:
        s=d[mask]
        for m in ['latest_risk','A_logistic','B_random_forest','D_random_forest','D_hgb']:
            rows.append(dict(cutoff=k,subset=name,n=len(s),pos=int(s.label.sum()),model=m,ap=ap(s.label,s[m]),auc=auc(s.label,s[m])))
sub=pd.DataFrame(rows); sub.to_csv('results/extra/subset_metrics.csv',index=False); print(sub.round(3).to_string())
# grouped permutation importance, B RF, k=3, out-of-fold
d=pd.read_csv('data/processed/matched_k3.csv')
B=feature_columns('B')
def fam(c):
    f=c.replace('latest__','')
    if f in ('risk','max_risk_estimate','max_risk_scaling'): return 'risk estimate'
    if f=='time_to_tca': return 'time to TCA'
    if f in ('miss_distance','relative_speed','mahalanobis_distance','geocentric_latitude','azimuth','elevation') or f.startswith('relative_'): return 'encounter geometry'
    if 'sigma' in f or 'covariance' in f or any(f[2:].startswith(p) for p in ('cr_','cn_','ct_','crdot','ctdot','cndot')): return 'position/velocity uncertainty'
    if any(x in f for x in ('lastob','od_span','obs_','residuals','weighted_rms','sedr')): return 'orbit-determination quality'
    return 'object and orbit properties'
groups={}
for c in B: groups.setdefault(fam(c),[]).append(c)
print({g:len(v) for g,v in groups.items()})
rng=np.random.default_rng(0); imp=[]
for fold in range(5):
    tr,te=d[d.fold!=fold],d[d.fold==fold]
    m=make_model('random_forest','B').fit(tr,tr.label)
    base=ap(te.label,m.predict_proba(te)[:,1])
    for g,cols in groups.items():
        for r in range(5):
            x=te.copy(); idx=rng.permutation(len(x))
            for c in cols: x[c]=x[c].to_numpy()[idx]
            imp.append(dict(fold=fold,group=g,drop=base-ap(te.label,m.predict_proba(x)[:,1])))
I=pd.DataFrame(imp).groupby('group').drop.agg(['mean','std']).sort_values('mean',ascending=False)
I.to_csv('results/extra/permutation_importance_B_rf_k3.csv'); print(I.round(3)); print(json.dumps({g:len(v) for g,v in groups.items()}))
