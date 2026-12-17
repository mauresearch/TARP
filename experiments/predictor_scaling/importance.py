import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[v]='1'
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score
from world_model import load_steps
from predictor import rows_from_df,FEATURE_NAMES
groups={'full':[],'task':[0,22,26,30],'step':[1,2,20,24,28],
'model':[3,4,5,*range(20,32)],'previous_model':list(range(6,10)),
'previous_action':list(range(10,15)),'observation':[15],'confidence':[16,21,25,29],
'invalid_count':[17],'tool_failures':[18],'context':[19,23,27,31]}
assert set(sum(groups.values(),[]))==set(range(32))
d=load_steps('data/steps.csv')
fold=d.qid.map(pd.read_csv('data/splits.csv').set_index('qid').fold)
assert fold.notna().all()
X=rows_from_df(d)
y=d.episode_success.values
r=d.remaining_steps.values
rows=[]
for f in range(1,6):
    test=fold.values==f
    train=~test
    z=(X-X[train].mean(0))/(X[train].std(0)+1e-9)
    for name,indices in groups.items():
        a=np.delete(z,indices,axis=1)
        p=LogisticRegression(C=1,max_iter=3000).fit(a[train],y[train]).predict_proba(a[test])[:,1]
        h=Ridge(alpha=1).fit(a[train],r[train]).predict(a[test]).clip(1)
        rows.append(pd.DataFrame(dict(row=np.flatnonzero(test),fold=f,group=name,p=p,h=h)))
raw=pd.concat(rows)
raw.to_csv('results/predictions.csv.gz',index=False)
def score(g):
    i=g.row.to_numpy()
    return np.array([roc_auc_score(y[i],g.p),np.mean((y[i]-g.p)**2),np.mean(abs(r[i]-g.h))])
out=[]
for f in range(6):
    a=raw if f==0 else raw[raw.fold==f]
    b=score(a[a.group=='full'])
    for name,g in a.groupby('group'):
        s=score(g)
        out.append([f,name,*s,*((s-b)*[-1,1,1])])
res=pd.DataFrame(out,columns='fold group auc brier mae auc_drop brier_increase mae_increase'.split())
res.to_csv('results/importance.csv',index=False)
print(res.head(11).round(5).to_string(index=False))
