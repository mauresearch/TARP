from pathlib import Path
import os
import pandas as pd
import numpy as np
os.chdir(Path(__file__).resolve().parent)
s=pd.read_csv('results/summary.csv')
r=pd.read_csv('results/runs.csv')
assert len(r)==240 and r.requests.eq(1350).all()
assert r.groupby(['protocol','scheduler','load']).seed.nunique().eq(5).all()
assert (r.goodput<=r.success_rate).all()
cols=['success_rate','goodput','p95_latency','cost_per_1k_req','energy_per_req_J']
e=pd.read_csv('data/E2_main_comparison.csv')
a=s[s.protocol=='original'].merge(e,on=['load','scheduler'],suffixes=('','_old'))
assert len(a)==9
print('Max E2 differences:',{k:abs(a[k]-a[k+'_old']).max() for k in cols})
for prot in s.protocol.unique():
 print(prot)
 print(s[s.protocol==prot][['load','scheduler']+cols].round(4).to_string(index=False))
rows=[]
for (prot,l),d in r.groupby(['protocol','load']):
 for name in ['TARP','TARP-FSD']:
  ref=d[d.scheduler==name].set_index('seed')
  for rival,g in d.groupby('scheduler'):
   if rival==name:continue
   delta=ref[cols]-g.set_index('seed')[cols]
   for k in cols:
    h=2.776445*delta[k].sem()
    rows.append([prot,l,name,rival,k,delta[k].mean(),delta[k].mean()-h,delta[k].mean()+h])
pd.DataFrame(rows,columns=['protocol','load','method','comparator','metric','difference','low95','high95']).to_csv('results/contrasts.csv',index=False)
