from experiment import pd,modes
import numpy as np
r=pd.read_csv('results/extra_runs.csv')
assert len(r)==140 and r.requests.eq(1350).all() and not r.duplicated(['load','mode','seed']).any()
cols=['success_rate','goodput','p95_latency','cost_per_1k_req','energy_per_req_J','share_cloud','queue_time','mean_steps']
g=r.groupby(['load','mode'])[cols]
s=g.mean()
s.join((g.sem()*2.093024).add_suffix('_half95')).to_csv('results/extra_summary.csv')
print(r.horizon.iloc[0],s.round(4).to_string())
out=[]
for l,a in r.groupby('load'):
 for b in modes[1:]+['interaction']:
    z=a.set_index(['mode','seed'])[cols]
    diff=z.loc['full']-z.loc[b] if b!='interaction' else z.loc['full']-z.loc['queue']-z.loc['nonqueue']+z.loc['myopic']
    for c in cols:
        y=diff[c].mean()
        h=diff[c].sem()*2.093024
        out.append([l,b,c,y,y-h,y+h])
pd.DataFrame(out,columns=['load','control','metric','estimate','low95','high95']).to_csv('results/extra_contrasts.csv',index=False)
