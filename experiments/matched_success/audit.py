import pandas as pd
import numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
e=pd.read_csv('data/E4_frontiers.csv')
cost='cost_per_1k_req'
rows=[]
for l,g in e.groupby('load'):
 t=g[g.scheduler=='TARP'].sort_values('success_rate')
 x=t.success_rate.values
 assert np.all(np.diff(x)>0)
 for r in g[g.scheduler.isin(['Static-Router','Cascade'])].itertuples():
    y=r.success_rate
    inside=x[0]<=y<=x[-1]
    j=min(max(1,np.searchsorted(x,y)),len(x)-1)
    c=np.interp(y,x,t[cost]) if inside else np.nan
    rows.append([l,r.scheduler,r.param,y,r.goodput,r.cost_per_1k_req,inside,x[j-1] if inside else None,x[j] if inside else None,c,100*(1-c/r.cost_per_1k_req)])
a=pd.DataFrame(rows,columns='load baseline param success goodput baseline_cost matched lower upper interpolated_cost saving_pct'.split())
a.to_csv('results/matches.csv',index=False)
print(a[a.matched].round(4).to_string(index=False))
