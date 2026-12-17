import pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parent/'results'
d=pd.read_csv(base/'runs.csv')
a=d.query("task=='all'").set_index(['scheduler','rate','deadline','seed']).sort_index()
res=[]
for l in [1.,2.5,4.]:
 for t in [2,4,6,8,12]:
    for control in ['Load-Static','Static-Router','Cascade','All-Cloud','TARP-12']:
        ref=a.loc[control,l,t] if control!='TARP-12' else a.loc['TARP',l,12]
        for k in ['success','goodput','energy','cost','p95']:
            diff=a.loc['TARP',l,t][k]-ref[k]
            h=2.776445*diff.sem()
            res.append([l,t,control,k,diff.mean(),diff.mean()-h,diff.mean()+h])
pd.DataFrame(res,columns=['rate','deadline','control','metric','difference','low95','high95']).to_csv(base/'paired.csv',index=False)
