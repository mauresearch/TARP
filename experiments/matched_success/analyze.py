from audit import e,pd,np,cost
from scipy.stats import t as student
d=pd.read_csv('results/runs.csv')
assert len(d)==240 and d.requests.eq(1350).all()
keys=['load','beta','mode']
assert d.groupby(keys).seed.nunique().eq(10).all()
cols=['success_rate','goodput',cost,'p95_latency','energy_per_req_J']
g=d.groupby(keys)[cols]
g.mean().join((g.sem()*student.ppf(.975,9)).add_suffix('_half95')).to_csv('results/summary.csv')
for (l,b,m),a in d.query("seed<=5 and mode!='shared'").groupby(keys):
    q=e[(e.load==l)&(e.param=='beta='+str(b))&(e.scheduler==('TARP' if m=='full' else 'TARP-myopic'))]
    np.testing.assert_allclose(a[cols].mean().values,q[cols].iloc[0].values,atol=1e-9,rtol=0)
rows=[]
for (l,b),a in d.groupby(keys[:2]):
    x=a.set_index(['mode','seed'])[cols].sort_index()
    for m in ['shared','myopic']:
        delta=x.loc['full']-x.loc[m]
        for c in cols:
            y=delta[c].mean()
            h=student.ppf(.975,9)*delta[c].sem()
            rows.append([l,b,m,c,x.loc['full'][c].mean(),x.loc[m][c].mean(),y,y-h,y+h,100*(1-x.loc['full'][c].mean()/x.loc[m][c].mean())])
r=pd.DataFrame(rows,columns='load beta control metric full_mean other_mean difference lo95 hi95 reduction_pct'.split())
r.to_csv('results/paired.csv',index=False)
print(r[(r.control=='shared')&r.metric.isin([cost,'goodput','success_rate'])].round(5).to_string(index=False))
