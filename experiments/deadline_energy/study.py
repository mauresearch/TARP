import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
import numpy as np
from predictor import Predictor,split_questions
from world_model import WorldModel
from sim import Simulator,SimConfig
from schedulers import TARP,StaticRouter,Cascade,AllCloud
from rivals import LoadStatic
os.chdir(Path(__file__).resolve().parent)
tiers=['edge','fog','cloud']
deadlines=[2,4,6,8,12]
def setup():
    global w,p,qs
    w=WorldModel('data/steps.csv')
    tr,te=split_questions(w.data)
    p=Predictor().fit(w.data[w.data.qid.isin(tr)])
    qs={t:[q for q in sorted(te) if w.qtask[q]==t] for t in ('hotpot','gsm8k')}
class Meter(Simulator):
    def _on_served(self,payload):
        r,node,_,_,_=payload
        # At service completion no later step of this request has begun.
        a=self.by_tier[r.rid]
        a[tiers.index(node.tier.name)]+=r.energy-a.sum()
        super()._on_served(payload)
def trial(job):
    name,rate,seed,D=job
    sched={'TARP':lambda:TARP(p,beta=.65),'Load-Static':lambda:LoadStatic(p),
           'Static-Router':lambda:StaticRouter(p),'Cascade':Cascade,'All-Cloud':AllCloud}[name]()
    sim=Meter(w,sched,qs,SimConfig(arrival_rate=rate,seed=seed,deadline=D or 12))
    sim.by_tier=np.zeros((1500,3))
    ref=sim.run()
    rs=sorted(sim.done,key=lambda r:r.rid)[150:]
    E=sim.by_tier[150:]
    np.testing.assert_allclose(E.sum(axis=1),[r.energy for r in rs])
    assert E.min()>=-1e-9
    y=np.array([r.state['success'] for r in rs])
    L=np.array([r.finish_time-r.arrival for r in rs])
    C=np.array([r.cost*1000 for r in rs])
    T=np.array([r.state['task'] for r in rs])
    out=[]
    for limit in ([D] if D else deadlines):
        for task in ['all','gsm8k','hotpot']:
            j=T==task if task!='all' else np.ones(len(T),bool)
            e=E[j].mean(axis=0)
            out.append(dict(scheduler=name,rate=rate,deadline=limit,task=task,seed=seed,
                n=j.sum(),success=y[j].mean(),goodput=(y[j]&(L[j]<=limit)).mean(),
                miss=(L[j]>limit).mean(),p95=np.percentile(L[j],95),cost=C[j].mean(),
                energy=e.sum(),**dict(zip(tiers,e))))
    return out
if __name__=='__main__':
    jobs=[(m,l,i,d) for l in [1.,2.5,4.] for i in range(1,6)
          for m in ['TARP','Load-Static','Static-Router','Cascade','All-Cloud']
          for d in (deadlines if m in ['TARP','Load-Static'] else [None])]
    with Pool(7,initializer=setup) as workers:
        rows=workers.map(trial,jobs,chunksize=1)
    r=pd.DataFrame(sum(rows,[]))
    r.to_csv('results/runs.csv',index=False)
    keys=['scheduler','rate','deadline','task']
    assert len(r)==1125 and r.groupby(keys).seed.nunique().eq(5).all()
    g=r.groupby(keys)[list(r.columns[5:])]
    s=g.mean().join((g.sem()*2.776445).add_suffix('_half95')).reset_index()
    s.to_csv('results/summary.csv',index=False)
    orig=pd.read_csv('data/E2_main_comparison.csv')
    a=s.query("deadline==12 and task=='all'").merge(orig,left_on=['scheduler','rate'],right_on=['scheduler','load'],suffixes=('','_e2'))
    assert len(a)==12
    for k,b in zip(['success','goodput','p95','cost','energy'],['success_rate','goodput_e2','p95_latency','cost_per_1k_req','energy_per_req_J']):
        np.testing.assert_allclose(a[k],a[b],atol=1e-9,rtol=0)
    print('E2 verified',len(jobs))
