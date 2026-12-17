import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[v]='1'
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
from time import perf_counter_ns
import platform
import numpy as np
import pandas as pd
import sim
from schedulers import TARP
from expanded_scheduler import TARP as Wide
from world_model import MODELS,SIZE,PREV_ACTIONS,load_steps
from predictor import Predictor,split_questions
from types import SimpleNamespace

class Expanded(Predictor):
    def predict_state(self,st,fut=None):
        hot=float(st['task']=='hotpot')
        t=st['t']
        lp=st['prev_mean_logprob']
        ctx=st['ctx_tokens_est']/1000
        a=[]
        for m in self.catalog:
            mv=[float(m==j) for j in self.catalog]
            x=[hot,float(t),float(t==1)]+mv
            x.extend(float(j==st['prev_model_size_b']) for j in self.sizes)
            x.extend(float(j==st['prev_action']) for j in PREV_ACTIONS)
            x.extend([st['prev_obs_ok'],lp,st['n_invalid_so_far'],st['n_tool_fail_so_far'],ctx])
            for v in mv:
                x.extend([v*t,v*lp,v*hot,v*ctx])
            a.append(x)
        p,h=self.predict_matrix(a)
        return {m:(float(p[i]),float(h[i])) for i,m in enumerate(self.catalog)}

d=load_steps('data/steps.csv')
tr,_=split_questions(d)
base=Predictor().fit(d[d.qid.isin(tr)])
state=dict(task='hotpot',t=2,prev_action='search',prev_model_size_b=1.5,prev_mean_logprob=-.1,
           prev_obs_ok=1,n_invalid_so_far=0,n_tool_fail_so_far=0,ctx_tokens_est=800)
def make(n,native=False):
    cat=MODELS+['synthetic'+str(i) for i in range(n-3)]
    tiers=sim.default_tiers()
    for i,m in enumerate(cat[3:]):
        ref=MODELS[i%3]
        SIZE[m]=8.+i
        sim.MEASURED_RATES[m]=sim.MEASURED_RATES[ref]
        sim.MEAN_COMPLETION['hotpot',m]=sim.MEAN_COMPLETION['hotpot',ref]
        for tier in tiers:
            if ref in tier.models:
                tier.models+=(m,)
                for a in [tier.speed,tier.price_in,tier.price_out]:
                    a[m]=a[ref]
    pred=Expanded()
    pred.catalog=cat
    pred.sizes=[0]+[SIZE[m] for m in cat]
    for key in ['mu','sd','wc','wr']:
        idx=[i%3 for i in range(n)]
        cols=[0,1,2]+[3+i for i in idx]+[6]+[7+i for i in idx]+list(range(10,20))+[20+4*i+j for i in idx for j in range(4)]
        vec=getattr(base,key)[cols].copy()
        if key=='mu':
            for j in range(3,n):
                vec[3+j]=vec[4+n+j]=0.
                vec[14+2*n+4*j:18+2*n+4*j]=0.
        setattr(pred,key,vec)
    pred.bc,pred.br=base.bc,base.br
    if n==3:
        assert pred.predict_state(state)==base.predict_state(state)
    if native:pred=base
    s=(TARP if native else Wide)(pred,beta=.65,q_init=18)
    ctx=sim.Simulator(SimpleNamespace(),s,{},sim.SimConfig(),tiers)
    req=sim.Request(0,'benchmark',0,state)
    def call():return s.decide(req)
    return call,len(ctx.candidates())
cases=[(3,True),(3,False),(10,False),(20,False),(50,False)]
bench={c:make(*c) for c in cases}
rows=[]
rng=np.random.default_rng(42)
for rep in range(21):
    for i in rng.permutation(len(cases)):
        n,native=cases[i]
        call,pairs=bench[n,native]
        start=perf_counter_ns()
        for k in range(150):call()
        ms=(perf_counter_ns()-start)/150e6
        if rep:rows.append([n,native,14+6*n,pairs,rep,ms])
df=pd.DataFrame(rows,columns='models native features pairs block ms'.split())
df.to_csv('results/timing.csv',index=False)
print(df.groupby(['models','native','features','pairs']).ms.median())
print(platform.python_version(),platform.machine())
