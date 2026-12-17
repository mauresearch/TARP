import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
from tempfile import TemporaryDirectory
from multiprocessing import Pool
import pandas as pd
import numpy as np
from predictor import Predictor,split_questions
from world_model import WorldModel
from sim import Simulator,SimConfig
from rivals import *
os.chdir(Path(__file__).resolve().parent)
loads=[1.,2.5,4.]
def pool(w,ids):
    return {t:[q for q in sorted(ids) if w.qtask[q]==t] for t in ('hotpot','gsm8k')}
def setup():
    global w,trainw,p,qs,prior
    w=WorldModel('data/steps.csv')
    train,test=split_questions(w.data)
    qs=pool(w,test)
    with TemporaryDirectory() as tmp:
        raw=pd.read_csv('data/steps.csv')
        path=Path(tmp)/'fit.csv'
        raw[raw.qid.isin(train)].to_csv(path,index=False)
        trainw=WorldModel(path)
    assert not test.intersection(trainw.dq)
    prior=pool(trainw,train)
    p=Predictor().fit(trainw.data)
def run(w,s,questions,l,seed,n=1500):
    return Simulator(w,s,questions,SimConfig(arrival_rate=l,n_requests=n,seed=seed)).run()
def fit(job):
    price,seed=job
    s=MonteCarlo(price,seed+200)
    for i,l in enumerate([1.,4.,2.5,4.,1.,2.5]):
        run(trainw,s,prior,l,1000+seed*10+i,1000)
    s.learn=False
    val=[]
    for l in loads:
        val.append(dict(price=price,seed=seed,load=l,**run(trainw,s,prior,l,300+seed,600)))
    return price,seed,s.table,val
def evaluate(job):
    seed,l,price,table,independent=job
    model,questions=(trainw,prior) if independent else (w,qs)
    rl=MonteCarlo(price,seed,False)
    rl.table=table
    policies={'RL-MC':rl,'TARP':TARP(p,beta=.65),'TARP-FSD':TARP(p,beta=.65,first_step_model=MODELS[1]),
              'Static-Router':StaticRouter(p),'Load-Static':LoadStatic(p),'Static-FSD':StaticFSD(p),
              'Cascade':Cascade(),'Cascade-3B':Cascade3()}
    return [dict(protocol='train-prior' if independent else 'original',seed=seed,load=l,scheduler=name,
                 **run(model,s,questions,l,seed+500 if independent else seed)) for name,s in policies.items()]
if __name__=='__main__':
    with Pool(7,initializer=setup) as workers:
        trained=workers.map(fit,[(a,b) for a in [8,20,50] for b in range(1,6)],chunksize=1)
        val=pd.DataFrame([r for *_,rows in trained for r in rows])
        val.to_csv('results/validation.csv',index=False)
        v=val.groupby('price').mean(numeric_only=True)
        print(v[['success_rate','goodput','cost_per_1k_req']],flush=True)
        ok=v[v.success_rate>=.65]
        a=ok.cost_per_1k_req.idxmin() if len(ok) else v.success_rate.idxmax()
        print('Selected',a,flush=True)
        jobs=[(b,l,A,t,i) for i in [False,True] for A,b,t,_ in trained if A==a for l in loads]
        out=[]
        for part in workers.imap_unordered(evaluate,jobs):
            out.extend(part)
            print(len(out),flush=True)
        df=pd.DataFrame(out).sort_values(['protocol','load','scheduler','seed'])
        df.to_csv('results/runs.csv',index=False)
        g=df.groupby(['protocol','load','scheduler'])[list(df.columns[4:])]
        g.mean().join((g.sem()*2.776445).add_suffix('_half95')).to_csv('results/summary.csv')
