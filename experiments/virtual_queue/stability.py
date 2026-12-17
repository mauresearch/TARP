from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.chdir(Path(__file__).resolve().parent)
from multiprocessing import Pool
import pandas as pd
import numpy as np
from predictor import Predictor,split_questions
from world_model import WorldModel
from schedulers import TARP
from sim import Simulator,SimConfig
def setup():
    global world,p,qs
    world=WorldModel('data/steps.csv')
    train,test=split_questions(world.data)
    p=Predictor().fit(world.data[world.data.qid.isin(train)])
    qs={t:[q for q in sorted(test) if world.qtask[q]==t] for t in ('hotpot','gsm8k')}
def evaluate(job):
    b,seed=job
    s=TARP(p,beta=b)
    sim=Simulator(world,s,qs,SimConfig(arrival_rate=2.5,n_requests=6000,seed=seed,warmup_frac=0))
    sim.run()
    z=np.array([int(r.state['success']) for r in sim.done])
    q=np.r_[0,s.Q_trace]
    x=np.r_[0,np.cumsum(b-z)]
    assert len(z)==6000 and np.allclose(q,x-np.minimum.accumulate(x),atol=1e-7)
    np.savez_compressed(f'results/trace_{b}_{seed}.npz',success=z,queue=q)
    return [dict(beta=b,seed=seed,n=n,success=z[:n].mean(),Q=q[n],Q_per_n=q[n]/n,
                 mean_Q=q[:n].mean(),last_half_growth=(q[n]-q[n//2])/(n//2),
                 reflected=(q[n]-x[n])/n) for n in [500,1500,3000,6000]]
if __name__=='__main__':
    with Pool(7,initializer=setup) as pool:
        a=pool.map(evaluate,[(b,i) for b in [.65,.68,.70,.75] for i in range(1,6)],chunksize=1)
    d=pd.DataFrame(sum(a,[]))
    d.to_csv('results/runs.csv',index=False)
    g=d.drop(columns='seed').groupby(['beta','n'])
    g.mean().join((g.sem()*2.776445).add_suffix('_half95')).to_csv('results/summary.csv')
    print(g.mean().round(5))
