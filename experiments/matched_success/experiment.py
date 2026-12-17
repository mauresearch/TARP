import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
from predictor import Predictor,split_questions
from world_model import WorldModel
from schedulers import TARP
from sim import Simulator,SimConfig
os.chdir(Path(__file__).resolve().parent)
modes=['full','myopic','queue','nonqueue','fixed_queue','fixed','shared']
def setup():
    global w,p,qs,h
    w=WorldModel('data/steps.csv')
    train,test=split_questions(w.data)
    d=w.data[w.data.qid.isin(train)]
    p=Predictor().fit(d)
    h=float(d.remaining_steps.mean())
    qs={t:[q for q in sorted(test) if w.qtask[q]==t] for t in ('hotpot','gsm8k')}
def evaluate(job):
    mode,load,seed,beta=job
    s=TARP(p,beta=beta,use_future=mode!='myopic')
    s.ablation=mode
    s.horizon=h
    sim=Simulator(w,s,qs,SimConfig(arrival_rate=load,seed=seed))
    return dict(load=load,mode=mode,seed=seed,beta=beta,**sim.run())
if __name__=='__main__':
    jobs=[(m,l,i,b) for l in [1.,4.] for b in [.5,.55,.6,.65] for i in range(1,11) for m in ['full','shared','myopic']]
    with Pool(7,initializer=setup) as workers:
        pd.DataFrame(workers.map(evaluate,jobs,chunksize=1)).to_csv('results/runs.csv',index=False)
