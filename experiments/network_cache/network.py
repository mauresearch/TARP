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
os.chdir(Path(__file__).resolve().parent)
def setup():
    global w,p,qs
    w=WorldModel('data/steps.csv')
    tr,te=split_questions(w.data)
    p=Predictor().fit(w.data[w.data.qid.isin(tr)])
    qs={t:[q for q in sorted(te) if w.qtask[q]==t] for t in ('hotpot','gsm8k')}
from sim import default_tiers
from collections import Counter

class Meter(Simulator):
    def _on_reach(self,payload):
        r,m,n,svc,back=payload
        if r.rid>=150:
            c=self.c
            ctx=r.state['ctx_tokens_est']
            pf=self.prefill_tokens(r,m,n)
            pre=n.rates(m)[0]
            c['upload_bytes']+=4*ctx
            c['prefill_s']+=pf/pre
            if r.steps:
                c['transitions']+=1
                model=m!=r.last_model
                node=n is not r.last_node
                c['model_changes']+=int(model)
                c['node_changes']+=int(node)
                if model or node:
                    assert pf==ctx
                    c['switches']+=1
                    c['switch_bytes']+=4*ctx
                    c['switch_prefill_s']+=pf/pre
                    c['switch_prompt_usd_1k']+=pf*n.tier.price_in[m]/1000
                    c['switch_energy_J']+=pf/pre*n.tier.power_w
                else:
                    c['reused']+=int(self.cfg.kv_reuse)
                    c['avoided_prefill_s']+=(ctx-pf)/pre
        super()._on_reach(payload)

def trial(job):
    name,load,scenario,seed=job
    tiers=default_tiers()
    for t in tiers:
        if scenario=='rtt3':t.rtt*=3
        if scenario in ('uplink1','uplink0.25'):t.uplink_mbps=float(scenario[6:])
    cfg=SimConfig(arrival_rate=load,seed=seed,kv_reuse=scenario!='no_cache')
    s=TARP(p,beta=.65) if name=='TARP' else StaticRouter(p)
    sim=Meter(w,s,qs,cfg,tiers)
    sim.c=Counter()
    y=sim.run()
    c=sim.c
    assert c['transitions']==sum(r.steps-1 for r in sim.done if r.rid>=150)
    assert c['reused']==(0 if not cfg.kv_reuse else c['transitions']-c['switches'])
    z={k:c[k]/1350 for k in ['upload_bytes','prefill_s','transitions','model_changes','node_changes','switches','switch_bytes','switch_prefill_s','switch_prompt_usd_1k','switch_energy_J','reused','avoided_prefill_s']}
    z['switch_fraction']=c['switches']/c['transitions']
    return dict(scheduler=name,load=load,scenario=scenario,seed=seed,**y,**z)

if __name__=='__main__':
    jobs=[(n,l,a,i) for n in ['TARP','Static-Router'] for l in [1.,4.] for a in ['base','rtt3','uplink1','uplink0.25','no_cache'] for i in range(1,6)]
    with Pool(7,initializer=setup) as pool:
        d=pd.DataFrame(pool.map(trial,jobs,chunksize=1))
    d.to_csv('results/runs.csv',index=False)
    g=d.groupby(['scheduler','load','scenario'])[list(d.columns[4:])]
    s=g.mean().join((g.sem()*2.776445).add_suffix('_half95')).reset_index()
    s.to_csv('results/summary.csv',index=False)
    a=s[s.scenario=='base'].merge(pd.read_csv('data/E2_main_comparison.csv'),on=['scheduler','load'],suffixes=('','_ref'))
    assert len(a)==4
    for k in ['success_rate','goodput','p95_latency','cost_per_1k_req','energy_per_req_J']:
        np.testing.assert_allclose(a[k],a[k+'_ref'],atol=1e-9,rtol=0)
    idx=['scheduler','load','seed']
    metrics=['success_rate','goodput','p95_latency','cost_per_1k_req','net_time','energy_per_req_J','switch_fraction']
    base=d[d.scenario=='base'].set_index(idx)[metrics]
    rows=[]
    for scenario,u in d.groupby('scenario'):
        diff=u.set_index(idx)[metrics]-base
        for (n,l),h in diff.groupby(level=[0,1]):
            for k in metrics:
                m=h[k].mean()
                hw=2.776445*h[k].sem()
                rows.append([scenario,n,l,k,m,m-hw,m+hw])
    pd.DataFrame(rows,columns=['scenario','scheduler','load','metric','delta','lo95','hi95']).to_csv('results/paired.csv',index=False)
    print('Verified reference cells and transition counts.')
