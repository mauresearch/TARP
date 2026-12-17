"""Offline factual calibration on recorded adaptive executions. No Ollama calls."""
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import validate_real as v
import agent_trace as at
from predictor import Predictor,split_questions
from world_model import load_steps,SIZE
from sim import Request, TOOL_LATENCY

def replay():
    d=load_steps('data/steps.csv')
    train,test=split_questions(d)
    fit=d[d.qid.isin(train)]
    predictors={m:Predictor().fit(fit if m=='mixed' else fit[fit.policy==m]) for m in ('mixed','fixed','random')}
    order=v.test_items(None,d,test)
    assert len(set(i['qid'] for i in order)-train)==300
    corpus=at.BM25Corpus(at.load_jsonl('data/hotpot_corpus.jsonl'))
    logs=v.load_done()
    rows=[]
    for policy in ['TARP','TARP-FSD']:
        ctx=v.LiveContext()
        sch=v.make_policy(policy,predictors['mixed'],logs[policy,order[0]['qid']]['q_init'])
        sch.attach(ctx)
        for rid,item in enumerate(order):
            q=item['qid']
            e=logs[policy,q]
            assert e['backend']=='ollama' and e['llm_calls']==e['n_steps']==len(e['steps'])
            st,_=v.initial_state(item)
            req=Request(rid,q,0,st)
            ctx.now=0
            for k,s in enumerate(e['steps'],1):
                m=s['model']
                assert k==s['t']
                # With empty queues identical fog nodes tie on first use.
                node=next(n for n in ctx.nodes if n.tier.name==s['tier'])
                if k>1:
                    reuse=req.last_node is node and req.last_model==m
                    assert not reuse or s['prefill_tokens']>21
                    st['ctx_tokens_est']=req.prev_ctx+s['prefill_tokens']-20 if reuse else s['prefill_tokens']
                assert ctx.prefill_tokens(req,m,node)==s['prefill_tokens']
                selected,n=sch.decide(req)
                for name,pred in predictors.items():
                    p,r=pred.predict_state(st)[m]
                    rows.append(dict(policy=policy,qid=q,task=item['task'],fresh=q not in test,k=k,
                        model=m,fit=name,p=p,eta=r,y=int(e['success']),remaining=len(e['steps'])-k+1,
                        match=selected==m and n.tier.name==s['tier'],Q=sch.Q))
                req.last_model,req.last_node,req.prev_ctx=m,node,st['ctx_tokens_est']
                a,arg=s['action'],s['arg']
                ctx.now+=s['latency_model_s']+TOOL_LATENCY.get(a,0)
                if k<len(e['steps']):
                    assert len(arg)<150 and a in TOOL_LATENCY
                    ok=(at.tool_calculate(arg) if a=='calculate' else getattr(at,'tool_'+a)(corpus,arg))[1]
                    st.update(t=k+1,prev_action=a,prev_obs_ok=float(ok),prev_model_size_b=SIZE[m],
                              prev_mean_logprob=s['mean_logprob'],n_tool_fail_so_far=st['n_tool_fail_so_far']+int(not ok))
            st['success']=e['success']
            sch.observe_done(req)
    return pd.DataFrame(rows)

def report(z):
    rows=[]
    for (policy,fit),g in z.groupby(['policy','fit']):
        for subset,x in [('all',g),('first',g[g.k==1]),('later',g[g.k>1]),('fresh',g[g.fresh]),
                         ('gsm8k',g[g.task=='gsm8k']),('hotpot',g[g.task=='hotpot'])]:
            rows.append(dict(policy=policy,fit=fit,subset=subset,n=len(x),questions=x.qid.nunique(),
                match=x.match.sum(),pred=x.p.mean(),observed=x.y.mean(),bias_pp=100*(x.p-x.y).mean(),
                auc=roc_auc_score(x.y,x.p),brier=((x.y-x.p)**2).mean(),mae=(x.remaining-x.eta).abs().mean(),
                step_bias=(x.eta-x.remaining).mean()))
    return pd.DataFrame(rows)

if __name__=='__main__':
    z=replay()
    z.to_csv('steps_audit.csv',index=False)
    r=report(z)
    r.to_csv('metrics.csv',index=False)
    print(r[(r.fit=='mixed')|(r.subset=='all')].round(4).to_string(index=False))
    clean=z[z.groupby(['policy','qid']).match.transform('all')]
    report(clean).to_csv('matched_episodes.csv',index=False)
    print(report(clean).query("fit=='mixed' and subset=='all'"))
