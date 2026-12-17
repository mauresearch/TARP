"""Question-disjoint validation of the two learned components of TARP."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from world_model import WorldModel, MODELS, load_steps
from predictor import Predictor, rows_from_df, model_ranking_accuracy

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
N=1000

def simulate(world,task,policy,seed):
    rng=np.random.default_rng(seed)
    world.rng=np.random.default_rng(seed+10000)
    pool=world.questions(task)
    wins=steps=0
    for _ in range(N):
        state=world.new_episode(pool[rng.integers(len(pool))])
        while not state['done']:
            m=policy if policy!='random' else MODELS[rng.integers(3)]
            world.step(state,m)
            steps+=1
        wins+=state['success']
    return wins/N,steps/N

def metrics(z):
    return dict(n=len(z),auc=roc_auc_score(z.y,z.p),brier=((z.y-z.p)**2).mean(),
                mae=(z.r-z.eta).abs().mean(),constant_mae=(z.r-z.base).abs().mean())

def main():
    path=ROOT/'data/steps.csv'
    raw=pd.read_csv(path)
    q=raw[['qid','task']].drop_duplicates().sort_values('qid').reset_index(drop=True)
    assert len(q)==q.qid.nunique()==300
    wm=[]; predictions=[]; ranks=[]
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(q,q.task),1):
        q.loc[te,'fold']=fold
        ids=set(q.loc[te,'qid'])
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'train.csv'
            raw[~raw.qid.isin(ids)].to_csv(f,index=False)
            world=WorldModel(f)
        assert len(world.dq)==240 and not ids.intersection(world.dq)
        train=world.data
        # Test data are used only for observed covariates and evaluation labels.
        test=load_steps(path)
        test=test[test.qid.isin(ids)]
        for mode in ['mixed','random','fixed']:
            fit=train if mode=='mixed' else train[train.policy==mode]
            pred=Predictor().fit(fit)
            p,eta=pred.predict_matrix(rows_from_df(test))
            z=test[['key','qid','task','t','policy','episode_success','remaining_steps']].copy()
            z.columns=['key','qid','task','t','policy','y','r']
            predictions.append(z.assign(fold=fold,training=mode,p=p,eta=eta,base=fit.remaining_steps.mean()))
            ranks.append(dict(fold=fold,training=mode,rank=model_ranking_accuracy(pred,test)))
        first=test[test.t==1]
        for i,task in enumerate(['gsm8k','hotpot']):
            for j,m in enumerate(MODELS+['random']):
                observed=first[(first.task==task)&((first.policy=='random') if m=='random' else ((first.policy=='fixed')&(first.model==m)))]
                assert observed.qid.nunique()==30
                s,k=simulate(world,task,m,100*fold+10*i+j)
                wm.append(dict(fold=fold,task=task,model=m,real=observed.episode_success.mean(),sim=s,
                               real_steps=observed.remaining_steps.mean(),sim_steps=k,n_real=len(observed),n_sim=N))
        print('Completed fold',fold,flush=True)
    q.to_csv(OUT/'splits.csv',index=False)
    z=pd.concat(predictions,ignore_index=True)
    assert len(z)==3*5612 and not z.duplicated(['training','key','t']).any()
    z.to_csv(OUT/'out_of_fold.csv',index=False)
    pd.DataFrame(ranks).to_csv(OUT/'first_step_rank.csv',index=False)
    rows=[]
    for (mode,fold),g in list(z.groupby(['training','fold']))+[((m,'pooled'),g) for m,g in z.groupby('training')]:
        for policy in ['all','fixed','random']:
            rows.append(dict(training=mode,fold=fold,evaluation=policy,**metrics(g if policy=='all' else g[g.policy==policy])))
    a=pd.DataFrame(rows)
    a.to_csv(OUT/'predictor.csv',index=False)
    print(a[a.fold=='pooled'].round(4).to_string(index=False))
    w=pd.DataFrame(wm)
    w['abs_gap_pp']=100*(w.real-w.sim).abs()
    w.to_csv(OUT/'world_folds.csv',index=False)
    b=w.groupby(['task','model'])[['real','sim','real_steps','sim_steps','abs_gap_pp']].mean().rename(columns={'abs_gap_pp':'mean_fold_abs_gap_pp'})
    b['pooled_abs_gap_pp']=100*(b.real-b.sim).abs()
    b.to_csv(OUT/'world_summary.csv')
    print(b.round(4).to_string())
if __name__=='__main__':
    main()
