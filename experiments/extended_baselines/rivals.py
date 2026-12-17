"""Additional policies. All agents use the same visible state and timing model."""
from schedulers import *
import random

class LoadStatic(StaticRouter):
    """Quality shortlist at entry, minimum normalized one-step burden, then model lock."""
    def decide(self,req):
        if req.rid not in self.choice:
            p=self.pred.predict_state(req.state)
            threshold=max(x[0] for x in p.values())-self.delta
            eligible=[a for a in self.sim.candidates() if p[a[0]][0]>=threshold]
        else:
            eligible=[a for a in self.sim.candidates() if a[0]==self.choice[req.rid]]
        def score(a):
            l,c,e=self.sim.estimate_step(req,*a)
            d=self.sim.cfg.deadline
            return l/d+c/self.C_ref+.2*e/self.E_ref+4*max(0,self.sim.now-req.arrival+l-d)/d
        a=min(eligible,key=score)
        self.choice[req.rid]=a[0]
        return a
    def attach(self,sim):
        super().attach(sim)
        self.C_ref,self.E_ref=refs(self)

def refs(s):
    cloud=s.nodes_of('cloud',BIG)[0]
    return ((800*cloud.tier.price_in[BIG]+45*cloud.tier.price_out[BIG])/1e6,
            cloud.service_time(BIG,800,45)*cloud.tier.power_w)

class StaticFSD(StaticRouter):
    def decide(self,req):
        if req.state['t']==1:
            m=MODELS[1]
            nodes=self.nodes_of('fog',m)
            i=self.rr.get(m,0)
            self.rr[m]=i+1
            return m,nodes[i%len(nodes)]
        return super().decide(req)

class Cascade3(Cascade):
    def decide(self,req):
        self.level.setdefault(req.rid,1)
        return super().decide(req)

class MonteCarlo(Scheduler):
    """Every-visit episodic Monte Carlo control with a fixed quality multiplier."""
    def __init__(self,price,seed,learn=True):
        self.price=price
        self.learn=learn
        self.rng=random.Random(seed)
        self.table={}
        self.paths={}
        self.count=0
    def attach(self,sim):
        super().attach(sim)
        self.C_ref,self.E_ref=refs(self)
        self.groups={}
        for m,n in sim.candidates():
            self.groups.setdefault((m,n.tier.name),[]).append(n)
    def decide(self,r):
        st=r.state
        cloud=self.nodes_of('cloud')[0]
        state=(st['task'],min(3,st['t']),int(st['prev_mean_logprob']<-.17 or not st['prev_obs_ok']),
               int(cloud.expected_wait()>.25))
        values=self.table.get(state,[[0,0.] for _ in self.groups])
        if self.learn and self.rng.random()<max(.08,.5-self.count/10000):
            j=self.rng.randrange(len(values))
        else:
            j=max(range(len(values)),key=lambda k:values[k][1] if values[k][0] else (float('inf') if self.learn else -float('inf')))
            if not self.learn and not any(v[0] for v in values):
                j=len(values)-1
        m,tier=list(self.groups)[j]
        n=min(self.groups[m,tier],key=lambda n:self.sim.estimate_step(r,m,n)[0])
        if self.learn:
            self.paths.setdefault(r.rid,[]).append((state,j,self.sim.now,r.cost,r.energy))
        return m,n
    def observe_done(self,r):
        if not self.learn:
            return
        self.count+=1
        D=self.sim.cfg.deadline
        for state,j,start,c,e in self.paths.pop(r.rid):
            ret=(self.price*float(r.state['success'])-(r.finish_time-start)/D
                 -(r.cost-c)/self.C_ref-.2*(r.energy-e)/self.E_ref
                 -4*max(0,r.finish_time-r.arrival-D)/D)
            v=self.table.setdefault(state,[[0,0.] for _ in self.groups])[j]
            v[0]+=1
            v[1]+=(ret-v[1])/v[0]
