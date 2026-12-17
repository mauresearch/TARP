"""
sim.py -- discrete-event simulator of agentic LLM requests in an edge-fog-cloud continuum.

A request is an agent episode (a question).  Each agent step is an LLM call that a
scheduler places on (model, node).  The step travels to the node, waits in the node's
FIFO queue, is served (prefill + decode), returns, and -- if the agent called a tool --
the tool runs at the user side before the next step is scheduled.  What the agent does at
each step (answer correctly / wrongly, call a tool, produce invalid output) and how many
tokens it produces is sampled by the WorldModel fitted on the real traces.

Service times follow a standard LLM latency model:
    service = prefill_tokens / prefill_rate(model, node) + completion_tokens / decode_rate(model, node)
Rates are the medians measured on the RTX 3060 (Ollama traces) multiplied by a per-tier
hardware speed factor.  When consecutive steps of a request run on the same node and model,
the KV cache is reused and only the new tokens are prefilled.
"""
import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from world_model import MODELS, SIZE

# measured on the user's RTX 3060 laptop GPU (median tokens/s from the Ollama traces)
MEASURED_RATES = {  # model: (prefill tok/s, decode tok/s)
    "qwen2.5:1.5b": (9995.0, 101.4),
    "qwen2.5:3b": (5981.5, 74.8),
    "qwen2.5:7b": (2180.6, 23.2),   # partly offloaded to CPU on the 6 GB laptop GPU
}
# mean completion tokens per step (from the traces) -- used by schedulers as an estimate
MEAN_COMPLETION = {("gsm8k", "qwen2.5:1.5b"): 35.0, ("gsm8k", "qwen2.5:3b"): 29.7, ("gsm8k", "qwen2.5:7b"): 45.6,
                   ("hotpot", "qwen2.5:1.5b"): 40.6, ("hotpot", "qwen2.5:3b"): 35.4, ("hotpot", "qwen2.5:7b"): 45.0}
TOOL_LATENCY = {"search": 0.40, "open": 0.25, "calculate": 0.02}   # seconds, executed at the user side


@dataclass
class TierSpec:
    name: str
    n_nodes: int
    slots: int                 # concurrent requests one node serves
    models: tuple
    speed: dict                # model -> hardware speed factor relative to MEASURED_RATES
    rtt: float                 # round-trip time user <-> node (s)
    rtt_jitter: float          # lognormal sigma of the RTT
    uplink_mbps: float
    price_in: dict             # model -> $ per 1M prompt tokens
    price_out: dict            # model -> $ per 1M completion tokens
    power_w: float             # power drawn by one busy slot (W)


def default_tiers():
    return [
        TierSpec("edge", n_nodes=4, slots=1, models=("qwen2.5:1.5b",),
                 speed={"qwen2.5:1.5b": 1.0}, rtt=0.005, rtt_jitter=0.2, uplink_mbps=200,
                 price_in={"qwen2.5:1.5b": 0.0}, price_out={"qwen2.5:1.5b": 0.0}, power_w=60),
        TierSpec("fog", n_nodes=2, slots=2, models=("qwen2.5:1.5b", "qwen2.5:3b"),
                 speed={"qwen2.5:1.5b": 1.6, "qwen2.5:3b": 1.6}, rtt=0.020, rtt_jitter=0.2, uplink_mbps=100,
                 price_in={"qwen2.5:1.5b": 0.02, "qwen2.5:3b": 0.04},
                 price_out={"qwen2.5:1.5b": 0.06, "qwen2.5:3b": 0.12}, power_w=150),
        TierSpec("cloud", n_nodes=1, slots=6, models=("qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"),
                 speed={"qwen2.5:1.5b": 3.0, "qwen2.5:3b": 3.0, "qwen2.5:7b": 4.0}, rtt=0.080,
                 rtt_jitter=0.3, uplink_mbps=50,
                 price_in={"qwen2.5:1.5b": 0.05, "qwen2.5:3b": 0.10, "qwen2.5:7b": 0.30},
                 price_out={"qwen2.5:1.5b": 0.10, "qwen2.5:3b": 0.20, "qwen2.5:7b": 0.60}, power_w=300),
    ]


@dataclass
class Node:
    nid: int
    tier: TierSpec
    busy: int = 0
    queue: list = field(default_factory=list)       # FIFO of jobs
    backlog_est: float = 0.0                         # sum of estimated service of queued + running jobs
    busy_time: float = 0.0

    @property
    def name(self):
        return f"{self.tier.name}{self.nid}"

    def rates(self, model):
        pre, dec = MEASURED_RATES[model]
        s = self.tier.speed[model]
        return pre * s, dec * s

    def service_time(self, model, prefill_tokens, completion_tokens):
        pre, dec = self.rates(model)
        return prefill_tokens / pre + completion_tokens / dec

    def expected_wait(self):
        free = self.tier.slots - self.busy
        if free > 0 and not self.queue:
            return 0.0
        return self.backlog_est / self.tier.slots


@dataclass
class SimConfig:
    arrival_rate: float = 1.0        # requests per second (Poisson)
    n_requests: int = 1500
    warmup_frac: float = 0.1
    deadline: float = 12.0           # end-to-end SLO per request (s)
    task_mix: float = 0.5            # fraction of HotpotQA requests
    seed: int = 0
    kv_reuse: bool = True


class Request:
    __slots__ = ("rid", "qid", "arrival", "state", "cost", "energy", "steps", "last_node", "last_model",
                 "finish_time", "models_used", "tiers_used", "net_time", "queue_time", "service_time",
                 "tool_time", "prev_ctx", "gated_steps")

    def __init__(self, rid, qid, arrival, state):
        self.rid, self.qid, self.arrival, self.state = rid, qid, arrival, state
        self.cost = self.energy = 0.0
        self.steps = 0
        self.last_node = self.last_model = None
        self.finish_time = None
        self.models_used, self.tiers_used = [], []
        self.net_time = self.queue_time = self.service_time = self.tool_time = 0.0
        self.prev_ctx = 0.0
        self.gated_steps = 0


class Simulator:
    def __init__(self, world, scheduler, questions, cfg: SimConfig, tiers=None):
        self.world, self.sched, self.cfg = world, scheduler, cfg
        self.questions = questions
        self.rng = np.random.default_rng(cfg.seed)
        world.rng = np.random.default_rng(cfg.seed + 1000)
        self.nodes = []
        for tier in (tiers or default_tiers()):
            for k in range(tier.n_nodes):
                self.nodes.append(Node(len(self.nodes), tier))
        self.now = 0.0
        self.events, self.seq = [], 0
        self.done = []
        self.sched.attach(self)

    # ---------------- helpers used by schedulers ----------------
    def candidates(self):
        return [(m, n) for n in self.nodes for m in n.tier.models]

    def prefill_tokens(self, req, model, node):
        ctx = req.state["ctx_tokens_est"]
        if self.cfg.kv_reuse and req.last_node is node and req.last_model == model:
            return max(ctx - req.prev_ctx, 1.0) + 20.0
        return ctx

    def net_delay(self, req, node, sample=False):
        up = req.state["ctx_tokens_est"] * 4 * 8 / (node.tier.uplink_mbps * 1e6)   # context upload
        rtt = node.tier.rtt
        if sample:
            rtt *= float(self.rng.lognormal(0.0, node.tier.rtt_jitter))
        return rtt + up

    def estimate_step(self, req, model, node):
        """Scheduler-side estimate of (latency, cost, energy) of running this step on (model, node)."""
        task = req.state["task"]
        ctok = MEAN_COMPLETION[(task, model)]
        pf = self.prefill_tokens(req, model, node)
        svc = node.service_time(model, pf, ctok)
        lat = self.net_delay(req, node) + node.expected_wait() + svc
        cost = (pf * node.tier.price_in[model] + ctok * node.tier.price_out[model]) / 1e6
        energy = svc * node.tier.power_w
        return lat, cost, energy

    # ---------------- event machinery ----------------
    def push(self, t, kind, payload):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, payload))

    def run(self):
        qs = self.questions
        t = 0.0
        for rid in range(self.cfg.n_requests):
            t += float(self.rng.exponential(1.0 / self.cfg.arrival_rate))
            task = "hotpot" if self.rng.random() < self.cfg.task_mix else "gsm8k"
            pool = qs[task]
            qid = pool[int(self.rng.integers(len(pool)))]
            self.push(t, "arrive", (rid, qid))
        while self.events:
            self.now, _, kind, p = heapq.heappop(self.events)
            getattr(self, "_on_" + kind)(p)
        return self.metrics()

    def _on_arrive(self, p):
        rid, qid = p
        req = Request(rid, qid, self.now, self.world.new_episode(qid))
        self._schedule_step(req)

    def _schedule_step(self, req):
        if req.state.get("gated"):
            # answer gate: the small model proposed a final answer -> regenerate this step with
            # the large model on the node with the lowest estimated latency
            model = MODELS[-1]
            node = min((n for n in self.nodes if model in n.tier.models),
                       key=lambda n: self.estimate_step(req, model, n)[0])
        else:
            model, node = self.sched.decide(req)
        assert model in node.tier.models, (model, node.name)
        est_svc = node.service_time(model, self.prefill_tokens(req, model, node),
                                    MEAN_COMPLETION[(req.state["task"], model)])
        d = self.net_delay(req, node, sample=True)
        req.net_time += d
        self.push(self.now + d / 2, "reach", (req, model, node, est_svc, d / 2))

    def _on_reach(self, p):
        req, model, node, est_svc, back = p
        node.backlog_est += est_svc
        node.queue.append((req, model, est_svc, back, self.now))
        self._try_start(node)

    def _try_start(self, node):
        while node.busy < node.tier.slots and node.queue:
            req, model, est_svc, back, t_enq = node.queue.pop(0)
            req.queue_time += self.now - t_enq
            pf = self.prefill_tokens(req, model, node)
            commit = (not getattr(self.sched, "gate", False)) or model == MODELS[-1]
            info = self.world.step(req.state, model, commit_finish=commit)   # what the agent does
            svc = node.service_time(model, pf, info["completion_tokens"])
            node.busy += 1
            node.busy_time += svc
            req.service_time += svc
            req.cost += (pf * node.tier.price_in[model] + info["completion_tokens"] * node.tier.price_out[model]) / 1e6
            req.energy += svc * node.tier.power_w
            req.steps += 1
            req.models_used.append(model)
            req.tiers_used.append(node.tier.name)
            req.prev_ctx = info["prompt_tokens"]
            req.last_node, req.last_model = node, model
            self.push(self.now + svc, "served", (req, node, est_svc, back, info))

    def _on_served(self, p):
        req, node, est_svc, back, info = p
        node.busy -= 1
        node.backlog_est = max(0.0, node.backlog_est - est_svc)
        self._try_start(node)
        self.push(self.now + back, "returned", (req, info))

    def _on_returned(self, p):
        req, info = p
        self.sched.observe_step(req, info)
        if req.state["done"]:
            req.finish_time = self.now
            self.sched.observe_done(req)
            self.done.append(req)
            return
        if info["action"] == "finish_proposed":
            req.gated_steps += 1
        tl = TOOL_LATENCY.get(info["action"], 0.0)
        req.tool_time += tl
        self.push(self.now + tl, "tool_done", req)

    def _on_tool_done(self, req):
        self._schedule_step(req)

    # ---------------- metrics ----------------
    def metrics(self):
        reqs = sorted(self.done, key=lambda r: r.rid)
        reqs = reqs[int(len(reqs) * self.cfg.warmup_frac):]
        lat = np.array([r.finish_time - r.arrival for r in reqs])
        succ = np.array([r.state["success"] for r in reqs], dtype=float)
        ontime = lat <= self.cfg.deadline
        steps = [m for r in reqs for m in r.models_used]
        tiers = [t for r in reqs for t in r.tiers_used]
        res = {
            "requests": len(reqs),
            "success_rate": succ.mean(),
            "goodput": (succ * ontime).mean(),                 # correct AND within the deadline
            "slo_violation": 1.0 - ontime.mean(),
            "mean_latency": lat.mean(),
            "p50_latency": float(np.percentile(lat, 50)),
            "p95_latency": float(np.percentile(lat, 95)),
            "p99_latency": float(np.percentile(lat, 99)),
            "cost_per_1k_req": 1000 * np.mean([r.cost for r in reqs]),
            "energy_per_req_J": np.mean([r.energy for r in reqs]),
            "mean_steps": np.mean([r.steps for r in reqs]),
            "queue_time": np.mean([r.queue_time for r in reqs]),
            "net_time": np.mean([r.net_time for r in reqs]),
            "service_time": np.mean([r.service_time for r in reqs]),
            "gated_per_req": np.mean([r.gated_steps for r in reqs]),
        }
        for m in MODELS:
            res[f"share_{SIZE[m]}b"] = steps.count(m) / max(len(steps), 1)
        for tn in ("edge", "fog", "cloud"):
            res[f"share_{tn}"] = tiers.count(tn) / max(len(tiers), 1)
        for task in ("gsm8k", "hotpot"):
            s = [r.state["success"] for r in reqs if r.state["task"] == task]
            res[f"success_{task}"] = float(np.mean(s)) if s else math.nan
        return res
