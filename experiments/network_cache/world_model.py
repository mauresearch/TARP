"""
world_model.py -- a data-driven model of how an LLM agent behaves, fitted on the real
Ollama traces (results/steps.csv).  It is the "ground truth" agent inside the simulator.

At every step the agent is in a state (task, step t, previous model, previous action,
number of invalid outputs so far, hidden question difficulty).  Given the model chosen for
the step, the world model samples what happens:

    FIN_OK   the model gives the final answer and it is correct   -> request succeeds
    FIN_BAD  the model gives a final answer that is wrong         -> request fails
    TOOL     the model calls a tool (search / open / calculate)   -> another step follows
    INVALID  the output cannot be parsed                          -> another step follows

The step probabilities come from a multinomial logistic regression (one per task) whose
inputs include interactions between the chosen model and the question difficulty, and the
previous model (so a weak step can hurt the next one).  Token counts and confidence
(mean log-probability) are resampled from the real steps with the same task, model and
outcome, so their joint distribution is preserved.

Question difficulty d_q in {0,1,2,3} = how many of the three models solved the question in
the fixed-policy runs.  It is HIDDEN from every scheduler: schedulers only see what a real
system would see (step index, previous action, confidence, context length, ...).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

OUTCOMES = ["FIN_OK", "FIN_BAD", "TOOL", "INVALID"]
MODELS = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]
SIZE = {"qwen2.5:1.5b": 1.5, "qwen2.5:3b": 3.0, "qwen2.5:7b": 7.0}
PREV_ACTIONS = ["start", "search", "open", "calculate", "invalid"]
MAX_STEPS = 8
MAX_CONSEC_INVALID = 3


def load_steps(path):
    d = pd.read_csv(path)
    d = d[d["backend"] == "ollama"].copy()
    d["prev_model_size_b"] = d["prev_model_size_b"].fillna(0.0)
    d["prev_obs_ok"] = d["prev_obs_ok"].fillna(1.0)
    d["prev_mean_logprob"] = d["prev_mean_logprob"].fillna(0.0)
    d["step_mean_logprob"] = d["step_mean_logprob"].fillna(d["step_mean_logprob"].median())
    d = d.sort_values(["key", "t"]).reset_index(drop=True)
    # outcome of each step
    out = np.where(d["step_action"] == "invalid", "INVALID", "TOOL")
    fin = d["step_action"] == "finish"
    out = np.where(fin & (d["episode_success"] == 1), "FIN_OK", out)
    out = np.where(fin & (d["episode_success"] == 0), "FIN_BAD", out)
    d["outcome"] = out
    # observation ok for tool steps = prev_obs_ok of the next row of the same episode
    nxt = d.groupby("key")["prev_obs_ok"].shift(-1)
    d["obs_ok"] = nxt.fillna(1.0)
    # context growth caused by this step (assistant text + observation)
    d["ctx_growth"] = (d.groupby("key")["ctx_tokens_est"].shift(-1) - d["ctx_tokens_est"])
    return d


def question_difficulty(d):
    """d_q = number of models (out of 3) that solved q under the fixed policy."""
    fx = d[(d["policy"] == "fixed") & (d["t"] == 1)]
    return fx.groupby("qid")["episode_success"].sum().astype(int).to_dict()


def features(task_rows):
    """Design matrix for the world model. task_rows: DataFrame with model, t, prev_model_size_b,
    prev_action, n_invalid_so_far, dq."""
    X = {}
    for m in MODELS:
        X[f"m_{SIZE[m]}"] = (task_rows["model"] == m).astype(float)
    for k in range(4):
        X[f"d_{k}"] = (task_rows["dq"] == k).astype(float)
        for m in MODELS:
            X[f"m_{SIZE[m]}_x_d_{k}"] = X[f"m_{SIZE[m]}"] * X[f"d_{k}"]
    for s in (0.0, 1.5, 3.0, 7.0):
        X[f"pm_{s}"] = (task_rows["prev_model_size_b"] == s).astype(float)
    for a in PREV_ACTIONS:
        X[f"pa_{a}"] = (task_rows["prev_action"] == a).astype(float)
    t = task_rows["t"].astype(float)
    X["t"] = t
    X["t2"] = t ** 2 / 10.0
    X["t1"] = (t == 1).astype(float)
    X["ninv"] = task_rows["n_invalid_so_far"].astype(float)
    for m in MODELS:
        X[f"m_{SIZE[m]}_x_t"] = X[f"m_{SIZE[m]}"] * t
    return pd.DataFrame(X).values


def feature_vector(model, t, prev_size, prev_action, ninv, dq):
    """Fast single-row version of features(); must produce the same column order."""
    mv = [1.0 if model == m else 0.0 for m in MODELS]
    dv = [1.0 if dq == k else 0.0 for k in range(4)]
    x = list(mv)
    for k in range(4):
        x.append(dv[k])
        x.extend(mv[j] * dv[k] for j in range(3))
    x.extend(1.0 if prev_size == v else 0.0 for v in (0.0, 1.5, 3.0, 7.0))
    x.extend(1.0 if prev_action == a else 0.0 for a in PREV_ACTIONS)
    t = float(t)
    x.extend([t, t * t / 10.0, 1.0 if t == 1 else 0.0, float(ninv)])
    x.extend(mv[j] * t for j in range(3))
    return np.array(x)


def multinomial_lr(C):
    """Multinomial logistic regression on every scikit-learn version: old versions (< 0.22)
    default to one-vs-rest, new ones (>= 1.7) no longer accept the multi_class argument."""
    import sklearn
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) < (1, 5):
        return LogisticRegression(C=C, max_iter=3000, solver="lbfgs", multi_class="multinomial")
    return LogisticRegression(C=C, max_iter=3000, solver="lbfgs")


class WorldModel:
    def __init__(self, steps_csv, seed=0):
        d = load_steps(steps_csv)
        self.dq = question_difficulty(d)
        d["dq"] = d["qid"].map(self.dq).fillna(1).astype(int)
        self.data = d
        self.clf, self.classes = {}, {}
        self.emp_step, self.emp_growth, self.obs_ok_rate, self.tool_mix = {}, {}, {}, {}
        self.init_ctx = d[d["t"] == 1].groupby("qid")["ctx_tokens_est"].median().to_dict()
        self.qtask = d.drop_duplicates("qid").set_index("qid")["task"].to_dict()
        for task, g in d.groupby("task"):
            clf = multinomial_lr(C=2.0)
            clf.fit(features(g), g["outcome"].values)
            self.clf[task] = clf
            self.classes[task] = list(clf.classes_)
            for (m, o), h in g.groupby(["model", "outcome"]):
                self.emp_step[(task, m, o)] = h[["step_completion_tokens", "step_mean_logprob"]].values
            tools = g[g["outcome"] == "TOOL"]
            for m, h in tools.groupby("model"):
                vc = h["step_action"].value_counts(normalize=True)
                self.tool_mix[(task, m)] = (list(vc.index), vc.values)
            for a, h in tools.groupby("step_action"):
                self.obs_ok_rate[(task, a)] = float(h["obs_ok"].mean())
                gr = h["ctx_growth"].dropna().values
                self.emp_growth[(task, a)] = gr[gr > 0] if (gr > 0).any() else np.array([150.0])
            inv = g[g["outcome"] == "INVALID"]["ctx_growth"].dropna().values
            self.emp_growth[(task, "invalid")] = inv[inv > 0] if (inv > 0).any() else np.array([60.0])
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def questions(self, task=None):
        qs = [q for q in self.dq if task is None or self.qtask.get(q) == task]
        return sorted(qs)

    def new_episode(self, qid):
        task = self.qtask[qid]
        return {"qid": qid, "task": task, "dq": self.dq.get(qid, 1), "t": 1,
                "prev_model_size_b": 0.0, "prev_action": "start", "prev_obs_ok": 1.0,
                "prev_mean_logprob": 0.0, "n_invalid_so_far": 0, "n_tool_fail_so_far": 0,
                "consec_invalid": 0, "ctx_tokens_est": float(self.init_ctx.get(qid, 450.0)),
                "done": False, "success": False, "termination": None}

    def outcome_probs(self, st, model):
        x = feature_vector(model, st["t"], st["prev_model_size_b"], st["prev_action"],
                           st["n_invalid_so_far"], st["dq"])
        clf = self.clf[st["task"]]
        z = clf.coef_ @ x + clf.intercept_
        z = np.exp(z - z.max())
        return dict(zip(self.classes[st["task"]], z / z.sum()))

    def step(self, st, model, commit_finish=True):
        """Samples one agent step with `model`. Mutates the state and returns step info.
        commit_finish=False implements the answer gate: if the model tries to give the final
        answer, the answer is NOT accepted, the state is left unchanged and st["gated"] is set,
        so the same step is regenerated by the large model."""
        task = st["task"]
        probs = self.outcome_probs(st, model)
        keys = list(probs)
        o = keys[self.rng.choice(len(keys), p=np.array([probs[k] for k in keys]))]
        emp = self.emp_step.get((task, model, o))
        if emp is None or len(emp) == 0:
            emp = self.emp_step.get((task, model, "TOOL"))
        ctok, lp = emp[self.rng.integers(len(emp))]
        info = {"model": model, "outcome": o, "prompt_tokens": st["ctx_tokens_est"],
                "completion_tokens": float(ctok), "mean_logprob": float(lp), "action": None}
        if o in ("FIN_OK", "FIN_BAD") and not commit_finish:
            info["action"] = "finish_proposed"
            st["gated"] = True
            return info
        st["gated"] = False
        # update state
        st["prev_model_size_b"] = SIZE[model]
        st["prev_mean_logprob"] = float(lp)
        if o in ("FIN_OK", "FIN_BAD"):
            st["done"], st["success"], st["termination"] = True, o == "FIN_OK", "finish"
            info["action"] = "finish"
            return info
        if o == "INVALID":
            info["action"] = "invalid"
            st["prev_action"], st["prev_obs_ok"] = "invalid", 0.0
            st["n_invalid_so_far"] += 1
            st["consec_invalid"] += 1
            growth = self.emp_growth[(task, "invalid")]
        else:
            names, w = self.tool_mix[(task, model)]
            a = names[self.rng.choice(len(names), p=w)]
            ok = self.rng.random() < self.obs_ok_rate.get((task, a), 0.9)
            info["action"] = a
            st["prev_action"], st["prev_obs_ok"] = a, float(ok)
            st["n_tool_fail_so_far"] += int(not ok)
            st["consec_invalid"] = 0
            growth = self.emp_growth[(task, a)]
        st["ctx_tokens_est"] = min(st["ctx_tokens_est"] + float(growth[self.rng.integers(len(growth))]), 2900.0)
        st["t"] += 1
        if st["consec_invalid"] >= MAX_CONSEC_INVALID:
            st["done"], st["termination"] = True, "format_fail"
        elif st["t"] > MAX_STEPS:
            st["done"], st["termination"] = True, "max_steps"
        return info
