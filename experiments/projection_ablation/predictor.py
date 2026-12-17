"""
predictor.py -- the model-conditioned remaining-work predictor used by the proposed scheduler.

Trained ONLY on real Ollama traces of the TRAIN questions, and ONLY on features a real
system can observe (no question difficulty).  For a candidate model m at the current state
it predicts:
    p_succ(m)  probability that the request finally succeeds if this step runs on m
    rem(m)     expected number of remaining steps, this one included

Two learners are provided:
    "gbm"  gradient-boosted trees (sklearn HistGradientBoosting)  -- more accurate, slower
    "lr"   logistic / ridge regression with model interactions      -- very fast
"""
import time
import numpy as np

def _hgb():
    """HistGradientBoosting is only needed for the optional 'gbm' learner. Older scikit-learn
    versions (< 1.0) keep it behind an experimental flag, very old ones do not have it."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    except ImportError:
        try:
            from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        except ImportError:
            return None
    return HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, mean_absolute_error, brier_score_loss

from world_model import MODELS, SIZE, PREV_ACTIONS

PHASE_FEATURES = False  # (explored) phase-aware model interactions -- no gain in simulation
STEP_EFFECT = False     # (explored, not used) logging-policy indicator
POLICY_CONDITIONED = False  # (explored) condition on the future model mix -- no gain in simulation

FEATURE_NAMES = (["task_hotpot", "t", "t1", "m_1.5", "m_3", "m_7", "pm_0", "pm_1.5", "pm_3", "pm_7"]
                 + [f"pa_{a}" for a in PREV_ACTIONS]
                 + ["prev_obs_ok", "prev_lp", "ninv", "nfail", "ctx_k"]
                 + [f"m{s}_x_{f}" for s in ("1.5", "3", "7") for f in ("t", "prev_lp", "task_hotpot", "ctx_k")])


def feat(task, t, model, prev_size, prev_action, prev_obs_ok, prev_lp, ninv, nfail, ctx, fixed=0.0,
         fut=(0.0, 0.0)):
    hot = 1.0 if task == "hotpot" else 0.0
    mv = [1.0 if model == m else 0.0 for m in MODELS]
    x = [hot, float(t), 1.0 if t == 1 else 0.0] + mv
    if STEP_EFFECT:
        # logging-policy indicator. In the 'fixed' traces the model chosen now is also used for every
        # later step, so its label mixes the effect of THIS step with the effect of all later steps.
        # Training with this indicator and predicting with fixed=0 isolates the effect of the current
        # step's model (the rest of the trajectory being chosen independently, as in the random traces).
        x += [fixed] + [fixed * v for v in mv]
    if POLICY_CONDITIONED:
        # share of the 3B / 7B model among the steps that FOLLOW this one. In training it is read
        # from the logged trajectory; at run time it is the share the scheduler itself has been using,
        # so the prediction answers "m now, and my usual policy afterwards".
        f3, f7 = fut
        x += [f3, f7] + [v * f3 for v in mv] + [v * f7 for v in mv]
    x += [1.0 if prev_size == v else 0.0 for v in (0.0, 1.5, 3.0, 7.0)]
    x += [1.0 if prev_action == a else 0.0 for a in PREV_ACTIONS]
    ctxk = ctx / 1000.0
    x += [float(prev_obs_ok), float(prev_lp), float(ninv), float(nfail), ctxk]
    for j in range(3):
        x += [mv[j] * t, mv[j] * prev_lp, mv[j] * hot, mv[j] * ctxk]
    if PHASE_FEATURES:
        # phase-aware interactions: how useful each model is depends on WHERE the agent is in its
        # trajectory (first planning step, after a search, after reading a page/calculating, ...)
        t1 = 1.0 if t == 1 else 0.0
        pa = [1.0 if prev_action == a else 0.0 for a in PREV_ACTIONS]
        for j in range(3):
            x += [mv[j] * t1] + [mv[j] * v for v in pa[1:]] + [mv[j] * hot * t1]
    return x


def future_mix(d):
    """For each step row: share of 3B and 7B among the later steps of the same episode.
    Steps with nothing after them get the share of the current step's model (a neutral value)."""
    d = d.sort_values(["key", "t"])
    f3, f7 = {}, {}
    for key, g in d.groupby("key", sort=False):
        ms = list(g["model"])
        for i, idx in enumerate(g.index):
            rest = ms[i + 1:] or [ms[i]]
            f3[idx] = sum(m == "qwen2.5:3b" for m in rest) / len(rest)
            f7[idx] = sum(m == "qwen2.5:7b" for m in rest) / len(rest)
    return f3, f7


def rows_from_df(d, as_deployed=False):
    f3, f7 = future_mix(d)
    X = [feat(r.task, r.t, r.model, r.prev_model_size_b, r.prev_action, r.prev_obs_ok,
              r.prev_mean_logprob, r.n_invalid_so_far, r.n_tool_fail_so_far, r.ctx_tokens_est,
              1.0 if (r.policy == "fixed" and not as_deployed) else 0.0, (f3[r.Index], f7[r.Index]))
         for r in d.itertuples()]
    return np.array(X)


def split_questions(d, test_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    train, test = set(), set()
    for task, g in d.groupby("task"):
        qs = np.array(sorted(g["qid"].unique()))
        rng.shuffle(qs)
        k = int(round(len(qs) * test_frac))
        test.update(qs[:k])
        train.update(qs[k:])
    return train, test


class Predictor:
    def __init__(self, kind="lr"):
        self.kind = kind

    def fit(self, d):
        X = rows_from_df(d)
        ys, yr = d["episode_success"].values, d["remaining_steps"].values.astype(float)
        if self.kind == "gbm" and _hgb() is None:
            print("  (this scikit-learn has no HistGradientBoosting -- using the 'lr' learner instead)")
            self.kind = "lr"
        if self.kind == "gbm":
            HistGradientBoostingClassifier, HistGradientBoostingRegressor = _hgb()
            self.cs = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                     l2_regularization=1.0, random_state=0).fit(X, ys)
            self.rr = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                    l2_regularization=1.0, random_state=0).fit(X, yr)
        else:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
            Z = (X - self.mu) / self.sd
            self.cs = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(Z, ys)
            self.rr = Ridge(alpha=1.0).fit(Z, yr)
            self.wc, self.bc = self.cs.coef_[0], self.cs.intercept_[0]
            self.wr, self.br = self.rr.coef_, self.rr.intercept_
        return self

    def predict_matrix(self, X):
        X = np.asarray(X, dtype=float)
        if self.kind == "gbm":
            return self.cs.predict_proba(X)[:, 1], np.maximum(1.0, self.rr.predict(X))
        Z = (X - self.mu) / self.sd
        p = 1.0 / (1.0 + np.exp(-(Z @ self.wc + self.bc)))
        r = np.maximum(1.0, Z @ self.wr + self.br)
        return p, r

    def predict_state(self, st, models=MODELS, fut=None):
        """st: agent state. fut: (share 3B, share 7B) the caller expects for the remaining steps;
        None = same model as the current step (the 'commit to this model' assumption).
        Returns {model: (p_succ, rem_steps)}."""
        def f(m):
            if fut is not None:
                return fut
            return (1.0 if m == "qwen2.5:3b" else 0.0, 1.0 if m == "qwen2.5:7b" else 0.0)
        X = [feat(st["task"], st["t"], m, st["prev_model_size_b"], st["prev_action"], st["prev_obs_ok"],
                  st["prev_mean_logprob"], st["n_invalid_so_far"], st["n_tool_fail_so_far"],
                  st["ctx_tokens_est"], 0.0, f(m)) for m in models]
        p, r = self.predict_matrix(X)
        return {m: (float(p[i]), float(r[i])) for i, m in enumerate(models)}


def evaluate(pred, d):
    X = rows_from_df(d)
    p, r = pred.predict_matrix(X)
    y, yr = d["episode_success"].values, d["remaining_steps"].values
    base_r = np.full_like(yr, fill_value=yr.mean(), dtype=float)
    return {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "mae_rem": mean_absolute_error(yr, r), "mae_rem_baseline": mean_absolute_error(yr, base_r),
            "n": len(d)}


def model_ranking_accuracy(pred, d):
    """How often the predictor ranks the models' final success in the right order at step 1,
    measured on questions where the fixed-policy outcomes of the models differ."""
    fx = d[(d["policy"] == "fixed") & (d["t"] == 1)]
    ok = tot = 0
    for qid, g in fx.groupby("qid"):
        if g["episode_success"].nunique() < 2:
            continue
        X = rows_from_df(g)
        p, _ = pred.predict_matrix(X)
        y = g["episode_success"].values
        for i in range(len(g)):
            for j in range(len(g)):
                if y[i] > y[j]:
                    tot += 1
                    ok += p[i] > p[j]
    return ok / max(tot, 1)
