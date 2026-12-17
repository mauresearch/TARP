"""Check the packaged source and the basic simulation without a model server."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIMULATION = ROOT / "simulation"
sys.path.insert(0, str(SIMULATION))

from predictor import Predictor, split_questions
from schedulers import StaticRouter, TARP
from sim import SimConfig, Simulator
from world_model import WorldModel


def main():
    sources = sorted(ROOT.rglob("*.py"))
    for path in sources:
        compile(path.read_bytes(), str(path), "exec")
    print(f"Source syntax checked: {len(sources)} files")

    world = WorldModel(str(SIMULATION / "data" / "steps.csv"))
    train, test = split_questions(world.data, test_frac=0.3, seed=0)
    assert len(train) == 210 and len(test) == 90 and not train & test

    predictor = Predictor("lr").fit(world.data[world.data["qid"].isin(train)])
    questions = {
        task: [qid for qid in sorted(test) if world.qtask[qid] == task]
        for task in ("gsm8k", "hotpot")
    }
    policies = [TARP(predictor, beta=0.65), StaticRouter(predictor)]
    for policy in policies:
        result = Simulator(
            world,
            policy,
            questions,
            SimConfig(arrival_rate=1.0, n_requests=60, seed=1),
        ).run()
        assert result["requests"] == 54
        assert 0.0 <= result["goodput"] <= result["success_rate"] <= 1.0
        for metric in ("cost_per_1k_req", "energy_per_req_J", "p95_latency"):
            assert math.isfinite(result[metric]) and result[metric] >= 0.0
        print(f"{policy.name}: simulation smoke test passed")

    archive = ROOT / "experiments" / "real_fsd" / "reference_results"
    matches = {}
    for policy in ("Static-FSD", "TARP-FSD"):
        records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((archive / policy).glob("*.json"))
        ]
        assert len(records) == len({e["qid"] for e in records}) == 300
        assert all(e["models_used"][0] == "qwen2.5:3b" and e["tiers_used"][0] == "fog"
                   for e in records)
        matches[policy] = {e["qid"] for e in records}
        assert sum(bool(e["success"]) for e in records) == (
            179 if policy == "Static-FSD" else 192
        )
    assert matches["Static-FSD"] == matches["TARP-FSD"]
    print("Archived matched-control records checked.")
    print("All smoke checks passed. No live-model inference was performed.")


if __name__ == "__main__":
    main()
