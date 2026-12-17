# TARP: Trajectory-Aware Routing and Placement

Research code and reproducibility artifacts for **Trajectory-Aware Joint Model
Routing and Placement for Agentic LLM Workflows in the Edge–Fog–Cloud Continuum**,
by Mohammadreza Ramezanpour and Reihaneh Khorsand.

TARP jointly selects a model and an execution node for each step of a multi-step
LLM agent. A learned predictor estimates eventual task success and remaining work.
The dispatcher combines these estimates with modeled latency, cost, energy,
deadline overrun, and a virtual success-deficit queue.

The repository contains the trace-collection pipeline, discrete-event simulator,
original evaluation, additional experiments, and archived real-model records.

## Requirements

- Python 3.12 (the simulation experiments were run with Python 3.12).
- NumPy, pandas, scikit-learn, SciPy, Matplotlib, and Requests.
- Ollama and the Qwen2.5-Instruct models (1.5B, 3B, 7B, Q4_K_M) for live-model
  executions only. Simulation and offline analysis do not require a GPU or a
  model server.

Install dependencies in a dedicated Python environment from the repository root:

```bash
python -m pip install -r requirements.txt
python simulation/check_env.py
python tests/smoke_test.py
```

For Spyder, install the requirements into the Python environment used by its
IPython console. Open the desired script and press F5. The live-model scripts
have editable settings near the top of the file.

## Repository layout

```text
TARP/
├── simulation/              # Original simulator, predictors and evaluation
│   ├── data/                # Agent traces, questions and retrieval corpus
│   ├── traces/              # Historical live-model validation records
│   ├── results/             # Reference evaluation tables
│   └── figures/             # Reference plots
├── trace_collection/        # Data preparation, model setup and agent execution
├── experiments/             # Additional reproducibility studies
├── tests/                   # Non-destructive smoke test
├── licenses/                # Third-party license notices
├── DATA_LICENSES.md
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## 1. Original simulation

```bash
python simulation/run_experiments.py
```

The default settings reproduce the full evaluation (E0–E6):

| ID | Experiment |
|---|---|
| E0 | Behavior-model validation |
| E1 | Remaining-work predictor accuracy |
| E2 | Main scheduler comparison |
| E3 | Arrival-rate sweep |
| E4 | Success–cost frontiers |
| E5 | Scheduler ablation |
| E6 | Success-target and Lyapunov-weight sensitivity |

The script writes CSV files to `simulation/results/` and figures to
`simulation/figures/`. The complete run involves multiple seeds and can take
substantial time. For a quick test, set `QUICK = True` in
`simulation/run_experiments.py`. Quick-mode results are not the reported
evaluation; use a separate working copy if preserving the distributed CSV files.

### Core modules

| Module | Purpose |
|---|---|
| `agent_trace.py` | ReAct execution, model backend, retrieval, calculator and answer scoring |
| `world_model.py` | Data-driven model of agent trajectories |
| `predictor.py` | Conditional task-success and remaining-step estimates |
| `sim.py` | Discrete-event edge–fog–cloud infrastructure |
| `schedulers.py` | TARP, comparison policies and ablations |
| `validate_real.py` | Live-model policy validation and trace summaries |

## 2. Additional experiments

Each directory is self-contained: it includes the exact simulation/model
implementation and data inputs used for that study. This avoids mixing
experiment-specific scheduler variants or accidentally changing historical
configurations. Identical source files are intentionally retained across these
snapshots.

Run the commands below from the **corresponding directory**. Per-study README
files describe the seeds, train/test protocol, estimands, and output columns.

| Study | Directory under `experiments/` | Entry points (in order) |
|---|---|---|
| Cross-validation | `cross_validation` | `python validate.py` |
| Adaptive-policy calibration | `adaptive_calibration` | `python audit.py` |
| Extended baselines | `extended_baselines` | `python run.py`, `python check.py` |
| Projection ablation | `projection_ablation` | `python experiment.py`, `python analyze.py`, `python confirm.py`, `python extra_analysis.py` |
| Virtual-queue stress | `virtual_queue` | `python stability.py` |
| Deadlines, task outcomes, energy | `deadline_energy` | `python study.py`, `python contrasts.py` |
| Feature importance and scaling | `predictor_scaling` | `python importance.py`, `python timing.py` |
| Network and cache sensitivity | `network_cache` | `python network.py` |
| Horizon and matched-success analysis | `matched_success` | `python experiment.py`, `python analyze.py`, `python audit.py` |
| Real first-step-matched control | `real_fsd` | `python run_static_fsd.py` (Ollama required; see its README) |

The process-pool experiments use seven workers, as in the reference runs.
Run these scripts as standalone processes from a terminal or a dedicated
Spyder console. Do not launch multiple copies that write to the same output
directory. The study-specific reference result files are included so the
reported analyses can be inspected without rerunning all simulations.

## 3. Live-model evaluation

The trace-driven simulation does not invoke live models. To collect or rerun
real trajectories, start Ollama and register the original local GGUF models
using the model names:

```text
qwen2.5:1.5b
qwen2.5:3b
qwen2.5:7b
```

The model registration script `trace_collection/install_models.py` documents
the original model files and names. Model weights are not bundled.

The historical evaluation records are already provided at
`simulation/traces/validation_v1.jsonl`. To rebuild the historical summary
without new model calls, set `SUMMARY_ONLY = True` in
`simulation/validate_real.py` and run the script. To execute live-model
validation instead, set `SUMMARY_ONLY = False` and `BACKEND = "ollama"`.
The original runner skips completed records; use a fresh working copy and
move the archived trace out of its output location if you want a fully fresh run.

For the matched 3B-first-step comparison, see
[`experiments/real_fsd/README.md`](experiments/real_fsd/README.md). That
directory includes the historical reference and the separate matched fresh
result snapshot. To rerun both policies under the same local model installation,
set `RERUN_TARP_FSD = True` in `run_static_fsd.py`.

## 4. Workload and measurement conventions

The original trace collection comprises 1,500 ReAct episodes and 5,612 model
calls on 300 distinct HotpotQA and GSM8K questions. Question-level splits
prevent the same logged question from appearing in predictor training and
held-out evaluation.

The infrastructure is a modeled edge–fog–cloud continuum. Real-model
experiments observe generated answers, tokens and inference durations;
distributed latency, pricing and compute energy are estimated with the
infrastructure model. A mock backend is provided only for software checks,
not for empirical model results.

- Task success: fraction of correctly completed requests.
- Goodput: fraction of all requests answered correctly within the deadline.
- Cost: modeled USD per 1,000 requests.
- Energy: modeled busy-slot compute joules per request.
- Latency and deadlines: seconds.

Seed-level results and uncertainty intervals are conditional on each
experiment's configuration and fitted environment. The archived real-model
comparison reports task-specific outcomes and both favorable and unfavorable
resource trade-offs.

## Citation and license

If you use this software, please cite the accompanying manuscript using the
author and title information in [CITATION.cff](CITATION.cff). No DOI or
publication status is asserted here.

The original TARP software is distributed under the [MIT License](LICENSE).
HotpotQA and GSM8K retain their upstream licenses; see
[DATA_LICENSES.md](DATA_LICENSES.md) for attribution and notices.
