# Remaining-work and queue projection ablation

Run python experiment.py then python analyze.py for replication. Run python confirm.py then python extra_analysis.py for the separate additional seeds. Use Python 3.12 with requirements.txt. No GPU needed. The source of the score variants is schedulers.py. Other simulator and predictor modules are unchanged. Analysis checks original full and myopic means against the bundled E5 reference for eight metrics. The design uses the original simulator fitted on all logs, a predictor fitted only on 210 training questions, and the 90-question evaluation pool. Additional seeds change simulated arrivals and trajectories, not the underlying questions or learned environment.

Let B denote network plus service time, W estimated wait, c cost, e energy, R the predicted remaining steps for the candidate, H=2.678 the step-weighted mean residual length on training data, and A the arithmetic mean of the three predictions at this state. Projected latency is h B + q W. Projected cost and energy are h c and h e. Deadline overrun uses the same projected latency. All variants retain per-model success prediction, escalation, virtual queue and the same initial weights. Myopic here refers to the penalty alone.

| mode | h | q |
|---|---|---|
|full|R|R|
|myopic|1|1|
|queue|1|R|
|nonqueue|R|1|
|fixed_queue|1|H|
|fixed|H|H|
|shared|A|A|

Shared removes candidate specificity from the horizon at decision time. It still uses state information and candidate-specific success probabilities. These tests do not switch off model-dependent dynamics in the environment.

Rates 1 and 4 requests/s, seeds 1–5. After inspecting this run we added seeds 101–120 at 4 only. Files starting with extra_ report this follow-up separately. Each run uses 1,500 arrivals with the first 150 excluded, beta 0.65, V 1 and deadline 12 s. Summary reports means and two-sided 95% Student t half-widths. Contrasts report full minus control, except interaction = full - queue - nonqueue + myopic. Pairing aligns arrival streams by seed, not every outcome. Intervals are descriptive and unadjusted for multiple comparisons. The unit is one run. P95 is averaged across runs. Cost is USD per 1,000 requests and energy is J per request.
