# Simulation study

Fits each model to synthetic data over a swept parameter (sample size,
smoothness, number of realizations, ...) and scores RMSE/CRPS/log-score.

## Configure

- `specs/*.json` — data-generating + fit settings for one scenario.
- `experiments.json` — the list of sweeps to run (name, swept parameter,
  values, reps, spec, optional model subset).

## Run one experiment locally (resumable)

```bash
bash examples/simulation_study/run_local.sh <experiment_name>
```

Results are appended to `output/<experiment>.csv` after every rep; re-running
resumes, `--fresh` starts over, `--no-plot` skips plotting. Run all experiments
in `experiments.json` sequentially with:

```bash
uv run python -m examples.simulation_study.frac_non_stat
```

## Run on Slurm

See [`slurm/README.md`](slurm/README.md):

```bash
bash examples/simulation_study/slurm/submit_sweep.sh <experiment_name>
```

## Inspect / plot

```bash
# estimate runtime before launching a sweep
uv run python -m examples.simulation_study.benchmark <experiment_name>
# fit a single config and visualize it
uv run python -m examples.simulation_study.fit_single --spec non_stationary
# LaTeX parameter table from a results CSV
uv run python -m examples.simulation_study.param_table output/<experiment>.csv
```

## Outputs

Under `output/`: `<experiment>.csv` (per-rep scores), score plots beside it,
and Slurm shards/logs under `output/slurm/`.
