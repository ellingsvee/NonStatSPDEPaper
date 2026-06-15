# Real-data SPDE case study

Two datasets, defined in `specs/`:

- `precip` — precipitation
- `sinmod` — SINMOD salinity

Each spec runs a per-model **full fit** (on every realization) and a
**leave-one-realization-out CV** evaluation (RMSE/CRPS for several `n_obs`
subsets of the held-out realization).

## On a slurm cluster

See [`slurm/README.md`](slurm/README.md). Short version:

```bash
bash examples/real_data/slurm/submit_case_study.sh precip
bash examples/real_data/slurm/submit_case_study.sh sinmod
```

This submits the full and CV arrays in parallel and a merge/analyze job
afterwards.

## Locally

Run the cluster CLI directly (single task at a time):

```bash
uv run python -m examples.real_data.cluster --spec precip run-task --kind full --task-id 0
uv run python -m examples.real_data.cluster --spec precip run-task --kind cv   --task-id 0
uv run python -m examples.real_data.cluster --spec precip merge
uv run python -m examples.real_data.cluster --spec precip analyze
```

Or run everything serially in one process (smoke testing):

```bash
uv run python -m examples.real_data.case_study --spec precip --quick
```

## Outputs

Under `<output_root>/<spec>/` (default `examples/real_data/output/<spec>/`):

- `fits/full/<model>/{fit.pkl,metrics.csv}` — full-fit shards.
- `case_study_cv/shards/<model>/realization_<r>/{fit.pkl,scores.csv,parameters.csv}` — CV shards.
- `case_study_cv/{scores_raw,fit_parameters,scores_summary}.csv` — merged CSVs.
- `analysis/` — plots, full-fit parameter table, CV parameter summary.
