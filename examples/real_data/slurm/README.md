# Real-data slurm workflow

Each spec (`precip`, `sinmod`) is submitted independently. Two array jobs run
in parallel:

- **full** — one array task per model, fits on every realization.
- **cv** — one array task per `(model, realization)`. Within each task the
  scores CSV is rewritten after every `n_obs` value, so a killed/timed-out job
  preserves all completed predictions.

A small **merge/analyze** job runs after both arrays (with `afterany`, so
partial results are still aggregated).

## Submit

```bash
bash examples/real_data/slurm/submit_case_study.sh precip
bash examples/real_data/slurm/submit_case_study.sh sinmod
```

Override array concurrency:

```bash
MAX_RUNNING=8 bash examples/real_data/slurm/submit_case_study.sh precip
```

Submit only one stage:

```bash
bash examples/real_data/slurm/submit_case_study.sh precip full
bash examples/real_data/slurm/submit_case_study.sh precip cv
bash examples/real_data/slurm/submit_case_study.sh precip analyze
```

## Generate plots

The `analyze` stage writes plots and summary tables under
`<output_root>/<spec>/analysis/`. To re-run analysis without resubmitting:

```bash
uv run python -m examples.real_data.cluster --spec precip analyze
uv run python -m examples.real_data.cluster --spec sinmod analyze
```

## Inspect / rerun individual tasks

```bash
uv run python -m examples.real_data.cluster --spec precip manifest --kind cv
uv run python -m examples.real_data.cluster --spec precip describe-task --kind cv --task-id 0
uv run python -m examples.real_data.cluster --spec precip run-task --kind cv --task-id 0 --overwrite
```

`--time`, `--mem`, and `--gres` for the fitting jobs live in
`run_array.sbatch`; they apply per array element. The merge job's resources
live in `merge_and_analyze.sbatch`.
