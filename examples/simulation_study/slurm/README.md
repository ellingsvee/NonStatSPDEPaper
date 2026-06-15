# Slurm Simulation Study

This directory runs one Slurm array task per `(sweep_value, model)` combination.
Each task loops over all repetitions for that combination and writes one CSV
shard under `examples/simulation_study/output/slurm/<experiment>/tasks/`. A
dependent merge job combines those shards into the normal
`examples/simulation_study/output/<experiment>.csv` file and writes the score
plots beside it.

For example, `3` sweep values, `4` models, and `20` reps submits `12` array
tasks. Each task runs `20` fits. This is usually friendlier to a shared cluster
than submitting `240` separate short jobs.

## Configure experiments

Edit the spec referenced by each experiment under
`examples/simulation_study/specs/<spec_name>.json` for the scenario settings:

- true data-generating parameters in `true`
- data sizes and seeds in `data`
- rational approximation and fit model details in `fit`
- initialization, priors, penalties, optimization, and plotting settings

Edit `examples/simulation_study/experiments.json` for the sweep plan:

- `sweep_values`
- `n_reps`
- `models`, if you only want a subset
- `sweep_name`, using either a short alias such as `n_obs`, `sigmae`, `m`, or
  `lr`, or a dotted spec path such as `optimization.max_iter` or `true.nu`
- `spec_name`, which points to a file under `examples/simulation_study/specs/`

The array size is computed from this experiment configuration, so the Slurm scripts
do not need to be edited when you add sweep values or models.

`examples/simulation_study/frac_non_stat.py` is only a local convenience entry
point. It loads the same `experiments.json` file and runs the listed studies
without Slurm.

For example:

```json
[
  {
    "name": "sweep_n_obs",
    "sweep_name": "n_obs",
    "sweep_values": [50, 500, 1000],
    "n_reps": 20,
    "models": ["frac_non_stat", "frac_stat"],
    "spec_name": "non_stationary"
  }
]
```

## Submit

From the repository root, submit the full `sweep_n_obs` analysis with:

```bash
bash examples/simulation_study/slurm/submit_sweep.sh sweep_n_obs
```

Use this after setting the desired `sweep_values` and `n_reps` in
`examples/simulation_study/experiments.json`. For example, with
`sweep_values=[50, 500, 1000]`, `n_reps=20`, and the four default models, this
submits `12` grouped array tasks, with at most `4` running at once.

By default, intermediate Slurm shards and logs go under
`examples/simulation_study/output/slurm`, and at most `4` array tasks run at the
same time.

Override `OUTPUT_ROOT` only if you want logs and task shards somewhere else,
for example on cluster scratch storage:

```bash
OUTPUT_ROOT=/scratch/$USER/fracnonstatspde/slurm \
  bash examples/simulation_study/slurm/submit_sweep.sh sweep_n_obs
```

Override `MAX_RUNNING` only if you want a different Slurm array concurrency cap:

```bash
MAX_RUNNING=2 bash examples/simulation_study/slurm/submit_sweep.sh sweep_n_obs
```

## Slurm details

Usually, submit through `submit_sweep.sh`. It writes the manifest, submits the
array job, and submits a dependent merge/plot job. You only call
`run_array.sbatch` directly if you are debugging one array task.

Each `run_array.sbatch` allocation is for one Slurm array element, not for the
entire sweep. In this workflow one array element means:

```text
one sweep value x one model x all repetitions for that pair
```

So the `--time`, `--mem`, `--cpus-per-task`, and GPU request in
`run_array.sbatch` must be large enough for all repetitions of one
`(sweep_value, model)` pair. The full sweep consumes that allocation once per
array task, with at most `MAX_RUNNING` tasks active at the same time.

Put cluster resource requests for the fitting jobs in
`examples/simulation_study/slurm/run_array.sbatch`. These are the lines to edit:

```bash
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
```

Use `--gres=gpu:1` when JAX should run the fit on GPU. If you want CPU-only
runs, remove the GPU request and change the JAX platform setting in
`examples/simulation_study/runner.py`.

Add cluster-specific fields there as needed, for example:

```bash
#SBATCH --partition=gpu
#SBATCH --account=<your-account>
```

Put resource requests for the lightweight merge/plot job in
`examples/simulation_study/slurm/merge_and_plot.sbatch`, for example its
`--time`, `--cpus-per-task`, and `--mem` lines. This job does not request a GPU.

If your cluster requires modules or environment setup, add those commands in the
marked setup block in both `.sbatch` files:

```bash
# module purge
# module load CUDA
# module load Python
```

## Inspect and recover

Write a task manifest without submitting jobs:

```bash
uv run python -m examples.simulation_study.cluster --experiment sweep_n_obs manifest
```

Show one task:

```bash
uv run python -m examples.simulation_study.cluster \
  --experiment sweep_n_obs \
  describe-task \
  --task-id 0
```

The manifest maps Slurm array indices to the corresponding sweep value, model,
and repetition range. It is written automatically during submission and is only
for inspection/debugging. Use `task_id_0_based` when passing `--task-id`.

Rerun one failed task manually:

```bash
uv run python -m examples.simulation_study.cluster \
  --experiment sweep_n_obs \
  run-task \
  --task-id 0 \
  --overwrite
```

Merge and plot after all shards exist:

```bash
uv run python -m examples.simulation_study.cluster \
  --experiment sweep_n_obs \
  merge
```
