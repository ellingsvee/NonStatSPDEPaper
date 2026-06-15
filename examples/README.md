# Examples

Three self-contained studies, each runnable locally or on a Slurm cluster. Shared data-generation helpers live in `setup.py`.

- `simulation_study/` — synthetic sweeps over sample size, smoothness, model type, etc. See [`simulation_study/README.md`](simulation_study/README.md).
- `real_data/` — precipitation and SINMOD salinity case studies, with leave-one-realization-out CV. See [`real_data/README.md`](real_data/README.md).
- `benchmarks/` — runtime, memory, accuracy, and rSPDE comparison benchmarks. See [`benchmarks/README.md`](benchmarks/README.md).

All commands are run from the repository root with `uv run`.
