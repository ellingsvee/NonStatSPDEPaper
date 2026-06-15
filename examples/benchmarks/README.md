# Benchmarks

Each script writes a CSV and a PDF under `output/`. Re-run with `--plot-only`
to regenerate plots from existing CSVs (see `export_all_plots.sh`).

Run one benchmark:

```bash
uv run python -m examples.benchmarks.benchmark_runtime_scaling
```

Regenerate every plot from cached CSVs:

```bash
bash examples/benchmarks/export_all_plots.sh
```

Export all benchmark CSVs to LaTeX tables (into `output/latex_tables/`):

```bash
uv run python -m examples.benchmarks.export_latex_tables
```

`benchmark_rspde_comparison.py` shells out to `rspde_iteration_benchmark.R`,
which requires R with the `Matrix` and `rSPDE` packages installed.
