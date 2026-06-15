"""Run a single experiment sequentially on the local machine.

Designed to be launched from a tmux session per experiment:

    uv run python -m examples.simulation_study.run_local <experiment_name>

Behavior:
- Each repetition is appended to ``<output_dir>/<experiment>.csv`` immediately
  after it finishes, so an interrupted run keeps every completed rep.
- Re-running the same command resumes: reps already in the CSV are skipped.
  Pass ``--fresh`` to start over.
- After all tasks finish, plots are generated next to the CSV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from examples.simulation_study.experiments import get_experiment
from examples.simulation_study.runner import (
    ExperimentConfig,
    _csv_append,
    _safe_run_single,
    task_grid,
)


def _completed_keys(csv_path: Path) -> set[tuple[str, str, str]]:
    """Return the (model, sweep_value, rep) triples already present in the CSV."""
    if not csv_path.exists():
        return set()
    keys: set[tuple[str, str, str]] = set()
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("error"):
                continue
            keys.add(
                (
                    str(row.get("model", "")),
                    str(row.get("sweep_value", "")),
                    str(row.get("rep", "")),
                )
            )
    return keys


def run_experiment_local(
    exp: ExperimentConfig,
    *,
    fresh: bool = False,
    plot: bool = True,
) -> Path:
    out_csv = exp.output_dir / f"{exp.name}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if fresh and out_csv.exists():
        out_csv.unlink()

    completed = _completed_keys(out_csv)
    tasks = task_grid(exp)

    pending: list[dict] = []
    for t in tasks:
        key = (t["spec"].name, str(t["sweep_value"]), str(t["rep"]))
        if key not in completed:
            pending.append(t)

    skipped = len(tasks) - len(pending)
    print(
        f"[{exp.name}] {len(tasks)} tasks total, "
        f"{skipped} already done, {len(pending)} to run -> {out_csv}"
    )

    for i, t in enumerate(pending, start=1):
        row = _safe_run_single(t)
        _csv_append(out_csv, [row])
        tag = row.get("model", "?")
        err = row.get("error")
        if err:
            msg = f"error: {err}"
        else:
            rmse = row.get("rmse")
            msg = f"rmse={rmse:.4f}" if isinstance(rmse, (int, float)) else "ok"
        print(
            f"  [{i}/{len(pending)}] {tag} "
            f"sv={row.get('sweep_value')} rep={row.get('rep')} {msg}"
        )

    print(f"[{exp.name}] done -> {out_csv}")

    if plot:
        from examples.simulation_study.visualization import plot_all_scores

        print(f"[{exp.name}] plotting...")
        plot_all_scores(out_csv, save_dir=out_csv.parent)
        print(f"[{exp.name}] plots written to {out_csv.parent}")

    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment name from experiments.json")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete any existing CSV and start over (default: resume).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plot generation after the run finishes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the experiment's output directory.",
    )
    args = parser.parse_args()

    exp = get_experiment(args.experiment)
    if args.output_dir is not None:
        exp.output_dir = args.output_dir

    run_experiment_local(exp, fresh=args.fresh, plot=not args.no_plot)


if __name__ == "__main__":
    main()
