"""Slurm-friendly entry points for the simulation study.

The Slurm workflow writes one CSV shard per array task and merges those shards
after the array has completed. This avoids concurrent writes to a shared CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from examples.simulation_study.experiments import get_experiment
from examples.simulation_study.experiments import load_experiments
from examples.simulation_study.runner import (
    ExperimentConfig,
    _csv_append,
    _safe_run_single,
)

DEFAULT_CLUSTER_OUTPUT = Path("examples/simulation_study/output/slurm")


def _experiment(name: str) -> ExperimentConfig:
    return get_experiment(name)


def _task_dir(output_root: Path, exp: ExperimentConfig) -> Path:
    return output_root / exp.name / "tasks"


def _task_path(output_root: Path, exp: ExperimentConfig, task_id: int) -> Path:
    return _task_dir(output_root, exp) / f"task_{task_id:06d}.csv"


def _coerce_task_id(task_id: int, n_tasks: int) -> int:
    if 0 <= task_id < n_tasks:
        return task_id
    raise IndexError(f"Task id {task_id} outside valid range 0-{n_tasks - 1}")


def grouped_task_grid(exp: ExperimentConfig) -> list[dict]:
    """Return Slurm-sized tasks: one sweep value and one model, all reps."""
    return [
        dict(sweep_idx=i, sweep_value=v, spec=spec, exp=exp)
        for i, v in enumerate(exp.sweep_values)
        for spec in exp.models
    ]


def task_count(experiment: str) -> int:
    return len(grouped_task_grid(_experiment(experiment)))


def experiment_names() -> list[str]:
    return [exp.name for exp in load_experiments()]


def write_manifest(experiment: str, output_root: Path) -> Path:
    exp = _experiment(experiment)
    tasks = grouped_task_grid(exp)
    manifest = output_root / exp.name / "manifest.csv"
    rows: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        rows.append(
            {
                "task_id_0_based": i,
                "task_id_1_based": i + 1,
                "experiment": exp.name,
                "sweep_name": exp.sweep_name,
                "sweep_value": task["sweep_value"],
                "rep_start": 0,
                "rep_stop_exclusive": exp.n_reps,
                "n_reps": exp.n_reps,
                "model": task["spec"].name,
            }
        )
    if manifest.exists():
        manifest.unlink()
    _csv_append(manifest, rows)
    return manifest


def describe_task(experiment: str, task_id: int) -> dict[str, Any]:
    exp = _experiment(experiment)
    tasks = grouped_task_grid(exp)
    idx = _coerce_task_id(task_id, len(tasks))
    task = tasks[idx]
    return {
        "task_id": idx,
        "experiment": exp.name,
        "sweep_name": exp.sweep_name,
        "sweep_value": task["sweep_value"],
        "rep_start": 0,
        "rep_stop_exclusive": exp.n_reps,
        "n_reps": exp.n_reps,
        "model": task["spec"].name,
    }


def run_task(
    experiment: str,
    task_id: int,
    output_root: Path,
    overwrite: bool,
    rep_start: int = 0,
    max_reps: int | None = None,
) -> Path:
    exp = _experiment(experiment)
    tasks = grouped_task_grid(exp)
    idx = _coerce_task_id(task_id, len(tasks))
    out = _task_path(output_root, exp, idx)
    if out.exists() and not overwrite:
        print(f"Task {idx} already exists, leaving it unchanged: {out}")
        return out

    task = tasks[idx]
    if rep_start < 0:
        raise ValueError("--rep-start must be non-negative")
    if rep_start >= exp.n_reps:
        raise ValueError(f"--rep-start must be smaller than n_reps={exp.n_reps}")
    rep_stop = exp.n_reps if max_reps is None else min(exp.n_reps, rep_start + max_reps)
    if rep_stop <= rep_start:
        raise ValueError("--max-reps must be positive")

    print(
        f"[{exp.name}] task {idx + 1}/{len(tasks)} "
        f"model={task['spec'].name} {exp.sweep_name}={task['sweep_value']} "
        f"reps={rep_start}..{rep_stop - 1}"
    )
    rows = []
    for rep in range(rep_start, rep_stop):
        row = _safe_run_single({**task, "rep": rep})
        rows.append(row)
        if row.get("error"):
            print(f"  rep={rep} error: {row['error']}")
        else:
            print(f"  rep={rep} rmse={row.get('rmse'):.4f}")
    if out.exists():
        out.unlink()
    _csv_append(out, rows)
    n_errors = sum(1 for row in rows if row.get("error"))
    if n_errors:
        print(f"[{exp.name}] task {idx} finished with {n_errors} errors -> {out}")
    else:
        print(f"[{exp.name}] task {idx} done -> {out}")
    return out


def merge_results(experiment: str, output_root: Path, plot: bool) -> Path:
    exp = _experiment(experiment)
    tasks = grouped_task_grid(exp)
    task_dir = _task_dir(output_root, exp)
    missing = [
        i for i in range(len(tasks)) if not _task_path(output_root, exp, i).exists()
    ]
    if missing:
        preview = ", ".join(str(i) for i in missing[:20])
        suffix = "" if len(missing) <= 20 else f", ... ({len(missing)} missing)"
        raise FileNotFoundError(f"Missing task CSVs: {preview}{suffix}")

    rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    seen: set[str] = set()
    for i in range(len(tasks)):
        with _task_path(output_root, exp, i).open(newline="") as f:
            reader = csv.DictReader(f)
            for name in reader.fieldnames or []:
                if name not in seen:
                    seen.add(name)
                    fieldnames.append(name)
            rows.extend(reader)

    out_csv = exp.output_dir / f"{exp.name}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"[{exp.name}] merged {len(rows)} rows from {task_dir} -> {out_csv}")
    if plot:
        from examples.simulation_study.visualization import plot_all_scores

        print("Plotting scores...")
        plot_all_scores(out_csv, save_dir=out_csv.parent)
        print(f"[{exp.name}] plots written to {out_csv.parent}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CLUSTER_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("count")
    sub.add_parser("list")
    sub.add_parser("manifest")
    sub.add_parser("output-dir")

    describe = sub.add_parser("describe-task")
    describe.add_argument("--task-id", type=int, required=True)

    run = sub.add_parser("run-task")
    run.add_argument("--task-id", type=int, required=True)
    run.add_argument("--overwrite", action="store_true")
    run.add_argument(
        "--rep-start",
        type=int,
        default=0,
        help="First repetition to run within the grouped task.",
    )
    run.add_argument(
        "--max-reps",
        type=int,
        help="Limit repetitions for benchmark/debug runs; defaults to all reps.",
    )

    merge = sub.add_parser("merge")
    merge.add_argument("--no-plot", action="store_true")

    args = parser.parse_args()

    if args.command != "list" and not args.experiment:
        parser.error(f"{args.command} requires --experiment")

    if args.command == "count":
        print(task_count(args.experiment))
    elif args.command == "list":
        print("\n".join(experiment_names()))
    elif args.command == "manifest":
        print(write_manifest(args.experiment, args.output_root))
    elif args.command == "output-dir":
        print(get_experiment(args.experiment).output_dir)
    elif args.command == "describe-task":
        print(json.dumps(describe_task(args.experiment, args.task_id), indent=2))
    elif args.command == "run-task":
        print(
            run_task(
                args.experiment,
                args.task_id,
                args.output_root,
                args.overwrite,
                rep_start=args.rep_start,
                max_reps=args.max_reps,
            )
        )
    elif args.command == "merge":
        print(merge_results(args.experiment, args.output_root, plot=not args.no_plot))


if __name__ == "__main__":
    main()
