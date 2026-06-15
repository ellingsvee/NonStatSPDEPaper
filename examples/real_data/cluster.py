"""Cluster-friendly entry points for the real-data case study.

Two task kinds:

- ``full`` -- one task per model. Fits the model on every realization and saves
  ``fits/full/<model>/{fit.pkl,metrics.csv}``.
- ``cv`` -- one task per ``(model, realization)``. Fits on the remaining
  realizations and scores the held-out one against several ``n_obs`` subsets.
  Writes shards under ``case_study_cv/shards/<model>/realization_<r>/``.

Each task writes only its own files, so concurrent slurm array elements never
race. Within a CV task the score CSV is rewritten after every ``n_obs`` value,
so a killed or timed-out job preserves all completed predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from fracnonstatspde.evaluate import crps, rmse
from fracnonstatspde.inference import predict
from fracnonstatspde.matrices import make_fem_base
from fracnonstatspde.mesh import create_observation_matrix
from fracnonstatspde.optimization import fit_adam_lbfgs

from examples.real_data.data_utils import as_jax_y, load_processed, save_processed
from examples.real_data.fit_model import _params_summary, build_initial_params
from examples.real_data.specs import RealDataSpec, load_spec, with_quick_overrides
from examples.simulation_study.param_specs import ModelSpec


# --------------------------------------------------------------------------- #
# I/O helpers                                                                 #
# --------------------------------------------------------------------------- #


def _csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                keys.append(k)
                seen.add(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _csv_read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Task grids                                                                  #
# --------------------------------------------------------------------------- #


def _model_map(spec: RealDataSpec) -> dict[str, ModelSpec]:
    return {m.name: m for m in spec.models}


def _stable_hash(s: str) -> int:
    import hashlib

    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


_PROCESSED_CACHE: dict[Path, dict] = {}


def _ensure_processed(spec: RealDataSpec) -> dict:
    if not spec.processed_path.exists():
        save_processed(spec)
    if spec.processed_path not in _PROCESSED_CACHE:
        _PROCESSED_CACHE[spec.processed_path] = load_processed(spec.processed_path)
    return _PROCESSED_CACHE[spec.processed_path]


def n_realizations(spec: RealDataSpec, processed: dict | None = None) -> int:
    if processed is None:
        processed = _ensure_processed(spec)
    n = int(processed["Y"].shape[1])
    if spec.evaluation.max_realizations is not None:
        n = min(n, int(spec.evaluation.max_realizations))
    return n


def task_grid(spec: RealDataSpec, kind: str) -> list[dict]:
    if kind == "full":
        return [{"kind": "full", "model": m.name} for m in spec.models]
    if kind == "cv":
        n = n_realizations(spec)
        return [
            {"kind": "cv", "model": m.name, "realization": r}
            for m in spec.models
            for r in range(n)
        ]
    raise ValueError(f"Unknown task kind: {kind!r} (expected 'full' or 'cv')")


# --------------------------------------------------------------------------- #
# Output paths                                                                #
# --------------------------------------------------------------------------- #


def _full_shard_dir(spec: RealDataSpec, model: str) -> Path:
    return spec.results_dir / "full" / model


def _cv_shard_dir(spec: RealDataSpec, model: str, realization: int) -> Path:
    return spec.cv_dir / "shards" / model / f"realization_{realization:02d}"


# --------------------------------------------------------------------------- #
# Core fit                                                                    #
# --------------------------------------------------------------------------- #


def _fit(
    spec: RealDataSpec,
    model: ModelSpec,
    y_train,
    a_train,
    mesh,
    fem,
    *,
    jitter_seed: int = 0,
):
    p0, rc = build_initial_params(spec, model, mesh, jitter_seed=jitter_seed)
    t0 = time.perf_counter()
    result = fit_adam_lbfgs(
        p0,
        y_train,
        a_train,
        mesh,
        fem,
        rc,
        fixed_nu=not model.fit_nu,
        adam_iter=spec.optimization.max_iter,
        lbfgs_iter=spec.optimization.lbfgs_iter,
        lr=spec.optimization.lr,
        ftol_rel=spec.optimization.ftol_rel,
        gtol=spec.optimization.gtol,
        log_every=spec.optimization.log_every,
        form=spec.fit.form,
    )
    return result, rc, time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# Tasks                                                                       #
# --------------------------------------------------------------------------- #


def run_full_task(spec: RealDataSpec, model_name: str, *, overwrite: bool) -> Path:
    model = _model_map(spec)[model_name]
    out_dir = _full_shard_dir(spec, model.name)
    fit_path = out_dir / "fit.pkl"
    metrics_path = out_dir / "metrics.csv"
    if fit_path.exists() and not overwrite:
        print(f"[{spec.name}:full:{model.name}] cached, skipping")
        return fit_path

    processed = _ensure_processed(spec)
    locs = np.asarray(processed["locs"])
    y = np.asarray(processed["Y"])
    mesh = processed["mesh"]
    fem = make_fem_base(mesh)
    a_all = create_observation_matrix(mesh, locs)
    y_all = as_jax_y(y)

    # Deterministic jitter seed for the full fit; varies per model name so
    # different models don't share identical perturbations.
    jitter_seed = int(spec.split.seed) + _stable_hash(model.name)
    fit_out = _fit(spec, model, y_all, a_all, mesh, fem, jitter_seed=jitter_seed)
    result, fit_seconds = fit_out[0], fit_out[2]
    metrics = {
        "dataset": spec.name,
        "model": model.name,
        "fit_type": "full",
        "n_locations": int(locs.shape[0]),
        "n_realizations": int(y.shape[1]),
        "iterations": result.iterations,
        "converged": result.converged,
        "final_loss": result.final_loss,
        "grad_norm": result.grad_norm,
        "fit_seconds": fit_seconds,
        "m": spec.fit.m,
        "m_beta": spec.fit.m_beta,
        "fractional": model.fractional,
        "stationary": model.stationary,
        "fit_nu": model.fit_nu,
    }
    metrics.update(_params_summary(result.params))

    out_dir.mkdir(parents=True, exist_ok=True)
    with fit_path.open("wb") as f:
        pickle.dump(
            {
                "result": result,
                "model": model,
                "metrics": metrics,
                "processed_path": str(spec.processed_path),
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    _csv_write(metrics_path, [metrics])
    print(f"[{spec.name}:full:{model.name}] {result}")
    return fit_path


def run_cv_task(
    spec: RealDataSpec,
    model_name: str,
    realization: int,
    *,
    overwrite: bool,
) -> Path:
    model = _model_map(spec)[model_name]
    out_dir = _cv_shard_dir(spec, model.name, realization)
    fit_path = out_dir / "fit.pkl"
    scores_path = out_dir / "scores.csv"
    params_path = out_dir / "parameters.csv"

    processed = _ensure_processed(spec)
    locs = np.asarray(processed["locs"])
    y = np.asarray(processed["Y"])
    mesh = processed["mesh"]
    fem = make_fem_base(mesh)
    a_all = create_observation_matrix(mesh, locs)

    n_real = n_realizations(spec, processed)
    if not 0 <= realization < n_real:
        raise ValueError(f"realization {realization} out of range [0, {n_real})")

    if fit_path.exists() and not overwrite:
        with fit_path.open("rb") as f:
            saved = pickle.load(f)
        result = saved["result"]
        rc = saved["rational"]
        fit_metrics = saved["metrics"]
        print(f"[{spec.name}:cv:{model.name}:r={realization}] cached fit")
    else:
        train_cols = np.arange(y.shape[1]) != realization
        y_train = as_jax_y(y[:, train_cols])
        jitter_seed = (
            int(spec.split.seed)
            + _stable_hash(model.name)
            + 1_000_003 * int(realization)
        )
        result, rc, fit_seconds = _fit(
            spec, model, y_train, a_all, mesh, fem, jitter_seed=jitter_seed
        )
        fit_metrics = {
            "dataset": spec.name,
            "model": model.name,
            "realization": int(realization),
            "n_train_realizations": int(y_train.shape[1]),
            "iterations": result.iterations,
            "converged": result.converged,
            "final_loss": result.final_loss,
            "grad_norm": result.grad_norm,
            "fit_seconds": fit_seconds,
        }
        fit_metrics.update(_params_summary(result.params))
        out_dir.mkdir(parents=True, exist_ok=True)
        with fit_path.open("wb") as f:
            pickle.dump(
                {
                    "result": result,
                    "rational": rc,
                    "model": model,
                    "metrics": fit_metrics,
                    "processed_path": str(spec.processed_path),
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"[{spec.name}:cv:{model.name}:r={realization}] {result}")
    _csv_write(params_path, [fit_metrics])

    rng = np.random.default_rng(spec.evaluation.subset_seed + 1_000_003 * realization)
    perm = rng.permutation(locs.shape[0])
    rows = [] if overwrite else _csv_read(scores_path)
    done = {int(r["n_obs"]) for r in rows}

    for n_obs in spec.evaluation.n_obs_values:
        n_obs = min(int(n_obs), locs.shape[0] - 1)
        if n_obs in done:
            continue
        obs_idx = np.sort(perm[:n_obs])
        pred_idx = np.sort(perm[n_obs:])
        a_obs = create_observation_matrix(mesh, locs[obs_idx])
        a_pred = create_observation_matrix(mesh, locs[pred_idx])
        y_obs = jnp.asarray(y[obs_idx, realization])[:, None]
        y_pred = jnp.asarray(y[pred_idx, realization])[:, None]
        mean_pred, var_pred = predict(
            y_obs,
            a_obs,
            a_pred,
            result.params,
            mesh,
            fem,
            rc,
            add_observation_noise=spec.evaluation.add_observation_noise_to_scores,
            form=spec.fit.form,
        )
        row = {
            "dataset": spec.name,
            "model": model.name,
            "realization": int(realization),
            "n_obs": int(n_obs),
            "n_pred": int(pred_idx.size),
            "rmse": float(rmse(mean_pred, y_pred)),
            "crps": float(crps(mean_pred, var_pred, y_pred)),
            "fit_final_loss": fit_metrics["final_loss"],
            "fit_converged": fit_metrics["converged"],
            "nu": fit_metrics["nu"],
            "sigmae": fit_metrics["sigmae"],
            "corr_range_stat": fit_metrics["corr_range_stat"],
        }
        rows.append(row)
        done.add(n_obs)
        _csv_write(scores_path, rows)
        print(
            f"[{spec.name}:cv:{model.name}:r={realization}:n={n_obs}] "
            f"rmse={row['rmse']:.4g} crps={row['crps']:.4g}"
        )
    return out_dir


def run_task(spec: RealDataSpec, kind: str, task_id: int, *, overwrite: bool) -> Path:
    tasks = task_grid(spec, kind)
    if not 0 <= task_id < len(tasks):
        raise IndexError(f"Task id {task_id} outside valid range 0-{len(tasks) - 1}")
    task = tasks[task_id]
    if task["kind"] == "full":
        return run_full_task(spec, task["model"], overwrite=overwrite)
    return run_cv_task(
        spec, task["model"], int(task["realization"]), overwrite=overwrite
    )


# --------------------------------------------------------------------------- #
# Manifest                                                                    #
# --------------------------------------------------------------------------- #


def _manifest_path(spec: RealDataSpec, kind: str) -> Path:
    return spec.cv_dir.parent / f"manifest_{kind}.csv"


def write_manifest(
    spec: RealDataSpec, kind: str, manifest_path: Path | None = None
) -> Path:
    tasks = task_grid(spec, kind)
    path = manifest_path or _manifest_path(spec, kind)
    rows: list[dict[str, Any]] = []
    for i, t in enumerate(tasks):
        row: dict[str, Any] = {
            "task_id": i,
            "spec": spec.name,
            "kind": t["kind"],
            "model": t["model"],
            "realization": t.get("realization", ""),
        }
        rows.append(row)
    _csv_write(path, rows)
    return path


# --------------------------------------------------------------------------- #
# Merge                                                                       #
# --------------------------------------------------------------------------- #


def merge_results(spec: RealDataSpec) -> dict[str, Path | None]:
    spec.cv_dir.mkdir(parents=True, exist_ok=True)
    spec.analysis_dir.mkdir(parents=True, exist_ok=True)

    full_rows: list[dict] = []
    for p in sorted((spec.results_dir / "full").glob("*/metrics.csv")):
        full_rows.extend(_csv_read(p))
    full_csv = spec.analysis_dir / "full_fit_parameters.csv"
    _csv_write(full_csv, full_rows)

    score_rows: list[dict] = []
    for p in sorted((spec.cv_dir / "shards").glob("*/realization_*/scores.csv")):
        score_rows.extend(_csv_read(p))
    if score_rows:
        score_rows.sort(
            key=lambda r: (r["model"], int(r["realization"]), int(r["n_obs"]))
        )
    score_csv = spec.cv_dir / "scores_raw.csv"
    _csv_write(score_csv, score_rows)

    param_rows: list[dict] = []
    for p in sorted((spec.cv_dir / "shards").glob("*/realization_*/parameters.csv")):
        param_rows.extend(_csv_read(p))
    if param_rows:
        param_rows.sort(key=lambda r: (r["model"], int(r["realization"])))
    param_csv = spec.cv_dir / "fit_parameters.csv"
    _csv_write(param_csv, param_rows)

    return {
        "full": full_csv if full_rows else None,
        "scores": score_csv if score_rows else None,
        "parameters": param_csv if param_rows else None,
    }


# --------------------------------------------------------------------------- #
# Summarize / plot                                                            #
# --------------------------------------------------------------------------- #


def summarize_scores(spec: RealDataSpec) -> Path | None:
    rows = _csv_read(spec.cv_dir / "scores_raw.csv")
    if not rows:
        return None
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model"], int(row["n_obs"])), []).append(row)
    summary = []
    for (model, n_obs), grp in sorted(groups.items()):
        rmse_vals = np.asarray([float(r["rmse"]) for r in grp], dtype=float)
        crps_vals = np.asarray([float(r["crps"]) for r in grp], dtype=float)
        summary.append(
            {
                "dataset": spec.name,
                "model": model,
                "n_obs": n_obs,
                "n_reps": len(grp),
                "rmse_mean": float(np.mean(rmse_vals)),
                "rmse_sd": float(np.std(rmse_vals, ddof=1)) if len(grp) > 1 else 0.0,
                "crps_mean": float(np.mean(crps_vals)),
                "crps_sd": float(np.std(crps_vals, ddof=1)) if len(grp) > 1 else 0.0,
            }
        )
    out = spec.cv_dir / "scores_summary.csv"
    _csv_write(out, summary)
    return out


def write_cv_parameter_summary(spec: RealDataSpec) -> Path | None:
    rows = _csv_read(spec.cv_dir / "fit_parameters.csv")
    if not rows:
        return None
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)
    field_names = (
        "nu",
        "sigmae",
        "corr_range_stat",
        "sigma_median",
        "anisotropy_median",
    )
    out_rows = []
    for model, model_rows in sorted(grouped.items()):
        out: dict[str, Any] = {
            "dataset": spec.name,
            "model": model,
            "n_reps": len(model_rows),
        }
        for f in field_names:
            vals = np.asarray(
                [float(r[f]) for r in model_rows if r.get(f) not in ("", None)],
                dtype=float,
            )
            if vals.size == 0:
                continue
            out[f"{f}_mean"] = float(np.mean(vals))
            out[f"{f}_sd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        out_rows.append(out)
    out_path = spec.analysis_dir / "cv_parameter_summary.csv"
    _csv_write(out_path, out_rows)
    return out_path


def plot_score_summary(spec: RealDataSpec) -> Path | None:
    import matplotlib.pyplot as plt
    import pandas as pd

    from examples.simulation_study.visualization import plot_rmse_crps

    raw_csv = spec.cv_dir / "scores_raw.csv"
    if not raw_csv.exists():
        return None
    df = pd.read_csv(raw_csv)
    if df.empty:
        return None

    df = df.rename(columns={"n_obs": "sweep_value"})
    df["sweep_name"] = "n_obs"

    spec.analysis_dir.mkdir(parents=True, exist_ok=True)

    variants = {
        "case_study_scores.pdf": None,
        "case_study_scores_subset.pdf": (10, 50, 250),
    }
    out_path: Path | None = None
    for filename, keep in variants.items():
        sub = df if keep is None else df[df["sweep_value"].isin(keep)]
        if sub.empty:
            continue
        tmp_csv = spec.cv_dir / "_scores_for_plot.csv"
        sub.to_csv(tmp_csv, index=False)
        target = spec.analysis_dir / filename
        n_vals = sub["sweep_value"].nunique()
        figsize = (max(11.5, 2.8 * n_vals), 4)
        try:
            plot_rmse_crps(tmp_csv, save_path=target, figsize=figsize)
        finally:
            plt.close("all")
            tmp_csv.unlink(missing_ok=True)
        out_path = target
    return out_path


def analyze(spec: RealDataSpec) -> None:
    from examples.real_data.analyze_results import plot_model_fields
    from examples.real_data.data_utils import plot_split

    processed = _ensure_processed(spec)
    spec.analysis_dir.mkdir(parents=True, exist_ok=True)
    plot_split(processed, spec.analysis_dir / "processed_data.png")
    merge_results(spec)
    summarize_scores(spec)
    plot_score_summary(spec)
    write_cv_parameter_summary(spec)
    for fit_path in sorted((spec.results_dir / "full").glob("*/fit.pkl")):
        plot_model_fields(
            fit_path,
            processed,
            spec.analysis_dir / "full_fields" / fit_path.parent.name,
        )


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #


def _resolved_spec(name: str, quick: bool) -> RealDataSpec:
    spec = load_spec(name)
    return with_quick_overrides(spec) if quick else spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="Spec name or JSON path.")
    parser.add_argument(
        "--quick", action="store_true", help="Use the smoke-test overrides."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("count", help="Print number of tasks for --kind.")
    c.add_argument("--kind", choices=("full", "cv"), required=True)

    m = sub.add_parser("manifest", help="Write a manifest CSV for --kind.")
    m.add_argument("--kind", choices=("full", "cv"), required=True)
    m.add_argument("--out", type=Path)

    d = sub.add_parser("describe-task")
    d.add_argument("--kind", choices=("full", "cv"), required=True)
    d.add_argument("--task-id", type=int, required=True)

    r = sub.add_parser("run-task", help="Run one task by id.")
    r.add_argument("--kind", choices=("full", "cv"), required=True)
    r.add_argument("--task-id", type=int, required=True)
    r.add_argument("--overwrite", action="store_true")

    sub.add_parser("merge", help="Merge per-task shards into canonical CSVs.")
    sub.add_parser("analyze", help="Merge, summarize and write plots.")
    sub.add_parser("preprocess", help="Build/refresh the processed pickle.")

    args = parser.parse_args()
    spec = _resolved_spec(args.spec, args.quick)

    if args.command == "count":
        print(len(task_grid(spec, args.kind)))
    elif args.command == "manifest":
        print(write_manifest(spec, args.kind, args.out))
    elif args.command == "describe-task":
        tasks = task_grid(spec, args.kind)
        print(json.dumps({"task_id": args.task_id, **tasks[args.task_id]}, indent=2))
    elif args.command == "run-task":
        run_task(spec, args.kind, args.task_id, overwrite=args.overwrite)
    elif args.command == "merge":
        for label, p in merge_results(spec).items():
            print(f"{label}: {p}")
    elif args.command == "analyze":
        analyze(spec)
    elif args.command == "preprocess":
        path = save_processed(spec)
        print(f"Processed data written to {path}")


if __name__ == "__main__":
    main()
