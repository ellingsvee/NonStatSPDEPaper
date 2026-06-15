from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracnonstatspde import parameters as P
from fracnonstatspde.inference import corr_range_stat
from fracnonstatspde.mesh import plot_mesh

from examples.real_data.data_utils import load_processed, plot_split, save_processed
from examples.real_data.specs import load_spec, with_quick_overrides


def _read_one_metrics(path: Path) -> dict:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else {}


def collect_metrics(results_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(results_dir.glob("*/metrics.csv")):
        row = _read_one_metrics(path)
        if row:
            rows.append(row)
    return rows


def write_metrics_table(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    rows = sorted(rows, key=lambda r: float(r.get("rmse", "inf")))
    keys = list(rows[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_bars(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    names = [r["model"] for r in rows]
    rmse = [float(r["rmse"]) for r in rows]
    crps = [float(r["crps"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    axes[0].bar(names, rmse)
    axes[0].set_title("RMSE")
    axes[1].bar(names, crps)
    axes[1].set_title("CRPS")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _load_fit(fit_path: Path) -> dict:
    with fit_path.open("rb") as f:
        return pickle.load(f)


def plot_model_fields(fit_path: Path, processed: dict, out_dir: Path) -> None:
    fit = _load_fit(fit_path)
    p = fit["result"].params
    mesh = processed["mesh"]
    nu = float(P.nu(p))
    local_range = np.asarray(np.sqrt(8.0 * nu) / P.kappa(p))
    local_sigma = np.asarray(P.sigma(p))
    local_v = np.sqrt(np.asarray(P.vx(p)) ** 2 + np.asarray(P.vy(p)) ** 2)
    anisotropy_ratio = np.exp(local_v)

    model = fit["model"].name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_mesh(
        mesh,
        local_range,
        symmetric_cbar=False,
        title=f"{model}: correlation range",
        show=False,
        save_path=out_dir / f"{model}_corr_range.png",
    )
    plot_mesh(
        mesh,
        local_sigma,
        symmetric_cbar=False,
        title=f"{model}: marginal sd",
        show=False,
        save_path=out_dir / f"{model}_sigma.png",
    )
    plot_mesh(
        mesh,
        anisotropy_ratio,
        symmetric_cbar=False,
        title=f"{model}: anisotropy ratio",
        show=False,
        save_path=out_dir / f"{model}_anisotropy.png",
    )


def plot_prediction_diagnostics(
    model_dir: Path, processed: dict, out_dir: Path
) -> None:
    pred_path = model_dir / "predictions.npz"
    if not pred_path.exists():
        return
    arr = np.load(pred_path)
    mean_pred = np.asarray(arr["mean_pred"])
    y_pred = np.asarray(arr["y_pred"])
    pred_idx = np.asarray(arr["pred_idx"], dtype=int)
    locs = np.asarray(processed["locs"])
    residual = y_pred - mean_pred
    sample_idx = int(processed.get("plot_sample", 0))
    sample_idx = max(0, min(sample_idx, y_pred.shape[1] - 1))

    model = model_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    axes[0].scatter(y_pred.ravel(), mean_pred.ravel(), s=4, alpha=0.45)
    lo = float(min(y_pred.min(), mean_pred.min()))
    hi = float(max(y_pred.max(), mean_pred.max()))
    axes[0].plot([lo, hi], [lo, hi], color="black", linewidth=1)
    axes[0].set_title("Predicted vs held-out")
    axes[0].set_xlabel("held-out")
    axes[0].set_ylabel("prediction")

    sc = axes[1].scatter(
        locs[pred_idx, 0],
        locs[pred_idx, 1],
        c=residual[:, sample_idx],
        s=8,
        cmap="coolwarm",
    )
    axes[1].set_title(f"Residual sample {sample_idx}")
    fig.colorbar(sc, ax=axes[1], fraction=0.046)
    sc = axes[2].scatter(
        locs[pred_idx, 0],
        locs[pred_idx, 1],
        c=mean_pred[:, sample_idx],
        s=8,
        cmap="viridis",
    )
    axes[2].set_title(f"Prediction sample {sample_idx}")
    fig.colorbar(sc, ax=axes[2], fraction=0.046)
    for ax in axes[1:]:
        ax.set_aspect("equal", adjustable="box")
    fig.savefig(out_dir / f"{model}_prediction_diagnostics.png", dpi=180)
    plt.close(fig)


def write_parameter_table(results_dir: Path, out_path: Path) -> None:
    rows = []
    for fit_path in sorted(results_dir.glob("*/fit.pkl")):
        fit = _load_fit(fit_path)
        p = fit["result"].params
        rows.append(
            {
                "model": fit["model"].name,
                "nu": float(P.nu(p)),
                "sigmae": float(P.sigmae(p)),
                "corr_range_stat": float(corr_range_stat(p)),
                "theta_logkappa": np.asarray(p.theta_logkappa).tolist(),
                "theta_logsigma": np.asarray(p.theta_logsigma).tolist(),
                "theta_vx": np.asarray(p.theta_vx).tolist(),
                "theta_vy": np.asarray(p.theta_vy).tolist(),
            }
        )
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze real-data SPDE fits.")
    parser.add_argument("--spec", default="precip", help="Spec name or JSON path.")
    parser.add_argument("--quick", action="store_true", help="Analyze quick outputs.")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if args.quick:
        spec = with_quick_overrides(spec)
    if not spec.processed_path.exists():
        save_processed(spec)
    processed = load_processed(spec.processed_path)
    spec.analysis_dir.mkdir(parents=True, exist_ok=True)
    plot_split(processed, spec.analysis_dir / "processed_data.png")

    rows = collect_metrics(spec.results_dir)
    write_metrics_table(rows, spec.analysis_dir / "metrics_summary.csv")
    plot_metric_bars(rows, spec.analysis_dir / "metric_comparison.png")
    write_parameter_table(spec.results_dir, spec.analysis_dir / "parameter_summary.csv")

    for model_dir in sorted(spec.results_dir.glob("*")):
        fit_path = model_dir / "fit.pkl"
        if fit_path.exists():
            plot_model_fields(fit_path, processed, spec.analysis_dir / "fields")
            plot_prediction_diagnostics(
                model_dir, processed, spec.analysis_dir / "predictions"
            )

    print(f"Wrote analysis outputs to {spec.analysis_dir}")


if __name__ == "__main__":
    main()
