"""Plot simulation-study results from the CSVs written by `runner.run_study`."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import (
    FormatStrFormatter,
    LogLocator,
    NullFormatter,
)

SCORES = ("rmse", "crps", "log_score")

DEFAULT_MODEL_ORDER = (
    "non_frac_stat",
    "frac_stat",
    "non_frac_non_stat",
    "frac_non_stat",
)

MODEL_LABELS = {
    "non_frac_stat": "NF-S",
    "frac_stat": "F-S",
    "non_frac_non_stat": "NF-NS",
    "frac_non_stat": "F-NS",
    "frac_non_stat_m1": "k=1",
    "frac_non_stat_m2": "k=2",
    "frac_non_stat_m3": "k=3",
    "frac_non_stat_m4": "k=4",
    "frac_non_stat_B8_C2": "B8-C2",
    "frac_non_stat_B8_C5": "B8-C5",
    "frac_non_stat_B8_C10": "B8-C10",
    "frac_non_stat_B24_C2": "B24-C2",
    "frac_non_stat_B24_C5": "B24-C5",
    "frac_non_stat_B24_C10": "B24-C10",
}

SCORE_LABELS = {
    "rmse": "RMSE",
    "crps": "CRPS",
    "log_score": "Log score",
}

SWEEP_LABELS = {
    "n_obs": "Observations",
    "n_pred": "Predictions",
    "n_realizations": "Realizations",
    "sigmae": r"$\sigma_e$",
    "mesh_size": "Mesh size",
    "m": "m",
    "lr": "Learning rate",
    "max_iter": "Max iterations",
}

PALETTE = "tab10"


def _model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _score_label(score: str) -> str:
    return SCORE_LABELS.get(score, score)


def _sweep_label(sweep_name: str) -> str:
    key = sweep_name.split(".")[-1]
    return SWEEP_LABELS.get(key, key)


def _collect_groups(
    df: pd.DataFrame,
    score: str,
    models: list[str],
    sweep_values: list,
) -> dict[str, list[np.ndarray]]:
    """Return per-model lists of score arrays, one entry per sweep value."""
    out: dict[str, list[np.ndarray]] = {}
    for model in models:
        sub = df[df["model"] == model]
        per_sweep = []
        for sv in sweep_values:
            vals = sub.loc[sub["sweep_value"] == sv, score].to_numpy()
            vals = vals[np.isfinite(vals)]
            per_sweep.append(vals)
        out[model] = per_sweep
    return out


def _resolve_models(df: pd.DataFrame, models: list[str] | None) -> list[str]:
    present = set(df["model"].unique())
    if models is None:
        ordered = [m for m in DEFAULT_MODEL_ORDER if m in present]
        extras = [m for m in df["model"].tolist() if m not in DEFAULT_MODEL_ORDER]
        extras = list(dict.fromkeys(extras))
        return ordered + extras
    return models


def _load(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "error" in df.columns:
        df = df[df["error"].isna()]
    if df.empty:
        raise ValueError(f"No successful rows in {csv_path}")
    return df


def _draw_boxes(
    ax: plt.Axes,
    groups: dict[str, list[np.ndarray]],
    sweep_values: list,
    models: list[str],
    colors: list,
) -> None:
    n_models = len(models)
    width = 0.8 / max(n_models, 1)
    x = np.arange(len(sweep_values))
    for i, model in enumerate(models):
        offset = (i - (n_models - 1) / 2) * width
        positions = x + offset
        data = [vals if vals.size > 0 else np.array([np.nan]) for vals in groups[model]]
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=width * 0.9,
            patch_artist=True,
            manage_ticks=False,
            showfliers=True,
            flierprops=dict(
                marker="o",
                markersize=3,
                markerfacecolor="black",
                markeredgecolor="black",
            ),
            medianprops=dict(color="black", linewidth=1.2),
            whiskerprops=dict(color="black", linewidth=1.0),
            capprops=dict(color="black", linewidth=1.0),
        )
        for box in bp["boxes"]:
            box.set_facecolor(colors[i % len(colors)])
            box.set_edgecolor("black")
            box.set_linewidth(1.0)

    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in sweep_values])
    ax.set_xlim(-0.5, len(sweep_values) - 0.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)


def _ylim_padded(groups: dict[str, list[np.ndarray]]) -> tuple[float, float]:
    all_vals = np.concatenate(
        [vals for per_sweep in groups.values() for vals in per_sweep if vals.size > 0]
    )
    all_vals = all_vals[np.isfinite(all_vals)]
    if all_vals.size == 0:
        return (0.0, 1.0)
    lo = float(np.min(all_vals))
    hi = float(np.max(all_vals))
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    pad = 0.08 * span
    return (lo - pad, hi + pad)


def _ylim_log(groups: dict[str, list[np.ndarray]]) -> tuple[float, float]:
    all_vals = np.concatenate(
        [vals for per_sweep in groups.values() for vals in per_sweep if vals.size > 0]
    )
    all_vals = all_vals[np.isfinite(all_vals) & (all_vals > 0)]
    if all_vals.size == 0:
        return (1e-3, 1.0)
    lo = float(np.min(all_vals))
    hi = float(np.max(all_vals))
    log_lo = np.log10(lo)
    log_hi = np.log10(hi)
    span = log_hi - log_lo if log_hi > log_lo else 0.5
    pad = 0.08 * span
    return (10 ** (log_lo - pad), 10 ** (log_hi + pad))


def _can_use_log_scale(groups: dict[str, list[np.ndarray]]) -> bool:
    for per_sweep in groups.values():
        for vals in per_sweep:
            finite = vals[np.isfinite(vals)]
            if finite.size and np.any(finite <= 0):
                return False
    return True


def _apply_y_scale(ax: plt.Axes, groups: dict[str, list[np.ndarray]]) -> None:
    if _can_use_log_scale(groups):
        lo, hi = _ylim_log(groups)
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        decades = np.log10(hi) - np.log10(lo)
        if decades >= 1.5:
            major_subs: tuple[float, ...] = (1.0,)
        elif decades >= 0.7:
            major_subs = (0.2, 0.5, 1.0)
        elif decades >= 0.3:
            major_subs = (0.2, 0.3, 0.5, 0.7, 1.0)
        else:
            major_subs = tuple(i * 0.1 for i in range(1, 11))
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=major_subs, numticks=12))
        ax.yaxis.set_minor_locator(
            LogLocator(
                base=10.0, subs=tuple(i * 0.1 for i in range(2, 10)), numticks=12
            )
        )
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(_ylim_padded(groups))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def plot_scores_bar(
    csv_path: str | Path,
    score: str = "rmse",
    *,
    models: list[str] | None = None,
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
) -> plt.Axes:
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, got {score!r}")

    df = _load(csv_path)
    models = _resolve_models(df, models)
    df = df[df["model"].isin(models)]
    sweep_values = sorted(df["sweep_value"].unique())
    sweep_name = df["sweep_name"].iloc[0]

    groups = _collect_groups(df, score, models, sweep_values)

    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 1.5 * len(sweep_values)), 4))

    cmap = plt.get_cmap(PALETTE)
    colors = [cmap(i) for i in range(len(models))]

    _draw_boxes(ax, groups, sweep_values, models, colors)
    ax.set_xlabel(_sweep_label(sweep_name))
    ax.set_ylabel(_score_label(score))
    _apply_y_scale(ax, groups)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], edgecolor="black")
        for i in range(len(models))
    ]
    ax.legend(
        handles,
        [_model_label(m) for m in models],
        frameon=False,
        fontsize=9,
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(save_path, bbox_inches="tight")

    return ax


def plot_rmse_crps(
    csv_path: str | Path,
    *,
    models: list[str] | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    df = _load(csv_path)
    models = _resolve_models(df, models)
    df = df[df["model"].isin(models)]
    sweep_values = sorted(df["sweep_value"].unique())
    sweep_name = df["sweep_name"].iloc[0]

    cmap = plt.get_cmap(PALETTE)
    colors = [cmap(i) for i in range(len(models))]

    if figsize is None:
        figsize = (max(11.5, 2.8 * len(sweep_values)), 4)
        # figsize = (max(14.0, 3.0 * len(sweep_values)), 4)  # For the NS-examples
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=False)
    for ax, score in zip(axes, ("rmse", "crps")):
        groups = _collect_groups(df, score, models, sweep_values)
        _draw_boxes(ax, groups, sweep_values, models, colors)
        ax.set_xlabel(_sweep_label(sweep_name))
        ax.set_ylabel(_score_label(score))
        _apply_y_scale(ax, groups)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], edgecolor="black")
        for i in range(len(models))
    ]
    labels = [_model_label(m) for m in models]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(models),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_all_scores(
    csv_path: str | Path,
    *,
    save_dir: str | Path | None = None,
    **kwargs,
) -> list[plt.Axes]:
    axes = []
    csv_path = Path(csv_path)
    for score in SCORES:
        save = None
        if save_dir is not None:
            save = Path(save_dir) / f"{csv_path.stem}_{score}.pdf"
        axes.append(plot_scores_bar(csv_path, score=score, save_path=save, **kwargs))

    if save_dir is not None:
        combined = Path(save_dir) / f"{csv_path.stem}_rmse_crps.pdf"
        plot_rmse_crps(csv_path, save_path=combined, **kwargs)

    return axes


if __name__ == "__main__":
    import sys

    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("examples/simulation_study/output/sweep_n_obs.csv")
    )
    plot_all_scores(path, save_dir=path.parent)
    plt.show()
