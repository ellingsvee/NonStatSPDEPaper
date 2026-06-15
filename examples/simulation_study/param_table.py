"""Generate a LaTeX summary table of parameter estimates from sweep CSVs.

Usage:
    uv run -m examples.simulation_study.param_table <folder_or_csv> [options]

If a folder is given, the script picks the single CSV in it, or you must pass
``--csv-name`` to disambiguate. ``--sweep-value`` filters to one slice of the
sweep (e.g. only the rows where n_obs=500); without it, all rows are used.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd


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
    "frac_non_stat_B16_C2": "B24-C2",
    "frac_non_stat_B16_C5": "B24-C5",
    "frac_non_stat_B16_C10": "B24-C10",
}

MODEL_ORDER = ("non_frac_stat", "non_frac_non_stat", "frac_stat", "frac_non_stat")


def _angle_deg(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    return np.degrees(0.5 * np.arctan2(vy, vx))


def _mean_std(arr: np.ndarray) -> tuple[float, float]:
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        return (float(arr[0]), 0.0)
    return (float(arr.mean()), float(arr.std(ddof=1)))


def _fmt(mean: float, std: float, precision: int) -> str:
    if not np.isfinite(mean):
        return "$-$"
    if not np.isfinite(std) or std == 0.0:
        return f"{mean:.{precision}f}"
    return f"{mean:.{precision}f} ({std:.{precision}f})"


def _model_cells(sub: pd.DataFrame) -> dict[str, str]:
    vx = sub["est_vx_stat"].to_numpy(dtype=float)
    vy = sub["est_vy_stat"].to_numpy(dtype=float)
    a = np.exp(np.sqrt(vx**2 + vy**2))
    psi = _angle_deg(vx, vy)

    return {
        "nu": _fmt(*_mean_std(sub["est_nu"].to_numpy(dtype=float)), precision=1),
        "rho": _fmt(
            *_mean_std(sub["est_corr_range_stat"].to_numpy(dtype=float)), precision=1
        ),
        "a": _fmt(*_mean_std(a), precision=1),
        "psi": _fmt(*_mean_std(psi), precision=0),
        "sigma": _fmt(
            *_mean_std(sub["est_sigma_stat"].to_numpy(dtype=float)), precision=1
        ),
        "sigmae": _fmt(
            *_mean_std(sub["est_sigmae"].to_numpy(dtype=float) * 10.0), precision=1
        ),
    }


def _true_cells(df: pd.DataFrame) -> dict[str, str]:
    row = df.iloc[0]
    vx = float(row["true_vx_stat"])
    vy = float(row["true_vy_stat"])
    a = np.exp(np.sqrt(vx**2 + vy**2))
    psi_str = (
        "$-$"
        if (vx == 0.0 and vy == 0.0)
        else f"{_angle_deg(np.array(vx), np.array(vy)):.0f}"
    )
    return {
        "nu": f"{float(row['true_nu']):.1f}",
        "rho": f"{float(row['true_corr_range_stat']):.1f}",
        "a": f"{a:.1f}",
        "psi": psi_str,
        "sigma": f"{float(row['true_sigma_stat']):.1f}",
        "sigmae": f"{float(row['true_sigmae']) * 10.0:.1f}",
    }


def _resolve_csv(path: Path, csv_name: str | None) -> Path:
    if path.is_file():
        return path
    if csv_name is not None:
        return path / csv_name
    csvs = sorted(path.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    if not csvs:
        raise FileNotFoundError(f"No CSVs in {path}")
    names = ", ".join(c.name for c in csvs)
    raise ValueError(
        f"Multiple CSVs in {path} — pass --csv-name to pick one. Found: {names}"
    )


def make_param_table(
    folder_or_csv: str | Path,
    *,
    csv_name: str | None = None,
    sweep_value: float | int | None = None,
    caption: str = ("Average and empirical standard deviation of parameter estimates."),
    label: str = "tab:ParamEstims",
    output_path: str | Path | None = None,
) -> str:
    csv_path = _resolve_csv(Path(folder_or_csv), csv_name)
    df = pd.read_csv(csv_path)
    if "error" in df.columns:
        df = cast(pd.DataFrame, df[df["error"].isna()])
    if sweep_value is not None:
        df = cast(pd.DataFrame, df[df["sweep_value"] == sweep_value])
    if df.empty:
        raise ValueError(f"No rows in {csv_path} matching sweep_value={sweep_value!r}")

    true = _true_cells(df)

    body_lines = []
    for model in MODEL_ORDER:
        sub = cast(pd.DataFrame, df[df["model"] == model])
        if sub.empty:
            continue
        c = _model_cells(sub)
        body_lines.append(
            f"      {MODEL_LABELS[model]:<5} & {c['nu']} & {c['rho']} & {c['a']} "
            f"& {c['psi']} & {c['sigma']} & {c['sigmae']} \\\\"
        )

    lines = [
        r"\begin{table}[pos=H]",
        r"  \centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        r"    \begin{tabular}{lcccccc}",
        r"      \toprule",
        r"      \multirow{2}{*}{\textbf{Model}} & \multicolumn{6}{c}{\textbf{Parameters}} \\",
        r"      \cmidrule(lr){2-7}",
        r"      & $\nu$ & $\rho_{0}$ & $a_{0}$ & $\psi_{0} \; [^{\circ}]$ "
        r"& $\sigma_{0}$ & $\sigma_{\mathrm{N}} \left[10^{-1}\right]$ \\",
        r"      \midrule",
        f"      True  & {true['nu']} & {true['rho']} & {true['a']} & {true['psi']} "
        f"& {true['sigma']} & {true['sigmae']} \\\\",
        r"      \midrule",
        *body_lines,
        r"      \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ]
    out = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(out)

    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Folder containing CSVs, or a CSV file")
    parser.add_argument("--csv-name", type=str, default=None)
    parser.add_argument("--sweep-value", type=float, default=None)
    parser.add_argument("--caption", type=str, default=None)
    parser.add_argument("--label", type=str, default="tab:ParamEstims")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    kwargs: dict = {
        "csv_name": args.csv_name,
        "sweep_value": args.sweep_value,
        "label": args.label,
        "output_path": args.output,
    }
    if args.caption is not None:
        kwargs["caption"] = args.caption

    print(make_param_table(args.path, **kwargs))
