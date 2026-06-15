"""Generate a LaTeX summary table of parameter estimates from a real-data study.

Reads the per-realization fits under ``output/<spec>/case_study_cv/shards/<model>
/realization_*/fit.pkl`` and prints a LaTeX table with mean (sd) across the CV
folds, mirroring the layout used in ``examples.simulation_study.param_table``.

Usage:
    uv run -m examples.real_data.param_table <spec_name> [options]
    uv run -m examples.real_data.param_table precip
    uv run -m examples.real_data.param_table sinmod --output sinmod_params.tex
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fracnonstatspde import parameters as P
from fracnonstatspde.inference import corr_range_stat, sigma_stat

from examples.real_data.specs import load_spec


MODEL_LABELS = {
    "non_frac_stat": "NF-S",
    "non_frac_non_stat": "NF-NS",
    "frac_stat": "F-S",
    "frac_non_stat": "F-NS",
}

MODEL_ORDER = ("non_frac_stat", "non_frac_non_stat", "frac_stat", "frac_non_stat")


@dataclass(frozen=True)
class UnitsSpec:
    rho_label: str  # LaTeX for the ρ_0 unit, e.g. r"\mathrm{km}"
    rho_scale: float  # multiply raw ρ_0 by this
    sigma_label: str  # LaTeX for σ_0 unit
    sigma_scale: float
    sigmae_label: str  # LaTeX for σ_N unit
    sigmae_scale: float


UNITS: dict[str, UnitsSpec] = {
    "precip": UnitsSpec(
        rho_label=r"^{\circ}",
        rho_scale=1.0,
        sigma_label=r"10^{-1}\,\mathrm{cm}",
        sigma_scale=10.0,
        sigmae_label=r"10^{-2}\,\mathrm{cm}",
        sigmae_scale=100.0,
    ),
    "sinmod": UnitsSpec(
        rho_label=r"\mathrm{km}",
        rho_scale=1e-3,  # raw corr_range_stat is in metres
        sigma_label=r"\mathrm{psu}",
        sigma_scale=1.0,
        sigmae_label=r"10^{-2}\,\mathrm{psu}",
        sigmae_scale=100.0,
    ),
}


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


def _load_params(fit_path: Path):
    with fit_path.open("rb") as f:
        return pickle.load(f)["result"].params


def _v_stat(p) -> tuple[float, float]:
    vx0 = float(p.theta_vx[0]) if p.theta_vx.size else 0.0
    vy0 = float(p.theta_vy[0]) if p.theta_vy.size else 0.0
    return vx0, vy0


def _collect_model_arrays(cv_dir: Path, model: str) -> dict[str, np.ndarray]:
    fits = sorted((cv_dir / "shards" / model).glob("realization_*/fit.pkl"))
    nu, sigmae, rho, sigma, vx, vy = [], [], [], [], [], []
    for fp in fits:
        p = _load_params(fp)
        nu.append(float(P.nu(p)))
        sigmae.append(float(P.sigmae(p)))
        rho.append(float(corr_range_stat(p)))
        sigma.append(float(sigma_stat(p)))
        vx0, vy0 = _v_stat(p)
        vx.append(vx0)
        vy.append(vy0)
    return {
        "nu": np.asarray(nu),
        "sigmae": np.asarray(sigmae),
        "rho": np.asarray(rho),
        "sigma": np.asarray(sigma),
        "vx": np.asarray(vx),
        "vy": np.asarray(vy),
    }


def _model_cells(arrs: dict[str, np.ndarray], units: UnitsSpec) -> dict[str, str]:
    a = np.exp(np.sqrt(arrs["vx"] ** 2 + arrs["vy"] ** 2))
    psi = np.degrees(0.5 * np.arctan2(arrs["vy"], arrs["vx"]))
    return {
        "nu": _fmt(*_mean_std(arrs["nu"]), precision=1),
        "rho": _fmt(*_mean_std(arrs["rho"] * units.rho_scale), precision=1),
        "a": _fmt(*_mean_std(a), precision=1),
        "psi": _fmt(*_mean_std(psi), precision=0),
        "sigma": _fmt(*_mean_std(arrs["sigma"] * units.sigma_scale), precision=1),
        "sigmae": _fmt(*_mean_std(arrs["sigmae"] * units.sigmae_scale), precision=1),
    }


def _resolve_units(name: str, override: UnitsSpec | None) -> UnitsSpec:
    if override is not None:
        return override
    if name in UNITS:
        return UNITS[name]
    raise KeyError(
        f"No units defined for spec {name!r}. Known: {sorted(UNITS)}. "
        f"Add an entry to UNITS or pass a custom UnitsSpec."
    )


def make_param_table(
    spec_name: str,
    *,
    units: UnitsSpec | None = None,
    caption: str | None = None,
    label: str | None = None,
    output_path: str | Path | None = None,
) -> str:
    spec = load_spec(spec_name)
    u = _resolve_units(spec.name, units)

    model_arrays: dict[str, dict[str, np.ndarray]] = {}
    n_reps = 0
    for model in MODEL_ORDER:
        arrs = _collect_model_arrays(spec.cv_dir, model)
        if arrs["nu"].size == 0:
            continue
        model_arrays[model] = arrs
        n_reps = max(n_reps, int(arrs["nu"].size))
    if not model_arrays:
        raise FileNotFoundError(f"No CV fits found under {spec.cv_dir / 'shards'}")

    if caption is None:
        caption = (
            f"Average and empirical standard deviation of parameter estimates "
            f"over ${n_reps}$ repetitions of holding out realizations from the "
            f"{spec.name} dataset."
        )
    if label is None:
        label = f"tab:ParamEstims_{spec.name}"

    body_lines: list[str] = []
    for model in MODEL_ORDER:
        if model not in model_arrays:
            continue
        c = _model_cells(model_arrays[model], u)
        body_lines.append(
            f"      {MODEL_LABELS[model]:<5} & {c['nu']} & {c['rho']} & {c['a']} "
            f"& {c['psi']} & {c['sigma']} & {c['sigmae']} \\\\"
        )

    header = (
        r"      & $\nu$ & $\rho_{0} \; [" + u.rho_label + r"]$ "
        r"& $a_{0}$ & $\psi_{0} \; [^{\circ}]$ "
        r"& $\sigma_{0} \; [" + u.sigma_label + r"]$ "
        r"& $\sigma_{\mathrm{N}} \left[" + u.sigmae_label + r"\right]$ \\"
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
        header,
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
    parser.add_argument("spec", help="Spec name (e.g. 'precip' or 'sinmod').")
    parser.add_argument("--caption", type=str, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    print(
        make_param_table(
            args.spec,
            caption=args.caption,
            label=args.label,
            output_path=args.output,
        )
    )
