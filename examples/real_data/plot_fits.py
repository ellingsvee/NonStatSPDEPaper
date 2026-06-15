"""Render the new-style parameter plots (PDFs with proper colorbar height,
quiver, iso-correlation, optional true marginal SD) for every fitted model
in ``examples/real_data/output/<dataset>/fits/full/``.

Outputs are written under ``output/<dataset>/analysis/full_fields/<model>/``.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

from fracnonstatspde import parameters as P
from fracnonstatspde.matrices import make_fem_base

from examples.simulation_study.explore_params import (
    _compute_marginal_sd,
    _plot_anisotropy_grid,
    _plot_iso_correlation,
    _tripcolor,
)

DATASETS = ("precip", "sinmod")


def _load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def plot_one_fit(
    fit_path: Path,
    mesh,
    out_dir: Path,
    *,
    plot_marginal_sd: bool,
    iso_corr_n_pts_x: int,
    iso_corr_n_pts_y: int,
    iso_corr_scale: float,
    quiver_n_pts_x: int,
    quiver_n_pts_y: int,
    quiver_length_scale: float,
    marg_sd_batch: int,
    plot_dpi: int,
) -> None:
    fit = _load_pickle(fit_path)
    p = fit["result"].params
    model_name = fit["model"].name

    out_dir.mkdir(parents=True, exist_ok=True)

    kappa_vals = np.asarray(P.kappa(p))
    sigma_vals = np.asarray(P.sigma(p))
    vx_vals = np.asarray(P.vx(p))
    vy_vals = np.asarray(P.vy(p))

    crop = mesh.loc_domain is not None

    _tripcolor(
        mesh,
        kappa_vals,
        save_path=out_dir / "kappa.pdf",
        crop_to_domain=crop,
        dpi=plot_dpi,
    )
    _tripcolor(
        mesh,
        sigma_vals,
        save_path=out_dir / "sigma.pdf",
        crop_to_domain=crop,
        dpi=plot_dpi,
    )

    if plot_marginal_sd:
        # Stationary fits don't carry a spatially varying SD, but the helper
        # still works (gives a near-constant field). It's costly for n ≈ 10k.
        fem = make_fem_base(mesh)
        print(f"[{model_name}] computing true marginal standard deviation...")
        sd_vals = _compute_marginal_sd(mesh, fem, p, batch=marg_sd_batch)
        _tripcolor(
            mesh,
            sd_vals,
            save_path=out_dir / "marginal_sd.pdf",
            crop_to_domain=crop,
            dpi=plot_dpi,
        )

    _plot_anisotropy_grid(
        mesh,
        vx_vals,
        vy_vals,
        out_dir / "v.pdf",
        n_pts_x=quiver_n_pts_x,
        n_pts_y=quiver_n_pts_y,
        length_scale=quiver_length_scale,
        crop_to_domain=crop,
    )

    _plot_iso_correlation(
        mesh,
        p,
        out_dir / "iso_correlation.pdf",
        n_pts_x=iso_corr_n_pts_x,
        n_pts_y=iso_corr_n_pts_y,
        scale=iso_corr_scale,
        crop_to_domain=crop,
    )


def run_dataset(
    dataset: str,
    *,
    output_root: Path,
    plot_marginal_sd: bool,
    iso_corr_n_pts_x: int,
    iso_corr_n_pts_y: int,
    iso_corr_scale: float,
    quiver_n_pts_x: int,
    quiver_n_pts_y: int,
    quiver_length_scale: float,
    marg_sd_batch: int,
    plot_dpi: int,
) -> None:
    ds_root = output_root / dataset
    processed_path = ds_root / "processed.pkl"
    fits_root = ds_root / "fits" / "full"
    if not processed_path.exists() or not fits_root.exists():
        print(f"[{dataset}] missing processed.pkl or fits dir — skipping")
        return

    processed = _load_pickle(processed_path)
    mesh = processed["mesh"]

    analysis_root = ds_root / "analysis" / "full_fields"
    for fit_path in sorted(fits_root.glob("*/fit.pkl")):
        model_name = fit_path.parent.name
        out_dir = analysis_root / model_name
        print(f"[{dataset}/{model_name}] generating plots → {out_dir}")
        plot_one_fit(
            fit_path,
            mesh,
            out_dir,
            plot_marginal_sd=plot_marginal_sd,
            iso_corr_n_pts_x=iso_corr_n_pts_x,
            iso_corr_n_pts_y=iso_corr_n_pts_y,
            iso_corr_scale=iso_corr_scale,
            quiver_n_pts_x=quiver_n_pts_x,
            quiver_n_pts_y=quiver_n_pts_y,
            quiver_length_scale=quiver_length_scale,
            marg_sd_batch=marg_sd_batch,
            plot_dpi=plot_dpi,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS),
        help="Datasets under examples/real_data/output to process.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("examples/real_data/output"),
    )
    parser.add_argument("--marginal-sd", action="store_true")
    parser.add_argument("--iso-corr-n-pts-x", type=int, default=10)
    parser.add_argument("--iso-corr-n-pts-y", type=int, default=10)
    parser.add_argument("--iso-corr-scale", type=float, default=1.0)
    parser.add_argument("--quiver-n-pts-x", type=int, default=12)
    parser.add_argument("--quiver-n-pts-y", type=int, default=12)
    parser.add_argument("--quiver-length-scale", type=float, default=1.0)
    parser.add_argument("--marg-sd-batch", type=int, default=128)
    parser.add_argument("--plot-dpi", type=int, default=300)
    args = parser.parse_args()

    for ds in args.datasets:
        run_dataset(
            ds,
            output_root=args.output_root,
            plot_marginal_sd=args.marginal_sd,
            iso_corr_n_pts_x=args.iso_corr_n_pts_x,
            iso_corr_n_pts_y=args.iso_corr_n_pts_y,
            iso_corr_scale=args.iso_corr_scale,
            quiver_n_pts_x=args.quiver_n_pts_x,
            quiver_n_pts_y=args.quiver_n_pts_y,
            quiver_length_scale=args.quiver_length_scale,
            marg_sd_batch=args.marg_sd_batch,
            plot_dpi=args.plot_dpi,
        )


if __name__ == "__main__":
    main()
