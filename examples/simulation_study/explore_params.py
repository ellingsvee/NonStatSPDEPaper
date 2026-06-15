from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.ticker import FixedLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

from examples.setup import _to_scipy_csc, gen_mesh, gen_true_params, simulate_spde_field
from examples.simulation_study.param_specs import (
    SimulationStudySpec,
    load_spec,
    mesh_kwargs,
)
from fracnonstatspde import parameters as P
from fracnonstatspde.matrices import compute_marginal_blocks, make_fem_base
from fracnonstatspde.mesh import domain_bounds


@dataclass
class ExploreConfig:
    run_name: str = "default"
    spec_name: str = "default"
    spec: SimulationStudySpec | None = None
    output_root: Path = field(
        default_factory=lambda: Path("examples/simulation_study/output/explore")
    )

    def resolved_spec(self) -> SimulationStudySpec:
        return self.spec if self.spec is not None else load_spec(self.spec_name)


def _set_even_ticks(ax, xlim, ylim, step: float = 2.0) -> None:
    """Place ticks at integer multiples of ``step`` covering ``xlim``/``ylim``."""
    x0, x1 = float(xlim[0]), float(xlim[1])
    y0, y1 = float(ylim[0]), float(ylim[1])
    xticks = np.arange(
        np.ceil(x0 / step) * step, np.floor(x1 / step) * step + 0.5 * step, step
    )
    yticks = np.arange(
        np.ceil(y0 / step) * step, np.floor(y1 / step) * step + 0.5 * step, step
    )
    ax.xaxis.set_major_locator(FixedLocator(xticks.tolist()))
    ax.yaxis.set_major_locator(FixedLocator(yticks.tolist()))


def _H_main_eigvec(vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Main-eigenvector direction (cos ψ, sin ψ) of H, parametrized by v.

    With ``H = cosh(‖v‖) I + sinh(‖v‖)/‖v‖ · [[vx, vy], [vy, -vx]]``, the
    eigenpair for λ_max = exp(‖v‖) is e_max = (cos ψ, sin ψ) where
    ``(cos 2ψ, sin 2ψ) = v / ‖v‖``, i.e. ψ = ½·arctan2(vy, vx).
    """
    psi = 0.5 * np.arctan2(vy, vx)
    return np.cos(psi), np.sin(psi)


def _tripcolor(
    mesh,
    values: np.ndarray,
    save_path: Path,
    *,
    cmap: str = "viridis",
    symmetric: bool = False,
    crop_to_domain: bool = True,
    dpi: int = 300,
) -> None:
    vals = np.asarray(values)
    scale_vals = vals
    if crop_to_domain and mesh.loc_domain is not None:
        scale_vals = vals[np.asarray(mesh.mask, dtype=bool)]
    if symmetric:
        a = float(np.max(np.abs(scale_vals)))
        vmin, vmax = -a, a
    else:
        vmin, vmax = float(np.min(scale_vals)), float(np.max(scale_vals))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    tpc = ax.tripcolor(
        mesh.vertices[:, 0],
        mesh.vertices[:, 1],
        mesh.simplices,
        vals,
        shading="gouraud",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_aspect("equal", adjustable="box")
    if crop_to_domain and mesh.loc_domain is not None:
        xlim, ylim = domain_bounds(mesh)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    else:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
    _set_even_ticks(ax, xlim, ylim)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(tpc, cax=cax)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def _plot_field(
    mesh,
    field_vals: np.ndarray,
    save_path: Path,
    *,
    crop_to_domain: bool = True,
    dpi: int = 300,
) -> None:
    _tripcolor(
        mesh,
        field_vals,
        save_path=save_path,
        cmap="viridis",
        symmetric=True,
        crop_to_domain=crop_to_domain,
        dpi=dpi,
    )


def _plot_anisotropy(
    mesh,
    vx_vals: np.ndarray,
    vy_vals: np.ndarray,
    save_path: Path,
    *,
    stride: int,
    crop_to_domain: bool = True,
    length_scale: float = 1.0,
) -> None:
    """Quiver of the main eigenvector of H at each mesh vertex.

    Each arrow points along e_max (the eigenvector of H with largest
    eigenvalue, i.e. the direction of maximum correlation), obtained from v
    via the closed form in :func:`_H_main_eigvec`. Arrow length is rescaled
    by the local anisotropy ratio λ_max/λ_min = exp(‖v‖).
    """
    pts = np.asarray(mesh.vertices)
    vx_vals = np.asarray(vx_vals)
    vy_vals = np.asarray(vy_vals)

    stride = max(1, int(stride))
    x_vals = np.unique(np.round(pts[:, 0], decimals=12))
    y_vals = np.unique(np.round(pts[:, 1], decimals=12))
    x_idx = np.searchsorted(x_vals, np.round(pts[:, 0], decimals=12))
    y_idx = np.searchsorted(y_vals, np.round(pts[:, 1], decimals=12))
    sub = np.where((x_idx % stride == 0) & (y_idx % stride == 0))[0]
    if crop_to_domain and mesh.loc_domain is not None:
        sub = sub[np.asarray(mesh.mask, dtype=bool)[sub]]

    ex, ey = _H_main_eigvec(vx_vals, vy_vals)
    ratio = np.exp(np.sqrt(vx_vals**2 + vy_vals**2))
    length = 0.2 + 0.8 * (ratio - 1.0) / max(float(np.max(ratio - 1.0)), 1e-12)
    dx = length * ex
    dy = length * ey

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.quiver(
        pts[sub, 0],
        pts[sub, 1],
        dx[sub],
        dy[sub],
        angles="xy",
        scale_units="xy",
        scale=max(2.0 / length_scale, 1e-6),
        width=0.003,
        linewidth=0.4,
    )
    ax.set_aspect("equal", adjustable="box")
    if crop_to_domain and mesh.loc_domain is not None:
        xlim, ylim = domain_bounds(mesh)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    else:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
    _set_even_ticks(ax, xlim, ylim)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_anisotropy_grid(
    mesh,
    vx_vals: np.ndarray,
    vy_vals: np.ndarray,
    save_path: Path,
    *,
    n_pts_x: int = 12,
    n_pts_y: int = 12,
    length_scale: float = 1.0,
    crop_to_domain: bool = True,
) -> None:
    """Quiver of H's main eigenvector on a regular n_pts_x × n_pts_y sampling
    grid; values at each sample are read from the nearest mesh vertex.

    Works for unstructured meshes (real-data fits), unlike ``_plot_anisotropy``
    which relies on a tensor-product structure to stride. The direction is
    computed via :func:`_H_main_eigvec`, i.e. the eigenvector of H for
    λ_max = exp(‖v‖).
    """
    pts = np.asarray(mesh.vertices)
    vx_vals = np.asarray(vx_vals)
    vy_vals = np.asarray(vy_vals)

    if crop_to_domain and mesh.loc_domain is not None:
        xlim, ylim = domain_bounds(mesh)
    else:
        xlim = (float(mesh.bbox.xmin), float(mesh.bbox.xmax))
        ylim = (float(mesh.bbox.ymin), float(mesh.bbox.ymax))

    xs = np.linspace(xlim[0], xlim[1], n_pts_x)
    ys = np.linspace(ylim[0], ylim[1], n_pts_y)
    X, Y = np.meshgrid(xs, ys)
    loc = np.column_stack([X.ravel(), Y.ravel()])

    diff = loc[:, None, :] - pts[None, :, :]
    nearest = np.argmin(np.sum(diff * diff, axis=-1), axis=1)
    vx_s = vx_vals[nearest]
    vy_s = vy_vals[nearest]

    ex, ey = _H_main_eigvec(vx_s, vy_s)
    ratio = np.exp(np.sqrt(vx_s**2 + vy_s**2))
    # Length scaled to roughly one grid spacing, modulated by local anisotropy.
    spacing = max(
        min(
            (xlim[1] - xlim[0]) / max(n_pts_x - 1, 1),
            (ylim[1] - ylim[0]) / max(n_pts_y - 1, 1),
        ),
        1e-12,
    )
    base = 0.4 + 0.6 * (ratio - 1.0) / max(float(np.max(ratio - 1.0)), 1e-12)
    length = base * spacing * length_scale
    dx = length * ex
    dy = length * ey

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.quiver(
        loc[:, 0],
        loc[:, 1],
        dx,
        dy,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.004,
        pivot="middle",
        linewidth=0.4,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _set_even_ticks(ax, xlim, ylim)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_iso_correlation(
    mesh,
    p,
    save_path: Path,
    *,
    n_pts_x: int = 10,
    n_pts_y: int = 10,
    scale: float = 1.0,
    crop_to_domain: bool = True,
) -> None:
    """Combined plot of correlation range and anisotropy as iso-correlation
    ellipses (boundary where the correlation drops to ≈0.13).

    At each sample location the ellipse has semi-axes ρ_max and ρ_min along
    the eigenvectors of H, where
        ρ = sqrt(8 ν) / κ
        ρ_max = ρ · exp(‖v‖ / 2),  ρ_min = ρ · exp(-‖v‖ / 2)
    and the orientation ψ satisfies (cos 2ψ, sin 2ψ) = v / ‖v‖.
    """
    if crop_to_domain and mesh.loc_domain is not None:
        xlim, ylim = domain_bounds(mesh)
    else:
        xlim = (float(mesh.bbox.xmin), float(mesh.bbox.xmax))
        ylim = (float(mesh.bbox.ymin), float(mesh.bbox.ymax))

    xs = np.linspace(xlim[0], xlim[1], n_pts_x)
    ys = np.linspace(ylim[0], ylim[1], n_pts_y)
    X, Y = np.meshgrid(xs, ys)
    loc = np.column_stack([X.ravel(), Y.ravel()])

    verts = np.asarray(mesh.vertices)
    # Map each sample location to its nearest mesh vertex to read off
    # parameter values. The non-stationary parameters are smooth, so
    # nearest-vertex interpolation is enough for visualization.
    diff = loc[:, None, :] - verts[None, :, :]
    nearest = np.argmin(np.sum(diff * diff, axis=-1), axis=1)

    kappa_vals = np.asarray(P.kappa(p))[nearest]
    vx_vals = np.asarray(P.vx(p))[nearest]
    vy_vals = np.asarray(P.vy(p))[nearest]
    nu_val = float(P.nu(p))

    v_norm = np.sqrt(vx_vals**2 + vy_vals**2)
    psi = 0.5 * np.arctan2(vy_vals, vx_vals)
    corr_range = np.sqrt(8.0 * nu_val) / kappa_vals
    rho_max = scale * corr_range * np.exp(0.5 * v_norm)
    rho_min = scale * corr_range * np.exp(-0.5 * v_norm)

    fig, ax = plt.subplots(figsize=(6, 5))
    for i in range(loc.shape[0]):
        ax.add_patch(
            Ellipse(
                xy=loc[i],
                width=2.0 * rho_max[i],
                height=2.0 * rho_min[i],
                angle=float(np.rad2deg(psi[i])),
                linewidth=1.2,
                facecolor="none",
                edgecolor="blue",
            )
        )
    ax.scatter(loc[:, 0], loc[:, 1], c="red", s=6, zorder=3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _set_even_ticks(ax, xlim, ylim)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _diag_of_inverse(factor, n: int, batch: int) -> np.ndarray:
    """Return diag(A^{-1}) for the SPD A behind a CHOLMOD factor.

    Solves A X = E_k in batches of unit columns. Each batch returns an
    n × batch dense matrix; we read only the on-diagonal entries.
    """
    diag = np.zeros(n)
    for start in range(0, n, batch):
        end = min(start + batch, n)
        width = end - start
        E = np.zeros((n, width))
        E[np.arange(start, end), np.arange(width)] = 1.0
        Y = factor.solve(E)
        diag[start:end] = Y[np.arange(start, end), np.arange(width)]
    return diag


def _compute_marginal_sd(mesh, fem, p, *, batch: int = 128) -> np.ndarray:
    """Marginal sd at each FEM node via the marginal-form blocks."""
    from sksparse.cholmod import cho_factor

    mb = compute_marginal_blocks(mesh, fem, p)
    n = mb.n
    diag_var = np.zeros(n)
    for B in mb.blocks:
        factor = cho_factor(_to_scipy_csc(B))
        diag_var += _diag_of_inverse(factor, n, batch)
    return np.sqrt(diag_var)


def explore(cfg: ExploreConfig) -> Path:
    study_spec = cfg.resolved_spec()
    data_cfg = study_spec.data
    plot_cfg = study_spec.plots

    out_dir = cfg.output_root / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = gen_mesh(data_cfg.mesh_size, **mesh_kwargs(study_spec))
    print(
        f"[explore:{cfg.run_name}] generated mesh with {mesh.vertices.shape[0]} vertices and {mesh.simplices.shape[0]} simplices"
    )

    fem = make_fem_base(mesh)

    p, ops, _ = gen_true_params(mesh, fem, study_spec.true)
    p = replace(
        p,
        logsigmae=jnp.asarray(float(np.log(data_cfg.sigmae)), dtype=p.logsigmae.dtype),
    )

    del ops  # use the covariance-form sampler below instead of operator-form Q
    rng = np.random.default_rng(data_cfg.sim_seed)
    field_vals = np.asarray(simulate_spde_field(mesh, fem, p, 1, rng)).squeeze(-1)

    kappa_vals = np.asarray(P.kappa(p))
    sigma_vals = np.asarray(P.sigma(p))
    vx_vals = np.asarray(P.vx(p))
    vy_vals = np.asarray(P.vy(p))

    _plot_field(
        mesh,
        field_vals,
        out_dir / "field.pdf",
        crop_to_domain=plot_cfg.crop_to_domain,
        dpi=plot_cfg.plot_dpi,
    )
    _tripcolor(
        mesh,
        kappa_vals,
        save_path=out_dir / "kappa.pdf",
        crop_to_domain=plot_cfg.crop_to_domain,
        dpi=plot_cfg.plot_dpi,
    )
    nu_val = float(P.nu(p))
    corr_range_vals = np.sqrt(8.0 * nu_val) / kappa_vals
    _tripcolor(
        mesh,
        corr_range_vals,
        save_path=out_dir / "corr_range.pdf",
        crop_to_domain=plot_cfg.crop_to_domain,
        dpi=plot_cfg.plot_dpi,
    )
    _tripcolor(
        mesh,
        sigma_vals,
        save_path=out_dir / "sigma.pdf",
        crop_to_domain=plot_cfg.crop_to_domain,
        dpi=plot_cfg.plot_dpi,
    )

    if plot_cfg.plot_true_sd:
        print(f"[explore:{cfg.run_name}] computing true marginal standard deviation...")
        sd_vals = _compute_marginal_sd(mesh, fem, p, batch=plot_cfg.marg_sd_batch)
        _tripcolor(
            mesh,
            sd_vals,
            save_path=out_dir / "marginal_sd.pdf",
            crop_to_domain=plot_cfg.crop_to_domain,
            dpi=plot_cfg.plot_dpi,
        )

    _plot_anisotropy(
        mesh,
        vx_vals,
        vy_vals,
        out_dir / "v.pdf",
        stride=plot_cfg.quiver_stride,
        crop_to_domain=plot_cfg.crop_to_domain,
        length_scale=plot_cfg.quiver_length_scale,
    )

    _plot_iso_correlation(
        mesh,
        p,
        out_dir / "iso_correlation.pdf",
        n_pts_x=plot_cfg.iso_corr_n_pts_x,
        n_pts_y=plot_cfg.iso_corr_n_pts_y,
        scale=plot_cfg.iso_corr_scale,
        crop_to_domain=plot_cfg.crop_to_domain,
    )

    print(f"[explore:{cfg.run_name}] saved plots to {out_dir}")
    return out_dir


def main() -> None:
    CONFIG = ExploreConfig(
        # run_name="non_stationary_m4",
        # spec_name="non_stationary_m4",
        run_name="test_extra",
        spec_name="test_extra",
        # run_name="non_stationary",
        # spec_name="non_stationary",
        # run_name="non_stationary_only_anisotropy",
        # spec_name="non_stationary_only_anisotropy",
        # run_name="non_stationary",
        # spec_name="non_stationary",
        # run_name="non_stationary_nu075",
        # spec_name="non_stationary_nu075",
    )
    explore(CONFIG)


if __name__ == "__main__":
    main()
