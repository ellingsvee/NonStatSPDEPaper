from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

from examples.setup import (
    _sample_domain_points,
    gen_mesh,
    gen_true_params,
    simulate_spde_field,
)
from examples.simulation_study.explore_params import _compute_marginal_sd
from examples.simulation_study.fit_single import _build_init_params
from examples.simulation_study.param_specs import (
    ModelSpec,
    SimulationStudySpec,
    fit_model_config,
    load_spec,
    mesh_kwargs,
)
from fracnonstatspde import parameters as P
from fracnonstatspde.inference import predict
from fracnonstatspde.matrices import make_fem_base
from fracnonstatspde.mesh import create_observation_matrix, domain_bounds
from fracnonstatspde.optimization import fit_adam_lbfgs


@dataclass
class VisualizeConfig:
    """All knobs for :func:`run_visualization`."""

    run_name: str = "non_stationary"
    spec_name: str = "non_stationary"
    spec: SimulationStudySpec | None = None
    model: ModelSpec = field(
        default_factory=lambda: ModelSpec(
            name="frac_non_stat", nu=0.5, n_freqs=2, fit_nu=True
        )
    )
    n_obs: int = 500
    pred_grid: int = 120
    realization_seed: int = 7
    output_root: Path = field(default_factory=lambda: Path("temp"))
    marg_sd_batch: int = 128
    crop_to_domain: bool = True
    dpi: int = 200

    def resolved_spec(self) -> SimulationStudySpec:
        return self.spec if self.spec is not None else load_spec(self.spec_name)


def _set_even_ticks(ax, xlim, ylim, step: float = 2.0) -> None:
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


def _tripcolor_field(
    mesh,
    values: np.ndarray,
    save_path: Path,
    title: str,
    *,
    cmap: str = "viridis",
    symmetric: bool = False,
    crop_to_domain: bool = True,
    dpi: int = 200,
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
    ax.set_title(title)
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


def _imshow_grid(
    values: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    save_path: Path,
    title: str,
    *,
    cmap: str = "viridis",
    symmetric: bool = False,
    overlay_xy: np.ndarray | None = None,
    dpi: int = 200,
) -> None:
    if symmetric:
        a = float(np.max(np.abs(values)))
        vmin, vmax = -a, a
    else:
        vmin, vmax = float(np.min(values)), float(np.max(values))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(
        values,
        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="bilinear",
    )
    if overlay_xy is not None:
        ax.scatter(
            overlay_xy[:, 0],
            overlay_xy[:, 1],
            s=3,
            c="k",
            alpha=0.4,
            linewidths=0,
        )
    ax.set_title(title)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _set_even_ticks(ax, xlim, ylim)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im, cax=cax)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def _generate_data(mesh, fem, p_true, n_obs: int, data_seed: int):
    """Re-implements :func:`gen_observations` but also returns the latent
    field that generated the data, so it can be plotted as ground truth."""
    rng = np.random.default_rng(data_seed)
    field_arr = np.asarray(simulate_spde_field(mesh, fem, p_true, 1, rng)).squeeze(-1)
    obs_xy = _sample_domain_points(mesh, n_obs, rng)
    A_obs = create_observation_matrix(mesh, obs_xy)
    sigmae = float(P.sigmae(p_true))
    Y_clean = np.asarray(A_obs.to_dense()) @ field_arr
    Y_obs = Y_clean + rng.standard_normal(n_obs) * sigmae
    return jnp.asarray(Y_obs[:, None]), A_obs, jnp.asarray(field_arr), obs_xy


def _build_pred_grid(mesh, n: int):
    xlim, ylim = domain_bounds(mesh)
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    if mesh.loc_domain is not None:
        from fracnonstatspde.mesh import _points_in_polygon

        # Shrink each grid point slightly toward the centroid so that any
        # point on the polygon boundary falls strictly inside, which keeps
        # the barycentric projector happy.
        domain = np.asarray(mesh.loc_domain)
        centroid = domain.mean(axis=0)
        shrunk = pts + 1e-6 * (centroid - pts)
        inside = _points_in_polygon(shrunk, domain)
        pts = pts[inside]
        idx = np.where(inside)[0]
    else:
        idx = np.arange(pts.shape[0])
    return pts, idx, (xs, ys, X.shape)


def run_visualization(cfg: VisualizeConfig) -> Path:
    study_spec = cfg.resolved_spec()
    data_cfg = study_spec.data
    opt_cfg = study_spec.optimization

    out_dir = cfg.output_root / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[visualize:{cfg.run_name}] building mesh, FEM base, and true params...")
    mesh = gen_mesh(data_cfg.mesh_size, **mesh_kwargs(study_spec))
    fem = make_fem_base(mesh)
    p_true, _ops_true, _ = gen_true_params(mesh, fem, study_spec.true)
    p_true = replace(
        p_true,
        logsigmae=jnp.asarray(
            float(np.log(data_cfg.sigmae)), dtype=p_true.logsigmae.dtype
        ),
    )

    print(
        f"[visualize:{cfg.run_name}] simulating field and {cfg.n_obs} observations..."
    )
    Y_obs, A_obs, true_field, obs_xy = _generate_data(
        mesh, fem, p_true, n_obs=cfg.n_obs, data_seed=data_cfg.data_seed
    )

    print(f"[visualize:{cfg.run_name}] building initial parameters and fitting...")
    fit_cfg_view = fit_model_config(study_spec)
    p_init, rc = _build_init_params(
        mesh,
        p_true,
        # _build_init_params expects a FitSingleConfig-like object; reusing
        # by constructing an ad-hoc shim is heavier than just inlining the
        # required attributes via a small dataclass.
        _FitSingleShim(model=cfg.model, spec=study_spec),
    )

    print(
        f"[visualize:{cfg.run_name}] model={cfg.model.name} "
        f"(nu={cfg.model.nu}, n_freqs={cfg.model.n_freqs}, fit_nu={cfg.model.fit_nu}) "
        f"m_true={study_spec.true.m} m_fit={fit_cfg_view.m}"
    )

    res = fit_adam_lbfgs(
        p_init,
        Y_obs,
        A_obs,
        mesh,
        fem,
        rc,
        fixed_nu=not cfg.model.fit_nu,
        adam_iter=opt_cfg.max_iter,
        lbfgs_iter=opt_cfg.lbfgs_iter,
        lr=opt_cfg.lr,
        ftol_rel=opt_cfg.ftol_rel,
        gtol=opt_cfg.gtol,
        log_every=opt_cfg.log_every,
    )
    print(res)
    p_fit = res.params

    print(f"[visualize:{cfg.run_name}] drawing a realization from the fit...")
    rng_real = np.random.default_rng(cfg.realization_seed)
    realization = np.asarray(
        simulate_spde_field(mesh, fem, p_fit, 1, rng_real)
    ).squeeze(-1)

    print(f"[visualize:{cfg.run_name}] computing estimated correlation range and SD...")
    corr_range_vals = np.asarray(P.corr_range(p_fit))
    marg_sd_vals = _compute_marginal_sd(mesh, fem, p_fit, batch=cfg.marg_sd_batch)

    print(f"[visualize:{cfg.run_name}] building prediction grid and kriging...")
    grid_pts, grid_idx, (xs, ys, grid_shape) = _build_pred_grid(mesh, cfg.pred_grid)
    A_pred = create_observation_matrix(mesh, grid_pts)
    mean_pred, var_pred = predict(Y_obs, A_obs, A_pred, p_fit, mesh, fem, rc)
    mean_pred = np.asarray(mean_pred).reshape(-1)
    std_pred = np.sqrt(np.asarray(var_pred).reshape(-1))

    mean_grid = np.full(grid_shape[0] * grid_shape[1], np.nan)
    std_grid = np.full(grid_shape[0] * grid_shape[1], np.nan)
    mean_grid[grid_idx] = mean_pred
    std_grid[grid_idx] = std_pred
    mean_grid = mean_grid.reshape(grid_shape)
    std_grid = std_grid.reshape(grid_shape)
    xlim, ylim = domain_bounds(mesh)

    print(f"[visualize:{cfg.run_name}] writing plots to {out_dir}")
    _tripcolor_field(
        mesh,
        realization,
        out_dir / "estimated_realization.pdf",
        title="Realization from fitted model",
        symmetric=True,
        crop_to_domain=cfg.crop_to_domain,
        dpi=cfg.dpi,
    )
    _tripcolor_field(
        mesh,
        corr_range_vals,
        out_dir / "estimated_corr_range.pdf",
        title=r"Estimated correlation range $\sqrt{8\nu}/\kappa$",
        crop_to_domain=cfg.crop_to_domain,
        dpi=cfg.dpi,
    )
    _tripcolor_field(
        mesh,
        marg_sd_vals,
        out_dir / "estimated_marginal_sd.pdf",
        title="Estimated marginal std. dev.",
        crop_to_domain=cfg.crop_to_domain,
        dpi=cfg.dpi,
    )
    _tripcolor_field(
        mesh,
        np.asarray(true_field),
        out_dir / "true_field.pdf",
        title="True field (data-generating)",
        symmetric=True,
        crop_to_domain=cfg.crop_to_domain,
        dpi=cfg.dpi,
    )
    obs_xy_np = np.asarray(obs_xy)
    _imshow_grid(
        mean_grid,
        xlim,
        ylim,
        out_dir / "kriging_mean.pdf",
        title="Kriging posterior mean",
        symmetric=True,
        overlay_xy=obs_xy_np,
        dpi=cfg.dpi,
    )
    _imshow_grid(
        std_grid,
        xlim,
        ylim,
        out_dir / "kriging_std.pdf",
        title="Kriging posterior std. dev.",
        overlay_xy=obs_xy_np,
        dpi=cfg.dpi,
    )

    print(f"[visualize:{cfg.run_name}] done")
    return out_dir


@dataclass
class _FitSingleShim:
    """Minimal stand-in accepted by :func:`_build_init_params`."""

    model: ModelSpec
    spec: SimulationStudySpec

    def resolved_spec(self) -> SimulationStudySpec:
        return self.spec


def main() -> None:
    CONFIG = VisualizeConfig(
        run_name="non_stationary",
        spec_name="non_stationary",
        model=ModelSpec(name="frac_non_stat", nu=0.5, n_freqs=2, fit_nu=True),
        n_obs=1000,
    )
    run_visualization(CONFIG)


if __name__ == "__main__":
    main()
