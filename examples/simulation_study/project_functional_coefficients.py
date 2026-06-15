from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as np

from examples.setup import gen_mesh
from examples.simulation_study.explore_params import _tripcolor
from examples.simulation_study.param_specs import (
    SimulationStudySpec,
    load_spec,
    mesh_kwargs,
    save_spec,
)
from fracnonstatspde.basis import Basis
from fracnonstatspde.mesh import domain_bounds, physical_bbox
from fracnonstatspde.parameters import (
    ModelConfig,
    make_calibrated_penalties,
    make_parameters,
)

TargetFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]

TARGET_NU = 0.75
PHYSICAL_DOMAIN_X = (0.0, 10.0)
PHYSICAL_DOMAIN_Y = (0.0, 10.0)
RANGE_LEFT = 0.5
RANGE_RIGHT = 5.0
MARGINAL_VARIANCE_BOTTOM = 0.2
MARGINAL_VARIANCE_TOP = 2.0


def target_vx(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.sin(x) + np.cos(y)


def _clipped_unit_coordinate(z: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    lo, hi = bounds
    return np.clip((z - lo) / (hi - lo), 0.0, 1.0)


def _paper_anisotropy_v(
    psi: np.ndarray,
    ratio: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert interpretable anisotropy angle/ratio to the paper's v-field.

    In the paper parameterization, the maximum-correlation direction has angle
    psi, while the parameterized vector has angle 2 * psi and norm log(ratio).
    """
    log_ratio = np.log(ratio)
    return log_ratio * np.cos(2.0 * psi), log_ratio * np.sin(2.0 * psi)


def _circular_anisotropy_v(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = 5.0, 5.0
    radius = np.hypot(x - cx, y - cy)
    psi = np.arctan2(y - cy, x - cx) + 0.5 * np.pi

    # Smoothly reduce the anisotropy ratio near the center where the tangential
    # direction is undefined.
    ratio = 5.0 + 5.0 * (1.0 - np.exp(-((radius / 2.0) ** 2)))
    return _paper_anisotropy_v(psi, ratio)
    # return 0.0, 0.0


def circular_anisotropy_vx(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    vx, _ = _circular_anisotropy_v(x, y)
    return vx


def circular_anisotropy_vy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    _, vy = _circular_anisotropy_v(x, y)
    return vy


def full_logkappa(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    del y
    # The extension is not part of the scientific domain, but it influences the
    # projected basis coefficients. Keep rho fixed at the nearest physical
    # boundary value outside the domain so the operator has sensible parameters
    # there without pulling the interior fit toward arbitrary extrapolated values.
    x_unit = _clipped_unit_coordinate(x, PHYSICAL_DOMAIN_X)
    rho = RANGE_LEFT + (RANGE_RIGHT - RANGE_LEFT) * x_unit
    kappa = np.sqrt(8.0 * TARGET_NU) / rho
    return np.log(kappa)
    # return np.log(np.sqrt(8.0 * TARGET_NU) / 4.0)


def full_logsigma(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    del x
    y_unit = _clipped_unit_coordinate(y, PHYSICAL_DOMAIN_Y)
    marginal_variance = (
        MARGINAL_VARIANCE_BOTTOM
        + (MARGINAL_VARIANCE_TOP - MARGINAL_VARIANCE_BOTTOM) * y_unit
    )
    return 0.5 * np.log(marginal_variance)
    # return np.log(1.0)


def _full_anisotropy_v(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Smooth sheared bands: direction bends across the domain, but does not
    # rotate around a center as in the circular-anisotropy example.
    psi = (
        0.20 * np.pi
        + 0.18 * np.pi * np.cos(np.pi * x / 10.0)
        - 0.12 * np.pi * np.cos(np.pi * y / 10.0)
    )
    ratio = (
        1.5
        + 1.2 * (0.5 + 0.5 * np.cos(np.pi * x / 10.0))
        + 1.0 * (0.5 + 0.5 * np.cos(np.pi * x / 10.0) * np.cos(np.pi * y / 10.0))
    )
    return _paper_anisotropy_v(psi, ratio)


def full_anisotropy_vx(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    vx, _ = _full_anisotropy_v(x, y)
    return vx


def full_anisotropy_vy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    _, vy = _full_anisotropy_v(x, y)
    return vy


# Edit these defaults and run:
#   uv run python -m examples.simulation_study.project_functional_coefficients
SPEC_NAME = "stationary_nu075"
OUTPUT_SPEC = "non_stationary_nu075"
# SPEC_NAME = "stationary"
# OUTPUT_SPEC = "non_stationary"
# OUTPUT_SPEC = "non_stationary_only_anisotropy"
OUTPUT_ROOT = Path("examples/simulation_study/output/explore")

# Map parameter names to Python functions evaluated on mesh vertex coordinates.
# Each function receives vectorized x and y arrays and must return one value per
# vertex, or a scalar that can be broadcast to all vertices.
TARGETS: dict[str, TargetFunction] = {
    "theta_logkappa": full_logkappa,
    "theta_logsigma": full_logsigma,
    # "theta_vx": full_anisotropy_vx,
    # "theta_vy": full_anisotropy_vy,
    "theta_vx": circular_anisotropy_vx,
    "theta_vy": circular_anisotropy_vy,
}

# If True, replace the stationary coefficient too. If False, only fit the
# non-stationary tail around the stationary value already in the loaded spec.
FIT_INTERCEPT = True

# Multiplies the same quadratic theta_tail penalty used by model fitting.
PENALTY_SCALE = 1.0


_PARAM_TO_PENALTY = {
    "theta_logkappa": "range",
    "theta_logsigma": "sd",
    "theta_vx": "anisotropy",
    "theta_vy": "anisotropy",
}


def _evaluate_target(
    target: TargetFunction,
    mesh,
) -> np.ndarray:
    if not callable(target):
        raise TypeError("Targets must be Python callables with signature f(x, y).")
    xy = np.asarray(mesh.vertices)
    x, y = xy[:, 0], xy[:, 1]
    values = target(x, y)
    return np.broadcast_to(np.asarray(values, dtype=float), x.shape)


def _project_to_basis(
    basis: Basis,
    target_values: np.ndarray,
    *,
    tau: float,
    penalty_scale: float,
    fit_intercept: bool,
    current_theta: np.ndarray | None = None,
) -> np.ndarray:
    if basis.n_bases == 0:
        return np.asarray([float(np.mean(target_values))])

    B_tail = basis.scaling_factor * np.asarray(basis.B_mat[:, 1:], dtype=float)
    q_diag = np.asarray(basis.Q_diag, dtype=float)
    penalty_diag = penalty_scale * tau * q_diag

    if fit_intercept:
        B = np.column_stack([np.ones(B_tail.shape[0]), B_tail])
        penalty = np.diag(np.r_[0.0, penalty_diag])
        lhs = B.T @ B + penalty
        rhs = B.T @ target_values
        return np.linalg.solve(lhs, rhs)

    if current_theta is None:
        raise ValueError("current_theta is required when fit_intercept=False.")
    intercept = float(current_theta[0])
    centered_target = target_values - intercept
    lhs = B_tail.T @ B_tail + np.diag(penalty_diag)
    rhs = B_tail.T @ centered_target
    tail = np.linalg.solve(lhs, rhs)
    return np.r_[intercept, tail]


def _basis_values(basis: Basis, theta: np.ndarray) -> np.ndarray:
    if basis.n_bases == 0:
        return np.asarray(basis.B_mat @ theta, dtype=float)
    return theta[0] + basis.scaling_factor * np.asarray(basis.B_mat[:, 1:]) @ theta[1:]


def _match_domain_value_range(
    basis: Basis,
    theta: np.ndarray,
    target_values: np.ndarray,
    mesh,
) -> np.ndarray:
    """Affine-rescale fitted basis values to match target min/max on the domain."""
    fitted_values = _basis_values(basis, theta)
    domain_mask = (
        np.asarray(mesh.mask, dtype=bool)
        if mesh.loc_domain is not None
        else np.ones_like(fitted_values, dtype=bool)
    )

    fit_min = float(np.min(fitted_values[domain_mask]))
    fit_max = float(np.max(fitted_values[domain_mask]))
    target_min = float(np.min(target_values[domain_mask]))
    target_max = float(np.max(target_values[domain_mask]))
    if abs(fit_max - fit_min) < 1e-12:
        return theta

    scale = (target_max - target_min) / (fit_max - fit_min)
    shift = target_min - scale * fit_min
    matched = np.asarray(theta, dtype=float).copy()
    matched[0] = scale * matched[0] + shift
    matched[1:] = scale * matched[1:]
    return matched


def _plot_max_correlation_direction(
    mesh,
    vx_vals: np.ndarray,
    vy_vals: np.ndarray,
    save_path: Path,
    *,
    stride: int,
    crop_to_domain: bool = True,
) -> None:
    pts = np.asarray(mesh.vertices)
    stride = max(1, int(stride))
    x_vals = np.unique(np.round(pts[:, 0], decimals=12))
    y_vals = np.unique(np.round(pts[:, 1], decimals=12))
    x_idx = np.searchsorted(x_vals, np.round(pts[:, 0], decimals=12))
    y_idx = np.searchsorted(y_vals, np.round(pts[:, 1], decimals=12))
    sub = np.where((x_idx % stride == 0) & (y_idx % stride == 0))[0]
    if crop_to_domain and mesh.loc_domain is not None:
        sub = sub[np.asarray(mesh.mask, dtype=bool)[sub]]

    psi = 0.5 * np.arctan2(vy_vals, vx_vals)
    ratio = np.exp(np.hypot(vx_vals, vy_vals))
    length = 0.2 + 0.8 * (ratio - 1.0) / max(float(np.max(ratio - 1.0)), 1e-12)
    dx = length * np.cos(psi)
    dy = length * np.sin(psi)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.quiver(
        pts[sub, 0],
        pts[sub, 1],
        dx[sub],
        dy[sub],
        angles="xy",
        scale_units="xy",
        scale=5.0,
        width=0.003,
        linewidth=0.4,
    )
    ax.set_aspect("equal", adjustable="box")
    if crop_to_domain and mesh.loc_domain is not None:
        xlim, ylim = domain_bounds(mesh)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_analytic_spinning_field(
    save_path: Path,
    *,
    cx: float = 5.0,
    cy: float = 5.0,
    xlim: tuple[float, float] = PHYSICAL_DOMAIN_X,
    ylim: tuple[float, float] = PHYSICAL_DOMAIN_Y,
    n_pts_x: int = 20,
    n_pts_y: int = 20,
    arrow_length: float = 0.35,
) -> None:
    """Reference plot of a CCW-tangent vector field around ``(cx, cy)``.

    Direction is generated analytically from sin/cos so the arrows rotate
    continuously around the center, by construction. Decoupled from the v
    basis projection — purely a visualization of the intended anisotropy
    direction for the circular non-stationary spec.
    """
    xs = np.linspace(xlim[0], xlim[1], n_pts_x)
    ys = np.linspace(ylim[0], ylim[1], n_pts_y)
    X, Y = np.meshgrid(xs, ys)
    dx_ = X - cx
    dy_ = Y - cy
    # CCW tangent direction (−sin θ, cos θ) with θ = arctan2(dy, dx).
    radius = np.hypot(dx_, dy_)
    radius_safe = np.where(radius > 1e-12, radius, 1.0)
    ex = -dy_ / radius_safe
    ey = dx_ / radius_safe
    # Shrink length smoothly near the center where direction is undefined.
    fade = 1.0 - np.exp(-((radius / 1.0) ** 2))
    dx_arr = arrow_length * fade * ex
    dy_arr = arrow_length * fade * ey

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.quiver(
        X,
        Y,
        dx_arr,
        dy_arr,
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
    step = 2.0
    ax.set_xticks(
        np.arange(np.ceil(xlim[0] / step) * step, xlim[1] + 0.5 * step, step).tolist()
    )
    ax.set_yticks(
        np.arange(np.ceil(ylim[0] / step) * step, ylim[1] + 0.5 * step, step).tolist()
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _build_template_parameters(spec: SimulationStudySpec):
    data_cfg = spec.data
    true_cfg = spec.true
    penalty_cfg = spec.penalties

    mesh = gen_mesh(data_cfg.mesh_size, **mesh_kwargs(spec))
    model_cfg = ModelConfig(
        m=true_cfg.m,
        d=2,
        anisotropy=true_cfg.anisotropy,
        fractional_smoothness=not float(true_cfg.nu).is_integer(),
        m_beta=true_cfg.m_beta,
    )
    p = make_parameters(
        mesh,
        model_cfg,
        n_freqs_logkappa=true_cfg.n_freqs,
        n_freqs_logsigma=true_cfg.n_freqs,
        n_freqs_v=true_cfg.n_freqs,
        lognu=float(np.log(true_cfg.nu)),
        penalties=penalty_cfg.make_penalties(),
        priors=spec.priors.make_priors(),
        basis_bbox=physical_bbox(mesh),
    )
    if penalty_cfg.calibrate_ns and p.bases.vx.n_bases > 0:
        p = replace(
            p,
            penalties=make_calibrated_penalties(
                p.bases,
                c_ns_range=penalty_cfg.c_ns_range,
                c_ns_sd=penalty_cfg.c_ns_sd,
                c_ns_anisotropy=penalty_cfg.c_ns_anisotropy,
                alpha=penalty_cfg.ns_alpha,
                n_samples=penalty_cfg.ns_samples,
                seed=penalty_cfg.ns_seed,
                mean_covariates=penalty_cfg.mean_covariates,
                v0=(float(p.theta_vx[0]), float(p.theta_vy[0])),
            ),
        )
    return mesh, p


def project_functional_coefficients(
    *,
    spec_name: str = SPEC_NAME,
    output_spec: str | Path = OUTPUT_SPEC,
    targets: dict[str, TargetFunction] = TARGETS,
    output_root: Path = OUTPUT_ROOT,
    fit_intercept: bool = FIT_INTERCEPT,
    penalty_scale: float = PENALTY_SCALE,
) -> Path:
    spec = load_spec(spec_name)
    projection_mesh_kwargs = mesh_kwargs(spec)
    mesh, p = _build_template_parameters(spec)
    true_cfg = spec.true

    theta_values = {
        "theta_logkappa": true_cfg.theta_logkappa,
        "theta_logsigma": true_cfg.theta_logsigma,
        "theta_vx": true_cfg.theta_vx,
        "theta_vy": true_cfg.theta_vy,
    }
    bases = {
        "theta_logkappa": p.bases.logkappa,
        "theta_logsigma": p.bases.logsigma,
        "theta_vx": p.bases.vx,
        "theta_vy": p.bases.vy,
    }

    out_dir = output_root / Path(output_spec).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict[str, float]] = {}

    for name, target in targets.items():
        if name not in bases:
            expected = ", ".join(bases)
            raise ValueError(f"Unknown target {name!r}. Expected one of: {expected}.")

        basis = bases[name]
        current = theta_values[name]
        current_theta = None if current is None else np.asarray(current, dtype=float)
        target_values = _evaluate_target(target, mesh)
        penalty_name = _PARAM_TO_PENALTY[name]
        tau = float(getattr(p.penalties, penalty_name))

        theta = _project_to_basis(
            basis,
            target_values,
            tau=tau,
            penalty_scale=penalty_scale,
            fit_intercept=fit_intercept,
            current_theta=current_theta,
        )
        if name == "theta_logkappa":
            theta = _match_domain_value_range(basis, theta, target_values, mesh)
        fitted_values = _basis_values(basis, theta)
        residual = fitted_values - target_values
        roughness = float(np.sum(np.asarray(basis.Q_diag) * theta[1:] ** 2))

        theta_values[name] = [float(v) for v in theta]
        metrics[name] = {
            "tau": tau,
            "penalty_scale": float(penalty_scale),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "max_abs_error": float(np.max(np.abs(residual))),
            "roughness": roughness,
            "penalty_value": float(0.5 * penalty_scale * tau * roughness),
        }

        _tripcolor(
            mesh,
            target_values,
            out_dir / f"{name}_target.png",
            symmetric=False,
            crop_to_domain=spec.plots.crop_to_domain,
        )
        _tripcolor(
            mesh,
            fitted_values,
            out_dir / f"{name}_basis_fit.png",
            symmetric=False,
            crop_to_domain=spec.plots.crop_to_domain,
        )
        _tripcolor(
            mesh,
            residual,
            out_dir / f"{name}_residual.png",
            symmetric=True,
            crop_to_domain=spec.plots.crop_to_domain,
        )

    new_true = replace(true_cfg, **theta_values)
    new_data = replace(
        spec.data,
        extension_distance=float(projection_mesh_kwargs["extension_distance"]),
    )
    new_spec = replace(spec, true=new_true, data=new_data)
    spec_path = save_spec(new_spec, output_spec)

    if "theta_vx" in targets or "theta_vy" in targets:
        vx_values = theta_values["theta_vx"]
        vy_values = theta_values["theta_vy"]
        vx = None if vx_values is None else np.asarray(vx_values, dtype=float)
        vy = None if vy_values is None else np.asarray(vy_values, dtype=float)
        if (
            vx is not None
            and vy is not None
            and vx.size == 1 + p.bases.vx.n_bases
            and vy.size == 1 + p.bases.vy.n_bases
        ):
            _plot_max_correlation_direction(
                mesh,
                _basis_values(p.bases.vx, vx),
                _basis_values(p.bases.vy, vy),
                out_dir / "max_correlation_direction.png",
                stride=spec.plots.quiver_stride,
                crop_to_domain=spec.plots.crop_to_domain,
            )

        if (
            targets.get("theta_vx") is circular_anisotropy_vx
            or targets.get("theta_vy") is circular_anisotropy_vy
        ):
            _plot_analytic_spinning_field(
                out_dir / "max_correlation_direction_analytic.pdf"
            )

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[project_functional_coefficients] wrote spec to {spec_path}")
    print(f"[project_functional_coefficients] wrote diagnostics to {out_dir}")
    for name, row in metrics.items():
        print(
            f"  {name}: rmse={row['rmse']:.4g}, "
            f"max_abs_error={row['max_abs_error']:.4g}, "
            f"penalty={row['penalty_value']:.4g}, tau={row['tau']:.4g}"
        )
    return spec_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project target functions onto the non-stationary basis."
    )
    parser.add_argument("--spec", default=SPEC_NAME)
    parser.add_argument("--output-spec", default=OUTPUT_SPEC)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    project_functional_coefficients(
        spec_name=args.spec,
        output_spec=args.output_spec,
    )


if __name__ == "__main__":
    main()
