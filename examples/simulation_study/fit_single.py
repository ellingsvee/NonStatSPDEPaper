from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from examples.setup import (
    gen_mesh,
    gen_observations,
    gen_true_params,
)
from examples.simulation_study.explore_params import (
    _plot_anisotropy,
    _tripcolor,
)
from examples.simulation_study.param_specs import (
    ModelSpec,
    SimulationStudySpec,
    fit_model_config,
    load_spec,
    mesh_kwargs,
)
from fracnonstatspde import parameters as P
from fracnonstatspde.inference import (
    corr_range_stat,
    kappa_stat,
    sigma_stat,
)
from fracnonstatspde.matrices import RationalCoeffs, load_rational_coeffs, make_fem_base
from fracnonstatspde.mesh import physical_bbox
from fracnonstatspde.optimization import fit_adam_lbfgs
from fracnonstatspde.parameters import (
    ModelConfig,
    Parameters,
    make_calibrated_penalties,
    make_parameters,
)


@dataclass
class FitSingleConfig:
    run_name: str = "default"
    model: ModelSpec = field(
        default_factory=lambda: ModelSpec(
            name="frac_non_stat", nu=0.5, n_freqs=2, fit_nu=True
        )
    )
    spec_name: str = "default"
    spec: SimulationStudySpec | None = None
    output_root: Path = field(
        default_factory=lambda: Path("examples/simulation_study/output/fit_single")
    )

    def resolved_spec(self) -> SimulationStudySpec:
        return self.spec if self.spec is not None else load_spec(self.spec_name)


def _build_init_params(
    mesh, p_true: Parameters, cfg: FitSingleConfig
) -> tuple[Parameters, RationalCoeffs]:
    study_spec = cfg.resolved_spec()
    spec = cfg.model
    fit_cfg = fit_model_config(study_spec)
    init_cfg = study_spec.init
    penalty_cfg = study_spec.penalties
    fractional = spec.fractional
    n_freqs = spec.n_freqs  # 0 -> stationary
    n_basis = (n_freqs + 1) ** 2 - 1

    rc = load_rational_coeffs(m=fit_cfg.m)
    model_cfg = ModelConfig(
        m=fit_cfg.m,
        d=2,
        anisotropy=fit_cfg.anisotropy,
        fractional_smoothness=fractional,
        m_beta=fit_cfg.m_beta,
    )

    lognu = float(np.log(spec.nu)) if not spec.fit_nu else init_cfg.lognu

    lk0 = (
        float(p_true.theta_logkappa[0])
        if init_cfg.logkappa0 is None
        else float(init_cfg.logkappa0)
    )
    ls0 = (
        float(p_true.theta_logsigma[0])
        if init_cfg.logsigma0 is None
        else float(init_cfg.logsigma0)
    )
    zeros = jnp.zeros(n_basis)
    theta_logkappa = jnp.concatenate([jnp.asarray([lk0]), zeros])
    theta_logsigma = jnp.concatenate([jnp.asarray([ls0]), zeros])
    theta_vx = jnp.concatenate([jnp.asarray([init_cfg.v0]), zeros])
    theta_vy = jnp.concatenate([jnp.asarray([init_cfg.v0]), zeros])

    p_init = make_parameters(
        mesh,
        model_cfg,
        n_freqs_logkappa=n_freqs,
        n_freqs_logsigma=n_freqs,
        n_freqs_v=n_freqs,
        lognu=lognu,
        logsigmae=init_cfg.logsigmae,
        theta_logkappa=theta_logkappa,
        theta_logsigma=theta_logsigma,
        theta_vx=theta_vx,
        theta_vy=theta_vy,
        priors=study_spec.priors.make_priors(),
        penalties=penalty_cfg.make_penalties(),
        basis_bbox=physical_bbox(mesh),
    )
    if penalty_cfg.calibrate_ns and n_basis > 0:
        p_init = replace(
            p_init,
            penalties=make_calibrated_penalties(
                p_init.bases,
                c_ns_range=penalty_cfg.c_ns_range,
                c_ns_sd=penalty_cfg.c_ns_sd,
                c_ns_anisotropy=penalty_cfg.c_ns_anisotropy,
                alpha=penalty_cfg.ns_alpha,
                n_samples=penalty_cfg.ns_samples,
                seed=penalty_cfg.ns_seed,
                mean_covariates=penalty_cfg.mean_covariates,
                v0=(float(p_init.theta_vx[0]), float(p_init.theta_vy[0])),
            ),
        )
    return p_init, rc


def _print_comparison(p_fit: Parameters, p_true: Parameters) -> None:
    rows = [
        ("nu", float(P.nu(p_fit)), float(P.nu(p_true))),
        ("sigmae", float(P.sigmae(p_fit)), float(P.sigmae(p_true))),
        ("kappa_stat", float(kappa_stat(p_fit)), float(kappa_stat(p_true))),
        ("sigma_stat", float(sigma_stat(p_fit)), float(sigma_stat(p_true))),
        ("range_stat", float(corr_range_stat(p_fit)), float(corr_range_stat(p_true))),
        (
            "vx[0]",
            float(p_fit.theta_vx[0]) if p_fit.theta_vx.size else 0.0,
            float(p_true.theta_vx[0]) if p_true.theta_vx.size else 0.0,
        ),
        (
            "vy[0]",
            float(p_fit.theta_vy[0]) if p_fit.theta_vy.size else 0.0,
            float(p_true.theta_vy[0]) if p_true.theta_vy.size else 0.0,
        ),
    ]
    print(f"\n{'param':<14}{'fit':>14}{'truth':>14}{'rel.err':>14}")
    print("-" * 56)
    for name, est, tru in rows:
        denom = abs(tru) if abs(tru) > 1e-12 else 1.0
        rel = abs(est - tru) / denom
        print(f"{name:<14}{est:>14.4f}{tru:>14.4f}{rel:>14.2%}")


def _plot_fields(
    mesh,
    p: Parameters,
    out_dir: Path,
    prefix: str,
    stride: int,
    *,
    crop_to_domain: bool = True,
) -> None:
    kappa_vals = np.asarray(P.kappa(p))
    sigma_vals = np.asarray(P.sigma(p))
    vx_vals = np.asarray(P.vx(p))
    vy_vals = np.asarray(P.vy(p))

    _tripcolor(
        mesh,
        kappa_vals,
        save_path=out_dir / f"{prefix}_kappa.png",
        crop_to_domain=crop_to_domain,
    )
    _tripcolor(
        mesh,
        sigma_vals,
        save_path=out_dir / f"{prefix}_sigma.png",
        crop_to_domain=crop_to_domain,
    )
    _plot_anisotropy(
        mesh,
        vx_vals,
        vy_vals,
        out_dir / f"{prefix}_v.png",
        stride=stride,
        crop_to_domain=crop_to_domain,
    )


def fit_single(cfg: FitSingleConfig):
    study_spec = cfg.resolved_spec()
    data_cfg = study_spec.data
    opt_cfg = study_spec.optimization
    plot_cfg = study_spec.plots

    out_dir = cfg.output_root / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = gen_mesh(data_cfg.mesh_size, **mesh_kwargs(study_spec))
    fem = make_fem_base(mesh)

    p_true, ops_true, _ = gen_true_params(mesh, fem, study_spec.true)
    p_true = replace(
        p_true,
        logsigmae=jnp.asarray(
            float(np.log(data_cfg.sigmae)), dtype=p_true.logsigmae.dtype
        ),
    )

    Y, A = gen_observations(
        mesh,
        p_true,
        ops_true,
        n_obs=data_cfg.n_obs,
        n_realizations=data_cfg.n_realizations,
        seed=data_cfg.data_seed,
        fem=fem,
    )

    p_init, rc = _build_init_params(mesh, p_true, cfg)
    fit_cfg = fit_model_config(study_spec)

    print(
        f"[fit_single:{cfg.run_name}] model={cfg.model.name} "
        f"(nu={cfg.model.nu}, n_freqs={cfg.model.n_freqs}, "
        f"fit_nu={cfg.model.fit_nu})  n_obs={data_cfg.n_obs}  "
        f"n_realizations={data_cfg.n_realizations}  sigmae={data_cfg.sigmae}  "
        f"m_true={study_spec.true.m}  m_fit={fit_cfg.m}"
    )
    print(
        "[fit_single:{name}] penalties: range={r:.3g} sd={s:.3g} anisotropy={a:.3g}".format(
            name=cfg.run_name,
            r=float(p_init.penalties.range),
            s=float(p_init.penalties.sd),
            a=float(p_init.penalties.anisotropy),
        )
    )

    # res = fit(
    res = fit_adam_lbfgs(
        p_init,
        Y,
        A,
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

    _print_comparison(res.params, p_true)

    if plot_cfg.make_plots:
        _plot_fields(
            mesh,
            p_true,
            out_dir,
            prefix="true",
            stride=plot_cfg.quiver_stride,
            crop_to_domain=plot_cfg.crop_to_domain,
        )
        _plot_fields(
            mesh,
            res.params,
            out_dir,
            prefix="fit",
            stride=plot_cfg.quiver_stride,
            crop_to_domain=plot_cfg.crop_to_domain,
        )
        print(f"[fit_single:{cfg.run_name}] saved plots to {out_dir}")

    return res, p_true, out_dir


def main() -> None:
    CONFIG = FitSingleConfig(
        run_name="default",
        model=ModelSpec(name="frac_non_stat", nu=0.5, n_freqs=2, fit_nu=True),
    )
    fit_single(CONFIG)


if __name__ == "__main__":
    main()
