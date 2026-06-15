from __future__ import annotations

import csv
import json
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from fracnonstatspde import parameters as P
from fracnonstatspde.evaluate import evaluate
from fracnonstatspde.inference import (
    corr_range_stat,
    kappa_stat,
    sigma_stat,
)
from fracnonstatspde.matrices import load_rational_coeffs, make_fem_base
from fracnonstatspde.mesh import physical_bbox
from fracnonstatspde.optimization import fit_adam_lbfgs
from fracnonstatspde.parameters import (
    ModelConfig,
    Parameters,
    make_calibrated_penalties,
    make_parameters,
)

from examples.setup import (
    gen_mesh,
    gen_obs_and_pred,
    gen_true_params,
)
from examples.simulation_study.param_specs import (
    DEFAULT_MODELS,
    ModelSpec,
    SimulationStudySpec,
    fit_model_config,
    load_spec,
    mesh_kwargs,
    override_spec,
)


@dataclass
class ExperimentConfig:
    """A sweep over one scalar parameter, repeated `n_reps` times per value.

    `sweep_name` may be a short alias such as "n_obs", "sigmae", "m", or "lr",
    or a dotted spec path such as "data.n_obs" or "optimization.lr".
    """

    name: str
    sweep_name: str
    sweep_values: list
    n_reps: int = 20
    models: tuple[ModelSpec, ...] = DEFAULT_MODELS

    spec_name: str = "default"
    spec: SimulationStudySpec | None = None

    output_dir: Path = field(
        default_factory=lambda: Path("examples/simulation_study/output")
    )

    def base_spec(self) -> SimulationStudySpec:
        return self.spec if self.spec is not None else load_spec(self.spec_name)

    def spec_for(self, sweep_value: Any) -> SimulationStudySpec:
        return override_spec(self.base_spec(), self.sweep_name, sweep_value)


def _params_row(p: Parameters, prefix: str = "est_") -> dict:
    vx0 = float(p.theta_vx[0]) if p.theta_vx.size else 0.0
    vy0 = float(p.theta_vy[0]) if p.theta_vy.size else 0.0
    return {
        f"{prefix}nu": float(P.nu(p)),
        f"{prefix}sigmae": float(P.sigmae(p)),
        f"{prefix}kappa_stat": float(kappa_stat(p)),
        f"{prefix}sigma_stat": float(sigma_stat(p)),
        f"{prefix}corr_range_stat": float(corr_range_stat(p)),
        f"{prefix}vx_stat": vx0,
        f"{prefix}vy_stat": vy0,
        f"{prefix}theta_logkappa": json.dumps(np.asarray(p.theta_logkappa).tolist()),
        f"{prefix}theta_logsigma": json.dumps(np.asarray(p.theta_logsigma).tolist()),
        f"{prefix}theta_vx": json.dumps(np.asarray(p.theta_vx).tolist()),
        f"{prefix}theta_vy": json.dumps(np.asarray(p.theta_vy).tolist()),
    }


def _data_seed(base_seed: int, sweep_idx: int, rep: int) -> int:
    return int(base_seed) + 1_000_003 * (sweep_idx + 1) + rep


def _init_seed(base_seed: int, sweep_idx: int, rep: int) -> int:
    # Distinct from _data_seed so init jitter is independent of the data noise.
    return int(base_seed) + 2_000_003 * (sweep_idx + 1) + 7919 * rep + 13


def _jitter_log(rng: np.random.Generator, log_value: float, fraction: float) -> float:
    """Multiplicative jitter on the natural scale: log(exp(x) * (1+u))."""
    u = float(rng.uniform(-fraction, fraction))
    return float(log_value + np.log1p(u))


_N_REAL_SWEEP_NAMES = {"n_realizations", "data.n_realizations"}


def _is_n_realizations_sweep(sweep_name: str) -> bool:
    return sweep_name in _N_REAL_SWEEP_NAMES


def _resolve_fit_m(spec: ModelSpec, cfg: SimulationStudySpec) -> int:
    fit_cfg = fit_model_config(cfg)
    return int(fit_cfg.m if spec.m is None else spec.m)


def _build_init_params(
    mesh,
    fem,
    p_true,
    spec: ModelSpec,
    cfg: SimulationStudySpec,
    *,
    sweep_idx: int,
    rep: int,
):
    fit_cfg = fit_model_config(cfg)
    init_cfg = cfg.init
    n_basis = (spec.n_freqs + 1) ** 2 - 1

    fit_m = _resolve_fit_m(spec, cfg)
    rc = load_rational_coeffs(m=fit_m)
    model_cfg = ModelConfig(
        m=fit_m,
        d=2,
        anisotropy=fit_cfg.anisotropy,
        fractional_smoothness=spec.fractional,
        m_beta=fit_cfg.m_beta,
    )
    lognu = float(np.log(spec.nu)) if not spec.fit_nu else init_cfg.lognu
    logsigmae = float(init_cfg.logsigmae)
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

    if cfg.jitter.enabled:
        rng = np.random.default_rng(_init_seed(cfg.data.data_seed, sweep_idx, rep))
        frac = float(cfg.jitter.fraction)
        if spec.fit_nu:
            lognu = _jitter_log(rng, lognu, frac)
        logsigmae = _jitter_log(rng, logsigmae, frac)
        lk0 = _jitter_log(rng, lk0, frac)
        ls0 = _jitter_log(rng, ls0, frac)

    zeros = jnp.zeros(n_basis)
    p_init = make_parameters(
        mesh,
        model_cfg,
        n_freqs_logkappa=spec.n_freqs,
        n_freqs_logsigma=spec.n_freqs,
        n_freqs_v=spec.n_freqs,
        lognu=lognu,
        logsigmae=logsigmae,
        theta_logkappa=jnp.concatenate([jnp.asarray([lk0]), zeros]),
        theta_logsigma=jnp.concatenate([jnp.asarray([ls0]), zeros]),
        theta_vx=jnp.concatenate([jnp.asarray([init_cfg.v0]), zeros]),
        theta_vy=jnp.concatenate([jnp.asarray([init_cfg.v0]), zeros]),
        priors=cfg.priors.make_priors(),
        penalties=cfg.penalties.make_penalties(),
        basis_bbox=physical_bbox(mesh),
    )
    # ``make_parameters`` already initialized ``lognu`` from ``spec.nu`` when
    # ``fit_nu`` is False; overwriting it here would bypass the sigmoid
    # transform used when a ν-prior is active.
    if cfg.penalties.calibrate_ns and not spec.stationary:
        c_ns_range = (
            cfg.penalties.c_ns_range if spec.c_ns_range is None else spec.c_ns_range
        )
        c_ns_sd = cfg.penalties.c_ns_sd if spec.c_ns_sd is None else spec.c_ns_sd
        c_ns_anisotropy = (
            cfg.penalties.c_ns_anisotropy
            if spec.c_ns_anisotropy is None
            else spec.c_ns_anisotropy
        )
        p_init = replace(
            p_init,
            penalties=make_calibrated_penalties(
                p_init.bases,
                c_ns_range=c_ns_range,
                c_ns_sd=c_ns_sd,
                c_ns_anisotropy=c_ns_anisotropy,
                alpha=cfg.penalties.ns_alpha,
                n_samples=cfg.penalties.ns_samples,
                seed=cfg.penalties.ns_seed,
                mean_covariates=p_init.penalties.mean_covariates,
                v0=(float(p_init.theta_vx[0]), float(p_init.theta_vy[0])),
            ),
        )
    return p_init, rc


def _run_single(
    sweep_idx: int,
    sweep_value: Any,
    rep: int,
    spec: ModelSpec,
    exp: ExperimentConfig,
) -> dict:
    study_spec = exp.spec_for(sweep_value)
    data_cfg = study_spec.data
    opt_cfg = study_spec.optimization

    n_real_sweep = _is_n_realizations_sweep(exp.sweep_name)
    if n_real_sweep:
        # Eval data must not depend on sweep_value: drop sweep_idx from the seed
        # and always simulate max(sweep_values) + 1 columns. Train slices the
        # first k columns; the final column is the held-out test realization,
        # observed at A_obs and ground-truthed at A_pred.
        seed = int(data_cfg.data_seed) + rep
        n_simulate = int(max(exp.sweep_values)) + 1
        k_train = int(sweep_value)
    else:
        seed = _data_seed(data_cfg.data_seed, sweep_idx, rep)
        n_simulate = int(data_cfg.n_realizations)
        k_train = n_simulate
    np.random.seed(seed)

    mesh = gen_mesh(int(data_cfg.mesh_size), **mesh_kwargs(study_spec))
    fem = make_fem_base(mesh)

    p_true, ops_true, _ = gen_true_params(mesh, fem, study_spec.true)
    p_true = replace(
        p_true,
        logsigmae=jnp.asarray(
            float(np.log(data_cfg.sigmae)), dtype=p_true.logsigmae.dtype
        ),
    )

    data = gen_obs_and_pred(
        mesh,
        p_true,
        ops_true,
        n_obs=int(data_cfg.n_obs),
        n_pred=int(data_cfg.n_pred),
        n_realizations=n_simulate,
        seed=seed,
        fem=fem,
    )

    if n_real_sweep:
        Y_obs_train = data.Y_obs[:, :k_train]
        Y_obs_eval = data.Y_obs[:, -1:]
        Y_pred_eval = data.Y_pred[:, -1:]
    else:
        Y_obs_train = data.Y_obs
        Y_obs_eval = data.Y_obs
        Y_pred_eval = data.Y_pred

    p_init, rc = _build_init_params(
        mesh, fem, p_true, spec, study_spec, sweep_idx=sweep_idx, rep=rep
    )

    t0 = time.perf_counter()
    r = fit_adam_lbfgs(
        p_init,
        Y_obs_train,
        data.A_obs,
        mesh,
        fem,
        rc,
        fixed_nu=not spec.fit_nu,
        adam_iter=opt_cfg.max_iter,
        lbfgs_iter=opt_cfg.lbfgs_iter,
        lr=opt_cfg.lr,
        ftol_rel=opt_cfg.ftol_rel,
        gtol=opt_cfg.gtol,
        log_every=opt_cfg.log_every,
    )
    fit_seconds = time.perf_counter() - t0

    ev = evaluate(
        A_obs=data.A_obs,
        Y_obs=Y_obs_eval,
        A_pred=data.A_pred,
        Y_pred=Y_pred_eval,
        p=r.params,
        mesh=mesh,
        fem=fem,
    )

    row = {
        "experiment": exp.name,
        "sweep_name": exp.sweep_name,
        "sweep_value": sweep_value,
        "rep": rep,
        "model": spec.name,
        "fractional": spec.fractional,
        "stationary": spec.stationary,
        "fit_nu": spec.fit_nu,
        "rmse": ev.rmse,
        "crps": ev.crps,
        "log_score": ev.log_score,
        "iterations": r.iterations,
        "converged": r.converged,
        "final_loss": r.final_loss,
        "grad_norm": r.grad_norm,
        "fit_seconds": fit_seconds,
        "n_obs": data_cfg.n_obs,
        "n_pred": data_cfg.n_pred,
        "n_realizations": data_cfg.n_realizations,
        "sigmae": data_cfg.sigmae,
        "mesh_size": data_cfg.mesh_size,
        "domain_x": json.dumps(list(data_cfg.domain_x)),
        "domain_y": json.dumps(list(data_cfg.domain_y)),
        "extension_factor": data_cfg.extension_factor,
        "extension_range": data_cfg.extension_range,
        "extension_distance": mesh_kwargs(study_spec)["extension_distance"],
        "outer_mesh_size": data_cfg.outer_mesh_size,
        "outer_mesh_factor": data_cfg.outer_mesh_factor,
        "n_mesh_vertices": mesh.n,
        "m": _resolve_fit_m(spec, study_spec),
        "m_beta": fit_model_config(study_spec).m_beta,
        "fit_anisotropy": fit_model_config(study_spec).anisotropy,
        "max_iter": opt_cfg.max_iter,
        "lr": opt_cfg.lr,
        "seed": seed,
    }
    row.update(_params_row(r.params, prefix="est_"))
    row.update(_params_row(p_true, prefix="true_"))
    return row


def _safe_run_single(kwargs: dict) -> dict:
    try:
        return _run_single(**kwargs)
    except Exception as exc:
        return {
            "experiment": kwargs["exp"].name,
            "sweep_name": kwargs["exp"].sweep_name,
            "sweep_value": kwargs["sweep_value"],
            "rep": kwargs["rep"],
            "model": kwargs["spec"].name,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def task_grid(exp: ExperimentConfig) -> list[dict]:
    """Return independent fit tasks in the same order used by `run_study`."""
    return [
        dict(sweep_idx=i, sweep_value=v, rep=rep, spec=spec, exp=exp)
        for i, v in enumerate(exp.sweep_values)
        for rep in range(exp.n_reps)
        for spec in exp.models
    ]


def _csv_append(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(rows)


def run_study(exp: ExperimentConfig) -> Path:
    out_csv = exp.output_dir / f"{exp.name}.csv"
    if out_csv.exists():
        out_csv.unlink()

    tasks = task_grid(exp)

    print(f"[{exp.name}] {len(tasks)} tasks -> {out_csv}")

    rows_buffer: list[dict] = []
    flush_every = max(1, len(tasks) // 20)

    def flush():
        nonlocal rows_buffer
        if rows_buffer:
            _csv_append(out_csv, rows_buffer)
            rows_buffer = []

    done = 0
    for t in tasks:
        row = _safe_run_single(t)
        rows_buffer.append(row)
        done += 1
        tag = row.get("model", "?")
        err = row.get("error")
        msg = f"error: {err}" if err else f"rmse={row.get('rmse'):.4f}"
        print(
            f"  [{done}/{len(tasks)}] {tag} sv={row.get('sweep_value')} rep={row.get('rep')} {msg}"
        )
        if done % flush_every == 0:
            flush()

    flush()
    print(f"[{exp.name}] done -> {out_csv}")
    return out_csv
