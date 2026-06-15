from __future__ import annotations

import argparse
import csv
import pickle
import time
from dataclasses import replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from fracnonstatspde import parameters as P
from fracnonstatspde.evaluate import crps, log_score, rmse
from fracnonstatspde.inference import corr_range_stat, predict
from fracnonstatspde.matrices import RationalCoeffs, load_rational_coeffs, make_fem_base
from fracnonstatspde.mesh import create_observation_matrix, physical_bbox
from fracnonstatspde.optimization import fit_adam_lbfgs
from fracnonstatspde.parameters import (
    ModelConfig,
    Parameters,
    make_calibrated_penalties,
    make_parameters,
)

from examples.real_data.data_utils import as_jax_y, load_processed, save_processed
from examples.real_data.specs import RealDataSpec, load_spec, with_quick_overrides
from examples.simulation_study.param_specs import ModelSpec


def _jitter_log(rng: np.random.Generator, log_value: float, fraction: float) -> float:
    """Multiplicative jitter on the natural scale: log(exp(x) * (1+u))."""
    u = float(rng.uniform(-fraction, fraction))
    return float(log_value + np.log1p(u))


def build_initial_params(
    spec: RealDataSpec,
    model: ModelSpec,
    mesh,
    *,
    jitter_seed: int = 0,
) -> tuple[Parameters, RationalCoeffs]:
    n_basis = (model.n_freqs + 1) ** 2 - 1
    rc = load_rational_coeffs(m=spec.fit.m)
    cfg = ModelConfig(
        m=spec.fit.m,
        d=2,
        anisotropy=spec.fit.anisotropy,
        fractional_smoothness=model.fractional,
        m_beta=spec.fit.m_beta,
    )

    lognu = float(np.log(model.nu)) if not model.fit_nu else float(spec.init.lognu)
    init_nu = model.nu if not model.fit_nu else float(np.exp(lognu))
    logkappa0 = (
        float(spec.init.logkappa0)
        if spec.init.logkappa0 is not None
        else float(np.log(np.sqrt(8.0 * init_nu) / spec.fit.initial_range))
    )
    logsigma0 = (
        float(spec.init.logsigma0)
        if spec.init.logsigma0 is not None
        else float(np.log(spec.fit.initial_sigma))
    )
    logsigmae = float(np.log(spec.fit.initial_sigmae))

    if spec.jitter.enabled:
        rng = np.random.default_rng(int(jitter_seed))
        frac = float(spec.jitter.fraction)
        if model.fit_nu:
            lognu = _jitter_log(rng, lognu, frac)
        logsigmae = _jitter_log(rng, logsigmae, frac)
        logkappa0 = _jitter_log(rng, logkappa0, frac)
        logsigma0 = _jitter_log(rng, logsigma0, frac)

    zeros = jnp.zeros(n_basis)

    p = make_parameters(
        mesh,
        cfg,
        n_freqs_logkappa=model.n_freqs,
        n_freqs_logsigma=model.n_freqs,
        n_freqs_v=model.n_freqs,
        lognu=lognu,
        logsigmae=logsigmae,
        theta_logkappa=jnp.concatenate([jnp.asarray([logkappa0]), zeros]),
        theta_logsigma=jnp.concatenate([jnp.asarray([logsigma0]), zeros]),
        theta_vx=jnp.concatenate([jnp.asarray([spec.init.v0]), zeros]),
        theta_vy=jnp.concatenate([jnp.asarray([spec.init.v0]), zeros]),
        priors=spec.priors.make_priors(),
        penalties=spec.penalties.make_penalties(),
        basis_bbox=physical_bbox(mesh),
    )
    # ``make_parameters`` already initialized ``lognu`` from ``model.nu`` when
    # ``fit_nu`` is False (line above sets ``lognu = log(model.nu)``), so no
    # post-hoc overwrite is needed. Skipping the overwrite is required when a
    # ν-prior is active, since ``Parameters.lognu`` then stores the logit
    # ``logit(ν/ub)`` rather than ``log(ν)``.
    if spec.penalties.calibrate_ns and not model.stationary:
        c_ns_range = (
            spec.penalties.c_ns_range if model.c_ns_range is None else model.c_ns_range
        )
        c_ns_sd = spec.penalties.c_ns_sd if model.c_ns_sd is None else model.c_ns_sd
        c_ns_anisotropy = (
            spec.penalties.c_ns_anisotropy
            if model.c_ns_anisotropy is None
            else model.c_ns_anisotropy
        )
        p = replace(
            p,
            penalties=make_calibrated_penalties(
                p.bases,
                c_ns_range=c_ns_range,
                c_ns_sd=c_ns_sd,
                c_ns_anisotropy=c_ns_anisotropy,
                alpha=spec.penalties.ns_alpha,
                n_samples=spec.penalties.ns_samples,
                seed=spec.penalties.ns_seed,
                mean_covariates=spec.penalties.mean_covariates,
                v0=(float(p.theta_vx[0]), float(p.theta_vy[0])),
            ),
        )
    return p, rc


def _params_summary(p: Parameters) -> dict[str, float]:
    local_range = np.asarray(np.sqrt(8.0 * float(P.nu(p))) / P.kappa(p))
    local_sigma = np.asarray(P.sigma(p))
    local_v = np.sqrt(np.asarray(P.vx(p)) ** 2 + np.asarray(P.vy(p)) ** 2)
    return {
        "nu": float(P.nu(p)),
        "sigmae": float(P.sigmae(p)),
        "corr_range_stat": float(corr_range_stat(p)),
        "corr_range_min": float(np.nanmin(local_range)),
        "corr_range_median": float(np.nanmedian(local_range)),
        "corr_range_max": float(np.nanmax(local_range)),
        "sigma_min": float(np.nanmin(local_sigma)),
        "sigma_median": float(np.nanmedian(local_sigma)),
        "sigma_max": float(np.nanmax(local_sigma)),
        "anisotropy_median": float(np.nanmedian(np.exp(local_v))),
    }


def fit_one(
    spec: RealDataSpec,
    model: ModelSpec,
    processed_path: Path | None = None,
    *,
    predict_metrics: bool = True,
) -> Path:
    path = processed_path or spec.processed_path
    if not path.exists():
        save_processed(spec, path)
    processed = load_processed(path)
    locs = np.asarray(processed["locs"])
    y = np.asarray(processed["Y"])
    mesh = processed["mesh"]
    train_idx = np.asarray(processed["train_idx"], dtype=int)
    pred_idx = np.asarray(processed["pred_idx"], dtype=int)

    Y_obs = as_jax_y(y[train_idx])
    A_obs = create_observation_matrix(mesh, locs[train_idx])
    fem = make_fem_base(mesh)
    import hashlib

    model_hash = int(hashlib.sha256(model.name.encode()).hexdigest()[:8], 16)
    jitter_seed = int(spec.split.seed) + model_hash
    p0, rc = build_initial_params(spec, model, mesh, jitter_seed=jitter_seed)

    out_dir = spec.results_dir / model.name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    result = fit_adam_lbfgs(
        p0,
        Y_obs,
        A_obs,
        mesh,
        fem,
        rc,
        fixed_nu=not model.fit_nu,
        adam_iter=spec.optimization.max_iter,
        lbfgs_iter=spec.optimization.lbfgs_iter,
        lr=spec.optimization.lr,
        ftol_rel=spec.optimization.ftol_rel,
        gtol=spec.optimization.gtol,
        log_every=spec.optimization.log_every,
    )
    fit_seconds = time.perf_counter() - t0

    metrics = {
        "dataset": spec.name,
        "model": model.name,
        "n_train": int(train_idx.size),
        "n_pred": int(pred_idx.size),
        "n_realizations": int(Y_obs.shape[1]),
        "iterations": result.iterations,
        "converged": result.converged,
        "final_loss": result.final_loss,
        "grad_norm": result.grad_norm,
        "fit_seconds": fit_seconds,
        "fractional": model.fractional,
        "stationary": model.stationary,
        "fit_nu": model.fit_nu,
    }
    metrics.update(_params_summary(result.params))

    if predict_metrics:
        Y_pred = as_jax_y(y[pred_idx])
        A_pred = create_observation_matrix(mesh, locs[pred_idx])
        mean_pred, var_pred = predict(
            Y_obs, A_obs, A_pred, result.params, mesh, fem, rc
        )
        metrics["rmse"] = float(rmse(mean_pred, Y_pred))
        metrics["crps"] = float(crps(mean_pred, var_pred, Y_pred))
        metrics["log_score"] = float(log_score(mean_pred, var_pred, Y_pred))
        np.savez(
            out_dir / "predictions.npz",
            mean_pred=np.asarray(mean_pred),
            var_pred=np.asarray(var_pred),
            y_pred=np.asarray(Y_pred),
            pred_idx=pred_idx,
            train_idx=train_idx,
        )

    with (out_dir / "fit.pkl").open("wb") as f:
        pickle.dump(
            {
                "result": result,
                "model": model,
                "metrics": metrics,
                "processed_path": str(path),
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    with (out_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    tail = (
        f"rmse={metrics['rmse']:.4g}"
        if predict_metrics
        else f"params saved (no predict)"
    )
    print(f"[{spec.name}:{model.name}] {result} {tail}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit real-data SPDE models.")
    parser.add_argument("--spec", default="precip", help="Spec name or JSON path.")
    parser.add_argument("--model", action="append", help="Model name to fit.")
    parser.add_argument("--quick", action="store_true", help="Use a small debug split.")
    parser.add_argument(
        "--no-predict",
        action="store_true",
        help="Fit and save parameter estimates only; skip the prediction "
        "step. Use when memory is tight or you only need the params.",
    )
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if args.quick:
        spec = with_quick_overrides(spec)

    wanted = set(args.model or [])
    for model in spec.models:
        if wanted and model.name not in wanted:
            continue
        fit_one(spec, model, predict_metrics=not args.no_predict)


if __name__ == "__main__":
    main()
