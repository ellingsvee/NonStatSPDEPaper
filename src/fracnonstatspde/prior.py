from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy import optimize, special, stats

from fracnonstatspde.basis import Basis, evaluate_basis


@dataclass
class PCPrior:
    bound: float
    use_upper_bound: bool
    alpha: float = 0.5


@dataclass
class BetaPrior:
    upper_bound: float
    alpha: float
    beta: float
    mean: float
    hpd_length: float


@dataclass(frozen=True)
class NSPenaltyCalibration:
    tau: float
    c_ns: float
    alpha: float
    threshold: float
    unit_quantile: float
    n_samples: int


def _fit_beta_params(
    target_mean: float,
    hpd_length_scaled: float,
    initial_guess: tuple[float, float] = (1.0, 1.0),
    n_grid: int = 1000,
    hpd_mass: float = 0.95,
) -> tuple[float, float]:
    def objective(p):
        a, b = p
        if a <= 0 or b <= 0:
            return 1e10
        mean = a / (a + b)
        mean_err = (mean - target_mean) ** 2

        x = np.linspace(0, 1, n_grid)
        pdf = stats.beta.pdf(x, a, b)
        order = np.argsort(pdf)[::-1]
        cum = np.cumsum(pdf[order]) / pdf.sum()
        idx = int(np.searchsorted(cum, hpd_mass))
        idx = min(idx, n_grid - 1)
        sel = x[order][:idx]
        if sel.size < 2:
            return 1e10
        length = float(sel.max() - sel.min())
        return mean_err + (length - hpd_length_scaled) ** 2

    res = optimize.minimize(
        objective, initial_guess, method="Nelder-Mead", options={"maxiter": 1000}
    )
    return float(res.x[0]), float(res.x[1])


def make_beta_prior(
    upper_bound: float = 2.0,
    mean: float | None = None,
    hpd_length: float = 0.2,
) -> BetaPrior:
    if mean is None:
        mean = min(1.0, 0.5 * upper_bound)
    if mean >= upper_bound:
        raise ValueError("mean must be less than upper_bound.")
    if hpd_length <= 0 or hpd_length >= upper_bound:
        raise ValueError("hpd_length must be in (0, upper_bound).")

    a, b = _fit_beta_params(mean / upper_bound, hpd_length / upper_bound)
    return BetaPrior(
        upper_bound=float(upper_bound),
        alpha=a,
        beta=b,
        mean=float(mean),
        hpd_length=float(hpd_length),
    )


def _log_beta_density(x: Array, a: float, b: float) -> Array:
    """log Beta(x; a, b) on (0, 1). Uses scipy's lgamma constant pre-computed."""
    log_norm = float(special.gammaln(a + b) - special.gammaln(a) - special.gammaln(b))
    return log_norm + (a - 1.0) * jnp.log(x) + (b - 1.0) * jnp.log1p(-x)


def beta_log_prob(prior: BetaPrior, theta: Array, clip_at_bound: bool = True) -> Array:
    ub = prior.upper_bound
    theta_in = jnp.clip(theta, min=1e-9, max=ub - 1e-3) if clip_at_bound else theta
    z = theta_in / ub
    log_d = _log_beta_density(z, prior.alpha, prior.beta) - jnp.log(ub)
    if clip_at_bound:
        barrier_scale = ub * 1e-2
        excess = jnp.maximum(theta - (ub - 1e-3), 0.0)
        log_d = log_d - 0.5 * (excess / barrier_scale) ** 2
    return log_d


def _basis_eval_matrix(basis: Basis, locs=None) -> np.ndarray:
    if basis.n_bases == 0:
        return np.zeros((basis.B_mat.shape[0], 0), dtype=float)

    if locs is None:
        B = np.asarray(basis.B_mat[:, 1:], dtype=float)
    else:
        B = np.asarray(
            evaluate_basis(
                basis.bbox,
                np.asarray(locs),
                basis.K,
                basis.L,
                basis.norm_const,
                dtype=np.asarray(basis.B_mat).dtype,
            )[:, 1:],
            dtype=float,
        )
    return basis.scaling_factor * B


def _validate_ns_calibration_args(c_ns: float, alpha: float, n_samples: int) -> float:
    if c_ns <= 1.0:
        raise ValueError("c_ns must be > 1 so log(c_ns) is a positive threshold.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    return float(np.log(c_ns))


def calibrate_ns_scalar_penalty(
    basis: Basis,
    c_ns: float,
    *,
    alpha: float = 0.05,
    n_samples: int = 20_000,
    seed: int = 0,
    locs=None,
    batch_size: int = 2_000,
) -> NSPenaltyCalibration:
    threshold = _validate_ns_calibration_args(c_ns, alpha, n_samples)
    if basis.n_bases == 0:
        return NSPenaltyCalibration(1.0, c_ns, alpha, threshold, 0.0, n_samples)

    F = _basis_eval_matrix(basis, locs)
    coef_sd = 1.0 / np.sqrt(np.asarray(basis.Q_diag, dtype=float))
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_samples, dtype=float)

    start = 0
    while start < n_samples:
        stop = min(start + batch_size, n_samples)
        coeff = rng.standard_normal((stop - start, basis.n_bases)) * coef_sd
        vals = F @ coeff.T
        maxima[start:stop] = np.max(np.abs(vals), axis=0)
        start = stop

    q = float(np.quantile(maxima, 1.0 - alpha))
    tau = (q / threshold) ** 2
    return NSPenaltyCalibration(float(tau), c_ns, alpha, threshold, q, n_samples)


def calibrate_ns_vector_penalty(
    basis: Basis,
    c_ns: float,
    *,
    alpha: float = 0.05,
    n_samples: int = 20_000,
    seed: int = 0,
    locs=None,
    batch_size: int = 2_000,
    v0: tuple[float, float] = (0.0, 0.0),
) -> NSPenaltyCalibration:
    threshold = _validate_ns_calibration_args(c_ns, alpha, n_samples)
    if basis.n_bases == 0:
        return NSPenaltyCalibration(1.0, c_ns, alpha, threshold, 0.0, n_samples)

    F = _basis_eval_matrix(basis, locs)
    coef_sd = 1.0 / np.sqrt(np.asarray(basis.Q_diag, dtype=float))
    vx0, vy0 = float(v0[0]), float(v0[1])
    log_a0 = float(np.hypot(vx0, vy0))

    rng = np.random.default_rng(seed)
    Z_x = rng.standard_normal((n_samples, basis.n_bases)) * coef_sd
    Z_y = rng.standard_normal((n_samples, basis.n_bases)) * coef_sd

    def quantile_for_eta(eta: float) -> float:
        """(1-alpha)-quantile of max_s |log(a(s)/a_0)| under v_NS = eta * (F Z)."""
        maxima = np.empty(n_samples, dtype=float)
        start = 0
        while start < n_samples:
            stop = min(start + batch_size, n_samples)
            vx = vx0 + eta * (F @ Z_x[start:stop].T)
            vy = vy0 + eta * (F @ Z_y[start:stop].T)
            log_a = np.sqrt(vx * vx + vy * vy)
            maxima[start:stop] = np.max(np.abs(log_a - log_a0), axis=0)
            start = stop
        return float(np.quantile(maxima, 1.0 - alpha))

    maxima0 = np.empty(n_samples, dtype=float)
    start = 0
    while start < n_samples:
        stop = min(start + batch_size, n_samples)
        vx = F @ Z_x[start:stop].T
        vy = F @ Z_y[start:stop].T
        maxima0[start:stop] = np.max(np.sqrt(vx * vx + vy * vy), axis=0)
        start = stop
    q0 = float(np.quantile(maxima0, 1.0 - alpha))
    eta0 = threshold / q0  # exact when log_a0 = 0

    if log_a0 == 0.0:
        eta_star = eta0
    else:
        f = lambda e: quantile_for_eta(e) - threshold
        eta_lo, eta_hi = eta0, eta0
        f0 = f(eta0)
        if f0 < 0:
            for _ in range(40):
                eta_hi *= 2.0
                if f(eta_hi) > 0:
                    break
            else:
                eta_hi = eta0 * 1e6
        else:
            for _ in range(40):
                eta_lo *= 0.5
                if f(eta_lo) < 0:
                    break
            else:
                eta_lo = max(eta0 * 1e-6, 1e-30)
        root = optimize.brentq(f, eta_lo, eta_hi, xtol=1e-6)
        eta_star = float(root[0]) if isinstance(root, tuple) else float(root)  # type: ignore[arg-type]

    tau = 1.0 / (eta_star**2)
    return NSPenaltyCalibration(
        float(tau), c_ns, alpha, threshold, float(eta_star), n_samples
    )
