from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from fracnonstatspde.basis import Basis, basis_vals, make_basis
from fracnonstatspde.mesh import Mesh
from fracnonstatspde.prior import BetaPrior, PCPrior
from fracnonstatspde.prior import (
    calibrate_ns_scalar_penalty,
    calibrate_ns_vector_penalty,
)


@dataclass
class ModelConfig:
    m: int = 1
    d: int = 2
    anisotropy: bool = False
    fractional_smoothness: bool = True
    m_beta: int = 1
    m_alpha: int | None = None
    precision_jitter: float = 1e-12

    def __post_init__(self) -> None:
        if self.m not in (1, 2, 3, 4):
            raise ValueError("m (rational-approximation order) must be in {1,2,3,4}.")
        if self.m_beta < 1:
            raise ValueError("m_beta must be >= 1.")
        if self.precision_jitter < 0:
            raise ValueError("precision_jitter must be non-negative.")
        if self.m_alpha is not None and self.m_alpha < 1:
            raise ValueError("m_alpha must be >= 1.")


@dataclass(eq=False)
class Bases:
    logkappa: Basis
    logsigma: Basis
    vx: Basis
    vy: Basis


@dataclass
class Penalties:
    range: float = 1.0
    sd: float = 1.0
    anisotropy: float = 1.0
    mean_covariates: float = 1.0


@dataclass
class Priors:
    nu: BetaPrior | None = None
    sigmae: PCPrior | None = None
    range: PCPrior | None = None
    sigma: PCPrior | None = None
    anisotropy: PCPrior | None = None


def make_calibrated_penalties(
    bases: Bases,
    *,
    c_ns_range: float = 3.0,
    c_ns_sd: float = 3.0,
    c_ns_anisotropy: float = 2.0,
    alpha: float = 0.05,
    n_samples: int = 20_000,
    seed: int = 0,
    mean_covariates: float = 1.0,
    v0: tuple[float, float] = (0.0, 0.0),
) -> Penalties:
    range_cal = calibrate_ns_scalar_penalty(
        bases.logkappa,
        c_ns_range,
        alpha=alpha,
        n_samples=n_samples,
        seed=seed,
    )
    sd_cal = calibrate_ns_scalar_penalty(
        bases.logsigma,
        c_ns_sd,
        alpha=alpha,
        n_samples=n_samples,
        seed=seed + 1,
    )
    anisotropy_cal = calibrate_ns_vector_penalty(
        bases.vx,
        c_ns_anisotropy,
        alpha=alpha,
        n_samples=n_samples,
        seed=seed + 2,
        v0=v0,
    )
    return Penalties(
        range=range_cal.tau,
        sd=sd_cal.tau,
        anisotropy=anisotropy_cal.tau,
        mean_covariates=mean_covariates,
    )


@jax.tree_util.register_pytree_node_class
@dataclass
class Parameters:
    bases: Bases
    config: ModelConfig
    lognu: Array
    logsigmae: Array
    theta_logkappa: Array
    theta_logsigma: Array
    theta_vx: Array
    theta_vy: Array
    penalties: Penalties = field(default_factory=Penalties)
    priors: Priors = field(default_factory=Priors)

    def tree_flatten(self):
        children = (
            self.lognu,
            self.logsigmae,
            self.theta_logkappa,
            self.theta_logsigma,
            self.theta_vx,
            self.theta_vy,
        )
        aux = (self.bases, self.config, self.penalties, self.priors)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        bases, config, penalties, priors = aux
        (lognu, logsigmae, t_lk, t_ls, t_vx, t_vy) = children
        obj = object.__new__(cls)
        object.__setattr__(obj, "bases", bases)
        object.__setattr__(obj, "config", config)
        object.__setattr__(obj, "lognu", lognu)
        object.__setattr__(obj, "logsigmae", logsigmae)
        object.__setattr__(obj, "theta_logkappa", t_lk)
        object.__setattr__(obj, "theta_logsigma", t_ls)
        object.__setattr__(obj, "theta_vx", t_vx)
        object.__setattr__(obj, "theta_vy", t_vy)
        object.__setattr__(obj, "penalties", penalties)
        object.__setattr__(obj, "priors", priors)
        return obj


def _zeros(n: int, dtype) -> Array:
    return jnp.zeros(n, dtype=dtype)


def _scalar(x, dtype) -> Array:
    return jnp.asarray(x, dtype=dtype).reshape(())


def _derive_m_alpha(nu: float, d: int) -> int:
    return max(1, int(jnp.floor(float(nu) + d / 2.0)))


def make_parameters(
    mesh: Mesh,
    config: ModelConfig | None = None,
    *,
    n_freqs_logkappa: int = 0,
    n_freqs_logsigma: int = 0,
    n_freqs_v: int = 0,
    lognu=0.0,
    logsigmae=0.0,
    theta_logkappa: Array | None = None,
    theta_logsigma: Array | None = None,
    theta_vx: Array | None = None,
    theta_vy: Array | None = None,
    penalties: Penalties | None = None,
    priors: Priors | None = None,
    dtype=jnp.float64,
    basis_bbox=None,
) -> Parameters:
    cfg = config or ModelConfig()
    nu_init_logical = float(jnp.exp(jnp.asarray(lognu)))
    if priors is not None and priors.nu is not None:
        ub = priors.nu.upper_bound
        nu_clipped = float(min(max(nu_init_logical, 1e-9), ub - 1e-6))
        lognu_internal = float(np.log(nu_clipped / (ub - nu_clipped)))
    else:
        lognu_internal = float(lognu)
    if cfg.m_alpha is None:
        import dataclasses

        cfg = dataclasses.replace(
            cfg,
            m_alpha=_derive_m_alpha(nu_init_logical, cfg.d),
        )
    bases = Bases(
        logkappa=make_basis(mesh, n_freqs_logkappa, bbox=basis_bbox),
        logsigma=make_basis(mesh, n_freqs_logsigma, bbox=basis_bbox),
        vx=make_basis(mesh, n_freqs_v, bbox=basis_bbox),
        vy=make_basis(mesh, n_freqs_v, bbox=basis_bbox),
    )

    def init_theta(theta: Array | None, basis: Basis) -> Array:
        n = 1 + basis.n_bases
        t = (
            _zeros(n, dtype)
            if theta is None
            else jnp.asarray(theta, dtype=dtype).reshape(-1)
        )
        if t.size != n:
            raise ValueError(f"theta has {t.size} elements, expected {n}.")
        return t

    return Parameters(
        bases=bases,
        config=cfg,
        lognu=_scalar(lognu_internal, dtype),
        logsigmae=_scalar(logsigmae, dtype),
        theta_logkappa=init_theta(theta_logkappa, bases.logkappa),
        theta_logsigma=init_theta(theta_logsigma, bases.logsigma),
        theta_vx=init_theta(theta_vx, bases.vx),
        theta_vy=init_theta(theta_vy, bases.vy),
        penalties=penalties or Penalties(),
        priors=priors or Priors(),
    )


def freeze_mask(p: Parameters, *, fix_nu: bool = False) -> dict:
    return {
        "lognu": fix_nu,
        "logsigmae": False,
        "theta_logkappa": False,
        "theta_logsigma": False,
        "theta_vx": not p.config.anisotropy,
        "theta_vy": not p.config.anisotropy,
    }


def nu(p: Parameters) -> Array:
    if p.priors.nu is None:
        return jnp.exp(p.lognu)
    ub = p.priors.nu.upper_bound
    return ub * jax.nn.sigmoid(p.lognu)


def sigmae(p: Parameters) -> Array:
    return jnp.exp(p.logsigmae)


def sigmae2(p: Parameters) -> Array:
    return sigmae(p) ** 2


def taue(p: Parameters) -> Array:
    return 1.0 / sigmae2(p)


def kappa(p: Parameters) -> Array:
    return jnp.exp(basis_vals(p.bases.logkappa, p.theta_logkappa))


def kappa2(p: Parameters) -> Array:
    return kappa(p) ** 2


def sigma(p: Parameters) -> Array:
    return jnp.exp(basis_vals(p.bases.logsigma, p.theta_logsigma))


def sigma2(p: Parameters) -> Array:
    return sigma(p) ** 2


def beta_smoothness(p: Parameters) -> Array:
    return (nu(p) + p.config.d / 2) / 2


def tau(p: Parameters) -> Array:
    b = beta_smoothness(p)
    norm = (
        4
        * jnp.pi
        * (
            jnp.exp(jax.scipy.special.gammaln(2 * b))
            / jnp.exp(jax.scipy.special.gammaln(2 * b - 1))
        )
    )
    return sigma(p) * jnp.sqrt(norm) * kappa(p) ** (2 * b - 1)


def vx(p: Parameters) -> Array:
    return basis_vals(p.bases.vx, p.theta_vx)


def vy(p: Parameters) -> Array:
    return basis_vals(p.bases.vy, p.theta_vy)


def v_norm(p: Parameters) -> Array:
    return jnp.sqrt(vx(p) ** 2 + vy(p) ** 2)


def angle(p: Parameters) -> Array:
    return 0.5 * jnp.arctan2(vy(p), vx(p))


def corr_range(p: Parameters) -> Array:
    return jnp.sqrt(8 * nu(p)) / kappa(p)


def corr_range_ratio(p: Parameters) -> Array:
    return jnp.exp(v_norm(p))


def corr_range_minmax(p: Parameters) -> tuple[Array, Array]:
    cr = corr_range(p)
    half = 0.5 * v_norm(p)
    return cr * jnp.exp(half), cr * jnp.exp(-half)
