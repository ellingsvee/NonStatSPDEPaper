import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from fracnonstatspde.inference import (
    _ns_penalty,
    log_prior_nu,
    log_prior_range_and_sd,
    log_prior_sigmae,
)
from fracnonstatspde.mesh import triangulate
from fracnonstatspde.parameters import (
    ModelConfig,
    Priors,
    make_calibrated_penalties,
    make_parameters,
)
from fracnonstatspde.prior import (
    PCPrior,
    beta_log_prob,
    calibrate_ns_scalar_penalty,
    make_beta_prior,
)


def _mesh(n: int = 5):
    grid = np.linspace(0.0, 1.0, n)
    xx, yy = np.meshgrid(grid, grid)
    return triangulate(np.column_stack([xx.ravel(), yy.ravel()]))


def test_nu_prior_includes_log_jacobian():
    prior = make_beta_prior(upper_bound=2.0, mean=1.0, hpd_length=1.8)
    p = make_parameters(_mesh(), lognu=np.log(0.5), priors=Priors(nu=prior))
    expected = beta_log_prob(prior, jnp.asarray(0.5)) + np.log(0.5)
    assert np.isclose(float(log_prior_nu(p)), float(expected))


def test_sigmae_prior_includes_log_jacobian():
    pc = PCPrior(bound=1.0, use_upper_bound=True, alpha=0.05)
    p = make_parameters(_mesh(), logsigmae=np.log(0.2), priors=Priors(sigmae=pc))
    lam = -np.log(pc.alpha) / pc.bound
    expected = np.log(lam) - lam * 0.2 + np.log(0.2)
    assert np.isclose(float(log_prior_sigmae(p)), expected)


def test_range_and_sd_prior_includes_log_jacobians():
    priors = Priors(
        range=PCPrior(bound=1.0, use_upper_bound=False, alpha=0.05),
        sigma=PCPrior(bound=3.0, use_upper_bound=True, alpha=0.05),
    )
    p = make_parameters(
        _mesh(),
        ModelConfig(d=2),
        lognu=np.log(0.5),
        theta_logkappa=jnp.asarray([np.log(2.0)]),
        theta_logsigma=jnp.asarray([np.log(0.7)]),
        priors=priors,
    )
    halfdim = p.config.d / 2
    corr_range = np.sqrt(8 * 0.5) / 2.0
    sigma = 0.7
    range_prior = priors.range
    sigma_prior = priors.sigma
    assert range_prior is not None and sigma_prior is not None
    lam1 = -np.log(range_prior.alpha) * (range_prior.bound**halfdim)
    lam2 = -np.log(sigma_prior.alpha) / sigma_prior.bound
    expected = (
        np.log(halfdim)
        + np.log(lam1)
        + np.log(lam2)
        - (halfdim + 1) * np.log(corr_range)
        - lam1 * corr_range ** (-halfdim)
        - lam2 * sigma
        + np.log(corr_range)
        + np.log(sigma)
    )
    assert np.isclose(float(log_prior_range_and_sd(p)), expected)


def test_scalar_ns_penalty_gets_stronger_for_tighter_bound():
    p = make_parameters(_mesh(), n_freqs_logkappa=1)
    loose = calibrate_ns_scalar_penalty(
        p.bases.logkappa, c_ns=4.0, n_samples=500, seed=1
    )
    tight = calibrate_ns_scalar_penalty(
        p.bases.logkappa, c_ns=2.0, n_samples=500, seed=1
    )
    assert tight.tau > loose.tau


def test_make_calibrated_penalties_returns_positive_taus():
    p = make_parameters(_mesh(), n_freqs_logkappa=1, n_freqs_logsigma=1, n_freqs_v=1)
    penalties = make_calibrated_penalties(p.bases, n_samples=500, seed=2)
    assert penalties.range > 0.0
    assert penalties.sd > 0.0
    assert penalties.anisotropy > 0.0


def test_ns_penalty_uses_calibrated_coefficient_scale_once():
    p = make_parameters(_mesh(), n_freqs_logkappa=1)
    theta = jnp.asarray([0.2, -0.1, 0.05])
    tau = 7.0
    expected = -0.5 * tau * jnp.sum(p.bases.logkappa.Q_diag * theta**2)
    assert np.isclose(float(_ns_penalty(theta, p.bases.logkappa, tau)), float(expected))
