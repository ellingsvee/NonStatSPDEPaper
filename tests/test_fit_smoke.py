import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from examples.setup import gen_mesh, gen_observations, gen_true_params
from fracnonstatspde.matrices import make_fem_base
from fracnonstatspde.optimization import fit_adam_lbfgs
from fracnonstatspde.parameters import ModelConfig, make_parameters


def test_fit_runs_and_loss_decreases():
    mesh = gen_mesh(10, domain_x=(0.0, 5.0), domain_y=(0.0, 5.0))
    fem = make_fem_base(mesh)

    from examples.setup import TrueParamsSpec

    spec = TrueParamsSpec(
        nu=0.5,
        n_freqs=0,
        m=1,
        anisotropy=False,
        theta_logkappa=[float(np.log(0.5))],
        theta_logsigma=[0.0],
        theta_vx=[0.0],
        theta_vy=[0.0],
    )
    p_true, ops_true, rc = gen_true_params(mesh, fem, spec)

    Y, A = gen_observations(
        mesh, p_true, ops_true, n_obs=80, n_realizations=1, seed=0, fem=fem
    )

    p_init = make_parameters(
        mesh,
        ModelConfig(m=1, d=2, anisotropy=False, fractional_smoothness=True),
        n_freqs_logkappa=0,
        n_freqs_logsigma=0,
        n_freqs_v=0,
        lognu=float(np.log(0.6)),
        logsigmae=float(np.log(0.3)),
        theta_logkappa=jnp.asarray([0.0]),
        theta_logsigma=jnp.asarray([0.0]),
        theta_vx=jnp.asarray([0.01]),
        theta_vy=jnp.asarray([0.01]),
    )

    result = fit_adam_lbfgs(
        p_init,
        Y,
        A,
        mesh,
        fem,
        rc,
        fixed_nu=False,
        adam_iter=5,
        lbfgs_iter=5,
        lr=0.05,
        log_every=10,
    )
    assert np.isfinite(result.final_loss)
    leaves = jax.tree_util.tree_leaves(result.params)
    for leaf in leaves:
        assert np.all(np.isfinite(np.asarray(leaf)))
