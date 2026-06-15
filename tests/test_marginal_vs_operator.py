from dataclasses import replace

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from examples.setup import gen_mesh, gen_obs_and_pred, gen_true_params
from examples.simulation_study.param_specs import load_spec, mesh_kwargs
from fracnonstatspde.inference import log_likelihood, predict
from fracnonstatspde.matrices import make_fem_base


def _setup(seed: int = 0):
    study = load_spec("stationary")
    mesh = gen_mesh(20, **mesh_kwargs(study))
    fem = make_fem_base(mesh)
    p_true, ops_true, rc = gen_true_params(mesh, fem, study.true)
    p_true = replace(
        p_true,
        logsigmae=jnp.asarray(
            float(np.log(study.data.sigmae)), dtype=p_true.logsigmae.dtype
        ),
    )
    p_nf = replace(
        p_true,
        config=replace(p_true.config, fractional_smoothness=False),
        lognu=jnp.asarray(float(np.log(1.0)), dtype=p_true.lognu.dtype),
    )
    data = gen_obs_and_pred(
        mesh, p_nf, ops_true, n_obs=60, n_pred=30, n_realizations=1, seed=seed, fem=fem
    )
    return mesh, fem, p_nf, rc, data


def test_non_fractional_log_likelihood_agrees():
    mesh, fem, p_nf, rc, data = _setup()
    ll_op = float(
        log_likelihood(
            data.Y_obs, data.A_obs, p_nf, mesh, fem, rational=rc, form="operator"
        )
    )
    ll_mg = float(log_likelihood(data.Y_obs, data.A_obs, p_nf, mesh, fem))
    assert np.isclose(ll_op, ll_mg, atol=1e-9, rtol=0.0)


def test_non_fractional_predict_agrees():
    mesh, fem, p_nf, rc, data = _setup()
    m_op, v_op = predict(
        data.Y_obs,
        data.A_obs,
        data.A_pred,
        p_nf,
        mesh,
        fem,
        rational=rc,
        form="operator",
    )
    m_mg, v_mg = predict(data.Y_obs, data.A_obs, data.A_pred, p_nf, mesh, fem)
    np.testing.assert_allclose(np.asarray(m_op), np.asarray(m_mg), atol=1e-9)
    np.testing.assert_allclose(np.asarray(v_op), np.asarray(v_mg), atol=1e-9)


def test_unknown_form_raises():
    mesh, fem, p_nf, _, data = _setup()
    try:
        log_likelihood(data.Y_obs, data.A_obs, p_nf, mesh, fem, form="bogus")
    except ValueError as exc:
        assert "bogus" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown form")
