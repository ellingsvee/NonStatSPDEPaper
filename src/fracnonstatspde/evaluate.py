from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

from sparsejax import SparseMatrix

from fracnonstatspde.inference import predict
from fracnonstatspde.matrices import FemBase
from fracnonstatspde.mesh import Mesh
from fracnonstatspde.parameters import Parameters


@dataclass
class EvaluationResults:
    rmse: float
    crps: float
    log_score: float


def rmse(mean_pred: Array, y_true: Array) -> Array:
    return jnp.sqrt(jnp.mean((mean_pred - y_true) ** 2))


def log_score(mean_pred: Array, var_pred: Array, y_true: Array) -> Array:
    var = var_pred[..., None] if var_pred.ndim < mean_pred.ndim else var_pred
    var = jnp.clip(var, min=1e-12)
    ls = 0.5 * (jnp.log(2 * math.pi * var) + (y_true - mean_pred) ** 2 / var)
    return ls.mean()


def crps(mean_pred: Array, var_pred: Array, y_true: Array) -> Array:
    sd = jnp.sqrt(jnp.clip(var_pred, min=1e-12))
    sd = sd[..., None] if sd.ndim < mean_pred.ndim else sd
    z = (y_true - mean_pred) / sd
    phi = jnp.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1.0 + jax_erf(z / math.sqrt(2.0)))
    vals = sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
    return vals.mean()


def jax_erf(x: Array) -> Array:
    import jax.scipy.special as jsp

    return jsp.erf(x)


def evaluate(
    A_obs: SparseMatrix,
    Y_obs: Array,
    A_pred: SparseMatrix,
    Y_pred: Array,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    *,
    form: str = "marginal",
) -> EvaluationResults:
    mean_pred, var_pred = predict(Y_obs, A_obs, A_pred, p, mesh, fem, form=form)
    return EvaluationResults(
        rmse=float(rmse(mean_pred, Y_pred)),
        crps=float(crps(mean_pred, var_pred, Y_pred)),
        log_score=float(log_score(mean_pred, var_pred, Y_pred)),
    )
