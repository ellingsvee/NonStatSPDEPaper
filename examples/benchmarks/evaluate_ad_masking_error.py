from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import sparsejax as sj

from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import make_fem_base

from examples.setup import gen_init_params, gen_mesh, gen_observations, gen_true_params


def _flatten(tree) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.concatenate([jnp.ravel(l) for l in leaves])


_PARAM_LEAF_NAMES = (
    "lognu",
    "logsigmae",
    "theta_logkappa",
    "theta_logsigma",
    "theta_vx",
    "theta_vy",
)


def _per_leaf_report(grad_sparse, grad_dense) -> None:
    leaves_s = jax.tree_util.tree_leaves(grad_sparse)
    leaves_d = jax.tree_util.tree_leaves(grad_dense)
    labels = (
        _PARAM_LEAF_NAMES
        if len(leaves_s) == len(_PARAM_LEAF_NAMES)
        else tuple(f"leaf[{i}]" for i in range(len(leaves_s)))
    )
    print(f"\n{'leaf':<20} {'abs_err':>12} {'rel_err':>12} {'||sparse||':>12}")
    for label, gs, gd in zip(labels, leaves_s, leaves_d):
        abs_err = float(jnp.linalg.norm(gs - gd))
        denom = float(jnp.linalg.norm(gd))
        rel_err = abs_err / denom if denom > 0 else float("nan")
        print(
            f"{label:<20} {abs_err:12.3e} {rel_err:12.3e} {float(jnp.linalg.norm(gs)):12.3e}"
        )


def main() -> None:
    jax.config.update("jax_platform_name", "gpu")

    np.random.seed(0)

    mesh = gen_mesh(20)
    fem = make_fem_base(mesh)
    p_true, ops_true, rc = gen_true_params(mesh, fem)
    Y, A = gen_observations(mesh, p_true, ops_true, n_obs=200, n_realizations=1)
    p, _, _ = gen_init_params(mesh, fem, p_true)

    def loss(params):
        return -log_likelihood(Y, A, params, mesh, fem, rc)

    val_sparse = float(loss(p))
    with sj.dense_mode():
        val_dense = float(loss(p))
    print(f"loss (sparse path): {val_sparse:.6f}")
    print(f"loss (dense path):  {val_dense:.6f}")
    print(f"forward diff: {abs(val_sparse - val_dense):.3e}")

    grad_sparse = jax.grad(loss)(p)

    def loss_dense(params):
        with sj.dense_mode():
            return -log_likelihood(Y, A, params, mesh, fem, rc)

    grad_dense = jax.grad(loss_dense)(p)

    flat_s = _flatten(grad_sparse)
    flat_d = _flatten(grad_dense)
    abs_err = float(jnp.linalg.norm(flat_s - flat_d))
    rel_err = abs_err / float(jnp.linalg.norm(flat_d))
    print("\nFlattened gradient over all parameters:")
    print(f"grad_sparse = {float(jnp.linalg.norm(flat_s)):.6e}")
    print(f"grad_dense = {float(jnp.linalg.norm(flat_d)):.6e}")
    print(f"grad_sparse - grad_dense = {abs_err:.6e}")
    print(f"relative error = {rel_err:.6e}")

    # _per_leaf_report(grad_sparse, grad_dense)


if __name__ == "__main__":
    main()
