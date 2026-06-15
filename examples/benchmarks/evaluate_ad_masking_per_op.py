from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import sparsejax as sj
from sparsejax import SparseMatrix

from fracnonstatspde.matrices import make_fem_base
from examples.setup import gen_mesh, gen_true_params


@dataclass
class OpResult:
    name: str
    abs_err: float
    rel_err: float
    grad_norm_sparse: float
    grad_norm_dense: float


def _compare(name: str, fn, args) -> OpResult:
    if len(args) == 1:
        grad_sparse = jax.grad(fn)(*args)
    else:
        grad_sparse = jax.grad(fn, argnums=tuple(range(len(args))))(*args)

    def fn_dense(*a):
        with sj.dense_mode():
            return fn(*a)

    if len(args) == 1:
        grad_dense = jax.grad(fn_dense)(*args)
    else:
        grad_dense = jax.grad(fn_dense, argnums=tuple(range(len(args))))(*args)

    if len(args) == 1:
        flat_s = jnp.ravel(grad_sparse)
        flat_d = jnp.ravel(grad_dense)
    else:
        flat_s = jnp.concatenate([jnp.ravel(g) for g in grad_sparse])
        flat_d = jnp.concatenate([jnp.ravel(g) for g in grad_dense])

    abs_err = float(jnp.linalg.norm(flat_s - flat_d))
    nd = float(jnp.linalg.norm(flat_d))
    rel_err = abs_err / nd if nd > 0 else float("nan")
    return OpResult(
        name=name,
        abs_err=abs_err,
        rel_err=rel_err,
        grad_norm_sparse=float(jnp.linalg.norm(flat_s)),
        grad_norm_dense=nd,
    )


def _print_table(results: list[OpResult]) -> None:
    print(f"\n{'op':<42} {'abs_err':>12} {'rel_err':>12} {'||grad_d||':>12}")
    print("-" * 82)
    for r in results:
        print(
            f"{r.name:<42} {r.abs_err:12.3e} {r.rel_err:12.3e} {r.grad_norm_dense:12.3e}"
        )


def _pair_sum(g: jnp.ndarray, indices: np.ndarray) -> jnp.ndarray:
    """Sum entries of ``g`` over (i,j)/(j,i) pairs.

    Returns a vector indexed by the canonical (min(i,j), max(i,j)) pair
    containing the total contribution. Diagonal entries (i==j) are kept
    as-is (their pair is themselves). The two paths should agree on this
    pair-sum by the symmetry argument; the per-entry split need not.
    """
    rows = np.asarray(indices[0], dtype=np.int64)
    cols = np.asarray(indices[1], dtype=np.int64)
    lo = np.minimum(rows, cols)
    hi = np.maximum(rows, cols)
    n_cols = int(max(rows.max(initial=0), cols.max(initial=0))) + 1
    lin = lo * n_cols + hi
    uniq, inv = np.unique(lin, return_inverse=True)
    inv_j = jnp.asarray(inv)
    out = jnp.zeros(uniq.size, dtype=g.dtype).at[inv_j].add(g)
    return out


def main() -> None:
    np.random.seed(0)

    mesh = gen_mesh(15)
    fem = make_fem_base(mesh)
    _, ops_true, _ = gen_true_params(mesh, fem)
    Q = ops_true.Q
    Pl = ops_true.Pl
    n = Q.shape[0]

    rng = np.random.default_rng(0)
    b = jnp.asarray(rng.standard_normal(n))
    w_vec = jnp.asarray(rng.standard_normal(n))

    # Pre-build the spspmm output pattern so we can fix a deterministic
    # weight vector w_C of the right length for the matrix-output reduction.
    C_template = Pl.T @ Pl
    w_C = jnp.asarray(rng.standard_normal(C_template.nnz))

    # ----------------------------- per-op tests -----------------------------
    print("=" * 82)
    print("Per-entry gradient comparison (sparse VJP vs dense AD)")
    print("=" * 82)

    results: list[OpResult] = []

    def f_logdet(d):
        Qd = SparseMatrix(d, indices=Q.indices, shape=Q.shape)
        return sj.logdet(Qd)

    results.append(
        _compare("logdet(Q)                    [Q.data]", f_logdet, (Q.data,))
    )

    def f_chol_data(d):
        Qd = SparseMatrix(d, indices=Q.indices, shape=Q.shape)
        return jnp.dot(w_vec, sj.cholesky_solve(Qd, b))

    results.append(
        _compare("w · cholesky_solve(Q, b)     [Q.data]", f_chol_data, (Q.data,))
    )

    def f_chol_b(b_):
        return jnp.dot(w_vec, sj.cholesky_solve(Q, b_))

    results.append(_compare("w · cholesky_solve(Q, b)     [b]     ", f_chol_b, (b,)))

    def f_chol_logdet(d):
        Qd = SparseMatrix(d, indices=Q.indices, shape=Q.shape)
        x, ld = sj.cholesky_solve_and_logdet(Qd, b)
        return jnp.dot(w_vec, x) + ld

    results.append(
        _compare("chol_solve_and_logdet(Q, b)  [Q.data]", f_chol_logdet, (Q.data,))
    )

    def f_spdmm_data(d):
        Qd = SparseMatrix(d, indices=Q.indices, shape=Q.shape)
        return jnp.dot(w_vec, Qd @ b)

    results.append(
        _compare("w · (Q @ b)                  [Q.data]", f_spdmm_data, (Q.data,))
    )

    def f_spdmm_b(b_):
        return jnp.dot(w_vec, Q @ b_)

    results.append(_compare("w · (Q @ b)                  [b]     ", f_spdmm_b, (b,)))

    def f_spspmm(d):
        Pl_d = SparseMatrix(d, indices=Pl.indices, shape=Pl.shape)
        C = Pl_d.T @ Pl_d
        return jnp.dot(w_C, C.data)

    results.append(
        _compare("w · (Pl.T @ Pl).data         [Pl.data]", f_spspmm, (Pl.data,))
    )

    _print_table(results)

    # -------------------- pair-summed (symmetric) view --------------------
    print("\n" + "=" * 82)
    print("After summing each (i,j)+(j,i) pair  →  sparse should match dense")
    print("=" * 82)

    def _pair_compare(name, fn, data, indices):
        gs = jax.grad(fn)(data)

        def fn_dense(d):
            with sj.dense_mode():
                return fn(d)

        gd = jax.grad(fn_dense)(data)
        ps = _pair_sum(gs, indices)
        pd = _pair_sum(gd, indices)
        abs_err = float(jnp.linalg.norm(ps - pd))
        nd = float(jnp.linalg.norm(pd))
        rel_err = abs_err / nd if nd > 0 else float("nan")
        return OpResult(name, abs_err, rel_err, float(jnp.linalg.norm(ps)), nd)

    paired = [
        _pair_compare(
            "logdet(Q)                    [paired]", f_logdet, Q.data, Q.indices
        ),
        _pair_compare(
            "chol_solve_and_logdet(Q, b)  [paired]", f_chol_logdet, Q.data, Q.indices
        ),
        _pair_compare(
            "w · cholesky_solve(Q, b)     [paired]", f_chol_data, Q.data, Q.indices
        ),
    ]
    _print_table(paired)

    # -------------------- symmetry-broken negative test --------------------
    print("\n" + "=" * 82)
    print("Symmetry-broken logdet — sparse VJP assumption violated")
    print("=" * 82)

    rows = np.asarray(Q.indices[0])
    cols = np.asarray(Q.indices[1])
    lower = jnp.asarray(rows > cols).astype(Q.data.dtype)
    asym_data = Q.data + 1e-2 * jnp.asarray(rng.standard_normal(Q.nnz)) * lower

    res_asym = _compare("logdet(Q_asym)               [Q.data]", f_logdet, (asym_data,))
    res_asym_paired = _pair_compare(
        "logdet(Q_asym)               [paired]", f_logdet, asym_data, Q.indices
    )
    _print_table([res_asym, res_asym_paired])
    print(
        "\nThe paired view does not recover here because the perturbation breaks the\n"
        "symmetry that the sparse-VJP's upper/lower convention silently assumes."
    )


if __name__ == "__main__":
    main()
