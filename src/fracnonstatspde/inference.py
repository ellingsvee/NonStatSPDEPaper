from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import sparsejax as sj
from sparsejax import SparseMatrix

from fracnonstatspde import parameters as P
from fracnonstatspde import sparse_ops as sp_ops
from fracnonstatspde.matrices import (
    FemBase,
    MarginalBlocks,
    RationalCoeffs,
    SpdeOperators,
    compute_marginal_blocks,
    compute_spde_operators,
)
from fracnonstatspde.mesh import Mesh
from fracnonstatspde.parameters import Parameters
from fracnonstatspde.prior import beta_log_prob


def kappa_stat(p: Parameters) -> Array:
    return jnp.exp(p.theta_logkappa[0])


def sigma_stat(p: Parameters) -> Array:
    return jnp.exp(p.theta_logsigma[0])


def corr_range_stat(p: Parameters) -> Array:
    return jnp.sqrt(8 * P.nu(p)) / kappa_stat(p)


def corr_range_ratio_stat(p: Parameters) -> Array:
    vx0, vy0 = p.theta_vx[0], p.theta_vy[0]
    return jnp.exp(jnp.sqrt(vx0**2 + vy0**2 + 1e-8))


def _zero(p: Parameters) -> Array:
    return jnp.zeros((), dtype=p.lognu.dtype)


def _ns_penalty(theta_tail: Array, basis, tau: float) -> Array:
    if theta_tail.size == 0:
        return jnp.zeros((), dtype=theta_tail.dtype)
    return -0.5 * jnp.sum(tau * basis.Q_diag * theta_tail**2)


def log_prior_nu(p: Parameters) -> Array:
    if p.priors.nu is None:
        return _zero(p)
    nu_v = P.nu(p)
    ub = p.priors.nu.upper_bound
    log_jacobian = jnp.log(nu_v) + jnp.log1p(-nu_v / ub)
    return beta_log_prob(p.priors.nu, nu_v, clip_at_bound=False) + log_jacobian


def log_prior_sigmae(p: Parameters) -> Array:
    pc = p.priors.sigmae
    if pc is None:
        return _zero(p)
    lam = -np.log(pc.alpha) / pc.bound
    return (
        jnp.log(jnp.asarray(lam, dtype=p.lognu.dtype)) - lam * P.sigmae(p) + p.logsigmae
    )


def log_prior_range_and_sd(p: Parameters) -> Array:
    pr, ps = p.priors.range, p.priors.sigma
    if pr is None or ps is None:
        return _zero(p)
    halfdim = p.config.d / 2
    lam1 = -np.log(pr.alpha) * (pr.bound**halfdim)
    lam2 = -np.log(ps.alpha) / ps.bound
    cr = corr_range_stat(p)
    ss = sigma_stat(p)
    lp = (
        np.log(halfdim)
        + np.log(lam1)
        + np.log(lam2)
        - (halfdim + 1) * jnp.log(cr)
        - lam1 * cr ** (-halfdim)
        - lam2 * ss
        + jnp.log(cr)
        + jnp.log(ss)
    )
    lp = lp + _ns_penalty(p.theta_logkappa[1:], p.bases.logkappa, p.penalties.range)
    lp = lp + _ns_penalty(p.theta_logsigma[1:], p.bases.logsigma, p.penalties.sd)
    return lp


def log_prior_anisotropy(p: Parameters) -> Array:
    pc = p.priors.anisotropy
    if pc is None:
        return _zero(p)
    sigmav2 = -0.5 * (np.log(pc.bound) ** 2) / np.log(pc.alpha)
    vx0 = p.theta_vx[0]
    vy0 = p.theta_vy[0]
    lp = -np.log(2.0 * np.pi * sigmav2) - 0.5 * (vx0**2 + vy0**2) / sigmav2
    lp = lp + _ns_penalty(p.theta_vx[1:], p.bases.vx, p.penalties.anisotropy)
    lp = lp + _ns_penalty(p.theta_vy[1:], p.bases.vy, p.penalties.anisotropy)
    return lp


def log_prior_total(p: Parameters) -> Array:
    lp = log_prior_nu(p) + log_prior_sigmae(p) + log_prior_range_and_sd(p)
    if p.config.anisotropy:
        lp = lp + log_prior_anisotropy(p)
    return lp


def _as_2d(Y: Array) -> tuple[Array, int, int]:
    if Y.ndim == 1:
        Y = Y[:, None]
    return Y, int(Y.shape[0]), int(Y.shape[1])


def _to_dense(X: SparseMatrix | Array | None, dtype) -> Array | None:
    if X is None:
        return None
    return (
        X.to_dense().astype(dtype) if isinstance(X, SparseMatrix) else X.astype(dtype)
    )


def _diag_sparse_dense(A_sparse: SparseMatrix, B_dense: Array) -> Array:
    """Return diag(A_sparse @ B_dense) in O(nnz)."""
    rows = A_sparse.indices[0]
    cols = A_sparse.indices[1]
    vals = A_sparse.data
    contrib = vals * B_dense[cols, rows]
    p = A_sparse.shape[0]
    return jnp.zeros(p, dtype=B_dense.dtype).at[rows].add(contrib)


def _marginal_sigma_apply(blocks: list[SparseMatrix], B: Array) -> Array:
    """Apply Sigma = sum_i B_i^{-1} to a dense rhs via per-block sparse solves."""
    out = jnp.zeros_like(B)
    for Bi in blocks:
        out = out + sj.cholesky_solve(Bi, B)
    return out


def _build_dense_M(
    S: SparseMatrix,
    Sigma_ST: Array,
    sigmae2: Array,
    X: SparseMatrix | Array | None,
    mean_cov_pen: float,
    N: int,
    dtype,
) -> Array:
    """M = S Sigma S^T + sigma_e^2 I + (1/tau_beta) X X^T."""
    SsigmaS = sj.spdmm(S, Sigma_ST)
    SsigmaS = 0.5 * (SsigmaS + SsigmaS.T)
    M = SsigmaS + sigmae2 * jnp.eye(N, dtype=dtype)
    if X is not None:
        X_dense = (
            X.to_dense().astype(dtype)
            if isinstance(X, SparseMatrix)
            else X.astype(dtype)
        )
        M = M + (1.0 / mean_cov_pen) * (X_dense @ X_dense.T)
    return M


def _ll_from_dense_M(Y: Array, M: Array, R: int) -> Array:
    L_M = jnp.linalg.cholesky(M)
    logdet_M = 2.0 * jnp.sum(jnp.log(jnp.diag(L_M)))
    Z = jax.scipy.linalg.solve_triangular(L_M, Y, lower=True)
    quad = jnp.sum(Z * Z)
    return -0.5 * R * logdet_M - 0.5 * quad


def log_likelihood_operator_form(
    Y: Array,
    A: SparseMatrix,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    operators: SpdeOperators | None = None,
) -> Array:
    ops = (
        operators
        if operators is not None
        else compute_spde_operators(mesh, fem, p, rational)
    )
    Y, N, R = _as_2d(Y)
    sigmae2 = 1.0 / P.taue(p)
    mean_cov_pen = p.penalties.mean_covariates

    APr = sp_ops.sparse_matmul(A, ops.Pr)
    APr_T_dense = APr.T.to_dense().astype(Y.dtype)
    Sigma_AT = sj.cholesky_solve(ops.Q, APr_T_dense)
    M = _build_dense_M(APr, Sigma_AT, sigmae2, X, mean_cov_pen, N, Y.dtype)
    return _ll_from_dense_M(Y, M, R) + log_prior_total(p)


def log_likelihood_marginal_form(
    Y: Array,
    A: SparseMatrix,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    *,
    X: SparseMatrix | None = None,
    blocks: MarginalBlocks | None = None,
) -> Array:
    mb = blocks if blocks is not None else compute_marginal_blocks(mesh, fem, p)
    Y, N, R = _as_2d(Y)
    sigmae2 = 1.0 / P.taue(p)
    mean_cov_pen = p.penalties.mean_covariates

    A_T_dense = A.T.to_dense().astype(Y.dtype)
    Sigma_AT = _marginal_sigma_apply(mb.blocks, A_T_dense)
    M = _build_dense_M(A, Sigma_AT, sigmae2, X, mean_cov_pen, N, Y.dtype)
    return _ll_from_dense_M(Y, M, R) + log_prior_total(p)


def _predict_from_M(
    Y: Array,
    L_M: Array,
    A_pred_sparse: SparseMatrix,
    A_sparse: SparseMatrix,
    Sigma_AT: Array,
    Sigma_ApredT: Array,
    X: SparseMatrix | Array | None,
    X_pred: SparseMatrix | Array | None,
    mean_cov_pen: float,
    sigmae2: Array,
    add_observation_noise: bool,
    dtype,
) -> tuple[Array, Array]:
    X_dense = _to_dense(X, dtype)
    X_pred_dense = _to_dense(X_pred, dtype)

    w = jax.scipy.linalg.cho_solve((L_M, True), Y)
    mu_u = Sigma_AT @ w
    mean_pred = sj.spdmm(A_pred_sparse, mu_u)
    if X_dense is not None and X_pred_dense is not None:
        mu_beta = (1.0 / mean_cov_pen) * (X_dense.T @ w)
        mean_pred = mean_pred + X_pred_dense @ mu_beta

    var_term1 = _diag_sparse_dense(A_pred_sparse, Sigma_ApredT)
    if X_pred_dense is not None:
        var_term1 = var_term1 + (1.0 / mean_cov_pen) * jnp.sum(
            X_pred_dense * X_pred_dense, axis=1
        )

    B_mat = sj.spdmm(A_sparse, Sigma_ApredT)
    if X_dense is not None and X_pred_dense is not None:
        B_mat = B_mat + (1.0 / mean_cov_pen) * (X_dense @ X_pred_dense.T)
    Z = jax.scipy.linalg.solve_triangular(L_M, B_mat, lower=True)
    var_term2 = jnp.sum(Z * Z, axis=0)

    var_pred = var_term1 - var_term2
    if add_observation_noise:
        var_pred = var_pred + sigmae2
    return mean_pred, var_pred


def predict_operator_form(
    Y: Array,
    A: SparseMatrix,
    A_pred: SparseMatrix,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    X_pred: SparseMatrix | None = None,
    add_observation_noise: bool = False,
    operators: SpdeOperators | None = None,
) -> tuple[Array, Array]:
    ops = (
        operators
        if operators is not None
        else compute_spde_operators(mesh, fem, p, rational)
    )
    Y, N, _ = _as_2d(Y)
    sigmae2 = 1.0 / P.taue(p)
    mean_cov_pen = p.penalties.mean_covariates
    dtype = Y.dtype

    APr = sp_ops.sparse_matmul(A, ops.Pr)
    APredPr = sp_ops.sparse_matmul(A_pred, ops.Pr)
    APr_T_dense = APr.T.to_dense().astype(dtype)
    APredPr_T_dense = APredPr.T.to_dense().astype(dtype)

    Sigma_AT = sj.cholesky_solve(ops.Q, APr_T_dense)
    Sigma_ApredT = sj.cholesky_solve(ops.Q, APredPr_T_dense)

    M = _build_dense_M(APr, Sigma_AT, sigmae2, X, mean_cov_pen, N, dtype)
    L_M = jnp.linalg.cholesky(M)
    return _predict_from_M(
        Y,
        L_M,
        APredPr,
        APr,
        Sigma_AT,
        Sigma_ApredT,
        X,
        X_pred,
        mean_cov_pen,
        sigmae2,
        add_observation_noise,
        dtype,
    )


def predict_marginal_form(
    Y: Array,
    A: SparseMatrix,
    A_pred: SparseMatrix,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    *,
    X: SparseMatrix | None = None,
    X_pred: SparseMatrix | None = None,
    add_observation_noise: bool = False,
    blocks: MarginalBlocks | None = None,
) -> tuple[Array, Array]:
    mb = blocks if blocks is not None else compute_marginal_blocks(mesh, fem, p)
    Y, N, _ = _as_2d(Y)
    sigmae2 = 1.0 / P.taue(p)
    mean_cov_pen = p.penalties.mean_covariates
    dtype = Y.dtype

    A_T_dense = A.T.to_dense().astype(dtype)
    A_pred_T_dense = A_pred.T.to_dense().astype(dtype)
    Sigma_AT = _marginal_sigma_apply(mb.blocks, A_T_dense)
    Sigma_ApredT = _marginal_sigma_apply(mb.blocks, A_pred_T_dense)

    M = _build_dense_M(A, Sigma_AT, sigmae2, X, mean_cov_pen, N, dtype)
    L_M = jnp.linalg.cholesky(M)
    return _predict_from_M(
        Y,
        L_M,
        A_pred,
        A,
        Sigma_AT,
        Sigma_ApredT,
        X,
        X_pred,
        mean_cov_pen,
        sigmae2,
        add_observation_noise,
        dtype,
    )


def log_likelihood(
    Y: Array,
    A: SparseMatrix,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    operators: SpdeOperators | None = None,
    blocks: MarginalBlocks | None = None,
    form: str = "marginal",
) -> Array:
    if form == "marginal":
        return log_likelihood_marginal_form(Y, A, p, mesh, fem, X=X, blocks=blocks)
    if form == "operator":
        return log_likelihood_operator_form(
            Y,
            A,
            p,
            mesh,
            fem,
            rational=rational,
            X=X,
            operators=operators,
        )
    raise ValueError(f"unknown form: {form!r}")


def predict(
    Y: Array,
    A: SparseMatrix,
    A_pred: SparseMatrix,
    p: Parameters,
    mesh: Mesh,
    fem: FemBase,
    rational: RationalCoeffs | None = None,
    *,
    X: SparseMatrix | None = None,
    X_pred: SparseMatrix | None = None,
    add_observation_noise: bool = False,
    operators: SpdeOperators | None = None,
    blocks: MarginalBlocks | None = None,
    form: str = "marginal",
) -> tuple[Array, Array]:
    if form == "marginal":
        return predict_marginal_form(
            Y,
            A,
            A_pred,
            p,
            mesh,
            fem,
            X=X,
            X_pred=X_pred,
            add_observation_noise=add_observation_noise,
            blocks=blocks,
        )
    if form == "operator":
        return predict_operator_form(
            Y,
            A,
            A_pred,
            p,
            mesh,
            fem,
            rational=rational,
            X=X,
            X_pred=X_pred,
            add_observation_noise=add_observation_noise,
            operators=operators,
        )
    raise ValueError(f"unknown form: {form!r}")
