from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import sparsejax as sj
from sparsejax import SparseMatrix

from fracnonstatspde import parameters as P
from fracnonstatspde import sparse_ops as sp_ops
from fracnonstatspde.mesh import Mesh
from fracnonstatspde.parameters import Parameters


def retrieve_edges(mesh: Mesh):
    p0 = mesh.vertices[mesh.simplices[:, 0]]
    p1 = mesh.vertices[mesh.simplices[:, 1]]
    p2 = mesh.vertices[mesh.simplices[:, 2]]
    return p2 - p1, p0 - p2, p1 - p0


def get_centroid_vals(mesh: Mesh, vals: Array) -> Array:
    val0 = vals[mesh.simplices[:, 0]]
    val1 = vals[mesh.simplices[:, 1]]
    val2 = vals[mesh.simplices[:, 2]]
    return (val0 + val1 + val2) / 3


def assemble_C(mesh: Mesh, vals: Array) -> SparseMatrix:
    e0, e1, e2 = retrieve_edges(mesh)
    mean_vals = get_centroid_vals(mesh, vals)

    cross1 = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    cross2 = e2[:, 0] * e0[:, 1] - e2[:, 1] * e0[:, 0]
    cross3 = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    a = jnp.abs(jnp.asarray((cross1 + cross2 + cross3) / 6.0))

    contrib = jnp.repeat(mean_vals * a / 3.0, 3)
    rows = mesh.simplices.ravel()
    cols = rows
    return SparseMatrix.from_coo(
        contrib, rows, cols, (mesh.n, mesh.n), sum_duplicates=True
    )


def assemble_H(
    mesh: Mesh,
    vx_vals: Array,
    vy_vals: Array,
    anisotropy: bool = True,
    epsilon: float = 1e-6,
):
    if anisotropy:
        vx = get_centroid_vals(mesh, vx_vals)
        vy = get_centroid_vals(mesh, vy_vals)
        v = jnp.sqrt(vx**2 + vy**2)

        cosh_vals = jnp.cosh(v)
        safe_v = jnp.where(v > epsilon, v, 1.0)
        sinh_over_magnitude = jnp.where(
            v > epsilon,
            jnp.sinh(v) / safe_v,
            1.0 + v**2 / 6.0 + v**4 / 120.0,
        )

        H00 = cosh_vals + sinh_over_magnitude * vx
        H01 = sinh_over_magnitude * vy
        H10 = H01
        H11 = cosh_vals - sinh_over_magnitude * vx
    else:
        n_tri = mesh.simplices.shape[0]
        H00 = jnp.ones(n_tri, dtype=vx_vals.dtype)
        H01 = jnp.zeros(n_tri, dtype=vx_vals.dtype)
        H10 = jnp.zeros(n_tri, dtype=vx_vals.dtype)
        H11 = jnp.ones(n_tri, dtype=vx_vals.dtype)
    return H00, H01, H10, H11


def assemble_G(
    mesh: Mesh,
    vx_vals: Array,
    vy_vals: Array,
    anisotropy: bool = True,
) -> SparseMatrix:
    H00, H01, H10, H11 = assemble_H(mesh, vx_vals, vy_vals, anisotropy=anisotropy)
    Hadj = jnp.stack(
        [
            jnp.stack([H11, -H01], axis=-1),
            jnp.stack([-H10, H00], axis=-1),
        ],
        axis=-2,
    )

    e0_np = mesh.vertices[mesh.simplices[:, 2]] - mesh.vertices[mesh.simplices[:, 1]]
    e1_np = mesh.vertices[mesh.simplices[:, 0]] - mesh.vertices[mesh.simplices[:, 2]]
    e2_np = mesh.vertices[mesh.simplices[:, 1]] - mesh.vertices[mesh.simplices[:, 0]]
    e0 = jnp.asarray(e0_np)
    e1 = jnp.asarray(e1_np)
    e2 = jnp.asarray(e2_np)

    cross3 = e0_np[:, 0] * e1_np[:, 1] - e0_np[:, 1] * e1_np[:, 0]
    fa = jnp.abs(jnp.asarray(cross3 / 2.0))

    E = jnp.stack((e0, e1, e2), axis=-1)
    rows_np = np.repeat(mesh.simplices, 3, axis=1).ravel()
    cols_np = np.tile(mesh.simplices, (1, 3)).ravel()

    G_values = (1.0 / (4.0 * fa)).reshape(-1, 1) * (
        jnp.transpose(E, (0, 2, 1)) @ Hadj @ E
    ).reshape(-1, 9)
    G_values = G_values.ravel()

    return SparseMatrix.from_coo(
        G_values, rows_np, cols_np, (mesh.n, mesh.n), sum_duplicates=True
    )


def cubic_hermite_interp(beta: Array, beta_values: Array, f_values: Array) -> Array:
    indices = jnp.searchsorted(beta_values, beta) - 1
    indices = jnp.clip(indices, 0, beta_values.shape[0] - 2)

    x0 = beta_values[indices]
    x1 = beta_values[indices + 1]
    y0 = f_values[indices]
    y1 = f_values[indices + 1]

    t = (beta - x0) / (x1 - x0)
    h00 = (1 + 2 * t) * (1 - t) ** 2
    h10 = t * (1 - t) ** 2
    h01 = t**2 * (3 - 2 * t)
    h11 = t**2 * (t - 1)

    dy = (y1 - y0) / (x1 - x0)
    return h00 * y0 + h10 * (x1 - x0) * dy + h01 * y1 + h11 * (x1 - x0) * dy


@dataclass
class RationalCoeffs:
    beta: Array
    factor: Array
    rb: Array
    rc: Array
    m: int


def load_rational_coeffs(m: int = 1, dtype=jnp.float64) -> RationalCoeffs:
    if m not in (1, 2, 3, 4):
        raise ValueError("m must be in {1,2,3,4}.")
    path = Path(__file__).parent / "m_tables" / f"m{m}table.csv"
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    beta = jnp.asarray(arr[:, 0], dtype=dtype)
    factor = jnp.asarray(arr[:, 1], dtype=dtype)
    rc = jnp.asarray(arr[:, 2 : 2 + m], dtype=dtype)
    rb = jnp.asarray(arr[:, 2 + m : 2 + 2 * m + 1], dtype=dtype)
    return RationalCoeffs(beta=beta, factor=factor, rb=rb, rc=rc, m=m)


@dataclass
class FemBase:
    C: SparseMatrix
    Ci: SparseMatrix
    G_iso: SparseMatrix
    eye: SparseMatrix
    dtype: jnp.dtype


def make_fem_base(mesh: Mesh, dtype=jnp.float64) -> FemBase:
    ones = jnp.ones(mesh.n, dtype=dtype)
    zeros_simp = jnp.zeros(mesh.simplices.shape[0], dtype=dtype)
    C = assemble_C(mesh, ones)
    G_iso = assemble_G(mesh, zeros_simp, zeros_simp, anisotropy=False)
    return FemBase(
        C=C,
        Ci=sp_ops.diag_inverse(C),
        G_iso=G_iso,
        eye=sj.eye(mesh.n, dtype=dtype),
        dtype=dtype,
    )


def _shifted_identity(eye: SparseMatrix, A: SparseMatrix, s) -> SparseMatrix:
    return eye + (-s) * A


def _build_L_and_CiL(
    mesh: Mesh, fem: FemBase, p: Parameters, scale: Array
) -> tuple[SparseMatrix, SparseMatrix]:
    G = (
        assemble_G(mesh, P.vx(p), P.vy(p), anisotropy=True)
        if p.config.anisotropy
        else fem.G_iso
    )
    L = (G + assemble_C(mesh, P.kappa2(p))) * (1.0 / scale)
    CiL = sj.spdiagmm(fem.Ci.data, L)
    return L, CiL


def compute_pl_pr(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
    rational: RationalCoeffs | None = None,
) -> tuple[SparseMatrix, SparseMatrix]:
    mcfg = p.config
    nu_v = P.nu(p)
    beta = (nu_v + mcfg.d / 2) / 2
    scale = P.kappa2(p).min()
    m_beta = mcfg.m_beta
    m = mcfg.m

    L, CiL = _build_L_and_CiL(mesh, fem, p, scale)

    if not mcfg.fractional_smoothness:
        Pl = L
        for _ in range(m_beta - 1):
            Pl = sp_ops.sparse_matmul(Pl, CiL)
        return Pl * (scale**beta), fem.eye

    if rational is None:
        rational = load_rational_coeffs(m=m, dtype=fem.dtype)
    if rational.m != m:
        raise ValueError(
            f"Rational table order ({rational.m}) does not match mcfg.m ({m})."
        )
    beta_interp = beta - float(m_beta - 1)
    factor = cubic_hermite_interp(beta_interp, rational.beta, rational.factor)
    rb = cubic_hermite_interp(beta_interp, rational.beta, rational.rb)
    rc = cubic_hermite_interp(beta_interp, rational.beta, rational.rc)

    Pl = _shifted_identity(fem.eye, CiL, rb[0])
    for i in range(1, m + 1):
        Pl = sp_ops.sparse_matmul(Pl, _shifted_identity(fem.eye, CiL, rb[i]))

    Lp = fem.C
    for _ in range(m_beta - 1):
        Lp = sp_ops.sparse_matmul(Lp, CiL)
    Pl = sp_ops.sparse_matmul(Lp, Pl)

    Pr = _shifted_identity(fem.eye, CiL, rc[0])
    for j in range(1, m):
        Pr = sp_ops.sparse_matmul(Pr, _shifted_identity(fem.eye, CiL, rc[j]))

    Pl_scale = scale**beta / factor
    return Pl * Pl_scale, Pr


@dataclass
class PlFactors:
    rb_factors: list[SparseMatrix]
    Pl_scale: Array
    C_diag: Array
    m_beta: int


def compute_pl_factors(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
    rational: RationalCoeffs | None = None,
) -> tuple[PlFactors, SparseMatrix, SparseMatrix]:
    mcfg = p.config
    if not mcfg.fractional_smoothness:
        raise ValueError("PlFactors is only defined for fractional smoothness.")
    if mcfg.m_beta != 1:
        raise NotImplementedError("Factor-by-factor sampling requires m_beta == 1.")

    nu_v = P.nu(p)
    beta = (nu_v + mcfg.d / 2) / 2
    scale = P.kappa2(p).min()
    m = mcfg.m

    _, CiL = _build_L_and_CiL(mesh, fem, p, scale)

    if rational is None:
        rational = load_rational_coeffs(m=m, dtype=fem.dtype)
    if rational.m != m:
        raise ValueError(
            f"Rational table order ({rational.m}) does not match mcfg.m ({m})."
        )
    beta_interp = beta - float(mcfg.m_beta - 1)
    factor = cubic_hermite_interp(beta_interp, rational.beta, rational.factor)
    rb = cubic_hermite_interp(beta_interp, rational.beta, rational.rb)
    rc = cubic_hermite_interp(beta_interp, rational.beta, rational.rc)

    rb_factors = [_shifted_identity(fem.eye, CiL, rb[i]) for i in range(m + 1)]
    Pl_scale = scale**beta / factor

    Pr = _shifted_identity(fem.eye, CiL, rc[0])
    for j in range(1, m):
        Pr = sp_ops.sparse_matmul(Pr, _shifted_identity(fem.eye, CiL, rc[j]))

    Ci_NS = sp_ops.diag_inverse(assemble_C(mesh, _noise_scale(p)))

    factors = PlFactors(
        rb_factors=rb_factors,
        Pl_scale=Pl_scale,
        C_diag=fem.C.data,
        m_beta=mcfg.m_beta,
    )
    return factors, Pr, Ci_NS


def _noise_scale(p: Parameters) -> Array:
    beta = (P.nu(p) + p.config.d / 2) / 2
    norm = jnp.exp(jax.scipy.special.gammaln(2 * beta)) / jnp.exp(
        jax.scipy.special.gammaln(2 * beta - 1)
    )
    return norm * 4 * jnp.pi * P.sigma2(p) * P.kappa2(p) ** (2 * beta - 1)


@dataclass
class SpdeOperators:
    Pl: SparseMatrix
    Pr: SparseMatrix
    Ci_NS: SparseMatrix
    Q: SparseMatrix


def compute_spde_operators(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
    rational: RationalCoeffs | None = None,
) -> SpdeOperators:
    Pl, Pr = compute_pl_pr(mesh, fem, p, rational)
    Ci_NS = sp_ops.diag_inverse(assemble_C(mesh, _noise_scale(p)))
    Q = sj.symmetrize(sp_ops.sandwich_diag(Pl, Ci_NS.data))
    Q = sp_ops.add_relative_diagonal_jitter(Q, p.config.precision_jitter)
    return SpdeOperators(Pl=Pl, Pr=Pr, Ci_NS=Ci_NS, Q=Q)


@dataclass
class _BrasilCoeffs:
    alpha_frac: Array
    r: Array
    pp: Array
    k_const: Array
    m: int


def _load_brasil_coeffs(m: int = 1, dtype=jnp.float64) -> _BrasilCoeffs:
    if m not in (1, 2, 3, 4):
        raise ValueError("m must be in {1,2,3,4}.")
    path = Path(__file__).parent / "m_tables" / "brasil" / f"m{m}.csv"
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    alpha_frac = jnp.asarray(arr[:, 0], dtype=dtype)
    r = jnp.asarray(arr[:, 1 : 1 + m], dtype=dtype)
    pp = jnp.asarray(arr[:, 1 + m : 1 + 2 * m], dtype=dtype)
    k_const = jnp.asarray(arr[:, 1 + 2 * m], dtype=dtype)
    return _BrasilCoeffs(alpha_frac=alpha_frac, r=r, pp=pp, k_const=k_const, m=m)


def _cubic_hermite_scalar(x: Array, xs: Array, ys: Array) -> Array:
    idx = jnp.searchsorted(xs, x) - 1
    idx = jnp.clip(idx, 0, xs.shape[0] - 2)
    x0 = xs[idx]
    x1 = xs[idx + 1]
    y0 = ys[idx]
    y1 = ys[idx + 1]
    t = (x - x0) / (x1 - x0)
    h00 = (1 + 2 * t) * (1 - t) ** 2
    h10 = t * (1 - t) ** 2
    h01 = t**2 * (3 - 2 * t)
    h11 = t**2 * (t - 1)
    dy = (y1 - y0) / (x1 - x0)
    return h00 * y0 + h10 * (x1 - x0) * dy + h01 * y1 + h11 * (x1 - x0) * dy


@dataclass
class MarginalBlocks:
    blocks: list[SparseMatrix]
    n: int


def compute_marginal_blocks(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
) -> MarginalBlocks:
    mcfg = p.config
    if not mcfg.fractional_smoothness:
        ops = compute_spde_operators(mesh, fem, p)
        return MarginalBlocks(blocks=[ops.Q], n=mesh.n)

    rational = _load_brasil_coeffs(m=mcfg.m, dtype=fem.dtype)
    nu_v = P.nu(p)
    alpha = nu_v + mcfg.d / 2.0
    beta = alpha / 2.0
    if mcfg.m_alpha is None:
        raise ValueError(
            "ModelConfig.m_alpha must be set for the marginal form; "
            "make_parameters auto-derives it from the initial lognu."
        )
    m_alpha = mcfg.m_alpha
    alpha_frac = alpha - float(m_alpha)
    scale = P.kappa2(p).min()

    L, CiL = _build_L_and_CiL(mesh, fem, p, scale)
    L_scaled = L

    M = fem.eye
    for _ in range(m_alpha):
        M = sp_ops.sparse_matmul(M, CiL)

    r_vals = _cubic_hermite_scalar(alpha_frac, rational.alpha_frac, rational.r)
    p_vals = _cubic_hermite_scalar(alpha_frac, rational.alpha_frac, rational.pp)
    k_val = _cubic_hermite_scalar(alpha_frac, rational.alpha_frac, rational.k_const)

    tau = 1.0 / jnp.sqrt(_noise_scale(p))
    overall = scale ** (2.0 * beta)

    blocks: list[SparseMatrix] = []
    for i in range(rational.m):
        Ki = sp_ops.sparse_matmul(L_scaled + (-p_vals[i]) * fem.C, M)
        Ki = Ki * (1.0 / r_vals[i])
        B = sj.symmetrize(sp_ops.diag_sandwich(Ki, tau))
        B = B * overall
        B = sp_ops.add_relative_diagonal_jitter(B, mcfg.precision_jitter)
        blocks.append(B)

    if m_alpha > 0:
        K = fem.C
        for _ in range(m_alpha):
            K = sp_ops.sparse_matmul(K, CiL)
    else:
        K = fem.Ci
    K = K * (1.0 / k_val)
    K = sj.symmetrize(sp_ops.diag_sandwich(K, tau))
    K = K * overall
    K = sp_ops.add_relative_diagonal_jitter(K, mcfg.precision_jitter)
    blocks.append(K)

    return MarginalBlocks(blocks=blocks, n=mesh.n)


def compute_q(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
    rational: RationalCoeffs | None = None,
) -> SparseMatrix:
    return compute_spde_operators(mesh, fem, p, rational).Q
