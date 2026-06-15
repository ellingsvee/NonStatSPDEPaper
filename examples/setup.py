from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax import Array
from scipy.sparse.linalg import splu, spsolve_triangular
from sparsejax import SparseMatrix, spdmm

from fracnonstatspde import parameters as P
from fracnonstatspde import sparse_ops as sp_ops
from fracnonstatspde.matrices import (
    FemBase,
    RationalCoeffs,
    SpdeOperators,
    compute_marginal_blocks,
    compute_spde_operators,
    load_rational_coeffs,
)
from fracnonstatspde.mesh import (
    Mesh,
    create_observation_matrix,
    physical_bbox,
    triangulate,
)
from fracnonstatspde.parameters import (
    ModelConfig,
    Parameters,
    Penalties,
    Priors,
    make_parameters,
)
from fracnonstatspde.prior import PCPrior, make_beta_prior


def _axis_points(lo: float, hi: float, n: int) -> np.ndarray:
    if n < 2:
        raise ValueError("Mesh axes need at least two points.")
    if hi <= lo:
        raise ValueError(f"Expected increasing axis bounds, got ({lo}, {hi}).")
    return np.linspace(float(lo), float(hi), int(n))


def _rect_polygon(domain_x, domain_y, dtype=np.float64) -> np.ndarray:
    xmin, xmax = (float(domain_x[0]), float(domain_x[1]))
    ymin, ymax = (float(domain_y[0]), float(domain_y[1]))
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(
            f"Expected increasing rectangular domain, got x={domain_x}, y={domain_y}."
        )
    return np.asarray(
        [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=dtype
    )


def nominal_correlation_range(spec: TrueParamsSpec) -> float:
    if spec.theta_logkappa is None:
        logkappa0 = _default_thetas((spec.n_freqs + 1) ** 2 - 1, spec.seed)[0][0]
    else:
        logkappa0 = float(spec.theta_logkappa[0])
    return float(np.sqrt(8.0 * float(spec.nu)) / np.exp(logkappa0))


def gen_mesh(
    n: int = 100,
    *,
    domain_x: Sequence[float] = (0.0, 10.0),
    domain_y: Sequence[float] = (0.0, 10.0),
    extension_distance: float = 0.0,
    outer_n: int | None = None,
    outer_mesh_factor: float = 2.0,
) -> Mesh:
    """Rectangular mesh with optional coarse extension ring."""
    n = int(n)
    domain = _rect_polygon(domain_x, domain_y)
    xmin, xmax = float(domain[0, 0]), float(domain[1, 0])
    ymin, ymax = float(domain[0, 1]), float(domain[2, 1])

    fine_x = _axis_points(xmin, xmax, n)
    fine_y = _axis_points(ymin, ymax, n)
    fine_xx, fine_yy = np.meshgrid(fine_x, fine_y)
    fine_pts = np.column_stack([fine_xx.ravel(), fine_yy.ravel()])

    extension_distance = float(extension_distance)
    if extension_distance <= 0.0:
        return triangulate(fine_pts)

    exmin = xmin - extension_distance
    exmax = xmax + extension_distance
    eymin = ymin - extension_distance
    eymax = ymax + extension_distance

    inner_h = max((xmax - xmin) / (n - 1), (ymax - ymin) / (n - 1))
    if outer_n is None:
        outer_h = max(float(outer_mesh_factor), 1.0) * inner_h
        outer_nx = max(3, int(np.ceil((exmax - exmin) / outer_h)) + 1)
        outer_ny = max(3, int(np.ceil((eymax - eymin) / outer_h)) + 1)
    else:
        outer_nx = outer_ny = int(outer_n)

    outer_x = _axis_points(exmin, exmax, outer_nx)
    outer_y = _axis_points(eymin, eymax, outer_ny)
    outer_xx, outer_yy = np.meshgrid(outer_x, outer_y)
    outer_pts = np.column_stack([outer_xx.ravel(), outer_yy.ravel()])
    # Drop outer points within tol of the inner-domain boundary to avoid
    # sliver triangles with tiny lumped mass at the interface.
    tol = 0.25 * inner_h
    outside_inner = (
        (outer_pts[:, 0] < xmin - tol)
        | (outer_pts[:, 0] > xmax + tol)
        | (outer_pts[:, 1] < ymin - tol)
        | (outer_pts[:, 1] > ymax + tol)
    )
    pts = np.vstack([fine_pts, outer_pts[outside_inner]])
    pts = np.unique(np.round(pts, decimals=12), axis=0)
    return triangulate(pts, domain_polygon=domain)


@dataclass
class TrueParamsSpec:
    nu: float = 0.5
    n_freqs: int = 2
    m: int = 1
    m_beta: int = 1
    anisotropy: bool = True
    theta_logkappa: Sequence[float] | None = None
    theta_logsigma: Sequence[float] | None = None
    theta_vx: Sequence[float] | None = None
    theta_vy: Sequence[float] | None = None
    seed: int = 1


def _default_thetas(n_basis: int, seed: int):
    rng = np.random.default_rng(seed)
    return (
        [np.log(0.5), *rng.normal(scale=0.3, size=n_basis)],
        [np.log(1.0), *rng.normal(scale=0.3, size=n_basis)],
        [0.25, *rng.normal(scale=0.25, size=n_basis)],
        [-0.15, *rng.normal(scale=0.25, size=n_basis)],
    )


def gen_true_params(
    mesh: Mesh,
    fem: FemBase,
    spec: TrueParamsSpec | None = None,
) -> tuple[Parameters, SpdeOperators, RationalCoeffs]:
    spec = spec or TrueParamsSpec()
    fractional_smoothness = not float(spec.nu).is_integer()
    n_basis = (spec.n_freqs + 1) ** 2 - 1

    dlk, dls, dvx, dvy = _default_thetas(n_basis, spec.seed)
    theta_logkappa = jnp.asarray(
        spec.theta_logkappa if spec.theta_logkappa is not None else dlk
    )
    theta_logsigma = jnp.asarray(
        spec.theta_logsigma if spec.theta_logsigma is not None else dls
    )
    theta_vx = jnp.asarray(spec.theta_vx if spec.theta_vx is not None else dvx)
    theta_vy = jnp.asarray(spec.theta_vy if spec.theta_vy is not None else dvy)

    expected = 1 + n_basis
    for name, t in (
        ("theta_logkappa", theta_logkappa),
        ("theta_logsigma", theta_logsigma),
        ("theta_vx", theta_vx),
        ("theta_vy", theta_vy),
    ):
        if t.size != expected:
            raise ValueError(
                f"{name} has {t.size} entries; expected {expected} for "
                f"n_freqs={spec.n_freqs}."
            )

    rc = load_rational_coeffs(m=spec.m)
    cfg = ModelConfig(
        m=spec.m,
        d=2,
        anisotropy=spec.anisotropy,
        fractional_smoothness=fractional_smoothness,
        m_beta=spec.m_beta,
    )

    p_true = make_parameters(
        mesh,
        cfg,
        n_freqs_logkappa=spec.n_freqs,
        n_freqs_logsigma=spec.n_freqs,
        n_freqs_v=spec.n_freqs,
        lognu=float(np.log(spec.nu)),
        logsigmae=float(np.log(0.15)),
        theta_logkappa=theta_logkappa,
        theta_logsigma=theta_logsigma,
        theta_vx=theta_vx,
        theta_vy=theta_vy,
        basis_bbox=physical_bbox(mesh),
    )
    ops_true = compute_spde_operators(mesh, fem, p_true, rc)
    return p_true, ops_true, rc


def gen_init_params(
    mesh: Mesh,
    fem: FemBase,
    p_true: Parameters,
    nu: float = 0.5,
    n_freqs: int = 2,
) -> tuple[Parameters, SpdeOperators, RationalCoeffs]:
    fractional_smoothness = not float(nu).is_integer()
    n_basis = (n_freqs + 1) ** 2 - 1

    m = 1
    rc = load_rational_coeffs(m=m)
    cfg = ModelConfig(
        m=m,
        d=2,
        anisotropy=True,
        fractional_smoothness=fractional_smoothness,
        m_beta=1,
    )

    priors = Priors(
        nu=make_beta_prior(upper_bound=2.0, mean=1.0, hpd_length=1.8),
        sigmae=PCPrior(bound=1.0, use_upper_bound=True, alpha=0.05),
        range=PCPrior(bound=1.0, use_upper_bound=False, alpha=0.05),
        sigma=PCPrior(bound=3.0, use_upper_bound=True, alpha=0.05),
        anisotropy=PCPrior(bound=2.0, use_upper_bound=True, alpha=0.05),
    )
    penalties = Penalties(range=1.0, sd=1.0, anisotropy=1.0, mean_covariates=1.0)

    zeros = jnp.zeros(n_basis)
    p_init = make_parameters(
        mesh,
        cfg,
        n_freqs_logkappa=n_freqs,
        n_freqs_logsigma=n_freqs,
        n_freqs_v=n_freqs,
        lognu=float(np.log(0.99)),
        logsigmae=float(np.log(0.3)),
        theta_logkappa=jnp.concatenate([p_true.theta_logkappa[:1], zeros]),
        theta_logsigma=jnp.concatenate([p_true.theta_logsigma[:1], zeros]),
        theta_vx=jnp.concatenate([jnp.asarray([1e-2]), zeros]),
        theta_vy=jnp.concatenate([jnp.asarray([1e-2]), zeros]),
        priors=priors,
        penalties=penalties,
        basis_bbox=physical_bbox(mesh),
    )

    ops = compute_spde_operators(mesh, fem, p_true, rc)
    return p_init, ops, rc


def _to_scipy_csc(A: SparseMatrix) -> sp.csc_matrix:
    data = np.asarray(A.data)
    row = np.asarray(A.indices[0])
    col = np.asarray(A.indices[1])
    return sp.csc_matrix((data, (row, col)), shape=A.shape).tocsc()


def _simulate_field_operator(
    ops: SpdeOperators, n_real: int, rng: np.random.Generator
) -> Array:
    """Sample u ~ N(0, Q^{-1}) via LU on Pl, using the operator-form Q."""
    Pl_csc = _to_scipy_csc(ops.Pl)
    n = ops.Pl.shape[0]

    diag_M = np.asarray(sp_ops.sparse_diagonal(ops.Ci_NS))
    if np.any(diag_M <= 0.0):
        raise ValueError("Ci_NS diagonal must be positive for Pl-level sampling.")
    sqrt_inv_M = (1.0 / np.sqrt(diag_M)).reshape(n, 1)

    Z = rng.standard_normal((n, n_real))
    W = sqrt_inv_M * Z

    Pl_lu = splu(Pl_csc.tocsc())
    U = Pl_lu.solve(W)
    return spdmm(ops.Pr, jnp.asarray(U))


def _simulate_field_marginal(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
    n_real: int,
    rng: np.random.Generator,
) -> Array:
    """Sample u = sum_i x_i with x_i ~ N(0, B_i^{-1}) using the marginal-form
    blocks (BRASIL for fractional, single block = operator-form Q for integer).
    Matches the LL's rational approximation."""
    blocks = compute_marginal_blocks(mesh, fem, p).blocks
    n = mesh.n
    total = np.zeros((n, n_real))

    try:
        from sksparse.cholmod import cho_factor as _cho_factor
    except ImportError:
        _cho_factor = None

    for B in blocks:
        B_csc = _to_scipy_csc(B)
        B_csc = 0.5 * (B_csc + B_csc.T).tocsc()

        if _cho_factor is not None:
            # The BRASIL blocks become ill-conditioned on fine meshes / small
            # kappa; cholmod's beta argument adds an absolute diagonal shift
            # to restore SPD without meaningfully perturbing the covariance.
            shift = 1e-8
            f = None
            while shift <= 1e-2:
                try:
                    f = _cho_factor(B_csc, beta=shift)
                    break
                except Exception:
                    shift *= 10.0
            if f is None:
                raise RuntimeError(
                    "BRASIL block not SPD even with shift=1e-2; check inputs."
                )
            L_attr = f.L
            L_mat = L_attr() if callable(L_attr) else L_attr
            perm = np.asarray(f.get_perm())
            L_csr = sp.csr_matrix(L_mat)
            Z = rng.standard_normal((n, n_real))
            Yp = spsolve_triangular(L_csr.T, Z, lower=False)
            X = np.empty_like(Yp)
            X[perm] = Yp
        else:
            Bd = B_csc.toarray()
            eigvals = np.linalg.eigvalsh(Bd)
            floor = 1e-8 * float(max(eigvals.max(), 1.0))
            min_eig = float(eigvals.min())
            if min_eig < floor:
                Bd = Bd + (floor - min_eig + 1e-12) * np.eye(n)
            L = np.linalg.cholesky(Bd)
            Z = rng.standard_normal((n, n_real))
            X = np.linalg.solve(L.T, Z)

        total = total + X
    return jnp.asarray(total)


def simulate_spde_field(
    mesh: Mesh,
    fem: FemBase,
    p: Parameters,
    n_real: int,
    rng: np.random.Generator,
) -> Array:
    """Draw n_real SPDE-field realizations on the FEM nodes. Fractional fields
    use the BRASIL marginal-form blocks (matches the LL's rational
    approximation); integer-smoothness fields use the operator-form Pl LU
    sampler (better conditioned)."""
    if p.config.fractional_smoothness:
        return _simulate_field_marginal(mesh, fem, p, n_real, rng)
    ops = compute_spde_operators(mesh, fem, p)
    return _simulate_field_operator(ops, n_real, rng)


def gen_observations(
    mesh: Mesh,
    p_true: Parameters,
    ops_true: SpdeOperators,
    n_obs: int = 1_000,
    n_realizations: int = 1,
    seed: int = 42,
    fem: FemBase | None = None,
) -> tuple[Array, SparseMatrix]:
    rng = np.random.default_rng(seed)
    if fem is not None:
        field = simulate_spde_field(mesh, fem, p_true, n_realizations, rng)
    else:
        field = _simulate_field_operator(ops_true, n_realizations, rng)

    obs_xy = _sample_domain_points(mesh, n_obs, rng)
    A = create_observation_matrix(mesh, obs_xy)

    Y_clean = spdmm(A, field)
    sigmae = float(P.sigmae(p_true))
    Y = Y_clean + jnp.asarray(rng.standard_normal((n_obs, n_realizations)) * sigmae)
    return Y, A


@dataclass
class TrainTestData:
    Y_obs: Array
    A_obs: SparseMatrix
    Y_pred: Array
    A_pred: SparseMatrix


def gen_obs_and_pred(
    mesh: Mesh,
    p_true: Parameters,
    ops_true: SpdeOperators,
    n_obs: int = 1_000,
    n_pred: int = 1_000,
    n_realizations: int = 1,
    seed: int = 42,
    fem: FemBase | None = None,
) -> TrainTestData:
    rng = np.random.default_rng(seed)
    if fem is not None:
        field = simulate_spde_field(mesh, fem, p_true, n_realizations, rng)
    else:
        field = _simulate_field_operator(ops_true, n_realizations, rng)

    full_xy = _sample_domain_points(mesh, n_obs + n_pred, rng)
    obs_xy, pred_xy = full_xy[:n_obs], full_xy[n_obs:]

    A_obs = create_observation_matrix(mesh, obs_xy)
    A_pred = create_observation_matrix(mesh, pred_xy)

    sigmae = float(P.sigmae(p_true))
    Y_obs = spdmm(A_obs, field) + jnp.asarray(
        rng.standard_normal((n_obs, n_realizations)) * sigmae
    )
    Y_pred = spdmm(A_pred, field)

    return TrainTestData(Y_obs=Y_obs, A_obs=A_obs, Y_pred=Y_pred, A_pred=A_pred)


def _sample_domain_points(
    mesh: Mesh,
    n: int,
    rng: np.random.Generator,
    *,
    margin: float = 0.3,
) -> np.ndarray:
    domain = mesh.loc_domain
    if domain is None:
        xmin, xmax = mesh.bbox.xmin, mesh.bbox.xmax
        ymin, ymax = mesh.bbox.ymin, mesh.bbox.ymax
    else:
        domain = np.asarray(domain)
        xmin, xmax = float(domain[:, 0].min()), float(domain[:, 0].max())
        ymin, ymax = float(domain[:, 1].min()), float(domain[:, 1].max())

    mx = min(float(margin), 0.25 * (xmax - xmin))
    my = min(float(margin), 0.25 * (ymax - ymin))
    return rng.uniform((xmin + mx, ymin + my), (xmax - mx, ymax - my), size=(n, 2))
