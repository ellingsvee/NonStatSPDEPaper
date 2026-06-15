import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from fracnonstatspde.matrices import (
    assemble_C,
    assemble_H,
    compute_marginal_blocks,
    compute_spde_operators,
    load_rational_coeffs,
    make_fem_base,
)
from fracnonstatspde.mesh import Bbox, Mesh, triangulate
from fracnonstatspde.parameters import ModelConfig, make_parameters


def _reversed_triangle_mesh() -> Mesh:
    vertices = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    simplices = np.asarray([[0, 2, 1]])
    return Mesh(
        n=3,
        vertices=vertices,
        simplices=simplices,
        centroids=vertices[simplices].mean(axis=1),
        mask=np.ones(3, dtype=bool),
        bbox=Bbox(xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0),
    )


def _small_mesh() -> Mesh:
    grid = np.linspace(0.0, 1.0, 5)
    xx, yy = np.meshgrid(grid, grid)
    return triangulate(np.column_stack([xx.ravel(), yy.ravel()]))


def test_mass_matrix_positive_for_reversed_orientation():
    mesh = _reversed_triangle_mesh()
    C = assemble_C(mesh, jnp.ones(mesh.n))
    assert np.all(np.asarray(C.data) > 0.0)


def test_anisotropy_sinhc_limit_near_isotropy():
    mesh = _reversed_triangle_mesh()
    vx = jnp.asarray([1e-10, 0.0, 0.0])
    vy = jnp.asarray([0.0, 0.0, 0.0])

    H00, H01, H10, H11 = assemble_H(mesh, vx, vy, anisotropy=True)

    np.testing.assert_allclose(np.asarray(H00), np.ones(1), atol=1e-9)
    np.testing.assert_allclose(np.asarray(H01), np.zeros(1), atol=1e-9)
    np.testing.assert_allclose(np.asarray(H10), np.zeros(1), atol=1e-9)
    np.testing.assert_allclose(np.asarray(H11), np.ones(1), atol=1e-9)


def _fractional_params(mesh):
    return make_parameters(
        mesh,
        ModelConfig(m=2, anisotropy=True, fractional_smoothness=True),
        n_freqs_logkappa=1,
        n_freqs_logsigma=1,
        n_freqs_v=1,
        lognu=np.log(0.5),
        logsigmae=np.log(0.1),
        theta_logkappa=jnp.asarray([0.0, 0.1, -0.1, 0.05]),
        theta_logsigma=jnp.asarray([0.0, -0.05, 0.05, 0.02]),
        theta_vx=jnp.asarray([0.2, 0.05, -0.05, 0.03]),
        theta_vy=jnp.asarray([-0.1, 0.02, 0.04, -0.01]),
    )


def test_operator_form_precision_is_spd():
    mesh = _small_mesh()
    fem = make_fem_base(mesh)
    p = _fractional_params(mesh)

    ops = compute_spde_operators(mesh, fem, p, load_rational_coeffs(m=2))
    Qd = np.asarray(ops.Q.to_dense())

    np.testing.assert_allclose(Qd, Qd.T, atol=1e-10)
    assert np.linalg.eigvalsh(Qd).min() > 0.0


def test_marginal_blocks_are_spd():
    mesh = _small_mesh()
    fem = make_fem_base(mesh)
    p = _fractional_params(mesh)

    mb = compute_marginal_blocks(mesh, fem, p)
    assert mb.n == mesh.n
    assert len(mb.blocks) == p.config.m + 1
    for B in mb.blocks:
        Bd = np.asarray(B.to_dense())
        np.testing.assert_allclose(Bd, Bd.T, atol=1e-10)
        assert np.linalg.eigvalsh(Bd).min() > 0.0


def test_marginal_blocks_non_fractional_returns_operator_q():
    mesh = _small_mesh()
    fem = make_fem_base(mesh)
    p = make_parameters(
        mesh,
        ModelConfig(m=1, anisotropy=True, fractional_smoothness=False),
        n_freqs_logkappa=0,
        n_freqs_logsigma=0,
        n_freqs_v=0,
        lognu=np.log(1.0),
        logsigmae=np.log(0.1),
        theta_logkappa=jnp.asarray([0.0]),
        theta_logsigma=jnp.asarray([0.0]),
        theta_vx=jnp.asarray([0.1]),
        theta_vy=jnp.asarray([0.05]),
    )

    mb = compute_marginal_blocks(mesh, fem, p)
    ops = compute_spde_operators(mesh, fem, p)
    assert len(mb.blocks) == 1
    np.testing.assert_allclose(
        np.asarray(mb.blocks[0].to_dense()),
        np.asarray(ops.Q.to_dense()),
        atol=1e-12,
    )
