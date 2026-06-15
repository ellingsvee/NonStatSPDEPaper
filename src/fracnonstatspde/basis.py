from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array

from fracnonstatspde.mesh import Bbox, Mesh


@dataclass(eq=False)
class Basis:
    bbox: Bbox
    n_freqs: int
    n_bases: int
    K: np.ndarray
    L: np.ndarray
    norm_const: np.ndarray
    scaling_factor: float
    B_mat: jnp.ndarray
    Q_diag: jnp.ndarray


def _freq_grid(n_freqs: int, area: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.arange(n_freqs + 1)
    K, L = np.meshgrid(arr, arr)
    K = K.flatten()
    L = L.flatten()
    keep = ~((K == 0) & (L == 0))
    K = K[keep]
    L = L[keep]
    norm = np.where(
        (K == 0) | (L == 0),
        (area / 2) ** 0.5,
        (area / 4) ** 0.5,
    )
    return K.astype(np.int64), L.astype(np.int64), norm.astype(np.float64)


def evaluate_basis(
    bbox: Bbox,
    locs: np.ndarray,
    K: np.ndarray,
    L: np.ndarray,
    norm_const: np.ndarray,
    dtype: np.dtype | type = np.float64,
) -> jnp.ndarray:
    n_loc = locs.shape[0]
    n_bases = K.shape[0]
    B = np.zeros((n_loc, 1 + n_bases), dtype=dtype)
    B[:, 0] = 1.0

    if n_bases == 0:
        return jnp.asarray(B)

    locs = np.asarray(locs, dtype=dtype)
    x = (locs[:, 0] - bbox.xmin) / bbox.width
    y = (locs[:, 1] - bbox.ymin) / bbox.height
    cos_k = np.cos(np.pi * K.astype(dtype)[None, :] * x[:, None])
    cos_l = np.cos(np.pi * L.astype(dtype)[None, :] * y[:, None])
    B[:, 1:] = cos_k * cos_l / norm_const.astype(dtype)[None, :]
    return jnp.asarray(B)


def _q_diag(K: np.ndarray, L: np.ndarray, bbox: Bbox, dtype) -> np.ndarray:
    if K.size == 0:
        return np.zeros(0, dtype=dtype)
    kx = (np.pi * K.astype(dtype) / bbox.width) ** 2
    ly = (np.pi * L.astype(dtype) / bbox.height) ** 2
    return (kx + ly) ** 2


def make_basis(
    mesh: Mesh,
    n_freqs: int,
    dtype=np.float64,
    bbox: Bbox | None = None,
) -> Basis:
    """Build the Fourier basis on the rectangle ``bbox``."""
    basis_bbox = bbox if bbox is not None else mesh.bbox
    K, L, norm_const = _freq_grid(n_freqs, basis_bbox.area)
    n_bases = int(K.shape[0])
    locs = np.asarray(mesh.vertices, dtype=dtype)
    B_mat = evaluate_basis(basis_bbox, locs, K, L, norm_const, dtype=dtype)
    Q_diag = _q_diag(K, L, basis_bbox, dtype)
    return Basis(
        bbox=basis_bbox,
        n_freqs=n_freqs,
        n_bases=n_bases,
        K=K,
        L=L,
        norm_const=norm_const.astype(dtype),
        scaling_factor=float(np.sqrt(basis_bbox.area / 4)),
        B_mat=B_mat,
        Q_diag=jnp.asarray(Q_diag),
    )


def basis_vals(basis: Basis, theta: Array) -> Array:
    if basis.n_bases == 0:
        return basis.B_mat @ theta
    stat = basis.B_mat[:, 0] * theta[0]
    non_stat = basis.scaling_factor * (basis.B_mat[:, 1:] @ theta[1:])
    return stat + non_stat


def basis_vals_at(basis: Basis, locs, theta: Array) -> Array:
    B = evaluate_basis(
        basis.bbox,
        np.asarray(locs),
        basis.K,
        basis.L,
        basis.norm_const,
        dtype=np.asarray(basis.B_mat).dtype,
    )
    if basis.n_bases == 0:
        return B @ theta
    return B[:, 0] * theta[0] + basis.scaling_factor * (B[:, 1:] @ theta[1:])
