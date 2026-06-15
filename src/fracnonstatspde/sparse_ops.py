"""Domain-specific sparse helpers that are not part of sparsejax."""

from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp
import numpy as np
from jax import Array

import sparsejax as sj
from sparsejax import SparseMatrix, spspmm, spdiagmm


def diag_inverse(A: SparseMatrix) -> SparseMatrix:
    """Inverse of a diagonal sparse matrix."""
    if not np.array_equal(A.indices[0], A.indices[1]):
        raise ValueError("diag_inverse: matrix is not diagonal.")
    return SparseMatrix(data=1.0 / A.data, structure=A.structure)


def sandwich_diag(A: SparseMatrix, d: Array) -> SparseMatrix:
    """A.T @ diag(d) @ A as a single sparse-sparse multiply."""
    return spspmm(A.T, spdiagmm(d, A))


def sparse_matmul(A: SparseMatrix, B: SparseMatrix) -> SparseMatrix:
    return spspmm(A, B)


def diag_sandwich(K: SparseMatrix, d: Array) -> SparseMatrix:
    """``diag(d) @ K @ diag(d)`` via direct data scaling."""
    rows = K.indices[0]
    cols = K.indices[1]
    new_data = K.data * d[rows] * d[cols]
    return SparseMatrix(data=new_data, structure=K.structure)


def sparse_diagonal(A: SparseMatrix) -> Array:
    """Return the diagonal, summing duplicate stored entries if present."""
    row = np.asarray(A.indices[0])
    col = np.asarray(A.indices[1])
    diag_mask = row == col
    diag_rows = row[diag_mask]
    diag_pos = np.nonzero(diag_mask)[0]
    diag_data = A.data[jnp.asarray(diag_pos)]
    return (
        jnp.zeros(A.shape[0], dtype=A.data.dtype)
        .at[jnp.asarray(diag_rows)]
        .add(diag_data)
    )


def add_relative_diagonal_jitter(A: SparseMatrix, jitter: float) -> SparseMatrix:
    """Add ``jitter * diag(diag(A))`` for numerical SPD regularization."""
    if jitter == 0.0:
        return A
    return A + sj.diag(jnp.asarray(jitter, dtype=A.data.dtype) * sparse_diagonal(A))


def hcat_sparse(blocks) -> SparseMatrix:
    """Concatenate SparseMatrix blocks along the column axis."""
    nrows = blocks[0].shape[0]
    rows_list, cols_list, vals_list = [], [], []
    offset = 0
    for B in blocks:
        if B.shape[0] != nrows:
            raise ValueError("hcat_sparse: row-count mismatch.")
        rows_list.append(np.asarray(B.indices[0]))
        cols_list.append(np.asarray(B.indices[1]) + offset)
        vals_list.append(B.data)
        offset += B.shape[1]
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = jnp.concatenate(vals_list)
    indices = np.stack([rows.astype(np.int32), cols.astype(np.int32)], axis=0)
    return SparseMatrix(data=vals, indices=indices, shape=(nrows, offset))


def block_sparse(
    blocks,  # list[(r0, c0, B)]
    shape: Tuple[int, int],
) -> SparseMatrix:
    rows_list, cols_list, vals_list = [], [], []
    for r0, c0, B in blocks:
        rows_list.append(np.asarray(B.indices[0]) + r0)
        cols_list.append(np.asarray(B.indices[1]) + c0)
        vals_list.append(B.data)
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = jnp.concatenate(vals_list)
    indices = np.stack([rows.astype(np.int32), cols.astype(np.int32)], axis=0)
    return SparseMatrix(
        data=vals, indices=indices, shape=(int(shape[0]), int(shape[1]))
    )
