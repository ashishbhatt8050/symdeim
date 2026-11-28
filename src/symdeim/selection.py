"""DEIM and QDEIM interpolation index selection algorithms."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import qr


def _validate_basis(basis: np.ndarray) -> np.ndarray:
    """Validate and normalize a 2D empirical basis matrix."""
    arr = np.asarray(basis, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D basis matrix, got shape {arr.shape}.")
    n, ell = arr.shape
    if ell == 0 or ell > n:
        raise ValueError(
            f"Basis shape {arr.shape} is invalid: require 1 <= n_basis <= n_rows."
        )
    return arr


def selection_matrix(n: int, indices: Sequence[int] | np.ndarray) -> np.ndarray:
    """Construct the boolean selection matrix E of shape (n, ell)."""
    idx = np.asarray(indices, dtype=np.intp)
    if idx.ndim != 1:
        raise ValueError(f"Expected 1D index array, got shape {idx.shape}.")
    if np.any(idx < 0) or np.any(idx >= n):
        raise ValueError(f"Indices out of bounds for dimension n={n}.")
    mat = np.zeros((n, len(idx)), dtype=float)
    mat[idx, np.arange(len(idx))] = 1.0
    return mat


def interpolation_matrix(
    basis: np.ndarray, indices: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Compute the DEIM oblique projector M = U (E^T U)^{-1} of shape (n, ell)."""
    u = _validate_basis(basis)
    idx = np.asarray(indices, dtype=np.intp)
    if len(idx) != u.shape[1]:
        raise ValueError(
            f"Number of indices ({len(idx)}) must match basis width ({u.shape[1]})."
        )
    eu = u[idx, :]
    # Solve (E^T U)^T M^T = U^T rather than inverting E^T U explicitly.
    return np.linalg.solve(eu.T, u.T).T


def greedy_deim(
    basis: np.ndarray, *, return_matrix: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Select interpolation indices via Greedy DEIM (Chaturantabut & Sorensen, 2010).

    Parameters
    ----------
    basis:
        Empirical basis matrix U of shape (n, ell).
    return_matrix:
        If True, also return the (n, ell) selection matrix E.

    Returns
    -------
    indices or (indices, E)
    """
    u = _validate_basis(basis)
    n, ell = u.shape
    indices: list[int] = []

    first_idx = int(np.argmax(np.abs(u[:, 0])))
    indices.append(first_idx)

    for j in range(1, ell):
        u_j = u[:, j]
        p_sub = u[indices, :j]
        rhs = u_j[indices]
        try:
            coeffs = np.linalg.solve(p_sub, rhs)
        except np.linalg.LinAlgError:
            coeffs = np.linalg.lstsq(p_sub, rhs, rcond=None)[0]
        residual = np.abs(u_j - u[:, :j] @ coeffs)
        # Mask already chosen indices to guarantee distinct interpolation points.
        residual[indices] = -1.0
        indices.append(int(np.argmax(residual)))

    idx_arr = np.asarray(indices, dtype=np.intp)
    if return_matrix:
        return idx_arr, selection_matrix(n, idx_arr)
    return idx_arr


def qdeim(
    basis: np.ndarray, *, return_matrix: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Select interpolation indices via QDEIM (Drmač & Gugercin, 2016).

    Computes column-pivoted QR factorization of U^T and selects the first ell pivots.

    Parameters
    ----------
    basis:
        Empirical basis matrix U of shape (n, ell).
    return_matrix:
        If True, also return the (n, ell) selection matrix E.

    Returns
    -------
    indices or (indices, E)
    """
    u = _validate_basis(basis)
    n, ell = u.shape
    _, _, pivots = qr(u.T, pivoting=True, mode="economic")
    idx_arr = np.asarray(pivots[:ell], dtype=np.intp)
    if return_matrix:
        return idx_arr, selection_matrix(n, idx_arr)
    return idx_arr


def select_indices(
    basis: np.ndarray, method: str = "qdeim", *, return_matrix: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Dispatch DEIM interpolation index selection by method name."""
    normalized = method.strip().lower()
    if normalized == "qdeim":
        return qdeim(basis, return_matrix=return_matrix)
    if normalized == "greedy":
        return greedy_deim(basis, return_matrix=return_matrix)
    raise ValueError(
        f"Unknown DEIM selection method {method!r}. Expected 'qdeim' or 'greedy'."
    )
