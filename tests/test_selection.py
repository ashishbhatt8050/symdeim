"""Unit tests for Greedy DEIM and QDEIM index selection."""

import numpy as np
import pytest

from symdeim.selection import (
    greedy_deim,
    interpolation_matrix,
    qdeim,
    select_indices,
    selection_matrix,
)


def _sample_basis(n: int = 200, ell: int = 8) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, n)
    mus = np.linspace(1.0, np.pi, 25)
    snapshots = np.column_stack(
        [(1.0 - x) * np.cos(3.0 * np.pi * m * (x + 1.0)) * np.exp(-(1.0 + x) * m) for m in mus]
    )
    u, _, _ = np.linalg.svd(snapshots, full_matrices=False)
    return u[:, :ell]


@pytest.mark.parametrize("method", ["greedy", "qdeim"])
def test_selection_distinct_and_exact_interpolation(method: str) -> None:
    u = _sample_basis(n=200, ell=8)
    indices, e_mat = select_indices(u, method=method, return_matrix=True)

    assert indices.shape == (8,)
    assert len(np.unique(indices)) == 8
    assert np.all((0 <= indices) & (indices < 200))
    assert e_mat.shape == (200, 8)
    assert np.allclose(e_mat.T @ u, u[indices, :])

    m_deim = interpolation_matrix(u, indices)
    # Oblique projector property: E^T M_DEIM = I_ell and M_DEIM E^T U = U
    assert np.allclose(m_deim[indices, :], np.eye(8), atol=1e-12)
    assert np.allclose(m_deim @ u[indices, :], u, atol=1e-12)


def test_greedy_matches_first_peak() -> None:
    u = _sample_basis(n=100, ell=5)
    idx_g = greedy_deim(u)
    assert idx_g[0] == int(np.argmax(np.abs(u[:, 0])))


def test_qdeim_conditioning_and_exact_subspace_recovery() -> None:
    u = _sample_basis(n=150, ell=10)
    idx_q = qdeim(u)
    m_deim = interpolation_matrix(u, idx_q)

    rng = np.random.default_rng(7)
    coeffs = rng.normal(size=10)
    vec = u @ coeffs
    recovered = m_deim @ vec[idx_q]
    assert np.allclose(recovered, vec, atol=1e-12)


def test_selection_validation_errors() -> None:
    with pytest.raises(ValueError):
        qdeim(np.ones(10))
    with pytest.raises(ValueError):
        greedy_deim(np.ones((4, 5)))
    with pytest.raises(ValueError):
        select_indices(np.eye(5), method="unknown")
    with pytest.raises(ValueError):
        selection_matrix(5, [0, 5])
