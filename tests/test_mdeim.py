"""Unit tests for SparseMatrixDEIM (SMDEIM)."""

import numpy as np
import pytest
import scipy.sparse as sps
import sympy as sp

from symdeim import SparseMatrixDEIM, symbolic_sparse_jacobian


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_sparse_matrix_deim_jacobian_recovery(backend: str) -> None:
    if backend == "numba":
        pytest.importorskip("numba")

    n = 40
    h = 1.0 / (n + 1)
    x_grid = np.linspace(h, 1.0 - h, n)
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")

    expr = []
    for i in range(n):
        u_l = u_syms[i - 1] if i > 0 else 0
        u_r = u_syms[i + 1] if i < n - 1 else 0
        expr.append((2 * u_syms[i] - u_l - u_r) / (h**2) + mu_sym * u_syms[i] ** 3)

    nz_rows, nz_cols, nz_exprs, shape = symbolic_sparse_jacobian(expr, u_syms)
    nnz = len(nz_exprs)

    # Exact nonzero evaluator for snapshot generation
    def exact_nz(u_val: np.ndarray, mu_val: float) -> np.ndarray:
        j = np.zeros((n, n))
        for i in range(n):
            j[i, i] = 2.0 / (h**2) + 3.0 * mu_val * (u_val[i] ** 2)
            if i > 0:
                j[i, i - 1] = -1.0 / (h**2)
            if i < n - 1:
                j[i, i + 1] = -1.0 / (h**2)
        return j[nz_rows, nz_cols]

    snaps = np.column_stack(
        [exact_nz(np.sin(np.pi * x_grid) * (1.0 + 0.1 * m), float(m)) for m in np.linspace(0.5, 4.0, 10)]
    )
    u_pod, _, _ = np.linalg.svd(snaps, full_matrices=False)
    ell = 4

    smdeim = SparseMatrixDEIM(u_pod[:, :ell], nz_rows, nz_cols, shape, method="qdeim")
    eval_entries = smdeim.compile(nz_exprs, state_vars=u_syms, parameters=[mu_sym], backend=backend)

    u_test = np.sin(np.pi * x_grid) * 1.25
    mu_test = 2.5
    entries_full = eval_entries(u_test, mu_test)
    assert entries_full.shape == (ell,)

    if smdeim.source_dofs is not None and len(smdeim.source_dofs) > 0:
        entries_stencil = eval_entries(u_test[smdeim.source_dofs], mu_test)
        assert np.allclose(entries_full, entries_stencil, atol=1e-14)

    j_sparse = smdeim.reconstruct(entries_full, as_sparse=True)
    assert sps.issparse(j_sparse)
    assert j_sparse.shape == (n, n)

    j_dense = smdeim.reconstruct(entries_full, as_sparse=False)
    assert np.allclose(j_sparse.toarray(), j_dense, atol=1e-14)

    # Exact match at the ell selected matrix entries
    nz_exact = exact_nz(u_test, mu_test)
    assert np.allclose(
        j_dense[smdeim.selected_rows, smdeim.selected_cols],
        nz_exact[smdeim.indices],
        atol=1e-12,
    )
    # Global relative error should be very small for smooth parametric family
    assert np.linalg.norm(j_dense[nz_rows, nz_cols] - nz_exact) / np.linalg.norm(nz_exact) < 1e-3
