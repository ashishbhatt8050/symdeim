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


def test_smdeim_from_snapshots_fixed_s_and_energy_tol() -> None:
    """Verify from_snapshots across input formats, fixed mode count s, and energy tol."""
    n = 20
    rng = np.random.default_rng(7)
    nz_rows = np.concatenate([np.arange(n), np.arange(1, n), np.arange(n - 1)])
    nz_cols = np.concatenate([np.arange(n), np.arange(n - 1), np.arange(1, n)])
    nnz = len(nz_rows)

    dense_snaps = []
    sparse_snaps = []
    for k in range(1, 9):
        mat = np.zeros((n, n))
        mat[nz_rows, nz_cols] = np.sin(0.2 * k * np.arange(nnz)) + 1.0 + 0.1 * k
        dense_snaps.append(mat)
        sparse_snaps.append(sps.coo_matrix(mat) if k % 2 == 0 else sps.csr_matrix(mat))
    nz_mat = np.column_stack([m[nz_rows, nz_cols] for m in dense_snaps])

    sm_nz = SparseMatrixDEIM.from_snapshots(nz_mat, nz_rows, nz_cols, (n, n), s=4)
    sm_dense = SparseMatrixDEIM.from_snapshots(dense_snaps, nz_rows, nz_cols, (n, n), s=4)
    sm_sparse = SparseMatrixDEIM.from_snapshots(sparse_snaps, nz_rows, nz_cols, (n, n), s=4)

    assert sm_nz.ell == 4 and sm_nz.s == 4
    assert sm_nz.singular_values is not None
    assert np.array_equal(sm_nz.indices, sm_dense.indices)
    assert np.array_equal(sm_nz.indices, sm_sparse.indices)
    assert np.allclose(sm_nz.projector, sm_dense.projector, atol=1e-14)
    assert np.allclose(sm_nz.projector, sm_sparse.projector, atol=1e-14)

    # Synthetic controlled singular spectrum for exact POD energy truncation verification
    q_cols, _ = np.linalg.qr(rng.normal(size=(nnz, 4)))
    svals = np.array([10.0, 1.0, 1e-4, 0.0])
    v_cols = np.eye(4)
    synth = (q_cols * svals) @ v_cols.T  # singular values are exactly [10, 1, 1e-4, 0]

    # Discarded energy after mode 1 is (1 + 1e-8) / (101 + 1e-8) ~= 0.00990099
    assert SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), tol=1e-2).s == 1
    assert SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), tol=1e-3).s == 2
    # Near machine precision tol still avoids 1 - tol cancellation and drops exact zero mode
    assert SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), tol=1e-16).s == 3
    assert SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), tol=0.0).s == 3

    with pytest.raises(ValueError):
        SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), s=2, tol=1e-3)
    with pytest.raises(ValueError):
        SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), s=0)
    with pytest.raises(ValueError):
        SparseMatrixDEIM.from_snapshots(synth, nz_rows, nz_cols, (n, n), tol=1.0)


def test_smdeim_project_basis_and_reconstruct_reduced() -> None:
    """Verify offline Galerkin/Petrov-Galerkin pre-projection matches dense lifting to ~1e-15."""
    m, n = 25, 18
    rng = np.random.default_rng(19)
    nz_rows = np.array([i % m for i in range(40)])
    nz_cols = np.array([(i * 3) % n for i in range(40)])
    # Deduplicate structural coordinates
    pairs = sorted({(int(r), int(c)) for r, c in zip(nz_rows, nz_cols)})
    nz_rows = np.array([p[0] for p in pairs], dtype=np.intp)
    nz_cols = np.array([p[1] for p in pairs], dtype=np.intp)
    nnz = len(nz_rows)

    snaps = [
        sps.csr_matrix(
            (np.cos(0.3 * k * np.arange(nnz)) + 0.5 * k, (nz_rows, nz_cols)),
            shape=(m, n),
        )
        for k in range(1, 10)
    ]
    smdeim = SparseMatrixDEIM.from_snapshots(snaps, nz_rows, nz_cols, (m, n), s=5)

    v_l, _ = np.linalg.qr(rng.normal(size=(m, 4)))
    v_r, _ = np.linalg.qr(rng.normal(size=(n, 6)))
    proj_pg = smdeim.project_basis(v_l, v_r)
    assert proj_pg.shape == (5, 4, 6)

    vals = rng.normal(size=5)
    j_red_fast = smdeim.reconstruct_reduced(vals, proj_pg)
    j_red_ref = v_l.T @ smdeim.reconstruct(vals, as_sparse=True).toarray() @ v_r
    assert np.allclose(j_red_fast, j_red_ref, atol=1e-14, rtol=1e-14)
    assert np.linalg.norm(j_red_fast - j_red_ref) / np.linalg.norm(j_red_ref) < 1e-14

    # Square Galerkin case (right_basis=None)
    nz_sq = np.arange(n, dtype=np.intp)
    snaps_sq = np.column_stack([np.sin(0.2 * k * (nz_sq + 1)) + k for k in range(1, 8)])
    sm_sq = SparseMatrixDEIM.from_snapshots(snaps_sq, nz_sq, nz_sq, (n, n), s=4)
    v_sq, _ = np.linalg.qr(rng.normal(size=(n, 5)))
    proj_sq = sm_sq.project_basis(v_sq)
    assert proj_sq.shape == (4, 5, 5)
    vals_sq = rng.normal(size=4)
    assert np.allclose(
        sm_sq.reconstruct_reduced(vals_sq, proj_sq),
        v_sq.T @ sm_sq.reconstruct(vals_sq, as_sparse=False) @ v_sq,
        atol=1e-14,
        rtol=1e-14,
    )

    with pytest.raises(ValueError):
        smdeim.project_basis(v_l)  # non-square requires right_basis
    with pytest.raises(ValueError):
        sm_sq.reconstruct_reduced(np.ones(3), proj_sq)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_smdeim_compile_from_residual_and_selected_only(backend: str) -> None:
    if backend == "numba":
        pytest.importorskip("numba")

    n = 30
    h = 1.0 / (n + 1)
    x_grid = np.linspace(h, 1.0 - h, n)
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr = [
        (2 * u_syms[i] - (u_syms[i - 1] if i > 0 else 0) - (u_syms[i + 1] if i < n - 1 else 0)) / (h**2)
        + u_syms[i] * ((u_syms[i + 1] if i < n - 1 else 0) - (u_syms[i - 1] if i > 0 else 0)) / (2 * h)
        + mu_sym * u_syms[i] ** 3
        for i in range(n)
    ]
    nz_rows, nz_cols, nz_exprs, shape = symbolic_sparse_jacobian(expr, u_syms)
    # Build numeric sparse snapshots analytically
    snaps = []
    for mv in np.linspace(0.5, 4.0, 8):
        uv = np.sin(np.pi * x_grid) * (1.0 + 0.1 * float(mv))
        j = np.zeros((n, n))
        for i in range(n):
            ul = uv[i - 1] if i > 0 else 0.0
            ur = uv[i + 1] if i < n - 1 else 0.0
            j[i, i] = 2.0 / (h**2) + (ur - ul) / (2 * h) + 3.0 * float(mv) * uv[i] ** 2
            if i > 0:
                j[i, i - 1] = -1.0 / (h**2) - uv[i] / (2 * h)
            if i < n - 1:
                j[i, i + 1] = -1.0 / (h**2) + uv[i] / (2 * h)
        snaps.append(j[nz_rows, nz_cols])

    smdeim = SparseMatrixDEIM.from_snapshots(np.column_stack(snaps), nz_rows, nz_cols, shape, s=6)
    eval_full_api = smdeim.compile(nz_exprs, state_vars=u_syms, parameters=[mu_sym], backend=backend)
    st_full = smdeim.source_dofs.copy()

    eval_res_api = smdeim.compile_from_residual(
        expr, state_vars=u_syms, parameters=[mu_sym], backend=backend
    )
    st_res = smdeim.source_dofs.copy()
    assert np.array_equal(st_full, st_res)

    sel_exprs = [nz_exprs[int(i)] for i in smdeim.indices]
    eval_sel_api = smdeim.compile(
        sel_exprs, state_vars=u_syms, parameters=[mu_sym], backend=backend, selected_only=True
    )

    u_test = np.sin(np.pi * x_grid) * 1.1
    v_ref = eval_full_api(u_test, 2.3)
    assert np.allclose(eval_res_api(u_test, 2.3), v_ref, atol=1e-14)
    assert np.allclose(eval_res_api(u_test[st_res], 2.3), v_ref, atol=1e-14)
    assert np.allclose(eval_sel_api(u_test, 2.3), v_ref, atol=1e-14)

    with pytest.raises(ValueError):
        smdeim.compile(sel_exprs[:-1], selected_only=True)
