"""Unit tests for symbolic restriction, stencil discovery, and automated differentiation."""

import numpy as np
import sympy as sp

from symdeim.diff import (
    symbolic_hessian,
    symbolic_jacobian,
    symbolic_sparse_jacobian,
    symbolic_sparse_jacobian_entries,
)
from symdeim.symbolic import discover_stencil, restrict_expression


def test_restrict_vector_and_scalar_expressions() -> None:
    x, mu = sp.symbols("x mu")
    coords = np.linspace(0.0, 1.0, 11)
    indices = np.array([1, 5, 9])

    scalar_expr = sp.sin(mu * x) + x**2
    r_scalar = restrict_expression(scalar_expr, indices, spatial_coords=[x], coords=coords)
    assert r_scalar.shape == (3, 1)

    vec_expr = [sp.sin(mu * float(c)) + float(c) ** 2 for c in coords]
    r_vec = restrict_expression(vec_expr, indices)
    assert r_vec.shape == (3, 1)

    for row, idx in enumerate(indices):
        val_s = float(r_scalar[row, 0].subs(mu, 1.7).evalf())
        val_v = float(r_vec[row, 0].subs(mu, 1.7).evalf())
        expected = np.sin(1.7 * coords[idx]) + coords[idx] ** 2
        assert np.isclose(val_s, expected, atol=1e-14)
        assert np.isclose(val_v, expected, atol=1e-14)


def test_stencil_discovery_symbols_and_indexed_base() -> None:
    n = 12
    u_syms = sp.symbols(f"u_:{n}")
    expr_syms = [
        2 * u_syms[i] - (u_syms[i - 1] if i > 0 else 0) - (u_syms[i + 1] if i < n - 1 else 0)
        + u_syms[i] ** 3
        for i in range(n)
    ]
    restricted = restrict_expression(expr_syms, [3, 8])
    source_dofs, active_vars = discover_stencil(restricted, u_syms)
    assert np.array_equal(source_dofs, np.array([2, 3, 4, 7, 8, 9]))
    assert active_vars == tuple(u_syms[j] for j in [2, 3, 4, 7, 8, 9])

    # IndexedBase variant
    u_base = sp.IndexedBase("u")
    expr_idx = [u_base[i] ** 2 + (u_base[i - 1] if i > 0 else 0) for i in range(n)]
    r_idx = restrict_expression(expr_idx, [0, 5])
    dofs_idx, vars_idx = discover_stencil(r_idx, u_base)
    assert np.array_equal(dofs_idx, np.array([0, 4, 5]))
    assert vars_idx == (u_base[0], u_base[4], u_base[5])


def test_symbolic_jacobian_sparse_jacobian_and_hessian() -> None:
    x0, x1, mu = sp.symbols("x0 x1 mu")
    g = sp.Matrix([sp.sin(x0 * mu) + x1**2, sp.exp(x0 - x1) * mu])

    jac = symbolic_jacobian(g, [x0, x1])
    assert jac.shape == (2, 2)
    subs = {x0: 0.4, x1: -0.3, mu: 1.2}
    j_num = np.array(jac.subs(subs).tolist(), dtype=float)
    j_ref = np.array(
        [
            [1.2 * np.cos(0.4 * 1.2), 2 * (-0.3)],
            [1.2 * np.exp(0.4 - (-0.3)), -1.2 * np.exp(0.4 - (-0.3))],
        ]
    )
    assert np.allclose(j_num, j_ref, atol=1e-14)

    # Sparse symbolic Jacobian
    rows, cols, derivs, shape = symbolic_sparse_jacobian(g, [x0, x1])
    assert shape == (2, 2)
    j_sparse = np.zeros(shape)
    for r, c, d_expr in zip(rows, cols, derivs):
        j_sparse[r, c] = float(d_expr.subs(subs).evalf())
    assert np.allclose(j_sparse, j_ref, atol=1e-14)

    # Vector Hessian (2 components, each 2x2)
    hess_vec = symbolic_hessian(g, [x0, x1])
    assert isinstance(hess_vec, list) and len(hess_vec) == 2
    h0 = np.array(hess_vec[0].subs(subs).tolist(), dtype=float)
    h0_ref = np.array([[-(1.2**2) * np.sin(0.4 * 1.2), 0.0], [0.0, 2.0]])
    assert np.allclose(h0, h0_ref, atol=1e-14)

    # Scalar potential Hessian
    phi = x0**3 * x1 + sp.cos(x1)
    hess_scalar = symbolic_hessian(phi, [x0, x1])
    assert isinstance(hess_scalar, sp.Matrix)
    hs_num = np.array(hess_scalar.subs({x0: 0.4, x1: -0.3}).tolist(), dtype=float)
    hs_ref = np.array(
        [
            [6 * 0.4 * (-0.3), 3 * 0.4**2],
            [3 * 0.4**2, -np.cos(-0.3)],
        ]
    )
    assert np.allclose(hs_num, hs_ref, atol=1e-14)


def test_symbolic_sparse_jacobian_entries_targeted_and_validation() -> None:
    n = 9
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr = [
        4 * u_syms[i]
        - (u_syms[i - 1] if i > 0 else 0)
        - (u_syms[i + 1] if i < n - 1 else 0)
        + mu_sym * u_syms[i] ** 3
        for i in range(n)
    ]
    rows_full, cols_full, derivs_full, _ = symbolic_sparse_jacobian(expr, u_syms)
    full_map = {(int(r), int(c)): d for r, c, d in zip(rows_full, cols_full, derivs_full)}

    # Request only 3 targeted entries including a zero entry (0, 5)
    sel_rows = np.array([0, 4, 4, 0])
    sel_cols = np.array([0, 3, 4, 5])
    sel_exprs = symbolic_sparse_jacobian_entries(expr, u_syms, sel_rows, sel_cols)
    assert len(sel_exprs) == 4
    subs = {sym: 0.2 * (k + 1) for k, sym in enumerate(u_syms)}
    subs[mu_sym] = 1.7
    for r, c, d_expr in zip(sel_rows, sel_cols, sel_exprs):
        ref = full_map.get((int(r), int(c)), sp.Integer(0))
        assert np.isclose(float(d_expr.subs(subs)), float(ref.subs(subs)), atol=1e-14)

    # IndexedBase support + validation errors
    u_base = sp.IndexedBase("u")
    expr_idx = [u_base[i] ** 2 + (u_base[i + 1] if i < n - 1 else 0) for i in range(n)]
    d_idx = symbolic_sparse_jacobian_entries(expr_idx, u_base, [2, 2], [2, 3])
    assert d_idx[0] == 2 * u_base[2] and d_idx[1] == 1

    with np.testing.assert_raises(ValueError):
        symbolic_sparse_jacobian_entries(expr, u_syms, [n], [0])
    with np.testing.assert_raises(ValueError):
        symbolic_sparse_jacobian_entries(expr, u_syms, [0], [n])
    with np.testing.assert_raises(ValueError):
        symbolic_sparse_jacobian_entries(expr, u_syms, [0, 1], [0])
