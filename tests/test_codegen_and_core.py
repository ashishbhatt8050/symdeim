"""Unit tests for CSE codegen and the SymDEIM offline-online API."""

import numpy as np
import pytest
import sympy as sp

from symdeim import SymDEIM, apply_cse


def _build_1d_basis(n: int = 300, ell: int = 10) -> tuple[np.ndarray, np.ndarray]:
    x_grid = np.linspace(-1.0, 1.0, n)
    mus = np.linspace(1.0, np.pi, 51)
    snapshots = np.column_stack(
        [(1.0 - x_grid) * np.cos(3.0 * np.pi * m * (x_grid + 1.0)) * np.exp(-(1.0 + x_grid) * m) for m in mus]
    )
    u, _, _ = np.linalg.svd(snapshots, full_matrices=False)
    return x_grid, u[:, :ell]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_symdeim_listing1_workflow_and_backends(backend: str) -> None:
    if backend == "numba":
        pytest.importorskip("numba")

    x_grid, u_basis = _build_1d_basis()
    x, mu = sp.symbols("x mu")
    f_expr = (1 - x) * sp.cos(3 * sp.pi * mu * (x + 1)) * sp.exp(-(1 + x) * mu)

    deim = SymDEIM(basis=u_basis, method="qdeim", coords=x_grid)
    eval_f, eval_jac, eval_hess = deim.compile(
        expr=f_expr,
        spatial_coords=[x],
        parameters=[mu],
        compute_jacobian=True,
        compute_hessian=True,
        backend=backend,
    )

    mu_test = 2.15
    x_sel = x_grid[deim.indices]
    f_sel_ref = (1.0 - x_sel) * np.cos(3.0 * np.pi * mu_test * (x_sel + 1.0)) * np.exp(-(1.0 + x_sel) * mu_test)
    f_full_ref = (1.0 - x_grid) * np.cos(3.0 * np.pi * mu_test * (x_grid + 1.0)) * np.exp(-(1.0 + x_grid) * mu_test)

    f_sel = eval_f(mu_test)
    assert f_sel.shape == (deim.ell,)
    assert np.allclose(f_sel, f_sel_ref, atol=1e-13)

    f_approx = deim.reconstruct(f_sel)
    assert f_approx.shape == (len(x_grid),)
    assert np.allclose(f_approx, deim.reconstruct(f_sel_ref), atol=1e-13)
    assert np.linalg.norm(f_approx - f_full_ref) / np.linalg.norm(f_full_ref) < 5e-2

    # Analytic derivatives wrt mu at selected points
    df_ref = sp.lambdify([x, mu], sp.diff(f_expr, mu), "numpy")(x_sel, mu_test)
    d2f_ref = sp.lambdify([x, mu], sp.diff(f_expr, mu, 2), "numpy")(x_sel, mu_test)

    jac = eval_jac(mu_test)
    hess = eval_hess(mu_test)
    assert jac.shape == (deim.ell, 1)
    assert hess.shape == (deim.ell, 1, 1)
    assert np.allclose(jac[:, 0], df_ref, atol=1e-13)
    assert np.allclose(hess[:, 0, 0], d2f_ref, atol=1e-12)


def test_symdeim_unbound_spatial_coords() -> None:
    x_grid, u_basis = _build_1d_basis(n=120, ell=6)
    x, mu = sp.symbols("x mu")
    f_expr = (1 - x) * sp.cos(3 * sp.pi * mu * (x + 1)) * sp.exp(-(1 + x) * mu)

    deim = SymDEIM(basis=u_basis, method="greedy")
    eval_f, eval_jac = deim.compile(
        expr=f_expr,
        spatial_coords=[x],
        parameters=[mu],
        compute_jacobian=True,
    )

    mu_test = 1.9
    x_sel = x_grid[deim.indices]
    # Accepts both full spatial array and pre-sliced array of length ell
    assert np.allclose(eval_f(mu_test, x_grid), eval_f(mu_test, x_sel), atol=1e-14)
    assert np.allclose(eval_jac(mu_test, x_grid), eval_jac(mu_test, x_sel), atol=1e-14)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_symdeim_wrt_spatial_coords(backend: str) -> None:
    if backend == "numba":
        pytest.importorskip("numba")

    x_1d = np.linspace(0.1, 0.9, 15)
    y_1d = np.linspace(0.1, 0.9, 15)
    xx, yy = np.meshgrid(x_1d, y_1d)
    coords = np.column_stack([xx.ravel(), yy.ravel()])

    mu_pairs = np.array([[-0.5, -0.5], [-0.2, -0.8], [-0.8, -0.2], [-0.4, -0.6], [-0.6, -0.4]])
    snaps = np.column_stack(
        [
            1.0 / np.sqrt((coords[:, 0] - m1) ** 2 + (coords[:, 1] - m2) ** 2 + 0.1**2)
            for m1, m2 in mu_pairs
        ]
    )
    u_full, _, _ = np.linalg.svd(snaps, full_matrices=False)

    x, y, mu1, mu2 = sp.symbols("x y mu1 mu2")
    f_expr = 1 / sp.sqrt((x - mu1) ** 2 + (y - mu2) ** 2 + sp.Float(0.1) ** 2)

    deim = SymDEIM(basis=u_full[:, :4], method="qdeim", coords=coords)
    eval_f, eval_jac, eval_hess = deim.compile(
        expr=f_expr,
        spatial_coords=[x, y],
        parameters=[mu1, mu2],
        wrt=[x, y],
        compute_jacobian=True,
        compute_hessian=True,
        backend=backend,
    )

    m1_t, m2_t = -0.35, -0.65
    coords_sel = coords[deim.indices]
    dx = coords_sel[:, 0] - m1_t
    dy = coords_sel[:, 1] - m2_t
    r2 = dx**2 + dy**2 + 0.1**2
    jac_ref = np.column_stack([-dx / (r2**1.5), -dy / (r2**1.5)])

    jac = eval_jac(m1_t, m2_t)
    assert jac.shape == (deim.ell, 2)
    assert np.allclose(jac, jac_ref, atol=1e-13)
    assert np.allclose(eval_f(m1_t, m2_t), 1.0 / np.sqrt(r2), atol=1e-14)

    # Second spatial derivatives wrt (x, y)
    d2f_dx2 = (3.0 * dx**2 - r2) / (r2**2.5)
    d2f_dy2 = (3.0 * dy**2 - r2) / (r2**2.5)
    d2f_dxdy = 3.0 * dx * dy / (r2**2.5)
    hess_ref = np.empty((deim.ell, 2, 2))
    hess_ref[:, 0, 0] = d2f_dx2
    hess_ref[:, 1, 1] = d2f_dy2
    hess_ref[:, 0, 1] = d2f_dxdy
    hess_ref[:, 1, 0] = d2f_dxdy

    hess = eval_hess(m1_t, m2_t)
    assert hess.shape == (deim.ell, 2, 2)
    assert np.allclose(hess, hess_ref, atol=1e-12)

    # Mixed wrt=[x, mu1]
    _, eval_mixed = deim.compile(
        expr=f_expr,
        spatial_coords=[x, y],
        parameters=[mu1, mu2],
        wrt=[x, mu1],
        compute_jacobian=True,
        backend=backend,
    )
    mixed_jac = eval_mixed(m1_t, m2_t)
    assert np.allclose(mixed_jac[:, 0], jac_ref[:, 0], atol=1e-13)
    assert np.allclose(mixed_jac[:, 1], -jac_ref[:, 0], atol=1e-13)


def test_symdeim_unbound_spatial_coords_wrt() -> None:
    x_grid, u_basis = _build_1d_basis(n=120, ell=6)
    x, mu = sp.symbols("x mu")
    f_expr = (1 - x) * sp.cos(3 * sp.pi * mu * (x + 1)) * sp.exp(-(1 + x) * mu)

    deim = SymDEIM(basis=u_basis, method="qdeim")
    eval_f, eval_jac, eval_hess = deim.compile(
        expr=f_expr,
        spatial_coords=[x],
        parameters=[mu],
        wrt=[x],
        compute_jacobian=True,
        compute_hessian=True,
    )

    mu_test = 1.9
    x_sel = x_grid[deim.indices]
    df_dx_ref = sp.lambdify([x, mu], sp.diff(f_expr, x), "numpy")(x_sel, mu_test)
    d2f_dx2_ref = sp.lambdify([x, mu], sp.diff(f_expr, x, 2), "numpy")(x_sel, mu_test)

    jac_full = eval_jac(mu_test, x_grid)
    jac_sel = eval_jac(mu_test, x_sel)
    assert jac_full.shape == (deim.ell, 1)
    assert np.allclose(jac_full[:, 0], df_dx_ref, atol=1e-12)
    assert np.allclose(jac_sel, jac_full, atol=1e-14)

    hess_full = eval_hess(mu_test, x_grid)
    assert hess_full.shape == (deim.ell, 1, 1)
    assert np.allclose(hess_full[:, 0, 0], d2f_dx2_ref, atol=1e-11)

    # Also verify pure spatial template without parameters
    coords_2d = np.column_stack([x_grid, x_grid**2])
    y = sp.Symbol("y")
    deim_noparam = SymDEIM(basis=u_basis[:, :3], method="qdeim", coords=coords_2d)
    eval_np, eval_np_jac = deim_noparam.compile(
        expr=x**2 + 3 * y,
        spatial_coords=[x, y],
        wrt=[x, y],
        compute_jacobian=True,
    )
    sel_2d = coords_2d[deim_noparam.indices]
    assert np.allclose(eval_np(), sel_2d[:, 0] ** 2 + 3.0 * sel_2d[:, 1], atol=1e-14)
    assert np.allclose(eval_np_jac(), np.column_stack([2.0 * sel_2d[:, 0], np.full(3, 3.0)]), atol=1e-14)


def test_symdeim_state_dependent_stencil_and_compact_jacobian() -> None:
    n, ell = 30, 5
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr = [
        mu_sym * u_syms[i] ** 3 + 0.5 * (u_syms[(i + 1) % n] - u_syms[(i - 1) % n])
        for i in range(n)
    ]

    rng = np.random.default_rng(123)
    basis, _ = np.linalg.qr(rng.normal(size=(n, ell)))
    deim = SymDEIM(basis=basis, method="qdeim")

    eval_f, eval_jac_full = deim.compile(
        expr=expr,
        state_vars=u_syms,
        parameters=[mu_sym],
        compute_jacobian=True,
        compact_jacobian=False,
    )
    _, eval_jac_compact = deim.compile(
        expr=expr,
        state_vars=u_syms,
        parameters=[mu_sym],
        compute_jacobian=True,
        compact_jacobian=True,
    )

    assert deim.source_dofs is not None
    assert len(deim.source_dofs) <= 3 * ell

    u_test = rng.normal(size=n)
    mu_test = 1.4
    u_stencil = u_test[deim.source_dofs]

    # Accepting both full state and compact stencil state
    assert np.allclose(eval_f(u_test, mu_test), eval_f(u_stencil, mu_test), atol=1e-14)

    j_full = eval_jac_full(u_test, mu_test)
    j_compact = eval_jac_compact(u_stencil, mu_test)
    assert j_full.shape == (ell, n)
    assert j_compact.shape == (ell, len(deim.source_dofs))
    assert np.allclose(j_full[:, deim.source_dofs], j_compact, atol=1e-14)

    # Verify Jacobian against central finite differences
    eps = 1e-7
    j_fd = np.zeros((ell, n))
    for k in range(n):
        du = np.zeros(n)
        du[k] = eps
        j_fd[:, k] = (eval_f(u_test + du, mu_test) - eval_f(u_test - du, mu_test)) / (2 * eps)
    assert np.allclose(j_full, j_fd, atol=1e-8)


def test_cse_and_error_handling() -> None:
    x = sp.Symbol("x")
    repls, reduced = apply_cse([sp.sin(x) ** 2 + sp.sin(x), sp.cos(sp.sin(x))])
    assert len(repls) >= 1
    assert len(reduced) == 2

    deim = SymDEIM(basis=np.eye(4, 2))
    with pytest.raises(ValueError):
        deim.compile(expr=[x, x, x, x], backend="invalid_backend")
