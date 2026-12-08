"""End-to-end tests for the optional pyMOR SymDEIMOperator adapter."""

import numpy as np
import pytest
import sympy as sp

pymor = pytest.importorskip("pymor")

from pymor.algorithms.ei import deim, qdeim  # noqa: E402
from pymor.algorithms.pod import pod  # noqa: E402
from pymor.models.basic import StationaryModel  # noqa: E402
from pymor.operators.constructions import VectorOperator  # noqa: E402
from pymor.operators.ei import EmpiricalInterpolatedOperator  # noqa: E402
from pymor.operators.numpy import NumpyMatrixOperator  # noqa: E402
from pymor.reductors.basic import StationaryRBReductor  # noqa: E402
from pymor.solvers.newton import NewtonSolver  # noqa: E402

from symdeim import SparseMatrixDEIM, SymDEIM, symbolic_sparse_jacobian  # noqa: E402
from symdeim.pymor_adapter import (  # noqa: E402
    HAS_PYMOR,
    SymDEIMHyperReducedOperator,
    SymDEIMOperator,
)


def _build_coupled_nonlinear_operator(n: int = 40):
    """Build 1D steady viscous Burgers + cubic reaction operator on (0, 1) with u(0)=u(1)=0."""
    h = 1.0 / (n + 1)
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")

    expr = []
    for i in range(n):
        u_left = u_syms[i - 1] if i > 0 else 0
        u_right = u_syms[i + 1] if i < n - 1 else 0
        diffusion = (2 * u_syms[i] - u_left - u_right) / (h**2)
        advection = u_syms[i] * (u_right - u_left) / (2 * h)
        reaction = mu_sym * u_syms[i] ** 3
        expr.append(diffusion + advection + reaction)

    op = SymDEIMOperator(
        expr=expr,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
        name="burgers_reaction",
    )
    return op, h


def test_pymor_operator_apply_restricted_and_jacobian() -> None:
    assert HAS_PYMOR
    n = 30
    op, _ = _build_coupled_nonlinear_operator(n=n)
    assert op.source.dim == n
    assert op.range.dim == n
    assert dict(op.parameters) == {"mu": 1}

    rng = np.random.default_rng(11)
    u_batch = rng.normal(scale=0.3, size=(n, 4))
    u_va = op.source.make_array(u_batch)
    mu = op.parameters.parse(2.5)

    out_va = op.apply(u_va, mu=mu)
    assert out_va in op.range
    assert len(out_va) == 4
    assert len(op.apply(op.source.zeros(0), mu=mu)) == 0

    # Test _restricted and restricted with multi-point stencil discovery
    dofs = np.array([10, 2, 22])
    r_op1, src_dofs1 = op._restricted(dofs)
    r_op2, src_dofs2 = op.restricted(dofs)
    assert np.array_equal(src_dofs1, src_dofs2)
    # 3-point stencil around {2, 10, 22} -> {1, 2, 3, 9, 10, 11, 21, 22, 23}
    assert np.array_equal(src_dofs1, np.array([1, 2, 3, 9, 10, 11, 21, 22, 23]))

    u_dofs_va = r_op1.source.make_array(u_va.dofs(src_dofs1))
    assert np.allclose(r_op1.apply(u_dofs_va, mu=mu).to_numpy(), out_va.dofs(dofs), atol=1e-13)

    # Jacobian returns NumpyMatrixOperator for both unrestricted and restricted operators
    u1 = u_va[0]
    jac_full = op.jacobian(u1, mu=mu)
    assert isinstance(jac_full, NumpyMatrixOperator)
    assert jac_full.source.dim == n and jac_full.range.dim == n

    jac_res = r_op1.jacobian(u_dofs_va[0], mu=mu)
    assert isinstance(jac_res, NumpyMatrixOperator)
    assert jac_res.source.dim == len(src_dofs1) and jac_res.range.dim == len(dofs)

    # Verify restricted Jacobian matches slice of full Jacobian and finite differences
    j_full_dense = jac_full.matrix.toarray() if jac_full.sparse else jac_full.matrix
    assert np.allclose(jac_res.matrix, j_full_dense[dofs, :][:, src_dofs1], atol=1e-13)

    eps = 1e-7
    u_vec = u1.to_numpy()[:, 0]
    j_fd = np.zeros((n, n))
    for k in range(n):
        du = np.zeros((n, 1))
        du[k, 0] = eps
        j_fd[:, k] = (
            op.apply(op.source.make_array(u_vec[:, None] + du), mu=mu).to_numpy()[:, 0]
            - op.apply(op.source.make_array(u_vec[:, None] - du), mu=mu).to_numpy()[:, 0]
        ) / (2.0 * eps)
    assert np.allclose(j_full_dense, j_fd, atol=1e-7)


def test_pymor_eim_and_quadratic_newton_convergence() -> None:
    """Wrap SymDEIMOperator in EmpiricalInterpolatedOperator and verify quadratic Newton convergence."""
    n = 40
    h = 1.0 / (n + 1)
    x_grid = np.linspace(h, 1.0 - h, n)

    # 1D steady nonlinear reaction-diffusion: -u'' + mu * u^3 + sin(u) = g(x)
    lap_mat = (
        np.diag(2.0 * np.ones(n))
        - np.diag(np.ones(n - 1), 1)
        - np.diag(np.ones(n - 1), -1)
    ) / (h**2)
    linear_op = NumpyMatrixOperator(lap_mat, name="laplacian")

    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    nl_expr = [mu_sym * u_syms[i] ** 3 + sp.sin(u_syms[i]) for i in range(n)]
    nl_op = SymDEIMOperator(
        expr=nl_expr,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
        name="nonlinear_reaction",
    )

    full_op = linear_op + nl_op
    rhs_vals = (15.0 * np.sin(np.pi * x_grid) + 5.0 * np.sin(2.0 * np.pi * x_grid)).reshape(-1, 1)
    rhs_vec = full_op.range.make_array(rhs_vals)

    solver_fom = NewtonSolver(rtol=1e-12, atol=1e-12, return_residuals=True)

    sol_snaps = full_op.source.empty()
    nl_snaps = nl_op.range.empty()
    for mval in np.linspace(0.5, 12.0, 14):
        mu_m = full_op.parameters.parse(float(mval))
        u_m = solver_fom.solve(full_op, rhs_vec, mu=mu_m)
        sol_snaps.append(u_m)
        nl_snaps.append(nl_op.apply(u_m, mu=mu_m))

    dofs, cb, _ = deim(nl_snaps, modes=10)
    ei_nl = EmpiricalInterpolatedOperator(nl_op, dofs, cb, triangular=False)
    ei_full_op = linear_op + ei_nl

    mu_test = full_op.parameters.parse(8.0)
    u_fom = solver_fom.solve(full_op, rhs_vec, mu=mu_test)

    # 1) Unprojected EmpiricalInterpolatedOperator with NewtonSolver
    solver_ei = NewtonSolver(rtol=1e-12, atol=1e-12, relax=1.0, return_residuals=True)
    u_ei, info_ei = solver_ei.solve(ei_full_op, rhs_vec, mu=mu_test, return_info=True)
    res_ei = info_ei["residual_norms"][0]
    assert res_ei[-1] < 1e-10
    assert ((u_fom - u_ei).norm() / u_fom.norm())[0] < 1e-8

    # Check quadratic convergence in active asymptotic regime (before machine floor)
    quad_ratios_ei = [
        res_ei[k + 1] / (res_ei[k] ** 2)
        for k in range(1, len(res_ei) - 1)
        if res_ei[k] > 1e-5 and res_ei[k + 1] > 1e-11
    ]
    assert len(quad_ratios_ei) >= 2
    assert all(r < 1.0 for r in quad_ratios_ei)

    # 2) Projected RB-DEIM ROM via StationaryRBReductor (also supports Armijo line search)
    rb, _ = pod(sol_snaps, modes=6)
    fom = StationaryModel(full_op, VectorOperator(rhs_vec))
    fom_ei = fom.with_(operator=ei_full_op)
    reductor = StationaryRBReductor(fom_ei, rb)
    rom = reductor.reduce()

    u_rom, info_rom = solver_fom.solve(
        rom.operator, rom.rhs.as_vector(), mu=mu_test, return_info=True
    )
    res_rom = info_rom["residual_norms"][0]
    assert res_rom[-1] < 1e-11
    u_rom_full = reductor.reconstruct(u_rom)
    assert ((u_fom - u_rom_full).norm() / u_fom.norm())[0] < 1e-6

    quad_ratios_rom = [
        res_rom[k + 1] / (res_rom[k] ** 2)
        for k in range(1, len(res_rom) - 1)
        if res_rom[k] > 1e-5 and res_rom[k + 1] > 1e-11
    ]
    assert len(quad_ratios_rom) >= 2
    assert all(r < 1.0 for r in quad_ratios_rom)


def test_pymor_qdeim_coupled_stencil_newton() -> None:
    """Verify QDEIM + EmpiricalInterpolatedOperator + Newton on a coupled stencil PDE."""
    n = 30
    op, _ = _build_coupled_nonlinear_operator(n=n)
    x_grid = np.linspace(1.0 / (n + 1), 1.0 - 1.0 / (n + 1), n)
    rhs_vec = op.range.make_array((10.0 * np.sin(np.pi * x_grid)).reshape(-1, 1))
    solver = NewtonSolver(rtol=1e-11, atol=1e-11, relax=1.0, return_residuals=True)

    # Collect nonlinear residuals/evaluations and solution snapshots
    sol_snaps = op.source.empty()
    eval_snaps = op.range.empty()
    for mval in np.linspace(1.0, 6.0, 10):
        mu_m = op.parameters.parse(float(mval))
        u_m, info_m = solver.solve(op, rhs_vec, mu=mu_m, return_info=True)
        sol_snaps.append(u_m)
        eval_snaps.append(op.apply(u_m, mu=mu_m))
        # Also include perturbed snapshots so collateral basis spans Newton trajectory
        eval_snaps.append(op.apply(0.5 * u_m, mu=mu_m))

    dofs, cb, _ = qdeim(eval_snaps, modes=12)
    ei_op = EmpiricalInterpolatedOperator(op, dofs, cb, triangular=False)
    assert len(ei_op.source_dofs) <= 3 * len(dofs)

    rb, _ = pod(sol_snaps, modes=6)
    fom = StationaryModel(op, VectorOperator(rhs_vec))
    reductor = StationaryRBReductor(fom.with_(operator=ei_op), rb)
    rom = reductor.reduce()

    mu_test = op.parameters.parse(3.5)
    u_fom = solver.solve(op, rhs_vec, mu=mu_test)
    u_rom, info_rom = solver.solve(rom.operator, rom.rhs.as_vector(), mu=mu_test, return_info=True)
    assert info_rom["residual_norms"][0][-1] < 1e-10
    assert ((u_fom - reductor.reconstruct(u_rom)).norm() / u_fom.norm())[0] < 1e-4


def test_pymor_edge_cases_and_constant_rows() -> None:
    """Verify restricted operator with zero-dependency rows and out-of-bounds validation."""
    u_syms = sp.symbols("u_:4")
    mu_sym = sp.Symbol("mu")
    expr = [mu_sym * u_syms[0] ** 2, sp.Integer(3) * mu_sym, u_syms[2] + u_syms[3], sp.Float(1.5)]
    op = SymDEIMOperator(expr, u_syms, parameter_symbols={"mu": mu_sym})

    # Row 1 and 3 depend only on parameter/constant -> source_dofs is empty
    r_const, src_const = op.restricted([1, 3])
    assert len(src_const) == 0
    assert r_const.source.dim == 0
    assert r_const.range.dim == 2

    mu = op.parameters.parse(2.0)
    u0 = r_const.source.zeros(1)
    assert np.allclose(r_const.apply(u0, mu=mu).to_numpy()[:, 0], [6.0, 1.5])
    j_empty = r_const.jacobian(u0, mu=mu)
    assert isinstance(j_empty, NumpyMatrixOperator)
    assert j_empty.matrix.shape == (2, 0)

    with pytest.raises(ValueError):
        op.restricted([4])


def test_symdeim_hyper_reduced_operator_end_to_end_and_quasi_newton() -> None:
    """Verify SymDEIMHyperReducedOperator offline/online separation and NewtonSolver convergence."""
    n = 40
    op, _ = _build_coupled_nonlinear_operator(n=n)
    x_grid = np.linspace(1.0 / (n + 1), 1.0 - 1.0 / (n + 1), n)
    rhs_vals = (10.0 * np.sin(np.pi * x_grid)).reshape(-1, 1)
    rhs_vec = op.range.make_array(rhs_vals)

    snap_solver = NewtonSolver(
        rtol=1e-12, atol=1e-12, relax=1.0, return_residuals=True, return_stages=True
    )
    sol_snaps = op.source.empty()
    eval_snaps = op.range.empty()
    jac_snaps = []
    nz_rows, nz_cols, nz_exprs, jac_shape = symbolic_sparse_jacobian(
        list(op.expr), op.state_vars
    )

    for mval in np.linspace(1.0, 6.0, 10):
        mu_m = op.parameters.parse(float(mval))
        u_m, info_m = snap_solver.solve(op, rhs_vec, mu=mu_m, return_info=True)
        sol_snaps.append(u_m)
        for u_st in info_m["stages"]:
            eval_snaps.append(op.apply(u_st, mu=mu_m))
            jac_snaps.append(op.jacobian(u_st, mu=mu_m).matrix)
        eval_snaps.append(op.apply(u_m, mu=mu_m))
        jac_snaps.append(op.jacobian(u_m, mu=mu_m).matrix)

    rb, _ = pod(sol_snaps, modes=5, rtol=1e-14)
    r = len(rb)
    v_mat = rb.to_numpy()
    _, cb, _ = qdeim(eval_snaps, modes=16, rtol=1e-14)
    f_deim = SymDEIM(cb.to_numpy(), method="qdeim")
    eval_f_ref = f_deim.compile(list(op.expr), state_vars=op.state_vars, parameters=op._param_syms)

    # Moderate rank s=3 (quasi-Newton) vs larger rank s=12 (quadratic)
    sm_low = SparseMatrixDEIM.from_snapshots(jac_snaps, nz_rows, nz_cols, jac_shape, s=3)
    sm_high = SparseMatrixDEIM.from_snapshots(jac_snaps, nz_rows, nz_cols, jac_shape, s=12)

    hr_low = SymDEIMHyperReducedOperator(basis=rb, f_deim=f_deim, smdeim=sm_low, operator=op)
    hr_high = SymDEIMHyperReducedOperator(basis=rb, f_deim=f_deim, smdeim=sm_high, operator=op)

    assert hr_high.source.dim == r
    assert hr_high.range.dim == r
    assert dict(hr_high.parameters) == {"mu": 1}
    assert hr_high.V_f_stencil.shape == (len(hr_high.f_stencil), r)
    assert hr_high.V_jac_stencil.shape == (len(hr_high.jac_stencil), r)
    assert hr_high.projected_f_basis.shape == (r, f_deim.ell)
    assert hr_high.projected_jac_basis.shape == (12, r, r)
    assert len(hr_high.f_stencil) <= 3 * f_deim.ell
    assert len(hr_high.jac_stencil) < n

    # Exact equivalence against dense n-dimensional lifting for apply() and jacobian()
    rng = np.random.default_rng(99)
    u_r_batch = rng.normal(scale=0.5, size=(r, 3))
    u_r_va = hr_high.source.make_array(u_r_batch)
    mu_test = op.parameters.parse(3.5)

    assert len(hr_high.apply(hr_high.source.zeros(0), mu=mu_test)) == 0
    out_hr = hr_high.apply(u_r_va, mu=mu_test).to_numpy()
    for col in range(3):
        u_full = v_mat @ u_r_batch[:, col]
        out_ref = v_mat.T @ f_deim.reconstruct(eval_f_ref(u_full, 3.5))
        assert np.allclose(out_hr[:, col], out_ref, atol=1e-12, rtol=1e-12)
        assert np.linalg.norm(out_hr[:, col] - out_ref) / np.linalg.norm(out_ref) < 1e-14

    eval_j_ref = sm_high.compile(nz_exprs, state_vars=op.state_vars, parameters=op._param_syms)
    j_hr = hr_high.jacobian(u_r_va[0], mu=mu_test)
    assert isinstance(j_hr, NumpyMatrixOperator)
    j_ref = v_mat.T @ sm_high.reconstruct(eval_j_ref(v_mat @ u_r_batch[:, 0], 3.5)) @ v_mat
    assert np.allclose(j_hr.matrix, j_ref, atol=1e-12, rtol=1e-12)
    assert np.linalg.norm(j_hr.matrix - j_ref) / np.linalg.norm(j_ref) < 1e-14

    # pyMOR ImmutableObject.with_ preserves behavior cleanly
    hr_renamed = hr_high.with_(name="smdeim_rom_renamed")
    assert hr_renamed.name == "smdeim_rom_renamed"
    assert np.allclose(hr_renamed.apply(u_r_va[0], mu=mu_test).to_numpy(), out_hr[:, :1], atol=1e-14)

    # Native pyMOR NewtonSolver on SymDEIMHyperReducedOperator
    solver = NewtonSolver(rtol=1e-12, atol=1e-12, relax=1.0, return_residuals=True)
    u_fom = solver.solve(op, rhs_vec, mu=mu_test)
    rhs_red = hr_high.range.make_array(rb.inner(rhs_vec))

    rom_low = StationaryModel(hr_low, VectorOperator(rhs_red))
    u_rom_low, info_low = solver.solve(
        rom_low.operator, rom_low.rhs.as_vector(), mu=mu_test, return_info=True
    )
    rom_high = StationaryModel(hr_high, VectorOperator(rhs_red))
    u_rom_high, info_high = solver.solve(
        rom_high.operator, rom_high.rhs.as_vector(), mu=mu_test, return_info=True
    )

    res_low = info_low["residual_norms"][0]
    res_high = info_high["residual_norms"][0]
    assert res_low[-1] < 1e-10
    assert res_high[-1] < 1e-10
    assert len(res_high) < len(res_low)

    u_high_full = rb.lincomb(u_rom_high.to_numpy()[:, 0])
    assert ((u_fom - u_high_full).norm() / u_fom.norm())[0] < 1e-5
    assert ((u_rom_high - u_rom_low).norm() / u_rom_high.norm())[0] < 1e-10

    # Quadratic convergence check in active asymptotic regime for s=12
    quad_ratios = [
        res_high[k + 1] / (res_high[k] ** 2)
        for k in range(1, len(res_high) - 1)
        if res_high[k] > 1e-5 and res_high[k + 1] > 1e-11
    ]
    assert len(quad_ratios) >= 2
    assert all(ratio < 1.0 for ratio in quad_ratios)


def test_symdeim_hyper_reduced_direct_expr_and_empty_stencil() -> None:
    """Verify construction without SymDEIMOperator, Petrov-Galerkin bases, and empty stencils."""
    n = 6
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    # Constant-Jacobian linear + parameter-only operator -> empty jac_stencil
    expr = [mu_sym * sp.Integer(i + 1) + 2 * u_syms[i] for i in range(n)]
    nz_rows = np.arange(n, dtype=np.intp)
    nz_cols = np.arange(n, dtype=np.intp)

    f_basis = np.eye(n, 3)
    f_deim = SymDEIM(f_basis, method="qdeim")
    j_snaps = np.column_stack([2.0 * np.ones(n), 2.0 * np.ones(n)])
    smdeim = SparseMatrixDEIM.from_snapshots(j_snaps, nz_rows, nz_cols, (n, n), s=1)

    rng = np.random.default_rng(5)
    v_l, _ = np.linalg.qr(rng.normal(size=(n, 3)))
    v_r, _ = np.linalg.qr(rng.normal(size=(n, 4)))

    hr_pg = SymDEIMHyperReducedOperator(
        basis=v_r,
        left_basis=v_l,
        f_deim=f_deim,
        smdeim=smdeim,
        expr=expr,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
    )
    assert hr_pg.source.dim == 4
    assert hr_pg.range.dim == 3
    assert len(hr_pg.jac_stencil) == 0

    mu = hr_pg.parameters.parse(2.0)
    u_batch = hr_pg.source.make_array(rng.normal(size=(4, 2)))
    out_batch = hr_pg.apply(u_batch, mu=mu).to_numpy()
    assert out_batch.shape == (3, 2)
    j_pg = hr_pg.jacobian(u_batch[0], mu=mu).matrix
    assert np.allclose(j_pg, 2.0 * (v_l.T @ v_r), atol=1e-13)

    # Empty state dependency (constant wrt u) with batch > 1
    expr_const = [mu_sym * sp.Integer(i + 1) for i in range(n)]
    hr_const = SymDEIMHyperReducedOperator(
        basis=v_r,
        left_basis=v_l,
        f_deim=f_deim,
        smdeim=smdeim,
        expr=expr_const,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
    )
    assert len(hr_const.f_stencil) == 0
    out_const = hr_const.apply(u_batch, mu=mu).to_numpy()
    assert out_const.shape == (3, 2)
    assert np.allclose(out_const[:, 0], out_const[:, 1], atol=1e-14)


def test_symdeim_hyper_reduced_strict_online_separation_and_numba(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify online apply/jacobian never touch n-dim projectors and support Numba backend."""
    numba = pytest.importorskip("numba")
    assert numba is not None

    n = 24
    op, _ = _build_coupled_nonlinear_operator(n=n)
    x_grid = np.linspace(1.0 / (n + 1), 1.0 - 1.0 / (n + 1), n)
    rhs_vec = op.range.make_array((8.0 * np.sin(np.pi * x_grid)).reshape(-1, 1))
    solver = NewtonSolver(rtol=1e-11, atol=1e-11, relax=1.0, return_stages=True)

    sol_snaps = op.source.empty()
    eval_snaps = op.range.empty()
    jac_snaps = []
    nz_rows, nz_cols, _, jac_shape = symbolic_sparse_jacobian(list(op.expr), op.state_vars)
    for mval in np.linspace(1.0, 5.0, 6):
        mu_m = op.parameters.parse(float(mval))
        u_m, info_m = solver.solve(op, rhs_vec, mu=mu_m, return_info=True)
        sol_snaps.append(u_m)
        for u_st in info_m["stages"]:
            eval_snaps.append(op.apply(u_st, mu=mu_m))
            jac_snaps.append(op.jacobian(u_st, mu=mu_m).matrix)

    rb, _ = pod(sol_snaps, modes=4, rtol=1e-12)
    _, cb, _ = qdeim(eval_snaps, modes=10, rtol=1e-12)
    f_deim = SymDEIM(cb.to_numpy(), method="qdeim")
    smdeim = SparseMatrixDEIM.from_snapshots(jac_snaps, nz_rows, nz_cols, jac_shape, tol=1e-10)

    hr_np = SymDEIMHyperReducedOperator(basis=rb, f_deim=f_deim, smdeim=smdeim, operator=op, backend="numpy")
    hr_nb = SymDEIMHyperReducedOperator(basis=rb, f_deim=f_deim, smdeim=smdeim, operator=op, backend="numba")

    rng = np.random.default_rng(3)
    u_r = hr_np.source.make_array(rng.normal(scale=0.3, size=(len(rb), 2)))
    mu = op.parameters.parse(2.5)
    ref_apply = hr_np.apply(u_r, mu=mu).to_numpy()
    ref_jac = hr_np.jacobian(u_r[0], mu=mu).matrix

    # Poison n-dimensional / nnz-dimensional arrays and full-order operator to verify zero online lifting
    monkeypatch.setattr(f_deim, "projector", None)
    monkeypatch.setattr(f_deim, "basis", None)
    monkeypatch.setattr(smdeim, "projector", None)
    monkeypatch.setattr(smdeim, "basis", None)
    monkeypatch.setattr(op, "_eval_f", lambda *a, **kw: pytest.fail("FOM eval_f must not be called online"))
    monkeypatch.setattr(op, "_eval_jac_nz", lambda *a, **kw: pytest.fail("FOM eval_jac must not be called online"))

    assert np.allclose(hr_nb.apply(u_r, mu=mu).to_numpy(), ref_apply, atol=1e-13, rtol=1e-13)
    assert np.allclose(hr_nb.jacobian(u_r[0], mu=mu).matrix, ref_jac, atol=1e-13, rtol=1e-13)


def test_symdeim_hyper_reduced_uses_targeted_o_s_diff_without_full_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify direct expr construction never invokes O(nnz) symbolic_sparse_jacobian."""
    import symdeim.pymor_adapter as adapter_mod

    n = 16
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr = [
        4 * u_syms[i]
        - (u_syms[i - 1] if i > 0 else 0)
        - (u_syms[i + 1] if i < n - 1 else 0)
        + mu_sym * u_syms[i] ** 3
        for i in range(n)
    ]
    nz_rows, nz_cols, _, shape = symbolic_sparse_jacobian(expr, u_syms)

    # Guard against accidental O(nnz) symbolic_sparse_jacobian inside SymDEIMHyperReducedOperator
    monkeypatch.setattr(
        adapter_mod,
        "symbolic_sparse_jacobian",
        lambda *a, **kw: pytest.fail("O(nnz) symbolic_sparse_jacobian must not be called here"),
    )

    rng = np.random.default_rng(17)
    v_mat, _ = np.linalg.qr(rng.normal(size=(n, 4)))
    f_basis, _ = np.linalg.qr(rng.normal(size=(n, 6)))
    j_snaps = np.column_stack([1.0 + 0.1 * k + np.sin(np.arange(len(nz_rows))) for k in range(1, 7)])

    f_deim = SymDEIM(f_basis, method="qdeim")
    smdeim = SparseMatrixDEIM.from_snapshots(j_snaps, nz_rows, nz_cols, shape, s=5)
    hr_op = SymDEIMHyperReducedOperator(
        basis=v_mat,
        f_deim=f_deim,
        smdeim=smdeim,
        expr=expr,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
    )
    u_r = hr_op.source.make_array(rng.normal(scale=0.3, size=(4, 1)))
    mu = hr_op.parameters.parse(2.0)
    j_mat = hr_op.jacobian(u_r[0], mu=mu).matrix
    assert j_mat.shape == (4, 4)
    assert np.all(np.isfinite(j_mat))


def test_2d_backward_euler_reduced_newton_parity() -> None:
    """Verify Backward Euler Newton step parity for a 2D 5-point nonlinear PDE."""
    import scipy.sparse as sps
    import sympy as sp

    nx = 5
    n = nx * nx
    h = 1.0 / (nx + 1)
    eps2 = 0.02
    dt = 0.05

    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr_nl = []
    rows, cols = [], []
    for i in range(nx):
        for j in range(nx):
            p = i * nx + j
            uc = u_syms[p]
            uw = u_syms[(i - 1) * nx + j] if i > 0 else 0
            ue = u_syms[(i + 1) * nx + j] if i < nx - 1 else 0
            us = u_syms[p - 1] if j > 0 else 0
            un = u_syms[p + 1] if j < nx - 1 else 0
            expr_nl.append(0.5 * uc * ((ue - uw) + (un - us)) / (2.0 * h) + mu_sym * (uc**3 - uc))
            if i > 0:
                rows.append(p)
                cols.append((i - 1) * nx + j)
            if j > 0:
                rows.append(p)
                cols.append(p - 1)
            rows.append(p)
            cols.append(p)
            if j < nx - 1:
                rows.append(p)
                cols.append(p + 1)
            if i < nx - 1:
                rows.append(p)
                cols.append((i + 1) * nx + j)

    nz_rows = np.asarray(rows, dtype=np.intp)
    nz_cols = np.asarray(cols, dtype=np.intp)
    d1 = sps.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx), format="csr")
    l_mat = (eps2 / (h**2)) * (sps.kron(d1, sps.eye(nx)) + sps.kron(sps.eye(nx), d1)).toarray()

    c1 = np.linspace(h, 1.0 - h, nx)
    xx, yy = np.meshgrid(c1, c1, indexing="ij")
    u0 = (0.5 * np.sin(np.pi * xx) * np.sin(np.pi * yy)).ravel()

    # Exact full-order Backward Euler step at mu=2.0 using symbolic evaluation
    op_nl = SymDEIMOperator(expr_nl, u_syms, parameter_symbols={"mu": mu_sym})
    mu_val = op_nl.parameters.parse(2.0)

    u_fom = u0.copy()
    for _ in range(10):
        u_va = op_nl.source.make_array(u_fom[:, None])
        nl_v = op_nl.apply(u_va, mu=mu_val).to_numpy()[:, 0]
        j_v = op_nl.jacobian(u_va, mu=mu_val).matrix
        j_dense = j_v.toarray() if sps.issparse(j_v) else j_v
        res = u_fom - u0 + dt * (l_mat @ u_fom + nl_v)
        if np.linalg.norm(res) < 1e-12:
            break
        u_fom = u_fom + np.linalg.solve(np.eye(n) + dt * (l_mat + j_dense), -res)

    # Full-rank POD / DEIM / SMDEIM should reproduce FOM step to near machine precision
    v_full = np.eye(n)
    f_deim = SymDEIM(np.eye(n), method="qdeim")
    smdeim = SparseMatrixDEIM(np.eye(len(nz_rows)), nz_rows, nz_cols, (n, n), method="qdeim")
    hr_op = SymDEIMHyperReducedOperator(
        basis=v_full,
        f_deim=f_deim,
        smdeim=smdeim,
        expr=expr_nl,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
    )
    l_red = v_full.T @ l_mat @ v_full
    u_rom = u0.copy()
    for _ in range(10):
        u_va = hr_op.source.make_array(u_rom[:, None])
        nl_r = hr_op.apply(u_va, mu=mu_val).to_numpy()[:, 0]
        res = u_rom - u0 + dt * (l_red @ u_rom + nl_r)
        if np.linalg.norm(res) < 1e-12:
            break
        j_r = hr_op.jacobian(u_va, mu=mu_val).matrix
        u_rom = u_rom + np.linalg.solve(np.eye(n) + dt * (l_red + j_r), -res)

    assert np.allclose(u_rom, u_fom, atol=1e-12)
