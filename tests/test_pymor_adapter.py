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

from symdeim.pymor_adapter import HAS_PYMOR, SymDEIMOperator  # noqa: E402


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
