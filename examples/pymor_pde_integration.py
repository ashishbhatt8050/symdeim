"""End-to-end pyMOR integration and Sparse Matrix DEIM (SMDEIM) example.

Solves a 1D steady coupled nonlinear advection-diffusion-reaction PDE on (0, 1):
    -nu * u''(x) + u(x) * u'(x) + mu * u(x)^3 = g(x),   u(0) = u(1) = 0

Demonstrates:
1. Wrapping the coupled nonlinear operator in ``SymDEIMOperator``.
2. Automated multi-point stencil discovery (``source_dofs`` > ``dofs``) via ``free_symbols``.
3. Empirical interpolation with ``pymor.algorithms.ei.qdeim`` and
   ``EmpiricalInterpolatedOperator`` + ``StationaryRBReductor``.
4. Sparse Matrix DEIM (``SparseMatrixDEIM``) hyper-reducing the sparse PDE Jacobian
   from ``nnz`` nonzero entries down to ``ell_jac`` compiled scalar entries.
5. Quadratic Newton convergence verification (semilog residual decay + slope-2 log-log plot).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import sympy as sp

from pymor.algorithms.ei import qdeim
from pymor.algorithms.pod import pod
from pymor.models.basic import StationaryModel
from pymor.operators.constructions import VectorOperator
from pymor.operators.ei import EmpiricalInterpolatedOperator
from pymor.reductors.basic import StationaryRBReductor
from pymor.solvers.newton import NewtonSolver

from symdeim import SparseMatrixDEIM, symbolic_sparse_jacobian
from symdeim.pymor_adapter import SymDEIMOperator


def main(
    n: int = 80,
    n_deim: int = 16,
    n_rb: int = 8,
    nu: float = 0.25,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    h = 1.0 / (n + 1)
    x_grid = np.linspace(h, 1.0 - h, n)

    # Coupled 3-point stencil symbolic PDE operator: -nu * u'' + u * u' + mu * u^3
    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr = []
    for i in range(n):
        u_left = u_syms[i - 1] if i > 0 else 0
        u_right = u_syms[i + 1] if i < n - 1 else 0
        diffusion = nu * (2 * u_syms[i] - u_left - u_right) / (h**2)
        advection = u_syms[i] * (u_right - u_left) / (2 * h)
        reaction = mu_sym * u_syms[i] ** 3
        expr.append(diffusion + advection + reaction)

    op = SymDEIMOperator(
        expr=expr,
        state_vars=u_syms,
        parameter_symbols={"mu": mu_sym},
        name="burgers_reaction",
    )

    rhs_vals = (12.0 * np.sin(np.pi * x_grid) + 4.0 * np.sin(2.0 * np.pi * x_grid)).reshape(-1, 1)
    rhs_vec = op.range.make_array(rhs_vals)
    newton_solver = NewtonSolver(rtol=1e-12, atol=1e-12, relax=1.0, return_residuals=True)

    # 1. Offline snapshots across training parameters
    sol_snaps = op.source.empty()
    eval_snaps = op.range.empty()
    jac_nz_snapshots = []

    nz_rows, nz_cols, nz_exprs, jac_shape = symbolic_sparse_jacobian(expr, u_syms)

    for mu_val in np.linspace(0.5, 8.0, 14):
        mu = op.parameters.parse(float(mu_val))
        u_sol = newton_solver.solve(op, rhs_vec, mu=mu)
        sol_snaps.append(u_sol)
        eval_snaps.append(op.apply(u_sol, mu=mu))
        eval_snaps.append(op.apply(0.5 * u_sol, mu=mu))

        j_sparse = op.jacobian(u_sol, mu=mu).matrix
        jac_nz_snapshots.append(np.asarray(j_sparse[nz_rows, nz_cols]).ravel())

    # 2. Vector DEIM + pyMOR EmpiricalInterpolatedOperator
    dofs, cb, _ = qdeim(eval_snaps, modes=n_deim)
    ei_op = EmpiricalInterpolatedOperator(op, dofs, cb, triangular=False)
    print(
        f"Vector DEIM: FOM n={n}, selected dofs={len(dofs)}, "
        f"auto-discovered source_dofs={len(ei_op.source_dofs)}"
    )

    # 3. Sparse Matrix DEIM (SMDEIM) on the sparse PDE Jacobian
    jac_mat_snaps = np.column_stack(jac_nz_snapshots)
    u_jac, _, _ = np.linalg.svd(jac_mat_snaps, full_matrices=False)
    ell_jac = min(8, u_jac.shape[1])
    smdeim = SparseMatrixDEIM(
        basis=u_jac[:, :ell_jac],
        nz_rows=nz_rows,
        nz_cols=nz_cols,
        shape=jac_shape,
        method="qdeim",
    )
    eval_jac_entries = smdeim.compile(
        nz_exprs, state_vars=u_syms, parameters=[mu_sym], backend="numpy"
    )
    print(
        f"Sparse Matrix DEIM: Jacobian nnz={smdeim.nnz}, compiled entries={smdeim.ell}, "
        f"auto-discovered stencil={len(smdeim.source_dofs)}"
    )

    # 4. POD-Galerkin + DEIM hyper-reduced ROM
    rb, _ = pod(sol_snaps, modes=n_rb)
    fom = StationaryModel(op, VectorOperator(rhs_vec))
    reductor = StationaryRBReductor(fom.with_(operator=ei_op), rb)
    rom = reductor.reduce()

    mu_test_val = 4.25
    mu_test = op.parameters.parse(mu_test_val)
    u_fom, info_fom = newton_solver.solve(op, rhs_vec, mu=mu_test, return_info=True)
    u_rom, info_rom = newton_solver.solve(
        rom.operator, rom.rhs.as_vector(), mu=mu_test, return_info=True
    )
    u_rom_full = reductor.reconstruct(u_rom)

    rel_err = ((u_fom - u_rom_full).norm() / u_fom.norm())[0]
    j_exact = op.jacobian(u_fom, mu=mu_test).matrix
    j_smdeim = smdeim.reconstruct(eval_jac_entries(u_fom.to_numpy()[:, 0], mu_test_val))
    jac_rel_err = np.linalg.norm((j_exact - j_smdeim).toarray()) / np.linalg.norm(j_exact.toarray())

    print(f"FOM Newton residuals (mu={mu_test_val}): {info_fom['residual_norms'][0]}")
    print(f"ROM Newton residuals (mu={mu_test_val}): {info_rom['residual_norms'][0]}")
    print(f"Relative L2 error (FOM vs SymDEIM-pyMOR ROM): {rel_err:.3e}")
    print(f"Sparse Matrix DEIM Jacobian relative error:   {jac_rel_err:.3e}")

    if plot or save_dir:
        import matplotlib.pyplot as plt
        from _plot_style import OKABE_ITO_PALETTE, configure_matplotlib, finalize_axes

        configure_matplotlib()
        res_fom = np.asarray(info_fom["residual_norms"][0], dtype=float)
        res_rom = np.asarray(info_rom["residual_norms"][0], dtype=float)
        u_fom_np = u_fom.to_numpy()[:, 0]
        u_rom_np = u_rom_full.to_numpy()[:, 0]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

        # Panel 1: Solution profile
        ax1.plot(x_grid, u_fom_np, "-", color=OKABE_ITO_PALETTE[0], linewidth=2.2, label="FOM")
        ax1.plot(x_grid, u_rom_np, "--", color=OKABE_ITO_PALETTE[1], linewidth=2.0, label="SymDEIM-pyMOR ROM")
        ax1.set_xlabel(r"Spatial coordinate $x$")
        ax1.set_ylabel(r"Solution $u(x)$")
        ax1.set_title(rf"Coupled PDE solution ($\mu = {mu_test_val}$)")
        finalize_axes(ax1, x_grid, np.concatenate([u_fom_np, u_rom_np]))
        ax1.legend(framealpha=0.9)

        # Panel 2: Log-log |r_{k+1}| vs |r_k| with exact slope-2 reference line
        mask_fom = (res_fom[:-1] > 1e-14) & (res_fom[1:] > 1e-15)
        mask_rom = (res_rom[:-1] > 1e-14) & (res_rom[1:] > 1e-15)
        xf, yf = res_fom[:-1][mask_fom], res_fom[1:][mask_fom]
        xr, yr = res_rom[:-1][mask_rom], res_rom[1:][mask_rom]
        ax2.loglog(xf, yf, "o-", color=OKABE_ITO_PALETTE[0], linewidth=2, label="FOM")
        ax2.loglog(xr, yr, "s--", color=OKABE_ITO_PALETTE[1], linewidth=2, label="ROM")

        all_x2 = [xf, xr]
        all_y2 = [yf, yr]
        if len(xr) >= 2:
            anchor_idx = 1 if len(xr) > 1 else 0
            c_slope2 = yr[anchor_idx] / (xr[anchor_idx] ** 2)
            y_floor = 0.1 * min(float(yf.min()), float(yr.min()))
            y_ceil = 2.0 * max(float(yf.max()), float(yr.max()))
            r_min_line = max(float(xr.min()), float(np.sqrt(y_floor / c_slope2)))
            r_max_line = min(float(xr.max()), float(np.sqrt(y_ceil / c_slope2)))
            r_line = np.logspace(np.log10(r_min_line), np.log10(r_max_line), 50)
            y_line = c_slope2 * (r_line**2)
            all_x2.append(r_line)
            all_y2.append(y_line)
            ax2.loglog(
                r_line,
                y_line,
                ":",
                color=OKABE_ITO_PALETTE[2],
                linewidth=2.0,
                label="Slope 2 (quadratic)",
            )

        ax2.set_xlabel(r"Current residual $\|r_k\|_2$")
        ax2.set_ylabel(r"Next residual $\|r_{k+1}\|_2$")
        ax2.set_title("Quadratic convergence (slope 2)")
        finalize_axes(ax2, np.concatenate(all_x2), np.concatenate(all_y2), x_log=True, y_log=True)
        ax2.legend(framealpha=0.9)

        fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, "pymor_pde_integration.pdf")
            fig.savefig(out_path, bbox_inches="tight")
            print(f"Saved figure: {out_path}")
        if plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Display solution and Newton convergence plots.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save PDF figure.")
    args = parser.parse_args()
    main(plot=args.plot, save_dir=args.save_dir)
