"""End-to-end pyMOR integration and Sparse Matrix DEIM (SMDEIM) example.

Solves a 1D steady coupled nonlinear advection-diffusion-reaction PDE on (0, 1):
    -nu * u''(x) + u(x) * u'(x) + mu * u(x)^3 = g(x),   u(0) = u(1) = 0

Demonstrates:
1. Wrapping the coupled nonlinear operator in ``SymDEIMOperator``.
2. Automated multi-point stencil discovery (``f_stencil`` and ``jac_stencil``)
   via ``free_symbols`` for both vector DEIM and Sparse Matrix DEIM.
3. Offline-online reduced hyper-reduction via ``SymDEIMHyperReducedOperator``
   (zero n-dimensional lifting in ``apply`` and ``jacobian``), powering pyMOR's
   ``NewtonSolver`` natively with SMDEIM Jacobians.
4. Quasi-Newton vs. quadratic convergence across SMDEIM ranks ``s``: moderate
   ranks hit a linear Jacobian approximation floor, while larger ``s`` recovers
   quadratic slope-2 convergence down to ``1e-12``.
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
from pymor.solvers.newton import NewtonSolver

from symdeim import (
    SparseMatrixDEIM,
    SymDEIM,
    SymDEIMHyperReducedOperator,
    SymDEIMOperator,
    symbolic_sparse_jacobian,
)


def _has_full_quadratic_convergence(res: np.ndarray, res_fom: np.ndarray) -> bool:
    """Return True when Newton matches FOM iteration count and quadratic asymptotic ratio."""
    iters = len(res) - 1
    fom_iters = len(res_fom) - 1
    ratios = [
        res[k + 1] / (res[k] ** 2)
        for k in range(1, len(res) - 1)
        if res[k] > 1e-5 and res[k + 1] > 1e-11
    ]
    fom_ratios = [
        res_fom[k + 1] / (res_fom[k] ** 2)
        for k in range(1, len(res_fom) - 1)
        if res_fom[k] > 1e-5 and res_fom[k + 1] > 1e-11
    ]
    if not ratios or not fom_ratios:
        return iters <= fom_iters
    return iters <= fom_iters and max(ratios) <= 5.0 * max(fom_ratios)


def main(
    n: int = 100,
    n_deim: int = 20,
    n_rb: int = 8,
    nu: float = 0.25,
    s_values: tuple[int, ...] = (5, 10, 15, 20, 25),
    samples_per_dim: int = 100,
    train_fraction: float = 0.6,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    rng = np.random.default_rng(42)
    h = 1.0 / (n + 1)
    x_grid = np.linspace(h, 1.0 - h, n)

    dim = 1
    n_samples = samples_per_dim * dim
    n_train = int(round(train_fraction * n_samples))
    n_test = n_samples - n_train
    mu_all = rng.uniform(0.5, 8.0, size=n_samples)
    mu_train = mu_all[:n_train]
    mu_tests = mu_all[n_train:]
    rep_idx = int(np.argmin(np.abs(mu_tests - 4.25)))
    mu_test_val = float(mu_tests[rep_idx])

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
    snapshot_solver = NewtonSolver(
        rtol=1e-12, atol=1e-12, relax=1.0, return_residuals=True, return_stages=True
    )
    newton_solver = NewtonSolver(rtol=1e-12, atol=1e-12, relax=1.0, return_residuals=True)

    # 1. Offline snapshots across n_train training parameters (including Newton trajectory stages)
    sol_snaps = op.source.empty()
    eval_snaps = op.range.empty()
    jac_snapshots = []

    nz_rows, nz_cols, _, jac_shape = symbolic_sparse_jacobian(expr, u_syms)

    for mu_val in mu_train:
        mu = op.parameters.parse(float(mu_val))
        u_sol, info = snapshot_solver.solve(op, rhs_vec, mu=mu, return_info=True)
        sol_snaps.append(u_sol)
        for u_stage in info["stages"]:
            eval_snaps.append(op.apply(u_stage, mu=mu))
            jac_snapshots.append(op.jacobian(u_stage, mu=mu).matrix)
        eval_snaps.append(op.apply(u_sol, mu=mu))
        jac_snapshots.append(op.jacobian(u_sol, mu=mu).matrix)

    # 2. Vector SymDEIM basis (using pyMOR QDEIM) and POD reduced basis
    dofs, cb, _ = qdeim(eval_snaps, modes=n_deim, rtol=1e-14)
    f_deim = SymDEIM(basis=cb.to_numpy(), method="qdeim")
    rb, _ = pod(sol_snaps, modes=n_rb, rtol=1e-14)

    # Precompute FOM truth across all unseen test parameters
    fom_sols = []
    fom_infos = []
    fom_jacs = []
    for m_val in mu_tests:
        mu_m = op.parameters.parse(float(m_val))
        u_fom_m, info_m = newton_solver.solve(op, rhs_vec, mu=mu_m, return_info=True)
        fom_sols.append(u_fom_m)
        fom_infos.append(info_m)
        fom_jacs.append(op.jacobian(u_fom_m, mu=mu_m).matrix)

    u_fom = fom_sols[rep_idx]
    info_fom = fom_infos[rep_idx]

    # 3. Sweep SMDEIM rank s over all n_test unseen test parameters
    results: dict[int, dict[str, object]] = {}
    for s in s_values:
        smdeim = SparseMatrixDEIM.from_snapshots(
            jac_snapshots, nz_rows, nz_cols, jac_shape, s=s, method="qdeim"
        )
        hr_op = SymDEIMHyperReducedOperator(
            basis=rb,
            f_deim=f_deim,
            smdeim=smdeim,
            operator=op,
        )
        rhs_red_vec = hr_op.range.make_array(rb.inner(rhs_vec))
        rom = StationaryModel(hr_op, VectorOperator(rhs_red_vec))

        sol_errs: list[float] = []
        jac_errs: list[float] = []
        iters_list: list[int] = []
        final_res_list: list[float] = []
        rep_u_rom_full = None
        rep_res = None

        eval_jac_entries = hr_op._eval_jac
        for idx_t, (m_val, u_fom_m, j_exact_m) in enumerate(
            zip(mu_tests, fom_sols, fom_jacs)
        ):
            m_float = float(m_val)
            mu_m = op.parameters.parse(m_float)
            u_rom_m, info_rom_m = newton_solver.solve(
                rom.operator, rom.rhs.as_vector(), mu=mu_m, return_info=True
            )
            u_rom_full_m = rb.lincomb(u_rom_m.to_numpy()[:, 0])
            rel_err = float(((u_fom_m - u_rom_full_m).norm() / u_fom_m.norm())[0])

            u_fom_np_m = u_fom_m.to_numpy()[:, 0]
            j_smdeim_m = smdeim.reconstruct(
                eval_jac_entries(u_fom_np_m[hr_op.jac_stencil], m_float)
            )
            jac_rel_err = float(
                np.linalg.norm((j_exact_m - j_smdeim_m).toarray())
                / np.linalg.norm(j_exact_m.toarray())
            )
            res_m = np.asarray(info_rom_m["residual_norms"][0], dtype=float)

            sol_errs.append(rel_err)
            jac_errs.append(jac_rel_err)
            iters_list.append(len(res_m) - 1)
            final_res_list.append(float(res_m[-1]))
            if idx_t == rep_idx:
                rep_u_rom_full = u_rom_full_m
                rep_res = res_m

        assert rep_u_rom_full is not None and rep_res is not None
        results[s] = {
            "nnz": smdeim.nnz,
            "u_rom_full": rep_u_rom_full,
            "res": rep_res,
            "rel_err": sol_errs[rep_idx],
            "jac_rel_err": jac_errs[rep_idx],
            "final_res": float(rep_res[-1]),
            "mean_sol_err": float(np.mean(sol_errs)),
            "std_sol_err": float(np.std(sol_errs)),
            "mean_jac_err": float(np.mean(jac_errs)),
            "std_jac_err": float(np.std(jac_errs)),
            "mean_iters": float(np.mean(iters_list)),
            "min_iters": int(np.min(iters_list)),
            "max_iters": int(np.max(iters_list)),
            "f_stencil": len(hr_op.f_stencil),
            "jac_stencil": len(hr_op.jac_stencil),
        }

    res_fom = np.asarray(info_fom["residual_norms"][0], dtype=float)
    reported_s: tuple[int, ...] = s_values
    if len(s_values) >= 2:
        is_quad = [
            _has_full_quadratic_convergence(np.asarray(results[s]["res"], dtype=float), res_fom)
            for s in s_values
        ]
        for idx_pair in range(1, len(s_values)):
            if not is_quad[idx_pair - 1] and is_quad[idx_pair]:
                reported_s = (s_values[idx_pair - 1], s_values[idx_pair])
                break
        else:
            reported_s = (s_values[0], s_values[-1])

    print("=" * 78)
    print(
        f"Vector SymDEIM: FOM n={n}, nnz={len(nz_rows)}, selected dofs={len(dofs)}, "
        f"POD r={len(rb)}, f_deim.ell={f_deim.ell}, n_train={n_train}, n_test={n_test}"
    )
    print(f"Representative test parameter mu_test = {mu_test_val:.6f} (closest to 4.25 in mu_tests)")
    print(f"Rank sweep s in {s_values}; reporting transition pair: {reported_s}")
    print("-" * 78)
    for s in reported_s:
        r_s = results[s]
        res_s = np.asarray(r_s["res"], dtype=float)
        print(
            f"SMDEIM s={s:2d} | f_stencil={r_s['f_stencil']}, jac_stencil={r_s['jac_stencil']} | "
            f"test({n_test}): sol_err={r_s['mean_sol_err']:.3e}±{r_s['std_sol_err']:.1e}, "
            f"jac_err={r_s['mean_jac_err']:.3e}±{r_s['std_jac_err']:.1e}, "
            f"iters={r_s['mean_iters']:.2f} [{r_s['min_iters']}..{r_s['max_iters']}] | "
            f"at mu_test: iters={len(res_s)-1}, sol_err={r_s['rel_err']:.3e}, "
            f"jac_err={r_s['jac_rel_err']:.3e}, final_res={r_s['final_res']:.2e}"
        )

    best_s = reported_s[-1]
    fom_res_rep = np.asarray(info_fom["residual_norms"][0], dtype=float)
    print(
        f"FOM Newton (mu_test={mu_test_val:.6f}): iters={len(fom_res_rep) - 1}, "
        f"residuals={fom_res_rep}"
    )
    for s in reported_s:
        print(
            f"ROM (s={s}, mu_test={mu_test_val:.6f}): "
            f"residuals={results[s]['res']}"
        )
    print("=" * 78)

    if plot or save_dir:
        import matplotlib.pyplot as plt
        from _plot_style import OKABE_ITO_PALETTE, configure_matplotlib, finalize_axes

        configure_matplotlib()
        plt.rcParams.update(
            {
                key: plt.rcParams[key] + 4
                for key in (
                    "font.size",
                    "axes.titlesize",
                    "axes.labelsize",
                    "legend.fontsize",
                    "xtick.labelsize",
                    "ytick.labelsize",
                )
            }
        )
        u_fom_np = u_fom.to_numpy()[:, 0]
        u_rom_np = results[best_s]["u_rom_full"].to_numpy()[:, 0]  # type: ignore[union-attr]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

        # Panel 1: Solution profile
        ax1.plot(x_grid, u_fom_np, "-", color=OKABE_ITO_PALETTE[0], linewidth=2.2, label="FOM")
        ax1.plot(
            x_grid,
            u_rom_np,
            "--",
            color=OKABE_ITO_PALETTE[1],
            linewidth=2.0,
            label=rf"SMDEIM ROM ($s={best_s}$)",
        )
        ax1.set_xlabel(r"Spatial coordinate $x$")
        ax1.set_ylabel(r"Solution $u(x)$")
        finalize_axes(ax1, x_grid, np.concatenate([u_fom_np, u_rom_np]))
        ax1.legend(framealpha=0.9)

        # Panel 2: Quasi-Newton vs. quadratic convergence across the reported transition pair
        mask_fom = (res_fom[:-1] > 1e-13) & (res_fom[1:] > 1e-14)
        xf, yf = res_fom[:-1][mask_fom], res_fom[1:][mask_fom]
        ax2.loglog(xf, yf, "o-", color=OKABE_ITO_PALETTE[0], linewidth=2.0, label="FOM (exact)")

        all_x2 = [xf]
        all_y2 = [yf]
        rank_styles = [
            (OKABE_ITO_PALETTE[1], "^--"),
            (OKABE_ITO_PALETTE[3], "d-."),
            (OKABE_ITO_PALETTE[2], "s:"),
            (OKABE_ITO_PALETTE[4], "v--"),
        ]
        for idx_s, s in enumerate(reported_s):
            res_s = np.asarray(results[s]["res"], dtype=float)
            mask_s = (res_s[:-1] > 1e-13) & (res_s[1:] > 1e-14)
            xs, ys = res_s[:-1][mask_s], res_s[1:][mask_s]
            color, marker_line = rank_styles[idx_s % len(rank_styles)]
            ax2.loglog(
                xs,
                ys,
                marker_line,
                color=color,
                linewidth=1.9,
                markersize=5.5,
                label=rf"SMDEIM ROM ($s={s}$)",
            )
            all_x2.append(xs)
            all_y2.append(ys)

        # Reference lines: offset vertically from data curves so both slopes remain unobstructed
        y_floor = 0.3 * min(float(np.min(y)) for y in all_y2)
        c_slope2 = 0.15 * (yf[max(1, len(xf) - 3)] / (xf[max(1, len(xf) - 3)] ** 2))
        if len(xf) >= 3:
            anchor_q = max(1, len(xf) - 3)
            c_slope2 = 0.15 * (yf[anchor_q] / (xf[anchor_q] ** 2))
            r_min_q = max(float(xf.min()), float(np.sqrt(y_floor / c_slope2)))
            r_max_q = float(xf[max(1, anchor_q - 1)])
            r_q = np.logspace(np.log10(r_min_q), np.log10(r_max_q), 50)
            y_q = c_slope2 * (r_q**2)
            all_x2.append(r_q)
            all_y2.append(y_q)
            ax2.loglog(
                r_q,
                y_q,
                linestyle=(0, (1.5, 2.0)),
                color="0.15",
                linewidth=2.0,
                label="Slope 2 (quadratic)",
            )

        low_s = min(reported_s)
        res_low = np.asarray(results[low_s]["res"], dtype=float)
        mask_low = (res_low[:-1] > 1e-13) & (res_low[1:] > 1e-14)
        xl, yl = res_low[:-1][mask_low], res_low[1:][mask_low]
        if len(xl) >= 4:
            anchor_l = len(xl) - 2
            c_slope1 = 15.0 * (yl[anchor_l] / xl[anchor_l])
            r_min_l = max(float(xl.min()), 1e-8, y_floor / c_slope1)
            # Stop Slope 1 well left of the Slope-2/FOM crossing so reference lines never intersect
            r_cross = c_slope1 / (yf[max(1, len(xf) - 3)] / (xf[max(1, len(xf) - 3)] ** 2))
            r_max_l = min(float(xl[max(0, anchor_l - 1)]), 0.03 * r_cross)
            if r_max_l > r_min_l * 2.0:
                r_l = np.logspace(np.log10(r_min_l), np.log10(r_max_l), 50)
                y_l = c_slope1 * r_l
                all_x2.append(r_l)
                all_y2.append(y_l)
                ax2.loglog(
                    r_l,
                    y_l,
                    linestyle=(0, (6, 2, 1.5, 2)),
                    color="0.25",
                    linewidth=1.8,
                    label="Slope 1 (quasi-Newton)",
                )

        ax2.set_xlabel(r"Current residual $\|r_k\|_2$")
        ax2.set_ylabel(r"Next residual $\|r_{k+1}\|_2$")
        finalize_axes(ax2, np.concatenate(all_x2), np.concatenate(all_y2), x_log=True, y_log=True)
        ax2.legend(loc="upper left", fontsize=13, framealpha=0.9)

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
