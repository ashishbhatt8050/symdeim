"""5D parameterized benchmark reproducing Example 1 of the SymDEIM manuscript.

Evaluates:
    f(x, mu) = 1 / sqrt(||x - mu||_2^2 + 0.1^2)
on [0.1, 0.9]^5 (Cartesian grid with 10^5 points) using a 60:40 split of
100 * d = 500 uniformly random parameter samples in [-1, -0.01]^5
(n_train = 300 snapshots, n_test = 200 unseen test runs) across QDEIM basis sizes
ell in {5, 10, 15, 20, 25}.

Also benchmarks:
1. Exact symbolic spatial Jacobian df/dx vs. Forward and Central finite differences
   across step sizes h in 10^{-11}..10^{-2} (without Hessian overhead).
2. Symbolic common subexpression elimination (``apply_cse``) operation counts.
3. Compiled online throughput for NumPy vs. Numba backends.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import sympy as sp

from symdeim import SymDEIM, apply_cse


def f_numerical(coords: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Evaluate 5D kernel at coordinate rows (m, d)."""
    dist_sq = np.sum((coords - mu) ** 2, axis=1)
    return 1.0 / np.sqrt(dist_sq + 0.1**2)


def df_dx_analytic(coords: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Exact spatial Jacobian df/dx of shape (m, d) for the 5D kernel."""
    diff = coords - mu
    denom3 = (np.sum(diff**2, axis=1, keepdims=True) + 0.1**2) ** 1.5
    return -diff / denom3


def _count_cse_ops(expr_mat: sp.Matrix) -> tuple[int, int, int]:
    """Return (raw_ops, cse_ops, num_subexprs) for a symbolic matrix."""
    raw_ops = int(sp.count_ops(expr_mat))
    repls, reduced = apply_cse(expr_mat)
    cse_ops = sum(int(sp.count_ops(sub)) for _, sub in repls) + sum(
        int(sp.count_ops(r)) for r in reduced
    )
    return raw_ops, cse_ops, len(repls)


def _time_single_call(fn, args_list: list[tuple[float, ...]], repeats: int = 5) -> list[float]:
    """Time per-call latency (ms) averaged over ``repeats`` sweeps for stable timing."""
    per_query_ms = [0.0] * len(args_list)
    for _ in range(repeats):
        for idx, args in enumerate(args_list):
            t0 = time.perf_counter()
            _ = fn(*args)
            per_query_ms[idx] += (time.perf_counter() - t0) * 1e3
    return [t / repeats for t in per_query_ms]


def run_benchmark(
    dim: int = 5,
    nx: int = 10,
    ell_values: tuple[int, ...] = (5, 10, 15, 20, 25),
    samples_per_dim: int = 100,
    train_fraction: float = 0.6,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    rng = np.random.default_rng(42)
    axis = np.linspace(0.1, 0.9, nx)
    mesh = np.meshgrid(*([axis] * dim), indexing="ij")
    coords = np.column_stack([m.ravel() for m in mesh])
    n = coords.shape[0]

    n_samples = samples_per_dim * dim
    n_train = int(round(train_fraction * n_samples))
    n_test = n_samples - n_train
    mu_all = rng.uniform(-1.0, -0.01, size=(n_samples, dim))
    mu_train = mu_all[:n_train]
    mu_tests = mu_all[n_train:]
    mu_args_list = [tuple(float(v) for v in m) for m in mu_tests]
    snapshots = np.column_stack([f_numerical(coords, m) for m in mu_train])

    u_full, _, _ = np.linalg.svd(snapshots, full_matrices=False)
    f_truth = [f_numerical(coords, m) for m in mu_tests]

    x_syms = sp.symbols(f"x_:{dim}")
    mu_syms = sp.symbols(f"mu_:{dim}")
    f_expr = 1 / sp.sqrt(sum((x_syms[k] - mu_syms[k]) ** 2 for k in range(dim)) + sp.Float(0.1) ** 2)

    try:
        import numba  # noqa: F401

        has_numba = True
    except ImportError:
        has_numba = False

    print(f"5D Benchmark (Study B): dim={dim}, n={n}, n_train={n_train}, n_test={n_test}")
    print("-" * 88)
    print(f"{'ell':<6} {'Method':<20} {'Rel. L2 Error (mean ± std)':<30} {'Time (ms)'}")
    print("-" * 88)

    hist_err_a, hist_err_b, hist_time_a, hist_time_b = [], [], [], []
    cse_stats: list[tuple[int, int, int, int]] = []
    backend_stats: list[tuple[int, float, float, float, float]] = []

    rep_deim = None
    rep_jac_np = None
    rep_jac_nb = None

    for ell in ell_values:
        deim = SymDEIM(basis=u_full[:, :ell], method="qdeim", coords=coords)

        t0_c = time.perf_counter()
        eval_f_np, eval_jac_np = deim.compile(
            expr=f_expr,
            spatial_coords=x_syms,
            parameters=mu_syms,
            wrt=x_syms,
            compute_jacobian=True,
            backend="numpy",
            cse=True,
        )
        t_comp_np = (time.perf_counter() - t0_c) * 1e3
        _ = eval_f_np(*mu_args_list[0])
        _ = eval_jac_np(*mu_args_list[0])

        raw_ops, cse_ops, n_sub = _count_cse_ops(deim.restricted_jacobian_expr)
        cse_stats.append((ell, raw_ops, cse_ops, n_sub))

        err_a, time_a = [], []
        for m_args, f_ref in zip(mu_args_list, f_truth):
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(eval_f_np(*m_args))
            time_a.append((time.perf_counter() - t0) * 1e3)
            err_a.append(np.linalg.norm(f_ref - f_approx) / np.linalg.norm(f_ref))

        coords_sel = coords[deim.indices]
        err_b, time_b = [], []
        for m, f_ref in zip(mu_tests, f_truth):
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(f_numerical(coords_sel, m))
            time_b.append((time.perf_counter() - t0) * 1e3)
            err_b.append(np.linalg.norm(f_ref - f_approx) / np.linalg.norm(f_ref))

        hist_err_a.append(err_a)
        hist_err_b.append(err_b)
        hist_time_a.append(time_a)
        hist_time_b.append(time_b)

        print(
            f"{ell:<6} {'A (SymDEIM)':<20} {np.mean(err_a):.2e} ± {np.std(err_a):.1e}          "
            f"{np.mean(time_a):.3f} ± {np.std(time_a):.3f}"
        )
        print(
            f"{ell:<6} {'B (Numerical)':<20} {np.mean(err_b):.2e} ± {np.std(err_b):.1e}          "
            f"{np.mean(time_b):.3f} ± {np.std(time_b):.3f}"
        )

        # Kernel throughput benchmark (f + spatial Jacobian evaluation, NumPy vs. Numba)
        t_j_np = float(np.mean(_time_single_call(eval_jac_np, mu_args_list, repeats=20)))
        t_j_nb = float("nan")
        t_comp_nb = float("nan")
        eval_jac_nb = None
        if has_numba:
            t0_nb = time.perf_counter()
            eval_f_nb, eval_jac_nb = deim.compile(
                expr=f_expr,
                spatial_coords=x_syms,
                parameters=mu_syms,
                wrt=x_syms,
                compute_jacobian=True,
                backend="numba",
                cse=True,
            )
            _ = eval_f_nb(*mu_args_list[0])
            _ = eval_jac_nb(*mu_args_list[0])
            t_comp_nb = (time.perf_counter() - t0_nb) * 1e3
            t_j_nb = float(np.mean(_time_single_call(eval_jac_nb, mu_args_list, repeats=20)))

        backend_stats.append((ell, t_comp_np, t_comp_nb, t_j_np, t_j_nb))
        if ell == ell_values[-1]:
            rep_deim = deim
            rep_jac_np = eval_jac_np
            rep_jac_nb = eval_jac_nb

    # 2. CSE Op-Count Reduction & Backend Throughput Table
    print("\nCSE Ablation & Jacobian Kernel Throughput (df/dx, shape = (ell, 5)):")
    print("-" * 88)
    print(
        f"{'ell':<6} {'Raw ops':<10} {'CSE ops':<10} {'Subexprs':<10} "
        f"{'Reduction':<12} {'NumPy J (ms)':<15} {'Numba J (ms)'}"
    )
    print("-" * 88)
    for (ell, raw_ops, cse_ops, n_sub), (_, _, _, t_np, t_nb) in zip(cse_stats, backend_stats):
        red_pct = 100.0 * (1.0 - cse_ops / max(raw_ops, 1))
        print(
            f"{ell:<6} {raw_ops:<10} {cse_ops:<10} {n_sub:<10} "
            f"{red_pct:>5.1f}%       {t_np:<15.4f} {t_nb:.4f}"
        )

    # 3. Exact Symbolic vs. Forward/Central FD Spatial Jacobian across step sizes h
    assert rep_deim is not None and rep_jac_np is not None
    coords_sel = coords[rep_deim.indices]
    j_truth_all = [df_dx_analytic(coords_sel, m) for m in mu_tests]
    j_norms = [float(np.linalg.norm(jt)) for jt in j_truth_all]

    h_values = tuple(10.0**p for p in range(-11, -1))
    fwd_means, cen_means = [], []

    def _eval_fd_jacobian(m_vec: np.ndarray, h: float, central: bool) -> np.ndarray:
        j_fd = np.empty((rep_deim.ell, dim), dtype=float)
        f0 = None if central else f_numerical(coords_sel, m_vec)
        for k in range(dim):
            shift = np.zeros(dim, dtype=float)
            shift[k] = h
            if central:
                j_fd[:, k] = (
                    f_numerical(coords_sel + shift, m_vec)
                    - f_numerical(coords_sel - shift, m_vec)
                ) / (2.0 * h)
            else:
                assert f0 is not None
                j_fd[:, k] = (f_numerical(coords_sel + shift, m_vec) - f0) / h
        return j_fd

    print(
        f"\nSpatial Jacobian df/dx Verification vs. Analytic Truth "
        f"(ell={rep_deim.ell}, d={dim}, n_test={n_test}):"
    )
    print("-" * 88)
    print(f"{'Step h':<12} {'Forward FD Rel Err':<26} {'Central FD Rel Err'}")
    print("-" * 88)
    for h in h_values:
        fwd_errs, cen_errs = [], []
        for m, jt, jn in zip(mu_tests, j_truth_all, j_norms):
            j_fwd = _eval_fd_jacobian(m, h, central=False)
            j_cen = _eval_fd_jacobian(m, h, central=True)
            fwd_errs.append(float(np.linalg.norm(j_fwd - jt) / jn))
            cen_errs.append(float(np.linalg.norm(j_cen - jt) / jn))
        fwd_m = float(np.mean(fwd_errs))
        cen_m = float(np.mean(cen_errs))
        fwd_means.append(fwd_m)
        cen_means.append(cen_m)
        print(f"{h:<12.0e} {fwd_m:.3e} ± {np.std(fwd_errs):.1e}        {cen_m:.3e} ± {np.std(cen_errs):.1e}")

    def _time_fd(central: bool) -> float:
        times = []
        for m in mu_tests:
            t0 = time.perf_counter()
            _ = _eval_fd_jacobian(m, 1e-6, central=central)
            times.append((time.perf_counter() - t0) * 1e3)
        return float(np.mean(times))

    sym_np_errs = [
        float(np.linalg.norm(rep_jac_np(*m_args) - jt) / jn)
        for m_args, jt, jn in zip(mu_args_list, j_truth_all, j_norms)
    ]
    sym_np_mean = float(np.mean(sym_np_errs))
    t_fwd_ms = _time_fd(central=False)
    t_cen_ms = _time_fd(central=True)
    t_sym_np_ms = backend_stats[-1][3]
    t_sym_nb_ms = backend_stats[-1][4]

    print("-" * 88)
    print(
        f"SymDEIM Symbolic (NumPy) : {sym_np_mean:.3e} ± {np.std(sym_np_errs):.1e}  |  "
        f"Time={t_sym_np_ms:.4f} ms vs. Forward FD={t_fwd_ms:.4f} ms, Central FD={t_cen_ms:.4f} ms"
    )
    if rep_jac_nb is not None:
        sym_nb_errs = [
            float(np.linalg.norm(rep_jac_nb(*m_args) - jt) / jn)
            for m_args, jt, jn in zip(mu_args_list, j_truth_all, j_norms)
        ]
        print(
            f"SymDEIM Symbolic (Numba) : {np.mean(sym_nb_errs):.3e} ± {np.std(sym_nb_errs):.1e}  |  "
            f"Time={t_sym_nb_ms:.4f} ms"
        )

    if plot or save_dir:
        import math
        import matplotlib.pyplot as plt
        from _plot_style import (
            OKABE_ITO_PALETTE,
            _adjust_linear_axis,
            _adjust_log_axis,
            configure_matplotlib,
            finalize_axes,
        )

        configure_matplotlib()
        plt.rcParams.update(
            {
                "font.size": 16,
                "axes.titlesize": 17,
                "axes.labelsize": 16,
                "legend.fontsize": 13.5,
                "xtick.labelsize": 15,
                "ytick.labelsize": 15,
            }
        )
        mean_err_a = [float(np.mean(e)) for e in hist_err_a]
        mean_err_b = [float(np.mean(e)) for e in hist_err_b]
        mean_time_a = [float(np.mean(t)) for t in hist_time_a]
        mean_time_b = [float(np.mean(t)) for t in hist_time_b]

        # Figure 1: Existing 5D error and online evaluation time scaling
        fig1, ax1 = plt.subplots(figsize=(6.8, 4.9))
        ax1.semilogy(
            ell_values,
            mean_err_a,
            "o-",
            color=OKABE_ITO_PALETTE[0],
            linewidth=2,
            label="Method A (SymDEIM) error",
        )
        ax1.semilogy(
            ell_values,
            mean_err_b,
            "s--",
            color=OKABE_ITO_PALETTE[1],
            linewidth=2,
            label="Method B (numerical) error",
        )
        ax1.set_xlabel(r"Reduced dimension ($\ell$)")
        ax1.set_ylabel(r"Mean relative $L_2$ error")
        finalize_axes(
            ax1, ell_values, mean_err_a + mean_err_b, y_log=True, explicit_xticks=ell_values
        )
        # Add clean margins so extreme markers stay inside axes spines
        xt = np.asarray(ell_values, dtype=float)
        ax1.set_xlim(xt[0] - 0.06 * (xt[-1] - xt[0]), xt[-1] + 0.06 * (xt[-1] - xt[0]))
        y1_lo, y1_hi = ax1.get_ylim()
        y1_pmin, y1_pmax = math.log10(y1_lo), math.log10(y1_hi)
        ax1.set_ylim(10.0 ** (y1_pmin - 0.18), 10.0 ** (y1_pmax + 0.18))

        ax2 = ax1.twinx()
        ax2.plot(
            ell_values,
            mean_time_a,
            "^:",
            color=OKABE_ITO_PALETTE[2],
            linewidth=2,
            label="Method A (SymDEIM) time",
        )
        ax2.plot(
            ell_values,
            mean_time_b,
            "d-.",
            color=OKABE_ITO_PALETTE[3],
            linewidth=2,
            label="Method B (numerical) time",
        )
        ax2.set_ylabel("Mean online time (ms)")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.tick_params(axis="y", direction="out")
        _adjust_linear_axis(
            ax2, np.asarray(mean_time_a + mean_time_b, dtype=float), "y"
        )
        y2_lo, y2_hi = ax2.get_ylim()
        y2_span = y2_hi - y2_lo
        ax2.set_ylim(y2_lo - 0.04 * y2_span, y2_hi + 0.04 * y2_span)

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            columnspacing=0.65,
            handlelength=1.4,
            handletextpad=0.4,
            framealpha=0.9,
        )
        fig1.tight_layout()

        # Figure 2: Finite-difference spatial Jacobian V-curve across step sizes h
        fig2, ax_j = plt.subplots(figsize=(6.8, 4.9))
        h_arr = np.asarray(h_values, dtype=float)
        ax_j.loglog(
            h_arr,
            fwd_means,
            "s--",
            color=OKABE_ITO_PALETTE[1],
            linewidth=2.2,
            markersize=6.5,
            label="Forward FD",
        )
        ax_j.loglog(
            h_arr,
            cen_means,
            "^:",
            color=OKABE_ITO_PALETTE[2],
            linewidth=2.2,
            markersize=7.0,
            label="Central FD",
        )
        ax_j.set_xlabel(r"Finite-difference step size ($h$)")
        ax_j.set_ylabel("Mean relative Frobenius error")
        yj_vals = np.concatenate([fwd_means, cen_means])
        finalize_axes(ax_j, h_arr, yj_vals, x_log=True, y_log=True)
        # Ensure outer ticks span the full data range before padding log-scale margins
        _adjust_log_axis(ax_j, h_arr, "x", max_ticks=4)
        _adjust_log_axis(ax_j, yj_vals, "y", max_ticks=4)
        for getter, setter in ((ax_j.get_xlim, ax_j.set_xlim), (ax_j.get_ylim, ax_j.set_ylim)):
            lo, hi = getter()
            pad = 0.05 * (math.log10(hi) - math.log10(lo))
            setter(10.0 ** (math.log10(lo) - pad), 10.0 ** (math.log10(hi) + pad))

        ax_j.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            framealpha=0.9,
        )
        fig2.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path1 = os.path.join(save_dir, "benchmark_5d_scaling.pdf")
            out_path2 = os.path.join(save_dir, "benchmark_5d_jacobian.pdf")
            fig1.savefig(out_path1, bbox_inches="tight")
            fig2.savefig(out_path2, bbox_inches="tight")
            print(f"Saved figure: {out_path1}")
            print(f"Saved figure: {out_path2}")
        if plot:
            plt.show()
        else:
            plt.close(fig1)
            plt.close(fig2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=10, help="Grid points per dimension.")
    parser.add_argument("--plot", action="store_true", help="Display benchmark plots.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save PDF figures.")
    args = parser.parse_args()
    run_benchmark(nx=args.nx, plot=args.plot, save_dir=args.save_dir)
