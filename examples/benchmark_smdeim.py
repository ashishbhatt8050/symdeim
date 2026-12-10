"""Sparse Matrix DEIM (SMDEIM) benchmark on a parametric 1D nonlinear PDE Jacobian.

Reproduces the Section 3.2 SMDEIM scaling study on n = 100 interior grid points
(full = 10,000, nnz = 298) using a 60:40 split of 100 * d = 100 uniformly random
parameter samples mu in [0.5, 8.0] (n_train = 60, n_test = 40) across SMDEIM
basis sizes ell in {5, 10, 15, 20, 25}. Demonstrates symbolic sparse Jacobian
extraction (``symbolic_sparse_jacobian``), SMDEIM entry selection
(``SparseMatrixDEIM``), automatic ``free_symbols`` stencil discovery, and
CSE-compiled evaluation.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import sympy as sp

from symdeim import SparseMatrixDEIM, symbolic_sparse_jacobian


def _eval_exact_sparse_jacobian(u: np.ndarray, mu: float, h: float, nu: float) -> np.ndarray:
    """Reference dense-assembled Jacobian for -nu*u'' + u*u' + mu*u^3."""
    n = len(u)
    j = np.zeros((n, n), dtype=float)
    for i in range(n):
        j[i, i] = 2.0 * nu / (h**2) + 3.0 * mu * (u[i] ** 2)
        u_left = u[i - 1] if i > 0 else 0.0
        u_right = u[i + 1] if i < n - 1 else 0.0
        j[i, i] += (u_right - u_left) / (2.0 * h)
        if i > 0:
            j[i, i - 1] = -nu / (h**2) - u[i] / (2.0 * h)
        if i < n - 1:
            j[i, i + 1] = -nu / (h**2) + u[i] / (2.0 * h)
    return j


def run_benchmark(
    n: int = 100,
    nu: float = 0.25,
    ell_values: tuple[int, ...] = (5, 10, 15, 20, 25),
    samples_per_dim: int = 100,
    train_fraction: float = 0.6,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    rng = np.random.default_rng(42)
    h = 1.0 / (n + 1)
    x_grid = np.linspace(h, 1.0 - h, n)

    u_syms = sp.symbols(f"u_:{n}")
    mu_sym = sp.Symbol("mu")
    expr = []
    for i in range(n):
        u_left = u_syms[i - 1] if i > 0 else 0
        u_right = u_syms[i + 1] if i < n - 1 else 0
        expr.append(
            nu * (2 * u_syms[i] - u_left - u_right) / (h**2)
            + u_syms[i] * (u_right - u_left) / (2 * h)
            + mu_sym * u_syms[i] ** 3
        )

    t0 = time.perf_counter()
    nz_rows, nz_cols, nz_exprs, shape = symbolic_sparse_jacobian(expr, u_syms)
    t_sym = (time.perf_counter() - t0) * 1e3
    nnz = len(nz_exprs)

    dim = 1
    n_samples = samples_per_dim * dim
    n_train = int(round(train_fraction * n_samples))
    n_test = n_samples - n_train
    mu_all = rng.uniform(0.5, 8.0, size=n_samples)
    mu_train = mu_all[:n_train]
    mu_tests = mu_all[n_train:]

    # Snapshot matrix of nonzero Jacobian entries over smooth parametric states
    nz_snapshots = []
    for m_val in mu_train:
        u_snap = np.sin(np.pi * x_grid) * (1.0 + 0.2 * np.cos(float(m_val) * np.pi * x_grid))
        j_ref = _eval_exact_sparse_jacobian(u_snap, float(m_val), h, nu)
        nz_snapshots.append(j_ref[nz_rows, nz_cols])
    u_pod, _, _ = np.linalg.svd(np.column_stack(nz_snapshots), full_matrices=False)

    test_cases = [
        (
            np.sin(np.pi * x_grid) * (1.0 + 0.2 * np.cos(float(m) * np.pi * x_grid)),
            float(m),
        )
        for m in mu_tests
    ]
    j_truth = [_eval_exact_sparse_jacobian(u_t, m_t, h, nu) for u_t, m_t in test_cases]

    print(
        f"Sparse Matrix DEIM Benchmark: n={n}, full={n*n}, nnz={nnz} "
        f"(symbolic sparse diff={t_sym:.1f} ms), n_train={n_train}, n_test={n_test}"
    )
    print("-" * 78)
    print(f"{'ell':<6} {'Stencil':<10} {'Rel. Frobenius Error (mean ± std)':<35} {'Time (ms)'}")
    print("-" * 78)

    mean_errs, mean_times = [], []
    for ell in ell_values:
        smdeim = SparseMatrixDEIM(
            basis=u_pod[:, :ell],
            nz_rows=nz_rows,
            nz_cols=nz_cols,
            shape=shape,
            method="qdeim",
        )
        eval_entries = smdeim.compile(
            nz_exprs, state_vars=u_syms, parameters=[mu_sym], backend="numpy"
        )
        _ = smdeim.reconstruct(eval_entries(test_cases[0][0], test_cases[0][1]))

        errs, times = [], []
        for (u_t, m_t), j_ref in zip(test_cases, j_truth):
            t_start = time.perf_counter()
            j_approx = smdeim.reconstruct(eval_entries(u_t, m_t))
            times.append((time.perf_counter() - t_start) * 1e3)
            errs.append(np.linalg.norm(j_ref - j_approx.toarray()) / np.linalg.norm(j_ref))

        mean_errs.append(float(np.mean(errs)))
        mean_times.append(float(np.mean(times)))
        stencil_len = len(smdeim.source_dofs) if smdeim.source_dofs is not None else 0
        print(
            f"{ell:<6} {stencil_len:<10} {np.mean(errs):.2e} ± {np.std(errs):.1e}               "
            f"{np.mean(times):.3f} ± {np.std(times):.3f}"
        )

    if plot or save_dir:
        import math
        import matplotlib.pyplot as plt
        from _plot_style import (
            OKABE_ITO_PALETTE,
            _adjust_linear_axis,
            configure_matplotlib,
            finalize_axes,
        )

        configure_matplotlib()
        plt.rcParams.update(
            {
                "font.size": 14,
                "axes.titlesize": 15,
                "axes.labelsize": 14,
                "legend.fontsize": 12,
                "xtick.labelsize": 13,
                "ytick.labelsize": 13,
            }
        )
        fig, ax1 = plt.subplots(figsize=(6.4, 4.5))
        ax1.semilogy(
            ell_values,
            mean_errs,
            "o-",
            color=OKABE_ITO_PALETTE[0],
            linewidth=2,
            label="Mean relative Frobenius error",
        )
        ax1.set_xlabel(r"SMDEIM basis dimension ($\ell$)")
        ax1.set_ylabel("Mean relative Frobenius error", color=OKABE_ITO_PALETTE[0])
        ax1.tick_params(axis="y", colors=OKABE_ITO_PALETTE[0])
        finalize_axes(ax1, ell_values, mean_errs, y_log=True, explicit_xticks=ell_values)
        xt = np.asarray(ell_values, dtype=float)
        ax1.set_xlim(xt[0] - 0.06 * (xt[-1] - xt[0]), xt[-1] + 0.06 * (xt[-1] - xt[0]))
        y1_lo, y1_hi = ax1.get_ylim()
        y1_pmin, y1_hi_log = math.log10(y1_lo), math.log10(y1_hi)
        ax1.set_ylim(10.0 ** (y1_pmin - 0.35), 10.0 ** (y1_hi_log + 0.35))

        ax2 = ax1.twinx()
        ax2.plot(
            ell_values,
            mean_times,
            "s--",
            color=OKABE_ITO_PALETTE[1],
            linewidth=2,
            label="Mean online time",
        )
        ax2.set_ylabel("Mean online time (ms)", color=OKABE_ITO_PALETTE[1])
        ax2.tick_params(axis="y", direction="out", colors=OKABE_ITO_PALETTE[1])
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        _adjust_linear_axis(ax2, np.asarray(mean_times, dtype=float), "y")
        y2_lo, y2_hi = ax2.get_ylim()
        y2_span = y2_hi - y2_lo
        ax2.set_ylim(y2_lo - 0.04 * y2_span, y2_hi + 0.04 * y2_span)

        fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, "benchmark_smdeim.pdf")
            fig.savefig(out_path, bbox_inches="tight")
            print(f"Saved figure: {out_path}")
        if plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Display SMDEIM scaling plots.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save PDF figure.")
    args = parser.parse_args()
    run_benchmark(plot=args.plot, save_dir=args.save_dir)
