"""1D scalar benchmark reproducing Section 3.1 of the SymDEIM manuscript.

Compares SymDEIM symbolic compiled evaluation (Method A) against traditional
numerical index slicing (Method B) for Greedy DEIM and QDEIM on:
    f(x, mu) = (1 - x) * cos(3 * pi * mu * (x + 1)) * exp(-(1 + x) * mu)
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import sympy as sp

from symdeim import SymDEIM


def f_numerical(x_vals: np.ndarray, mu: float) -> np.ndarray:
    """Reference NumPy evaluation of the 1D parameterized benchmark."""
    return (1.0 - x_vals) * np.cos(3.0 * np.pi * mu * (x_vals + 1.0)) * np.exp(-(1.0 + x_vals) * mu)


def run_benchmark(
    n: int = 50_000,
    ell: int = 10,
    n_train: int = 51,
    n_test: int = 225,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    rng = np.random.default_rng(42)
    x_grid = np.linspace(-1.0, 1.0, n)
    mu_train = np.linspace(1.0, np.pi, n_train)

    snapshots = np.column_stack([f_numerical(x_grid, float(m)) for m in mu_train])
    u_full, svals, _ = np.linalg.svd(snapshots, full_matrices=False)
    u_basis = u_full[:, :ell]

    x_sym, mu_sym = sp.symbols("x mu")
    f_expr = (1 - x_sym) * sp.cos(3 * sp.pi * mu_sym * (x_sym + 1)) * sp.exp(-(1 + x_sym) * mu_sym)

    mu_tests = rng.uniform(1.0, np.pi, size=n_test)
    f_truth = [f_numerical(x_grid, float(m)) for m in mu_tests]

    print(f"1D Benchmark: n={n}, ell={ell}, n_train={n_train}, n_test={n_test}")
    print("-" * 78)
    print(f"{'Selector':<10} {'Method':<22} {'Rel. L2 Error (mean ± std)':<30} {'Time (ms)'}")
    print("-" * 78)

    for method_name, label in [("greedy", "Greedy"), ("qdeim", "QDEIM")]:
        deim = SymDEIM(basis=u_basis, method=method_name, coords=x_grid)
        eval_f, eval_jac = deim.compile(
            expr=f_expr,
            spatial_coords=[x_sym],
            parameters=[mu_sym],
            compute_jacobian=True,
            backend="numpy",
        )
        # Warmup JIT/cache
        _ = deim.reconstruct(eval_f(float(mu_tests[0])))

        # Method A: SymDEIM compiled evaluation
        err_a, time_a = [], []
        for m, f_ref in zip(mu_tests, f_truth):
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(eval_f(float(m)))
            time_a.append((time.perf_counter() - t0) * 1e3)
            err_a.append(np.linalg.norm(f_ref - f_approx) / np.linalg.norm(f_ref))

        # Method B: Traditional numerical index slicing
        x_sel = x_grid[deim.indices]
        err_b, time_b = [], []
        for m, f_ref in zip(mu_tests, f_truth):
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(f_numerical(x_sel, float(m)))
            time_b.append((time.perf_counter() - t0) * 1e3)
            err_b.append(np.linalg.norm(f_ref - f_approx) / np.linalg.norm(f_ref))

        print(f"{label:<10} {'A (SymDEIM)':<22} {np.mean(err_a):.2e} ± {np.std(err_a):.1e}          {np.mean(time_a):.3f} ± {np.std(time_a):.3f}")
        print(f"{label:<10} {'B (Numerical)':<22} {np.mean(err_b):.2e} ± {np.std(err_b):.1e}          {np.mean(time_b):.3f} ± {np.std(time_b):.3f}")

    # Verify automated Jacobian at a sample point
    mu_sample = 2.15
    df_dmu_exact = sp.lambdify([x_sym, mu_sym], sp.diff(f_expr, mu_sym), "numpy")(x_grid[deim.indices], mu_sample)
    jac_err = np.linalg.norm(eval_jac(mu_sample)[:, 0] - df_dmu_exact) / np.linalg.norm(df_dmu_exact)
    print("-" * 78)
    print(f"Row-restricted symbolic Jacobian relative error at mu={mu_sample}: {jac_err:.2e}")

    if plot or save_dir:
        import matplotlib.pyplot as plt
        from _plot_style import OKABE_ITO_PALETTE, configure_matplotlib, finalize_axes

        configure_matplotlib()
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        idx = np.arange(1, len(svals) + 1)
        ax.semilogy(idx, svals, "o-", color=OKABE_ITO_PALETTE[0], markersize=4, linewidth=1.5)
        ax.set_title("1D benchmark snapshot singular values")
        ax.set_xlabel("Mode index")
        ax.set_ylabel("Singular value")
        finalize_axes(ax, idx, svals, y_log=True, integer_x=True)
        fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, "benchmark_1d_sv.pdf")
            fig.savefig(out_path, bbox_inches="tight")
            print(f"Saved figure: {out_path}")
        if plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Display singular value plot.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save PDF figure.")
    args = parser.parse_args()
    run_benchmark(plot=args.plot, save_dir=args.save_dir)
