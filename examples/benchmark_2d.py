"""2D parameterized benchmark reproducing Sections 3.2 and 3.4 of the SymDEIM manuscript.

Evaluates:
    f(x, y, mu1, mu2) = 1 / sqrt((x - mu1)^2 + (y - mu2)^2 + 0.1^2)
over [0.1, 0.9]^2 with mu in [-1, -0.01]^2, and verifies automated symbolic
Jacobians against analytic truth and finite-difference approximations.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import sympy as sp

from symdeim import SymDEIM


def f_numerical(xy: np.ndarray, mu1: float, mu2: float) -> np.ndarray:
    """Evaluate 2D benchmark kernel at coordinate rows (m, 2)."""
    return 1.0 / np.sqrt((xy[:, 0] - mu1) ** 2 + (xy[:, 1] - mu2) ** 2 + 0.1**2)


def df_dxy_analytic(xy: np.ndarray, mu1: float, mu2: float) -> np.ndarray:
    """Analytic spatial Jacobian df/d(x, y) of shape (m, 2)."""
    dx = xy[:, 0] - mu1
    dy = xy[:, 1] - mu2
    denom3 = (dx**2 + dy**2 + 0.1**2) ** 1.5
    return np.column_stack([-dx / denom3, -dy / denom3])


def run_benchmark(
    nx: int = 100,
    ny: int = 100,
    ell: int = 10,
    n_test: int = 225,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    rng = np.random.default_rng(42)
    x_1d = np.linspace(0.1, 0.9, nx)
    y_1d = np.linspace(0.1, 0.9, ny)
    xx, yy = np.meshgrid(x_1d, y_1d)
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    n = coords.shape[0]

    mu1_train = np.linspace(-1.0, -0.01, 15)
    mu2_train = np.linspace(-1.0, -0.01, 15)
    mu_pairs = np.array(np.meshgrid(mu1_train, mu2_train)).T.reshape(-1, 2)
    snapshots = np.column_stack([f_numerical(coords, float(m1), float(m2)) for m1, m2 in mu_pairs])

    u_full, svals, _ = np.linalg.svd(snapshots, full_matrices=False)
    u_basis = u_full[:, :ell]

    x_sym, y_sym, mu1_sym, mu2_sym = sp.symbols("x y mu1 mu2")
    f_expr = 1 / sp.sqrt((x_sym - mu1_sym) ** 2 + (y_sym - mu2_sym) ** 2 + sp.Float(0.1) ** 2)

    mu_tests = rng.uniform(-1.0, -0.01, size=(n_test, 2))
    f_truth = [f_numerical(coords, float(m1), float(m2)) for m1, m2 in mu_tests]

    print(f"2D Benchmark: n={n} ({nx}x{ny}), ell={ell}, n_train={len(mu_pairs)}, n_test={n_test}")
    print("-" * 78)
    print(f"{'Selector':<10} {'Method':<22} {'Rel. L2 Error (mean ± std)':<30} {'Time (ms)'}")
    print("-" * 78)

    qdeim_eval_f = None
    qdeim_eval_jac = None
    qdeim_obj = None

    for method_name, label in [("greedy", "Greedy"), ("qdeim", "QDEIM")]:
        deim = SymDEIM(basis=u_basis, method=method_name, coords=coords)
        eval_f, eval_jac = deim.compile(
            expr=f_expr,
            spatial_coords=[x_sym, y_sym],
            parameters=[mu1_sym, mu2_sym],
            wrt=[x_sym, y_sym],
            compute_jacobian=True,
            backend="numpy",
        )
        if method_name == "qdeim":
            qdeim_eval_f, qdeim_eval_jac, qdeim_obj = eval_f, eval_jac, deim

        _ = deim.reconstruct(eval_f(float(mu_tests[0, 0]), float(mu_tests[0, 1])))

        err_a, time_a = [], []
        for (m1, m2), f_ref in zip(mu_tests, f_truth):
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(eval_f(float(m1), float(m2)))
            time_a.append((time.perf_counter() - t0) * 1e3)
            err_a.append(np.linalg.norm(f_ref - f_approx) / np.linalg.norm(f_ref))

        coords_sel = coords[deim.indices]
        err_b, time_b = [], []
        for (m1, m2), f_ref in zip(mu_tests, f_truth):
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(f_numerical(coords_sel, float(m1), float(m2)))
            time_b.append((time.perf_counter() - t0) * 1e3)
            err_b.append(np.linalg.norm(f_ref - f_approx) / np.linalg.norm(f_ref))

        print(f"{label:<10} {'A (SymDEIM)':<22} {np.mean(err_a):.2e} ± {np.std(err_a):.1e}          {np.mean(time_a):.3f} ± {np.std(time_a):.3f}")
        print(f"{label:<10} {'B (Numerical)':<22} {np.mean(err_b):.2e} ± {np.std(err_b):.1e}          {np.mean(time_b):.3f} ± {np.std(time_b):.3f}")

    # Automated spatial Jacobian df/d(x, y) accuracy comparison
    assert qdeim_eval_f is not None and qdeim_eval_jac is not None and qdeim_obj is not None
    coords_sel = coords[qdeim_obj.indices]
    h = 1e-6
    dx_shift = np.array([h, 0.0])
    dy_shift = np.array([0.0, h])
    fwd_errs, cen_errs, sym_errs = [], [], []
    for m1, m2 in mu_tests:
        m1f, m2f = float(m1), float(m2)
        j_true = df_dxy_analytic(coords_sel, m1f, m2f)
        f0 = f_numerical(coords_sel, m1f, m2f)
        j_fwd = np.column_stack([
            (f_numerical(coords_sel + dx_shift, m1f, m2f) - f0) / h,
            (f_numerical(coords_sel + dy_shift, m1f, m2f) - f0) / h,
        ])
        j_cen = np.column_stack([
            (f_numerical(coords_sel + dx_shift, m1f, m2f) - f_numerical(coords_sel - dx_shift, m1f, m2f)) / (2.0 * h),
            (f_numerical(coords_sel + dy_shift, m1f, m2f) - f_numerical(coords_sel - dy_shift, m1f, m2f)) / (2.0 * h),
        ])
        j_sym = qdeim_eval_jac(m1f, m2f)
        norm_true = np.linalg.norm(j_true)
        fwd_errs.append(np.linalg.norm(j_fwd - j_true) / norm_true)
        cen_errs.append(np.linalg.norm(j_cen - j_true) / norm_true)
        sym_errs.append(np.linalg.norm(j_sym - j_true) / norm_true)

    print(f"\nSpatial Jacobian df/d(x, y) Verification vs Analytic Truth (QDEIM rows, {n_test} test runs):")
    print(f"  Forward FD (h={h:.0e}) : {np.mean(fwd_errs):.2e}")
    print(f"  Central FD (h={h:.0e}) : {np.mean(cen_errs):.2e}")
    print(f"  SymDEIM Symbolic      : {np.mean(sym_errs):.2e}")

    if plot or save_dir:
        import matplotlib.pyplot as plt
        from _plot_style import OKABE_ITO_PALETTE, configure_matplotlib, finalize_axes

        configure_matplotlib()
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        idx = np.arange(1, len(svals) + 1)
        ax.semilogy(idx, svals, "o-", color=OKABE_ITO_PALETTE[0], markersize=3.5, linewidth=1.5)
        ax.set_title("2D benchmark snapshot singular values")
        ax.set_xlabel("Mode index")
        ax.set_ylabel("Singular value")
        finalize_axes(ax, idx, svals, y_log=True, integer_x=True)
        fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, "benchmark_2d_sv.pdf")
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
