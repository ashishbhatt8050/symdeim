"""5D parameterized benchmark reproducing Section 3.1 of the SymDEIM manuscript.

Evaluates:
    f(x, mu) = 1 / sqrt(||x - mu||_2^2 + 0.1^2)
on [0.1, 0.9]^5 (Cartesian grid with 10^5 points) using a 60:40 split of
100 * d = 500 uniformly random parameter samples in [-1, -0.01]^5
(n_train = 300 snapshots, n_test = 200 unseen test runs) across QDEIM basis sizes
ell in {5, 10, 15, 20, 25}.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import sympy as sp

from symdeim import SymDEIM


def f_numerical(coords: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Evaluate 5D kernel at coordinate rows (m, d)."""
    dist_sq = np.sum((coords - mu) ** 2, axis=1)
    return 1.0 / np.sqrt(dist_sq + 0.1**2)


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
    snapshots = np.column_stack([f_numerical(coords, m) for m in mu_train])

    u_full, _, _ = np.linalg.svd(snapshots, full_matrices=False)
    f_truth = [f_numerical(coords, m) for m in mu_tests]

    x_syms = sp.symbols(f"x_:{dim}")
    mu_syms = sp.symbols(f"mu_:{dim}")
    f_expr = 1 / sp.sqrt(sum((x_syms[k] - mu_syms[k]) ** 2 for k in range(dim)) + sp.Float(0.1) ** 2)

    print(f"5D Benchmark: dim={dim}, n={n}, n_train={n_train}, n_test={n_test}")
    print("-" * 78)
    print(f"{'ell':<6} {'Method':<20} {'Rel. L2 Error (mean ± std)':<30} {'Time (ms)'}")
    print("-" * 78)

    hist_err_a, hist_err_b, hist_time_a, hist_time_b = [], [], [], []

    for ell in ell_values:
        deim = SymDEIM(basis=u_full[:, :ell], method="qdeim", coords=coords)
        eval_f = deim.compile(
            expr=f_expr,
            spatial_coords=x_syms,
            parameters=mu_syms,
            backend="numpy",
        )
        _ = deim.reconstruct(eval_f(*mu_tests[0].tolist()))

        err_a, time_a = [], []
        for m, f_ref in zip(mu_tests, f_truth):
            m_args = [float(v) for v in m]
            t0 = time.perf_counter()
            f_approx = deim.reconstruct(eval_f(*m_args))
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

        print(f"{ell:<6} {'A (SymDEIM)':<20} {np.mean(err_a):.2e} ± {np.std(err_a):.1e}          {np.mean(time_a):.3f} ± {np.std(time_a):.3f}")
        print(f"{ell:<6} {'B (Numerical)':<20} {np.mean(err_b):.2e} ± {np.std(err_b):.1e}          {np.mean(time_b):.3f} ± {np.std(time_b):.3f}")

    if plot or save_dir:
        import matplotlib.pyplot as plt
        from _plot_style import (
            OKABE_ITO_PALETTE,
            _adjust_linear_axis,
            configure_matplotlib,
            finalize_axes,
        )

        configure_matplotlib()
        mean_err_a = [np.mean(e) for e in hist_err_a]
        mean_err_b = [np.mean(e) for e in hist_err_b]
        mean_time_a = [np.mean(t) for t in hist_time_a]
        mean_time_b = [np.mean(t) for t in hist_time_b]

        fig, ax1 = plt.subplots(figsize=(6.4, 4.5))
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

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            framealpha=0.9,
        )

        fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, "benchmark_5d_scaling.pdf")
            fig.savefig(out_path, bbox_inches="tight")
            print(f"Saved figure: {out_path}")
        if plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=10, help="Grid points per dimension.")
    parser.add_argument("--plot", action="store_true", help="Display error and timing scaling plots.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save PDF figure.")
    args = parser.parse_args()
    run_benchmark(nx=args.nx, plot=args.plot, save_dir=args.save_dir)
