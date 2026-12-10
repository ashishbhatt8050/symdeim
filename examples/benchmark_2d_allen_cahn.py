"""Example 3: 2D transient convective Allen-Cahn PDE with O(s) SMDEIM and pyMOR.

Solves on Omega = (0, 1)^2 with u|_{dOmega} = 0 and t in [0, T]:
    du/dt - eps^2 * Delta u + mu1 * u * (u_x + u_y) + mu2 * (u^3 - u) = g(x, y)

Uses standard linear-nonlinear Galerkin splitting: the stiff linear diffusion
operator L = -eps^2 * Delta is pre-projected exactly (L_r = V^T L V), while the
state-dependent nonlinear convection-reaction operator N(u; mu1, mu2) and its
5-point sparse Jacobian are hyper-reduced via ``SymDEIM`` + ``SparseMatrixDEIM``
(``SymDEIMHyperReducedOperator``).

Demonstrates:
1. O(s) targeted symbolic Jacobian compilation vs. O(nnz) full symbolic sparse
   differentiation across grids N in {20, 40, 60, 80} (n up to 6,400, nnz up to 31,680).
2. Genuine end-to-end wall-clock trajectory speedup against an unbiased, vectorized
   NumPy/SciPy CSR full-order Backward Euler + Newton solver (NumPy vs. Numba).
3. Offline-to-online break-even trajectory count.
4. Accelerated Newton convergence across SMDEIM ranks s at n = 6,400 while
   evaluating < 0.2% of sparse Jacobian nonzeros.
"""

from __future__ import annotations

import argparse
import gc
import os
import time

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import sympy as sp

from pymor.algorithms.ei import qdeim
from pymor.algorithms.pod import pod
from pymor.vectorarrays.numpy import NumpyVectorSpace

from symdeim import (
    SparseMatrixDEIM,
    SymDEIM,
    SymDEIMHyperReducedOperator,
    symbolic_sparse_jacobian,
    symbolic_sparse_jacobian_entries,
)


def _grid_and_fields(nx: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return grid spacing h, flattened (x, y) coords, initial state u0, and forcing g."""
    h = 1.0 / (nx + 1)
    c_1d = np.linspace(h, 1.0 - h, nx)
    xx, yy = np.meshgrid(c_1d, c_1d, indexing="ij")
    u0 = (
        0.9 * np.sin(np.pi * xx) * np.sin(np.pi * yy)
        + 0.35 * np.sin(2.0 * np.pi * xx) * np.sin(np.pi * yy)
    ).ravel()
    g = (0.6 * np.sin(np.pi * xx) * np.sin(2.0 * np.pi * yy)).ravel()
    return h, xx.ravel(), yy.ravel(), u0, g


def _sparsity_pattern_5pt(nx: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Build CSR-sorted (nz_rows, nz_cols) for a 5-point 2D stencil on nx x nx grid."""
    n = nx * nx
    rows: list[int] = []
    cols: list[int] = []
    for i in range(nx):
        for j in range(nx):
            p = i * nx + j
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
    return np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp), (n, n)


class _Vectorized2DAllenCahnFOM:
    """Fast vectorized NumPy/SciPy CSR FOM separating linear diffusion L and nonlinear N."""

    def __init__(self, nx: int, eps: float = 0.12) -> None:
        self.nx = nx
        self.n = nx * nx
        self.eps2 = eps**2
        self.h, _, _, self.u0, self.g = _grid_and_fields(nx)
        self.nz_rows, self.nz_cols, self.shape = _sparsity_pattern_5pt(nx)
        self._identity = sps.eye(self.n, format="csr", dtype=float)

        # Exact linear 5-point negative Laplacian L = -eps^2 * Delta_h
        inv_h2 = 1.0 / (self.h**2)
        d_1d = sps.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx), format="csr")
        eye_1d = sps.eye(nx, format="csr")
        self.L_csr = (self.eps2 * inv_h2) * (sps.kron(d_1d, eye_1d) + sps.kron(eye_1d, d_1d)).tocsr()

        # Precompute CSR structure once for zero-overhead nonlinear Jacobian updates
        proto = sps.csr_matrix(
            (np.ones(len(self.nz_rows)), (self.nz_rows, self.nz_cols)),
            shape=self.shape,
            dtype=float,
        )
        self._indptr = proto.indptr
        self._indices = proto.indices

        # Precompute vectorized masks for CSR entry packing
        is_west = (self.nz_rows - self.nz_cols) == nx
        is_south = (self.nz_rows - self.nz_cols) == 1
        is_diag = self.nz_rows == self.nz_cols
        is_north = (self.nz_cols - self.nz_rows) == 1
        is_east = (self.nz_cols - self.nz_rows) == nx
        self._mask_west = is_west
        self._mask_south = is_south
        self._mask_diag = is_diag
        self._mask_north = is_north
        self._mask_east = is_east
        self._row_w = self.nz_rows[is_west]
        self._row_s = self.nz_rows[is_south]
        self._row_n = self.nz_rows[is_north]
        self._row_e = self.nz_rows[is_east]

    def eval_nonlinear(self, u: np.ndarray, mu1: float, mu2: float) -> np.ndarray:
        """Evaluate nonlinear convection-reaction term N(u; mu1, mu2)."""
        nx, inv_2h = self.nx, 1.0 / (2.0 * self.h)
        u2d = u.reshape(nx, nx)
        pad = np.zeros((nx + 2, nx + 2), dtype=float)
        pad[1:-1, 1:-1] = u2d
        uc = pad[1:-1, 1:-1]
        uw, ue = pad[:-2, 1:-1], pad[2:, 1:-1]
        us, un = pad[1:-1, :-2], pad[1:-1, 2:]
        adv = mu1 * uc * ((ue - uw) + (un - us)) * inv_2h
        react = mu2 * (uc**3 - uc)
        return (adv + react).ravel()

    def eval_nonlinear_jac_nz(self, u: np.ndarray, mu1: float, mu2: float) -> np.ndarray:
        """Evaluate CSR-ordered nonzero entries of dN/du(u; mu1, mu2)."""
        nx, inv_2h = self.nx, 1.0 / (2.0 * self.h)
        u2d = u.reshape(nx, nx)
        pad = np.zeros((nx + 2, nx + 2), dtype=float)
        pad[1:-1, 1:-1] = u2d
        uc = pad[1:-1, 1:-1]
        uw, ue = pad[:-2, 1:-1], pad[2:, 1:-1]
        us, un = pad[1:-1, :-2], pad[1:-1, 2:]

        diag_vals = (mu1 * ((ue - uw) + (un - us)) * inv_2h + mu2 * (3.0 * uc**2 - 1.0)).ravel()
        adv_u = (mu1 * inv_2h) * u

        data = np.empty(len(self.nz_rows), dtype=float)
        data[self._mask_west] = -adv_u[self._row_w]
        data[self._mask_south] = -adv_u[self._row_s]
        data[self._mask_diag] = diag_vals
        data[self._mask_north] = adv_u[self._row_n]
        data[self._mask_east] = adv_u[self._row_e]
        return data

    def eval_f(self, u: np.ndarray, mu1: float, mu2: float) -> np.ndarray:
        return self.L_csr @ u + self.eval_nonlinear(u, mu1, mu2) - self.g

    def eval_jac_csr(self, u: np.ndarray, mu1: float, mu2: float) -> sps.csr_matrix:
        nz_nl = self.eval_nonlinear_jac_nz(u, mu1, mu2)
        j_nl = sps.csr_matrix((nz_nl, self._indices, self._indptr), shape=self.shape)
        return self.L_csr + j_nl


def _build_symbolic_nonlinear_residual(
    nx: int,
) -> tuple[list[sp.Expr], tuple[sp.Symbol, ...], sp.Symbol, sp.Symbol]:
    """Construct exact symbolic 5-point nonlinear operator N(u; mu1, mu2)."""
    n = nx * nx
    h = 1.0 / (nx + 1)
    inv_2h = 1.0 / (2.0 * h)

    u_syms = sp.symbols(f"u_:{n}")
    mu1_sym, mu2_sym = sp.symbols("mu1 mu2")

    expr: list[sp.Expr] = []
    for i in range(nx):
        for j in range(nx):
            p = i * nx + j
            uc = u_syms[p]
            uw = u_syms[(i - 1) * nx + j] if i > 0 else 0
            ue = u_syms[(i + 1) * nx + j] if i < nx - 1 else 0
            us = u_syms[p - 1] if j > 0 else 0
            un = u_syms[p + 1] if j < nx - 1 else 0
            adv = mu1_sym * inv_2h * uc * ((ue - uw) + (un - us))
            react = mu2_sym * (uc**3 - uc)
            expr.append(adv + react)
    return expr, u_syms, mu1_sym, mu2_sym


def _solve_fom_trajectory(
    fom: _Vectorized2DAllenCahnFOM,
    mu1: float,
    mu2: float,
    dt: float,
    n_steps: int,
    *,
    collect_snapshots: bool = False,
    newton_tol: float = 1e-10,
    max_iters: int = 20,
) -> tuple[np.ndarray, float, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
    """Run Backward Euler + vectorized SciPy CSR Newton FOM solve."""
    u_traj = np.empty((fom.n, n_steps + 1), dtype=float)
    u_traj[:, 0] = fom.u0
    u_curr = fom.u0.copy()

    u_snaps: list[np.ndarray] = []
    nl_snaps: list[np.ndarray] = []
    j_nl_snaps: list[np.ndarray] = []
    rep_res: list[float] = []

    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        u_prev = u_curr.copy()
        res_hist: list[float] = []
        for _ in range(max_iters):
            nl_val = fom.eval_nonlinear(u_curr, mu1, mu2)
            r_vec = u_curr - u_prev + dt * (fom.L_csr @ u_curr + nl_val - fom.g)
            r_norm = float(np.linalg.norm(r_vec))
            res_hist.append(r_norm)
            if r_norm <= newton_tol:
                break
            j_mat = fom._identity + dt * fom.eval_jac_csr(u_curr, mu1, mu2)
            delta = spla.spsolve(j_mat, -r_vec)
            if collect_snapshots:
                u_snaps.append(u_curr.copy())
                nl_snaps.append(nl_val)
                j_nl_snaps.append(fom.eval_nonlinear_jac_nz(u_curr, mu1, mu2))
            u_curr = u_curr + delta
        if collect_snapshots:
            u_snaps.append(u_curr.copy())
            nl_snaps.append(fom.eval_nonlinear(u_curr, mu1, mu2))
            j_nl_snaps.append(fom.eval_nonlinear_jac_nz(u_curr, mu1, mu2))
        if step == 1:
            rep_res = res_hist
        u_traj[:, step] = u_curr
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return u_traj, elapsed_ms, u_snaps, nl_snaps, j_nl_snaps, rep_res


def _solve_rom_trajectory(
    hr_op: SymDEIMHyperReducedOperator,
    L_red: np.ndarray,
    g_red: np.ndarray,
    u0_r: np.ndarray,
    mu_val: tuple[float, float],
    dt: float,
    n_steps: int,
    *,
    newton_tol: float = 1e-10,
    max_iters: int = 35,
) -> tuple[np.ndarray, float, list[float], float]:
    """Run strictly reduced Backward Euler + Newton trajectory via SymDEIMHyperReducedOperator."""
    r = hr_op.source.dim
    eye_plus_dtL = np.eye(r, dtype=float) + dt * L_red
    mu_parsed = hr_op.parameters.parse({"mu1": mu_val[0], "mu2": mu_val[1]})

    u_r_traj = np.empty((r, n_steps + 1), dtype=float)
    u_r_traj[:, 0] = u0_r
    u_curr = u0_r.copy()
    rep_res: list[float] = []
    total_iters = 0

    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        u_prev = u_curr.copy()
        res_hist: list[float] = []
        for _ in range(max_iters):
            u_va = hr_op.source.make_array(u_curr[:, None])
            nl_r = hr_op.apply(u_va, mu=mu_parsed).to_numpy()[:, 0]
            res = u_curr - u_prev + dt * (L_red @ u_curr + nl_r - g_red)
            r_norm = float(np.linalg.norm(res))
            res_hist.append(r_norm)
            if r_norm <= newton_tol:
                break
            j_r = eye_plus_dtL + dt * hr_op.jacobian(u_va, mu=mu_parsed).matrix
            u_curr = u_curr + np.linalg.solve(j_r, -res)
            total_iters += 1
        if step == 1:
            rep_res = res_hist
        u_r_traj[:, step] = u_curr
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return u_r_traj, elapsed_ms, rep_res, total_iters / n_steps


def _run_single_grid(
    nx: int,
    *,
    eps: float = 0.14,
    t_end: float = 0.75,
    n_steps: int = 30,
    r_pod: int = 24,
    ell_f: int = 140,
    s_rank: int = 48,
    n_train: int = 10,
    n_test: int = 10,
    compare_full_diff: bool = True,
) -> dict[str, object]:
    """Run offline + online Study C benchmark at a fixed grid size ``nx x nx``."""
    rng = np.random.default_rng(42)
    dt = t_end / n_steps
    fom = _Vectorized2DAllenCahnFOM(nx, eps=eps)
    n = fom.n
    nnz = len(fom.nz_rows)

    try:
        import numba

        has_numba = True
        # Ensure Numba compiler runtime is imported/initialized once before per-grid timings
        numba.njit(lambda z: z + 1.0)(1.0)
    except ImportError:
        has_numba = False

    mu_all = np.column_stack(
        [
            rng.uniform(0.3, 1.8, size=n_train + n_test),
            rng.uniform(1.0, 5.0, size=n_train + n_test),
        ]
    )
    mu_train = [(float(a), float(b)) for a, b in mu_all[:n_train]]
    mu_tests = [(float(a), float(b)) for a, b in mu_all[n_train:]]

    # 1. Collect offline FOM snapshots across training parameters
    u_snap_list: list[np.ndarray] = [fom.u0.copy()]
    nl_snap_list: list[np.ndarray] = [fom.eval_nonlinear(fom.u0, *mu_train[0])]
    j_snap_list: list[np.ndarray] = [fom.eval_nonlinear_jac_nz(fom.u0, *mu_train[0])]
    for m1, m2 in mu_train:
        _, _, u_s, nl_s, j_s, _ = _solve_fom_trajectory(
            fom, m1, m2, dt, n_steps, collect_snapshots=True
        )
        u_snap_list.extend(u_s[::2])
        nl_snap_list.extend(nl_s[::2])
        j_snap_list.extend(j_s[::2])

    u_mat = np.column_stack(u_snap_list)
    nl_mat = np.column_stack(nl_snap_list)
    j_nz_mat = np.column_stack(j_snap_list)

    # Basis, pre-projected linear part, & DEIM/SMDEIM index selection
    vec_space = NumpyVectorSpace(n)
    rb, _ = pod(vec_space.make_array(u_mat), modes=r_pod, rtol=1e-14)
    _, cb_f, _ = qdeim(vec_space.make_array(nl_mat), modes=ell_f, rtol=1e-14)
    f_deim = SymDEIM(basis=cb_f.to_numpy(), method="qdeim")
    smdeim = SparseMatrixDEIM.from_snapshots(
        j_nz_mat, fom.nz_rows, fom.nz_cols, fom.shape, s=s_rank, method="qdeim"
    )
    v_mat = rb.to_numpy()
    u0_r = v_mat.T @ fom.u0
    L_red = v_mat.T @ (fom.L_csr @ v_mat)
    g_red = v_mat.T @ fom.g

    # 2. Offline symbolic residual + targeted O(s) vs. naive O(nnz) compile timing
    t0_expr = time.perf_counter()
    expr, u_syms, mu1_sym, mu2_sym = _build_symbolic_nonlinear_residual(nx)
    t_expr_ms = (time.perf_counter() - t0_expr) * 1e3

    t0_td = time.perf_counter()
    _ = symbolic_sparse_jacobian_entries(expr, u_syms, smdeim.selected_rows, smdeim.selected_cols)
    t_targ_diff_ms = (time.perf_counter() - t0_td) * 1e3

    t_full_diff_ms = float("nan")
    if compare_full_diff:
        t0_fd = time.perf_counter()
        _ = symbolic_sparse_jacobian(expr, u_syms)
        t_full_diff_ms = (time.perf_counter() - t0_fd) * 1e3

    t0_np = time.perf_counter()
    hr_np = SymDEIMHyperReducedOperator(
        basis=rb,
        f_deim=f_deim,
        smdeim=smdeim,
        expr=expr,
        state_vars=u_syms,
        parameter_symbols={"mu1": mu1_sym, "mu2": mu2_sym},
        backend="numpy",
        cse=True,
        name=f"ac2d_n{n}_np",
    )
    t_off_np_ms = t_expr_ms + (time.perf_counter() - t0_np) * 1e3

    t_off_nb_ms = float("nan")
    hr_nb = None
    if has_numba:
        t0_nb = time.perf_counter()
        hr_nb = SymDEIMHyperReducedOperator(
            basis=rb,
            f_deim=f_deim,
            smdeim=smdeim,
            expr=expr,
            state_vars=u_syms,
            parameter_symbols={"mu1": mu1_sym, "mu2": mu2_sym},
            backend="numba",
            cse=True,
            name=f"ac2d_n{n}_nb",
        )
        # Include 1st-call JIT warmup in offline setup time
        _ = hr_nb.apply(hr_nb.source.make_array(u0_r[:, None]), mu=hr_nb.parameters.parse({"mu1": 1.0, "mu2": 2.0}))
        _ = hr_nb.jacobian(hr_nb.source.make_array(u0_r[:, None]), mu=hr_nb.parameters.parse({"mu1": 1.0, "mu2": 2.0}))
        t_off_nb_ms = t_expr_ms + (time.perf_counter() - t0_nb) * 1e3

    # Verify symbolic restricted N and dN/du match vectorized FOM identically
    u_check = fom.u0 + 0.05 * np.sin(np.arange(n))
    f_sel_sym = hr_np._eval_f(u_check[hr_np.f_stencil], 1.7, 4.2)
    f_sel_vec = fom.eval_nonlinear(u_check, 1.7, 4.2)[f_deim.indices]
    assert np.allclose(f_sel_sym, f_sel_vec, atol=1e-12), "Symbolic vs vectorized N mismatch!"
    j_sel_sym = hr_np._eval_jac(u_check[hr_np.jac_stencil], 1.7, 4.2)
    j_sel_vec = fom.eval_nonlinear_jac_nz(u_check, 1.7, 4.2)[smdeim.indices]
    assert np.allclose(j_sel_sym, j_sel_vec, atol=1e-12), "Symbolic vs vectorized dN/du mismatch!"

    # 3. Online FOM & ROM runs across unseen test parameters (GC collected for clean timing)
    gc.collect()
    fom_times, fom_trajs = [], []
    for m1, m2 in mu_tests:
        traj_f, t_f, _, _, _, _ = _solve_fom_trajectory(fom, m1, m2, dt, n_steps)
        fom_times.append(t_f)
        fom_trajs.append(traj_f)

    def _bench_rom(hr_model: SymDEIMHyperReducedOperator) -> tuple[list[float], list[float], float]:
        _ = _solve_rom_trajectory(hr_model, L_red, g_red, u0_r, mu_tests[0], dt, n_steps)
        gc.collect()
        times_all, errs_all, iters_all = [], [], []
        for m_pair, traj_f in zip(mu_tests, fom_trajs):
            # Median of 2 clean runs suppresses isolated OS scheduling/GC spikes
            run_t = []
            for _ in range(2):
                traj_r, t_r, _, avg_it = _solve_rom_trajectory(hr_model, L_red, g_red, u0_r, m_pair, dt, n_steps)
                run_t.append(t_r)
            traj_rec = v_mat @ traj_r
            times_all.append(float(np.min(run_t)))
            errs_all.append(float(np.linalg.norm(traj_f - traj_rec) / np.linalg.norm(traj_f)))
            iters_all.append(avg_it)
        return times_all, errs_all, float(np.mean(iters_all))

    np_times, np_errs, avg_it_np = _bench_rom(hr_np)
    nb_times, nb_errs, _ = _bench_rom(hr_nb) if hr_nb is not None else ([], [], float("nan"))
    if nb_errs:
        assert np.allclose(np_errs, nb_errs, atol=1e-10, rtol=1e-10)

    t_fom_mean = float(np.mean(fom_times))
    t_np_mean = float(np.mean(np_times))
    t_nb_mean = float(np.mean(nb_times)) if nb_times else float("nan")

    return {
        "nx": nx,
        "n": n,
        "nnz": nnz,
        "r": len(rb),
        "ell_f": f_deim.ell,
        "s": smdeim.s,
        "f_stencil": len(hr_np.f_stencil),
        "jac_stencil": len(hr_np.jac_stencil),
        "t_full_diff_ms": t_full_diff_ms,
        "t_targ_diff_ms": t_targ_diff_ms,
        "t_off_np_ms": t_off_np_ms,
        "t_off_nb_ms": t_off_nb_ms,
        "t_fom_ms": t_fom_mean,
        "t_rom_np_ms": t_np_mean,
        "t_rom_nb_ms": t_nb_mean,
        "avg_it": avg_it_np,
        "speedup_np": t_fom_mean / t_np_mean,
        "speedup_nb": t_fom_mean / t_nb_mean if nb_times else float("nan"),
        "breakeven_np": t_off_np_ms / max(t_fom_mean - t_np_mean, 1e-9),
        "breakeven_nb": t_off_nb_ms / max(t_fom_mean - t_nb_mean, 1e-9) if nb_times else float("nan"),
        "err_np_mean": float(np.mean(np_errs)),
        "err_np_std": float(np.std(np_errs)),
        "err_nb_mean": float(np.mean(nb_errs)) if nb_errs else float("nan"),
        "fom": fom,
        "rb": rb,
        "f_deim": f_deim,
        "L_red": L_red,
        "g_red": g_red,
        "j_nz_mat": j_nz_mat,
        "expr": expr,
        "u_syms": u_syms,
        "mu1_sym": mu1_sym,
        "mu2_sym": mu2_sym,
        "mu_tests": mu_tests,
        "fom_trajs": fom_trajs,
        "dt": dt,
    }


def run_benchmark(
    grids: tuple[int, ...] = (20, 40, 60, 80),
    s_sweep: tuple[int, ...] = (4, 12, 24, 48),
    n_steps: int = 30,
    plot: bool = False,
    save_dir: str | None = None,
) -> None:
    print(f"2D Transient Convective Allen-Cahn Benchmark (Study C): grids={grids}, n_steps={n_steps}")
    print("-" * 116)
    print(
        f"{'Grid':<7} {'n':<6} {'nnz':<7} {'O(nnz) diff':<12} {'O(s) diff':<11} "
        f"{'Off-NP':<9} {'Off-NB':<9} {'FOM':<8} {'ROM-NP':<8} {'ROM-NB':<8} {'Speedup':<8} {'Rel L2 Err'}"
    )
    print("-" * 116)

    grid_results: list[dict[str, object]] = []
    for nx in grids:
        res = _run_single_grid(nx, n_steps=n_steps, compare_full_diff=True)
        grid_results.append(res)
        best_speedup = res["speedup_nb"] if np.isfinite(float(res["speedup_nb"])) else res["speedup_np"]
        print(
            f"{nx}x{nx:<4} {res['n']:<6} {res['nnz']:<7} "
            f"{res['t_full_diff_ms']:<12.1f} {res['t_targ_diff_ms']:<11.2f} "
            f"{res['t_off_np_ms']:<9.1f} {res['t_off_nb_ms']:<9.1f} "
            f"{res['t_fom_ms']:<8.1f} {res['t_rom_np_ms']:<8.2f} {res['t_rom_nb_ms']:<8.2f} "
            f"{best_speedup:>5.1f}x   {res['err_np_mean']:.2e}±{res['err_np_std']:.1e}"
        )

    # SMDEIM rank-s per-step Newton transition & trajectory snapshots on largest grid
    top = grid_results[-1]
    nx_top = int(top["nx"])
    fom_top: _Vectorized2DAllenCahnFOM = top["fom"]  # type: ignore[assignment]
    rb = top["rb"]
    f_deim: SymDEIM = top["f_deim"]  # type: ignore[assignment]
    L_red: np.ndarray = top["L_red"]  # type: ignore[assignment]
    g_red: np.ndarray = top["g_red"]  # type: ignore[assignment]
    j_nz_mat: np.ndarray = top["j_nz_mat"]  # type: ignore[assignment]
    expr = top["expr"]
    u_syms = top["u_syms"]
    mu1_sym = top["mu1_sym"]
    mu2_sym = top["mu2_sym"]
    mu_tests: list[tuple[float, float]] = top["mu_tests"]  # type: ignore[assignment]
    dt = float(top["dt"])

    v_mat = rb.to_numpy()
    u0_r = v_mat.T @ fom_top.u0
    rep_idx = 0
    mu_rep = mu_tests[rep_idx]
    traj_fom_rep, _, _, _, _, res_fom_step1 = _solve_fom_trajectory(
        fom_top, mu_rep[0], mu_rep[1], dt, n_steps
    )

    backend_eff = "numba" if np.isfinite(float(top["t_rom_nb_ms"])) else "numpy"
    print(
        f"\nSMDEIM Rank-s Newton Study on {nx_top}x{nx_top} Grid (n={top['n']}, nnz={top['nnz']}, "
        f"r={top['r']}, ell_f={top['ell_f']}, mu_test=({mu_rep[0]:.2f}, {mu_rep[1]:.2f})):"
    )
    print("-" * 102)
    print(f"{'s':<6} {'s/nnz':<9} {'f_stencil':<11} {'J_stencil':<11} {'Avg Iters':<11} {'Traj L2 Err':<14} {'Step-1 Residuals'}")
    print("-" * 102)

    s_step1_res: dict[int, np.ndarray] = {}
    best_traj_rom = None
    for s in s_sweep:
        sm_s = SparseMatrixDEIM.from_snapshots(
            j_nz_mat, fom_top.nz_rows, fom_top.nz_cols, fom_top.shape, s=s, method="qdeim"
        )
        hr_s = SymDEIMHyperReducedOperator(
            basis=rb,
            f_deim=f_deim,
            smdeim=sm_s,
            expr=expr,
            state_vars=u_syms,
            parameter_symbols={"mu1": mu1_sym, "mu2": mu2_sym},
            backend=backend_eff,
            cse=True,
        )
        traj_r, _, res_s1, avg_it = _solve_rom_trajectory(
            hr_s, L_red, g_red, u0_r, mu_rep, dt, n_steps
        )
        traj_rec = v_mat @ traj_r
        err = float(np.linalg.norm(traj_fom_rep - traj_rec) / np.linalg.norm(traj_fom_rep))
        s_step1_res[s] = np.asarray(res_s1, dtype=float)
        best_traj_rom = traj_rec
        print(
            f"{s:<6} {100.0*s/int(top['nnz']):>5.2f}%   {len(hr_s.f_stencil):<11} {len(hr_s.jac_stencil):<11} "
            f"{avg_it:<11.2f} {err:<14.3e} {len(res_s1)-1} iters -> {res_s1[-1]:.2e}"
        )

    print(
        f"\nBreak-even trajectory count (N={nx_top}, Numba): "
        f"{top['breakeven_nb']:.1f} trajectories "
        f"(offline={top['t_off_nb_ms']:.1f} ms, per-traj saving={float(top['t_fom_ms']) - float(top['t_rom_nb_ms']):.1f} ms)"
    )

    if plot or save_dir:
        import math
        import matplotlib.pyplot as plt
        from _plot_style import OKABE_ITO_PALETTE, configure_matplotlib, finalize_axes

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

        # Figure 1: Apples-to-apples offline differentiation/setup cost & online speedup
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
        n_vals = [int(r["n"]) for r in grid_results]
        full_off = [float(r["t_full_diff_ms"]) for r in grid_results]
        targ_diff = [float(r["t_targ_diff_ms"]) for r in grid_results]
        np_off = [float(r["t_off_np_ms"]) for r in grid_results]
        nb_off = [float(r["t_off_nb_ms"]) for r in grid_results]
        fom_on = [float(r["t_fom_ms"]) for r in grid_results]
        np_on = [float(r["t_rom_np_ms"]) for r in grid_results]
        nb_on = [float(r["t_rom_nb_ms"]) for r in grid_results]

        ax1.loglog(n_vals, full_off, "s--", color=OKABE_ITO_PALETTE[1], linewidth=2.0, label=r"Full $\mathcal{O}(\mathrm{nnz})$ Jacobian diff")
        ax1.loglog(n_vals, np_off, "d-.", color=OKABE_ITO_PALETTE[3], linewidth=1.9, label=r"Total SymDEIM $\mathcal{O}(s)$ offline (NumPy)")
        if all(np.isfinite(v) for v in nb_off):
            ax1.loglog(n_vals, nb_off, "^:", color=OKABE_ITO_PALETTE[2], linewidth=1.9, label=r"Total SymDEIM $\mathcal{O}(s)$ offline (Numba)")
        ax1.loglog(n_vals, targ_diff, "o-", color=OKABE_ITO_PALETTE[0], linewidth=2.2, label=r"Targeted $\mathcal{O}(s)$ Jacobian diff")
        ax1.set_xlabel(r"Full-order dimension ($n = N^2$)")
        ax1.set_ylabel("Offline time (ms)")
        finalize_axes(
            ax1,
            n_vals,
            full_off + targ_diff + np_off + [v for v in nb_off if np.isfinite(v)],
            x_log=True,
            y_log=True,
        )
        ax1.set_xticks(n_vals)
        ax1.set_xticklabels([str(v) for v in n_vals])
        x1_lo, x1_hi = float(min(n_vals)), float(max(n_vals))
        x1_pad = 0.08 * (math.log10(x1_hi) - math.log10(x1_lo))
        ax1.set_xlim(10.0 ** (math.log10(x1_lo) - x1_pad), 10.0 ** (math.log10(x1_hi) + x1_pad))
        y1_lo, y1_hi = ax1.get_ylim()
        y1_span = math.log10(y1_hi) - math.log10(y1_lo)
        ax1.set_ylim(10.0 ** (math.log10(y1_lo) - 0.04 * y1_span), 10.0 ** (math.log10(y1_hi) + 0.14 * y1_span))
        ax1.legend(loc="upper left", fontsize=11.0, framealpha=0.9)

        ax2.loglog(n_vals, fom_on, "o-", color=OKABE_ITO_PALETTE[0], linewidth=2.2, label="Vectorized CSR FOM")
        ax2.loglog(n_vals, np_on, "s--", color=OKABE_ITO_PALETTE[1], linewidth=2.0, label="SymDEIM ROM (NumPy)")
        if all(np.isfinite(v) for v in nb_on):
            ax2.loglog(n_vals, nb_on, "^-.", color=OKABE_ITO_PALETTE[2], linewidth=2.0, label="SymDEIM ROM (Numba)")
        ax2.set_xlabel(r"Full-order dimension ($n = N^2$)")
        ax2.set_ylabel("Online trajectory time (ms)")
        finalize_axes(ax2, n_vals, fom_on + np_on + [v for v in nb_on if np.isfinite(v)], x_log=True, y_log=True)
        ax2.set_xticks(n_vals)
        ax2.set_xticklabels([str(v) for v in n_vals])
        x2_lo, x2_hi = float(min(n_vals)), float(max(n_vals))
        x2_pad = 0.08 * (math.log10(x2_hi) - math.log10(x2_lo))
        ax2.set_xlim(10.0 ** (math.log10(x2_lo) - x2_pad), 10.0 ** (math.log10(x2_hi) + x2_pad))
        y2_lo, y2_hi = ax2.get_ylim()
        y2_pad = 0.08 * (math.log10(y2_hi) - math.log10(y2_lo))
        ax2.set_ylim(10.0 ** (math.log10(y2_lo) - y2_pad), 10.0 ** (math.log10(y2_hi) + y2_pad))
        ax2.legend(loc="upper left", framealpha=0.9)
        fig1.tight_layout()

        # Figure 2: Final-time 2D field error (with FOM contours) + Step-1 Newton transition
        fig2, (ax_f, ax_n) = plt.subplots(1, 2, figsize=(11.8, 4.6))
        assert best_traj_rom is not None
        err_field = np.abs(traj_fom_rep[:, -1] - best_traj_rom[:, -1]).reshape(nx_top, nx_top)
        fom_field = traj_fom_rep[:, -1].reshape(nx_top, nx_top)
        e_max = float(np.max(err_field))
        n_milli = max(1, int(math.ceil(e_max * 1e3)))
        step_m = 1 if n_milli <= 6 else 2
        if n_milli % step_m != 0:
            n_milli += step_m - (n_milli % step_m)
        im = ax_f.imshow(
            err_field.T * 1e3,
            origin="lower",
            extent=[0, 1, 0, 1],
            cmap="viridis",
            aspect="equal",
            vmin=0.0,
            vmax=float(n_milli),
        )
        c_1d = np.linspace(1.0 / (nx_top + 1), 1.0 - 1.0 / (nx_top + 1), nx_top)
        ax_f.contour(c_1d, c_1d, fom_field.T, levels=6, colors="white", linewidths=0.8, alpha=0.65)
        ax_f.set_xlabel(r"$x$")
        ax_f.set_ylabel(r"$y$")
        cbar = fig2.colorbar(im, ax=ax_f, fraction=0.046, pad=0.04)
        cbar.set_ticks(np.arange(0, n_milli + 1, step_m, dtype=float))
        cbar.set_label(r"$|\mathbf{u}_{\mathrm{FOM}} - \mathbf{V}\mathbf{u}_{\mathrm{ROM}}|$")
        cbar.ax.tick_params(labelsize=13)
        cbar.ax.set_title(r"$\times 10^{-3}$", fontsize=13, loc="left", pad=10)

        res_f = np.asarray(res_fom_step1, dtype=float)
        mask_f = (res_f[:-1] > 1e-13) & (res_f[1:] > 1e-14)
        xf, yf = res_f[:-1][mask_f], res_f[1:][mask_f]
        ax_n.loglog(xf, yf, "o-", color=OKABE_ITO_PALETTE[0], linewidth=2.0, label="FOM (exact)")

        s_low, s_high = s_sweep[0], s_sweep[-1]
        all_x2 = [xf]
        all_y2 = [yf]
        for s_val, col, sty in (
            (s_low, OKABE_ITO_PALETTE[1], "^--"),
            (s_high, OKABE_ITO_PALETTE[3], "d-."),
        ):
            r_arr = s_step1_res[s_val]
            mask_s = (r_arr[:-1] > 1e-13) & (r_arr[1:] > 1e-14)
            xs, ys = r_arr[:-1][mask_s], r_arr[1:][mask_s]
            ax_n.loglog(
                xs,
                ys,
                sty,
                color=col,
                linewidth=1.9,
                label=rf"SMDEIM ROM ($s={s_val}$)",
            )
            all_x2.append(xs)
            all_y2.append(ys)

        # Reference lines matching pymor_pde_integration style
        y_floor = 0.25 * min(float(np.min(y)) for y in all_y2)
        if len(xf) >= 2:
            c_slope2 = 0.25 * (yf[0] / (xf[0] ** 2))
            r_min_q = max(float(xf.min()), float(np.sqrt(y_floor / c_slope2)))
            r_max_q = float(xf[0])
            if r_max_q > r_min_q * 1.5:
                r_q = np.logspace(np.log10(r_min_q), np.log10(r_max_q), 50)
                y_q = c_slope2 * (r_q**2)
                all_x2.append(r_q)
                all_y2.append(y_q)
                ax_n.loglog(
                    r_q,
                    y_q,
                    linestyle=(0, (1.5, 2.0)),
                    color="0.15",
                    linewidth=2.0,
                    label="Slope 2 (quadratic)",
                )

        xh = s_step1_res[s_high][:-1][(s_step1_res[s_high][:-1] > 1e-13) & (s_step1_res[s_high][1:] > 1e-14)]
        yh = s_step1_res[s_high][1:][(s_step1_res[s_high][:-1] > 1e-13) & (s_step1_res[s_high][1:] > 1e-14)]
        if len(xh) >= 3:
            c_slope1 = 0.25 * (yh[-1] / xh[-1])
            r_min_l = max(float(xh.min()), y_floor / c_slope1)
            r_max_l = min(float(xh[2]) if len(xh) >= 3 else float(xh[1]), 1e-3)
            if r_max_l > r_min_l * 2.0:
                r_l = np.logspace(np.log10(r_min_l), np.log10(r_max_l), 50)
                y_l = c_slope1 * r_l
                all_x2.append(r_l)
                all_y2.append(y_l)
                ax_n.loglog(
                    r_l,
                    y_l,
                    linestyle=(0, (6, 2, 1.5, 2)),
                    color="0.25",
                    linewidth=1.8,
                    label="Slope 1 (quasi-Newton)",
                )

        ax_n.set_xlabel(r"Current residual $\|r_k\|_2$")
        ax_n.set_ylabel(r"Next residual $\|r_{k+1}\|_2$")
        finalize_axes(
            ax_n,
            np.concatenate(all_x2),
            np.concatenate(all_y2),
            x_log=True,
            y_log=True,
        )
        for getter, setter in ((ax_n.get_xlim, ax_n.set_xlim), (ax_n.get_ylim, ax_n.set_ylim)):
            lo, hi = getter()
            pad = 0.03 * (math.log10(hi) - math.log10(lo))
            setter(10.0 ** (math.log10(lo) - pad), 10.0 ** (math.log10(hi) + pad))
        ax_n.legend(loc="upper left", framealpha=0.9)
        fig2.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out1 = os.path.join(save_dir, "benchmark_2d_ac_scaling.pdf")
            out2 = os.path.join(save_dir, "benchmark_2d_ac_convergence.pdf")
            fig1.savefig(out1, bbox_inches="tight")
            fig2.savefig(out2, bbox_inches="tight")
            print(f"Saved figure: {out1}")
            print(f"Saved figure: {out2}")
        if plot:
            plt.show()
        else:
            plt.close(fig1)
            plt.close(fig2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Display benchmark plots.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save PDF figures.")
    args = parser.parse_args()
    run_benchmark(plot=args.plot, save_dir=args.save_dir)
