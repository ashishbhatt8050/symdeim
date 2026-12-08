"""Symbolic Sparse Matrix Discrete Empirical Interpolation Method (SMDEIM)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse as sps

from .codegen import compile_expression
from .diff import symbolic_sparse_jacobian_entries
from .selection import interpolation_matrix, select_indices
from .symbolic import as_expression_list, discover_stencil, normalize_symbols


def _as_basis_matrix(basis: Any, *, name: str) -> np.ndarray:
    """Convert a 2D array or pyMOR VectorArray into a float ndarray of shape (m, r)."""
    if hasattr(basis, "to_numpy") and not isinstance(basis, np.ndarray):
        arr = np.asarray(basis.to_numpy(), dtype=float)
    else:
        arr = np.asarray(basis, dtype=float)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(
            f"Expected 2D `{name}` with at least one column, got shape {arr.shape}."
        )
    return arr


def _extract_nonzero_snapshots(
    snapshots: Any,
    nz_rows: np.ndarray,
    nz_cols: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Extract (nnz, n_s) nonzero entry snapshot matrix P T[J] from inputs."""
    nnz = len(nz_rows)
    if isinstance(snapshots, np.ndarray):
        if snapshots.ndim == 2:
            if snapshots.shape[0] != nnz or snapshots.shape[1] == 0:
                raise ValueError(
                    f"Expected 2D snapshot array of shape ({nnz}, n_s) with n_s >= 1, "
                    f"got {snapshots.shape}."
                )
            return np.asarray(snapshots, dtype=float)
        if snapshots.ndim == 3:
            if snapshots.shape[1:] != shape or snapshots.shape[0] == 0:
                raise ValueError(
                    f"Expected 3D snapshot tensor of shape (n_s, {shape[0]}, {shape[1]}) "
                    f"with n_s >= 1, got {snapshots.shape}."
                )
            return np.asarray(snapshots[:, nz_rows, nz_cols].T, dtype=float)
        raise ValueError(
            f"Expected 2D or 3D snapshot array, got ndim={snapshots.ndim}."
        )

    items = list(snapshots)
    if not items:
        raise ValueError("`snapshots` sequence must contain at least one matrix.")

    cols: list[np.ndarray] = []
    for idx, item in enumerate(items):
        if sps.issparse(item):
            if item.shape != shape:
                raise ValueError(
                    f"Snapshot {idx} has shape {item.shape}, expected {shape}."
                )
            item_csr = (
                item
                if isinstance(item, (sps.csr_matrix, sps.csc_matrix, sps.csr_array, sps.csc_array))
                else item.tocsr()
            )
            cols.append(np.asarray(item_csr[nz_rows, nz_cols], dtype=float).ravel())
        else:
            arr = np.asarray(item, dtype=float)
            if arr.ndim == 2 and arr.shape == shape:
                cols.append(arr[nz_rows, nz_cols].ravel())
            elif arr.ndim == 1 and arr.shape == (nnz,):
                cols.append(arr)
            else:
                raise ValueError(
                    f"Snapshot {idx} has shape {arr.shape}; expected {shape} or ({nnz},)."
                )
    return np.column_stack(cols)


def _pod_truncation_rank(
    singular_values: np.ndarray, *, s: int | None, tol: float | None
) -> int:
    """Determine SMDEIM truncation rank from fixed mode count `s` or energy `tol`."""
    max_modes = len(singular_values)
    if s is not None and tol is not None:
        raise ValueError("Specify at most one of `s` or `tol`, not both.")
    if s is not None:
        if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or int(s) < 1:
            raise ValueError(f"Mode count `s` must be a positive integer, got {s!r}.")
        return min(int(s), max_modes)
    if tol is not None:
        tol_f = float(tol)
        if not np.isfinite(tol_f) or not (0.0 <= tol_f < 1.0):
            raise ValueError(
                f"POD energy threshold `tol` must lie in [0, 1), got {tol!r}."
            )
        energy = singular_values**2
        total_energy = float(np.sum(energy))
        if total_energy == 0.0:
            return 1
        # Compute discarded tail energy directly to avoid 1 - tol cancellation near 1.
        tail_after = np.empty_like(energy)
        tail_after[:-1] = np.cumsum(energy[:0:-1])[::-1]
        tail_after[-1] = 0.0
        discarded_ratio = tail_after / total_energy
        valid = np.flatnonzero(discarded_ratio <= tol_f)
        return int(valid[0]) + 1
    return max_modes


class SparseMatrixDEIM:
    """Symbolic Sparse Matrix DEIM (SMDEIM) for sparse matrix-valued operators.

    Compresses the ``nnz`` structurally nonzero entries of a sparse matrix
    A(u, mu) in R^{m x n} onto an empirical basis U_s in R^{nnz x s}, selects
    s scalar matrix entries via Greedy DEIM or QDEIM, compiles only those s
    symbolic expressions with CSE and automatic stencil discovery, and supports
    offline Galerkin pre-projection for O(s * r_L * r_R) online reduced assembly.

    Parameters
    ----------
    basis:
        Empirical basis matrix of shape (nnz, s) built from snapshots of the
        nonzero entries of A.
    nz_rows:
        1D array of row indices (length nnz) for the nonzero entries.
    nz_cols:
        1D array of column indices (length nnz) for the nonzero entries.
    shape:
        Full matrix shape (m, n).
    method:
        Index selection strategy: ``'qdeim'`` (default) or ``'greedy'``.
    singular_values:
        Optional 1D array of snapshot singular values from ``from_snapshots``.
    """

    def __init__(
        self,
        basis: np.ndarray,
        nz_rows: Sequence[int] | np.ndarray,
        nz_cols: Sequence[int] | np.ndarray,
        shape: tuple[int, int],
        method: str = "qdeim",
        *,
        singular_values: np.ndarray | None = None,
    ) -> None:
        self.basis = np.asarray(basis, dtype=float)
        self.nz_rows = np.asarray(nz_rows, dtype=np.intp)
        self.nz_cols = np.asarray(nz_cols, dtype=np.intp)
        self.shape = (int(shape[0]), int(shape[1]))
        self.method = method
        self.singular_values = (
            None if singular_values is None else np.asarray(singular_values, dtype=float)
        )

        if self.shape[0] <= 0 or self.shape[1] <= 0:
            raise ValueError(f"Matrix shape must be positive, got {self.shape}.")

        self.nnz, self.ell = self.basis.shape
        if self.nz_rows.shape != (self.nnz,) or self.nz_cols.shape != (self.nnz,):
            raise ValueError(
                f"nz_rows {self.nz_rows.shape} and nz_cols {self.nz_cols.shape} "
                f"must both have length nnz={self.nnz}."
            )
        if np.any(self.nz_rows < 0) or np.any(self.nz_rows >= self.shape[0]):
            raise ValueError(f"nz_rows contains indices out of bounds for {self.shape}.")
        if np.any(self.nz_cols < 0) or np.any(self.nz_cols >= self.shape[1]):
            raise ValueError(f"nz_cols contains indices out of bounds for {self.shape}.")

        self.indices = select_indices(self.basis, method=method)
        self.projector = interpolation_matrix(self.basis, self.indices)
        self.selected_rows = self.nz_rows[self.indices]
        self.selected_cols = self.nz_cols[self.indices]

        self.restricted_exprs: list[Any] | None = None
        self.source_dofs: np.ndarray | None = None

    @property
    def s(self) -> int:
        """Number of SMDEIM basis modes / selected matrix entries."""
        return self.ell

    @classmethod
    def from_snapshots(
        cls,
        snapshots: Any,
        nz_rows: Sequence[int] | np.ndarray,
        nz_cols: Sequence[int] | np.ndarray,
        shape: tuple[int, int],
        s: int | None = None,
        tol: float | None = None,
        method: str = "qdeim",
    ) -> SparseMatrixDEIM:
        """Construct ``SparseMatrixDEIM`` from sparse/dense matrices or nonzero snapshots.

        Extracts ``P T[J]`` of shape ``(nnz, n_s)``, computes a thin SVD in
        ``O(nnz * n_s^2)`` (assuming ``n_s <= nnz``), and truncates either by fixed
        mode count ``s`` or POD relative energy threshold ``tol`` (``epsilon_POD``).
        """
        nz_rows_arr = np.asarray(nz_rows, dtype=np.intp)
        nz_cols_arr = np.asarray(nz_cols, dtype=np.intp)
        shape_tuple = (int(shape[0]), int(shape[1]))
        if shape_tuple[0] <= 0 or shape_tuple[1] <= 0:
            raise ValueError(f"Matrix shape must be positive, got {shape_tuple}.")
        if nz_rows_arr.ndim != 1 or nz_cols_arr.ndim != 1 or nz_rows_arr.shape != nz_cols_arr.shape:
            raise ValueError("`nz_rows` and `nz_cols` must be 1D arrays of identical length.")
        if len(nz_rows_arr) == 0:
            raise ValueError("Sparsity pattern must contain at least one nonzero entry.")
        if np.any(nz_rows_arr < 0) or np.any(nz_rows_arr >= shape_tuple[0]):
            raise ValueError(f"nz_rows contains indices out of bounds for {shape_tuple}.")
        if np.any(nz_cols_arr < 0) or np.any(nz_cols_arr >= shape_tuple[1]):
            raise ValueError(f"nz_cols contains indices out of bounds for {shape_tuple}.")

        snap_mat = _extract_nonzero_snapshots(snapshots, nz_rows_arr, nz_cols_arr, shape_tuple)
        u_sj, sigma, _ = np.linalg.svd(snap_mat, full_matrices=False)
        rank = _pod_truncation_rank(sigma, s=s, tol=tol)
        return cls(
            basis=u_sj[:, :rank],
            nz_rows=nz_rows_arr,
            nz_cols=nz_cols_arr,
            shape=shape_tuple,
            method=method,
            singular_values=sigma,
        )

    def _compile_selected_expressions(
        self,
        selected_exprs: list[Any],
        *,
        state_vars: Any = None,
        parameters: Any = None,
        backend: str = "numpy",
        cse: bool = True,
    ) -> Callable[..., np.ndarray]:
        """Discover input stencils and compile the s selected entry expressions."""
        self.restricted_exprs = selected_exprs

        param_syms = normalize_symbols(parameters)
        state_syms = normalize_symbols(state_vars)

        source_dofs: np.ndarray | None = None
        active_state_vars: tuple[Any, ...] = ()
        if state_vars is not None:
            source_dofs, active_state_vars = discover_stencil(selected_exprs, state_vars)
            self.source_dofs = source_dofs
            n_full = len(state_syms) if state_syms else self.shape[1]
        else:
            self.source_dofs = None
            n_full = 0

        arg_groups: list[Any] = []
        if state_vars is not None:
            arg_groups.append(active_state_vars)
        arg_groups.extend(param_syms)

        raw_fn = compile_expression(
            selected_exprs,
            arg_groups,
            backend=backend,
            cse=cse,
            output_shape=(self.ell,),
        )

        if state_vars is None:
            return raw_fn

        def eval_entries(*args: Any) -> np.ndarray:
            if len(args) != 1 + len(param_syms):
                raise TypeError(
                    f"Expected {1 + len(param_syms)} arguments (state, *parameters), "
                    f"got {len(args)}."
                )
            u_in = np.asarray(args[0], dtype=float)
            assert source_dofs is not None
            if u_in.shape[0] == len(source_dofs):
                u_loc = u_in
            elif u_in.shape[0] == n_full:
                u_loc = u_in[source_dofs]
            else:
                raise ValueError(
                    f"Expected state input of length {len(source_dofs)} or {n_full}, "
                    f"got {u_in.shape}."
                )
            return raw_fn(u_loc, *args[1:])

        return eval_entries

    def compile(
        self,
        nz_exprs: Sequence[Any],
        *,
        state_vars: Any = None,
        parameters: Any = None,
        backend: str = "numpy",
        cse: bool = True,
        selected_only: bool = False,
    ) -> Callable[..., np.ndarray]:
        """Compile only the s selected matrix entry expressions.

        Parameters
        ----------
        nz_exprs:
            Sequence of length ``nnz`` (default) containing symbolic expressions for
            all nonzero entries, or length ``s`` if ``selected_only=True``.
        state_vars:
            Optional state variable symbols (length n) for automatic stencil discovery.
        parameters:
            Optional parameter symbols.
        backend:
            ``'numpy'`` or ``'numba'``.
        cse:
            Enable ``sympy.cse`` common subexpression elimination.
        selected_only:
            If True, interpret ``nz_exprs`` as already aligned to the ``s``
            selected entries ``(selected_rows, selected_cols)``.
        """
        expr_list = as_expression_list(list(nz_exprs))
        if selected_only:
            if len(expr_list) != self.ell:
                raise ValueError(
                    f"Expected {self.ell} pre-selected expressions, got {len(expr_list)}."
                )
            selected_exprs = expr_list
        else:
            if len(expr_list) != self.nnz:
                raise ValueError(
                    f"Expected {self.nnz} nonzero expressions, got {len(expr_list)}."
                )
            selected_exprs = [expr_list[int(i)] for i in self.indices]

        return self._compile_selected_expressions(
            selected_exprs,
            state_vars=state_vars,
            parameters=parameters,
            backend=backend,
            cse=cse,
        )

    def compile_from_residual(
        self,
        expr: Any,
        *,
        state_vars: Any,
        parameters: Any = None,
        backend: str = "numpy",
        cse: bool = True,
        simplify: bool = False,
    ) -> Callable[..., np.ndarray]:
        """Differentiate and compile ONLY the s selected Jacobian entries from residual ``expr``.

        Runs in O(s) symbolic differentiations instead of O(nnz), avoiding full
        sparse Jacobian construction for large-scale PDEs.
        """
        selected_exprs = symbolic_sparse_jacobian_entries(
            expr,
            state_vars,
            self.selected_rows,
            self.selected_cols,
            simplify=simplify,
        )
        return self._compile_selected_expressions(
            selected_exprs,
            state_vars=state_vars,
            parameters=parameters,
            backend=backend,
            cse=cse,
        )

    def reconstruct(
        self, restricted_values: np.ndarray, *, as_sparse: bool = True
    ) -> sps.csr_matrix | np.ndarray:
        """Reconstruct the approximated matrix from its ell selected entries."""
        nz_vals = self.projector @ np.asarray(restricted_values, dtype=float)
        if as_sparse:
            return sps.csr_matrix(
                (nz_vals, (self.nz_rows, self.nz_cols)),
                shape=self.shape,
                dtype=float,
            )
        mat = np.zeros(self.shape, dtype=float)
        mat[self.nz_rows, self.nz_cols] = nz_vals
        return mat

    def project_basis(
        self, left_basis: Any, right_basis: Any | None = None
    ) -> np.ndarray:
        """Precompute the offline Galerkin tensor ``J_hat`` of shape ``(s, r_L, r_R)``.

        Computes ``J_hat[j] = V_L^T (T^{-1} P^T [M_s]_{:, j}) V_R`` for
        ``j = 0, ..., s - 1``, eliminating all full-order matrix assembly online.
        """
        v_l = _as_basis_matrix(left_basis, name="left_basis")
        if v_l.shape[0] != self.shape[0]:
            raise ValueError(
                f"Expected left_basis with {self.shape[0]} rows, got shape {v_l.shape}."
            )
        if right_basis is None:
            if self.shape[0] != self.shape[1]:
                raise ValueError(
                    f"`right_basis` is required for non-square matrix shape {self.shape}."
                )
            v_r = v_l
        else:
            v_r = _as_basis_matrix(right_basis, name="right_basis")
            if v_r.shape[0] != self.shape[1]:
                raise ValueError(
                    f"Expected right_basis with {self.shape[1]} rows, got shape {v_r.shape}."
                )

        vl_nz = v_l[self.nz_rows, :]
        vr_nz = v_r[self.nz_cols, :]
        projected = np.empty((self.ell, v_l.shape[1], v_r.shape[1]), dtype=float)
        for j in range(self.ell):
            projected[j] = (vl_nz * self.projector[:, j : j + 1]).T @ vr_nz
        return projected

    def reconstruct_reduced(
        self, restricted_values: np.ndarray, projected_basis: np.ndarray
    ) -> np.ndarray:
        """Evaluate ``sum_{j=1}^s c_j J_hat_j`` online in O(s * r_L * r_R) without lifting."""
        coeffs = np.asarray(restricted_values, dtype=float)
        proj = np.asarray(projected_basis, dtype=float)
        if proj.ndim != 3 or proj.shape[0] != self.ell:
            raise ValueError(
                f"Expected projected_basis of shape ({self.ell}, r_L, r_R), got {proj.shape}."
            )
        if coeffs.ndim != 1 or coeffs.shape[0] != self.ell:
            raise ValueError(
                f"Expected restricted_values of shape ({self.ell},), got {coeffs.shape}."
            )
        return np.tensordot(coeffs, proj, axes=(0, 0))
