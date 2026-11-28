"""Symbolic Sparse Matrix Discrete Empirical Interpolation Method (SMDEIM)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse as sps

from .codegen import compile_expression
from .selection import interpolation_matrix, select_indices
from .symbolic import as_expression_list, discover_stencil, normalize_symbols


class SparseMatrixDEIM:
    """Symbolic Sparse Matrix DEIM (SMDEIM) for sparse matrix-valued operators.

    Compresses the ``nnz`` structurally nonzero entries of a sparse matrix
    A(u, mu) in R^{m x n} onto an empirical basis U_M in R^{nnz x ell}, selects
    ell scalar matrix entries via Greedy DEIM or QDEIM, and compiles only those
    ell symbolic expressions with CSE and automatic stencil discovery.

    Parameters
    ----------
    basis:
        Empirical basis matrix of shape (nnz, ell) built from snapshots of the
        nonzero entries of A.
    nz_rows:
        1D array of row indices (length nnz) for the nonzero entries.
    nz_cols:
        1D array of column indices (length nnz) for the nonzero entries.
    shape:
        Full matrix shape (m, n).
    method:
        Index selection strategy: ``'qdeim'`` (default) or ``'greedy'``.
    """

    def __init__(
        self,
        basis: np.ndarray,
        nz_rows: Sequence[int] | np.ndarray,
        nz_cols: Sequence[int] | np.ndarray,
        shape: tuple[int, int],
        method: str = "qdeim",
    ) -> None:
        self.basis = np.asarray(basis, dtype=float)
        self.nz_rows = np.asarray(nz_rows, dtype=np.intp)
        self.nz_cols = np.asarray(nz_cols, dtype=np.intp)
        self.shape = (int(shape[0]), int(shape[1]))
        self.method = method

        self.nnz, self.ell = self.basis.shape
        if self.nz_rows.shape != (self.nnz,) or self.nz_cols.shape != (self.nnz,):
            raise ValueError(
                f"nz_rows {self.nz_rows.shape} and nz_cols {self.nz_cols.shape} "
                f"must both have length nnz={self.nnz}."
            )

        self.indices = select_indices(self.basis, method=method)
        self.projector = interpolation_matrix(self.basis, self.indices)
        self.selected_rows = self.nz_rows[self.indices]
        self.selected_cols = self.nz_cols[self.indices]

        self.restricted_exprs: list[Any] | None = None
        self.source_dofs: np.ndarray | None = None

    def compile(
        self,
        nz_exprs: Sequence[Any],
        *,
        state_vars: Any = None,
        parameters: Any = None,
        backend: str = "numpy",
        cse: bool = True,
    ) -> Callable[..., np.ndarray]:
        """Compile only the ell selected matrix entry expressions.

        Parameters
        ----------
        nz_exprs:
            Sequence of length ``nnz`` containing the symbolic expressions for each
            nonzero entry (e.g. from ``symbolic_sparse_jacobian``).
        state_vars:
            Optional state variable symbols (length n) for automatic stencil discovery.
        parameters:
            Optional parameter symbols.
        backend:
            ``'numpy'`` or ``'numba'``.
        cse:
            Enable ``sympy.cse`` common subexpression elimination.
        """
        expr_list = as_expression_list(list(nz_exprs))
        if len(expr_list) != self.nnz:
            raise ValueError(
                f"Expected {self.nnz} nonzero expressions, got {len(expr_list)}."
            )

        selected_exprs = [expr_list[int(i)] for i in self.indices]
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
