"""Automated symbolic Jacobian and Hessian derivation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import sympy as sp

from .symbolic import as_expression_list, discover_row_stencils, normalize_symbols


def _diff_wrt_tokens(
    exprs: list[sp.Expr], wrt_tokens: tuple[sp.Basic, ...]
) -> tuple[list[sp.Expr], tuple[sp.Symbol, ...], dict[sp.Symbol, sp.Basic]]:
    """Replace non-Symbol differentiation tokens (e.g. Indexed) with dummy Symbols."""
    subs_to_dummy: dict[sp.Basic, sp.Symbol] = {}
    subs_from_dummy: dict[sp.Symbol, sp.Basic] = {}
    diff_vars: list[sp.Symbol] = []

    for idx, tok in enumerate(wrt_tokens):
        if isinstance(tok, sp.Symbol):
            diff_vars.append(tok)
        else:
            dummy = sp.Dummy(f"_wrt_{idx}")
            subs_to_dummy[tok] = dummy
            subs_from_dummy[dummy] = tok
            diff_vars.append(dummy)

    if subs_to_dummy:
        exprs = [e.subs(subs_to_dummy) for e in exprs]
    return exprs, tuple(diff_vars), subs_from_dummy


def symbolic_jacobian(
    expr: Any, wrt: Any, *, simplify: bool = False
) -> sp.Matrix:
    """Compute the exact symbolic Jacobian matrix d(expr)/d(wrt).

    Parameters
    ----------
    expr:
        Scalar expression, sequence of expressions, or SymPy Matrix.
    wrt:
        Symbolic variable(s) with respect to which derivatives are taken.
    simplify:
        If True, apply ``sympy.simplify`` to each nonzero derivative entry.

    Returns
    -------
    SymPy Matrix of shape (len(expr), len(wrt)).
    """
    wrt_tokens = normalize_symbols(wrt)
    expr_list = (
        [sp.sympify(expr)]
        if isinstance(expr, sp.Expr) and not isinstance(expr, sp.MatrixBase)
        else as_expression_list(expr)
    )
    m, k = len(expr_list), len(wrt_tokens)
    if m == 0 or k == 0:
        return sp.zeros(m, k)

    exprs_sub, diff_vars, restore = _diff_wrt_tokens(expr_list, wrt_tokens)
    jac = sp.Matrix(exprs_sub).jacobian(list(diff_vars))
    if restore:
        jac = jac.subs(restore)
    if simplify:
        jac = jac.applyfunc(lambda v: sp.simplify(v) if v != 0 else v)
    return jac


def _prepare_state_dummies(
    vars_tuple: tuple[sp.Basic, ...], prefix: str = "_sv_"
) -> tuple[list[sp.Basic], dict[sp.Basic, sp.Symbol], dict[sp.Symbol, sp.Basic]]:
    """Substitute non-Symbol state tokens (e.g. Indexed) with dummy Symbols."""
    needs_dummy = any(not isinstance(v, sp.Symbol) for v in vars_tuple)
    if not needs_dummy:
        return list(vars_tuple), {}, {}
    dummies: list[sp.Basic] = [
        v if isinstance(v, sp.Symbol) else sp.Dummy(f"{prefix}{j}")
        for j, v in enumerate(vars_tuple)
    ]
    to_dummy = {v: d for v, d in zip(vars_tuple, dummies) if v is not d}
    from_dummy = {d: v for v, d in to_dummy.items()}
    return dummies, to_dummy, from_dummy


def _differentiate_entry(
    work_expr: sp.Expr,
    diff_var: sp.Basic,
    from_dummy: dict[sp.Symbol, sp.Basic],
    *,
    simplify: bool,
) -> sp.Expr:
    """Differentiate a single row expression wrt one variable and post-process."""
    d_expr = sp.diff(work_expr, diff_var)
    if d_expr == 0:
        return sp.Integer(0)
    if from_dummy:
        d_expr = d_expr.subs(from_dummy)
    if simplify:
        d_expr = sp.simplify(d_expr)
    return d_expr


def symbolic_sparse_jacobian(
    expr: Any, state_vars: Any, *, simplify: bool = False
) -> tuple[np.ndarray, np.ndarray, list[sp.Expr], tuple[int, int]]:
    """Compute the sparse symbolic Jacobian using per-row ``free_symbols`` stencils.

    For each row i, only derivatives wrt variables actually appearing in row i are
    computed, avoiding O(n^2) symbolic differentiation for localized operators.

    Returns
    -------
    rows, cols, deriv_exprs, shape
    """
    expr_list = as_expression_list(expr)
    vars_tuple = normalize_symbols(state_vars)
    m, n = len(expr_list), len(vars_tuple)
    if m == 0 or n == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), [], (m, n)

    stencils = discover_row_stencils(expr_list, vars_tuple)
    dummies, to_dummy, from_dummy = _prepare_state_dummies(vars_tuple)

    rows: list[int] = []
    cols: list[int] = []
    derivs: list[sp.Expr] = []

    for i, (row_expr, col_indices) in enumerate(zip(expr_list, stencils)):
        if not col_indices:
            continue
        work_expr = row_expr.subs(to_dummy) if to_dummy else row_expr
        for j in col_indices:
            d_expr = _differentiate_entry(work_expr, dummies[j], from_dummy, simplify=simplify)
            if d_expr == 0:
                continue
            rows.append(i)
            cols.append(j)
            derivs.append(d_expr)

    return (
        np.asarray(rows, dtype=np.intp),
        np.asarray(cols, dtype=np.intp),
        derivs,
        (m, n),
    )


def symbolic_sparse_jacobian_entries(
    expr: Any,
    state_vars: Any,
    rows: Sequence[int] | np.ndarray,
    cols: Sequence[int] | np.ndarray,
    *,
    simplify: bool = False,
) -> list[sp.Expr]:
    """Compute symbolic Jacobian derivatives only at the requested ``(rows, cols)`` entries.

    Achieves O(s) symbolic differentiation complexity when evaluating only ``s``
    SMDEIM-selected matrix entries from an ``n``-dimensional residual vector.
    """
    rows_arr = np.asarray(rows, dtype=np.intp)
    cols_arr = np.asarray(cols, dtype=np.intp)
    if rows_arr.ndim != 1 or cols_arr.ndim != 1 or rows_arr.shape != cols_arr.shape:
        raise ValueError("`rows` and `cols` must be 1D arrays of equal length.")

    if isinstance(expr, sp.MatrixBase):
        raw_seq: Any = expr
        m = len(expr)
    elif isinstance(expr, np.ndarray):
        raw_seq = expr.ravel()
        m = len(raw_seq)
    elif isinstance(expr, (list, tuple)):
        raw_seq = expr
        m = len(expr)
    else:
        raw_seq = as_expression_list(expr)
        m = len(raw_seq)

    if len(rows_arr) == 0:
        return []
    if np.any(rows_arr < 0) or np.any(rows_arr >= m):
        raise ValueError(f"`rows` contains indices out of bounds for length {m}.")

    is_indexed_base = isinstance(state_vars, sp.IndexedBase)
    if is_indexed_base:
        if np.any(cols_arr < 0):
            raise ValueError("`cols` contains negative indices for IndexedBase state_vars.")
        unique_cols = np.unique(cols_arr)
        idx_tokens = tuple(state_vars[int(c)] for c in unique_cols)
        dummies, to_dummy, from_dummy = _prepare_state_dummies(idx_tokens, prefix="_svc_")
        col_to_diff_var = {int(c): d for c, d in zip(unique_cols, dummies)}
    else:
        vars_tuple = normalize_symbols(state_vars)
        n = len(vars_tuple)
        if np.any(cols_arr < 0) or np.any(cols_arr >= n):
            raise ValueError(f"`cols` contains indices out of bounds for {n} state variables.")
        dummies, to_dummy, from_dummy = _prepare_state_dummies(vars_tuple)
        col_to_diff_var = {j: dummies[j] for j in range(n)}

    row_cache: dict[int, sp.Expr] = {}
    derivs: list[sp.Expr] = []

    for r_raw, c_raw in zip(rows_arr, cols_arr):
        r, c = int(r_raw), int(c_raw)
        if r not in row_cache:
            raw_r = raw_seq[r]
            row_expr = raw_r if isinstance(raw_r, sp.Expr) else sp.sympify(raw_r)
            row_cache[r] = row_expr.subs(to_dummy) if to_dummy else row_expr
        derivs.append(
            _differentiate_entry(row_cache[r], col_to_diff_var[c], from_dummy, simplify=simplify)
        )

    return derivs


def symbolic_hessian(
    expr: Any, wrt: Any, *, simplify: bool = False
) -> sp.Matrix | list[sp.Matrix]:
    """Compute the exact symbolic Hessian d^2(expr)/d(wrt)^2.

    For a scalar ``expr``, returns a symmetric (k, k) ``sp.Matrix``.
    For a vector ``expr`` of length m, returns a list of m symmetric (k, k) matrices.
    """
    wrt_tokens = normalize_symbols(wrt)
    is_scalar = isinstance(expr, sp.Expr) and not isinstance(expr, sp.MatrixBase)
    expr_list = [sp.sympify(expr)] if is_scalar else as_expression_list(expr)
    k = len(wrt_tokens)

    if k == 0:
        empty = sp.zeros(0, 0)
        return empty if is_scalar else [empty.copy() for _ in expr_list]

    exprs_sub, diff_vars, restore = _diff_wrt_tokens(expr_list, wrt_tokens)
    hessians: list[sp.Matrix] = []

    for row_expr in exprs_sub:
        grad = [sp.diff(row_expr, v) for v in diff_vars]
        h_mat = sp.zeros(k, k)
        for a in range(k):
            if grad[a] == 0:
                continue
            for b in range(a, k):
                d2 = sp.diff(grad[a], diff_vars[b])
                if d2 != 0:
                    if restore:
                        d2 = d2.subs(restore)
                    if simplify:
                        d2 = sp.simplify(d2)
                    h_mat[a, b] = d2
                    if a != b:
                        h_mat[b, a] = d2
        hessians.append(h_mat)

    return hessians[0] if is_scalar else hessians
