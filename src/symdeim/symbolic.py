"""Symbolic expression restriction and automatic input stencil discovery."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import sympy as sp


def normalize_symbols(syms: Any) -> tuple[sp.Basic, ...]:
    """Normalize None, a single symbol/IndexedBase, Matrix, or iterable into a tuple."""
    if syms is None:
        return ()
    if isinstance(syms, (sp.Symbol, sp.Indexed, sp.IndexedBase)):
        return (syms,)
    if isinstance(syms, sp.MatrixBase):
        return tuple(syms)
    return tuple(syms)


def _ensure_sympy_expr(val: Any) -> sp.Expr:
    """Fast-path conversion to ``sp.Expr`` without redundant ``sympify`` calls."""
    return val if isinstance(val, sp.Expr) else sp.sympify(val)


def as_expression_list(expr: Any) -> list[sp.Expr]:
    """Convert a symbolic vector or matrix column into a flat list of SymPy expressions."""
    if isinstance(expr, sp.MatrixBase):
        return [_ensure_sympy_expr(e) for e in expr]
    if isinstance(expr, np.ndarray):
        return [_ensure_sympy_expr(e) for e in expr.ravel()]
    if isinstance(expr, (list, tuple)):
        return [_ensure_sympy_expr(e) for e in expr]
    raise TypeError(
        f"Expected a vector symbolic expression (Matrix, list, tuple, or ndarray), got {type(expr).__name__}."
    )


def _normalize_coords(coords: Any, n_expected: int | None, n_dims: int) -> np.ndarray:
    """Validate and reshape spatial coordinate arrays to shape (n, d)."""
    arr = np.asarray(coords, dtype=float)
    if arr.ndim == 1:
        if n_dims != 1:
            raise ValueError(
                f"Got 1D coords of shape {arr.shape}, expected {n_dims} spatial dimensions."
            )
        arr = arr.reshape(-1, 1)
    elif arr.ndim == 2:
        if arr.shape[1] != n_dims:
            raise ValueError(
                f"Expected coords with {n_dims} columns, got shape {arr.shape}."
            )
    else:
        raise ValueError(f"Expected 1D or 2D coords array, got shape {arr.shape}.")

    if n_expected is not None and arr.shape[0] != n_expected:
        raise ValueError(
            f"Coords row count ({arr.shape[0]}) does not match expected dimension ({n_expected})."
        )
    return arr


def _coord_substitutions(
    indices: Sequence[int] | np.ndarray,
    *,
    spatial_coords: Any = None,
    coords: Any = None,
) -> list[dict[sp.Basic, sp.Float]]:
    """Build per-row coordinate substitution dicts at the selected ``indices``."""
    idx = np.asarray(indices, dtype=np.intp)
    if idx.ndim != 1:
        raise ValueError(f"Expected 1D index array, got shape {idx.shape}.")

    coord_syms = normalize_symbols(spatial_coords)
    if not coord_syms:
        return [{} for _ in idx]

    if coords is None:
        raise ValueError(
            "Scalar template restriction requires numerical `coords` or runtime spatial arguments."
        )

    coord_arr = _normalize_coords(coords, n_expected=None, n_dims=len(coord_syms))
    if np.any(idx < 0) or np.any(idx >= coord_arr.shape[0]):
        raise ValueError(
            f"Selection indices out of bounds for coords with {coord_arr.shape[0]} rows."
        )

    return [
        {sym: sp.Float(coord_arr[int(i), k]) for k, sym in enumerate(coord_syms)}
        for i in idx
    ]


def restrict_expression(
    expr: Any,
    indices: Sequence[int] | np.ndarray,
    *,
    spatial_coords: Any = None,
    coords: Any = None,
) -> sp.Matrix:
    """Form the row-restricted symbolic vector E^T f(tau_s).

    Supports both:
    - Vector expressions of length n (sliced directly at ``indices``).
    - Scalar template expressions depending on ``spatial_coords`` (instantiated
      exclusively at the selected rows ``coords[indices]``, avoiding O(n) ASTs).
    """
    idx = np.asarray(indices, dtype=np.intp)
    if idx.ndim != 1:
        raise ValueError(f"Expected 1D index array, got shape {idx.shape}.")

    if isinstance(expr, (sp.MatrixBase, list, tuple, np.ndarray)):
        if isinstance(expr, np.ndarray):
            flat_seq = expr.ravel()
            n = len(flat_seq)
            if np.any(idx < 0) or np.any(idx >= n):
                raise ValueError(f"Selection indices out of bounds for vector of length {n}.")
            return sp.Matrix([_ensure_sympy_expr(flat_seq[int(i)]) for i in idx])
        n = len(expr)
        if np.any(idx < 0) or np.any(idx >= n):
            raise ValueError(f"Selection indices out of bounds for vector of length {n}.")
        return sp.Matrix([_ensure_sympy_expr(expr[int(i)]) for i in idx])

    scalar_expr = sp.sympify(expr)
    # Instantiate only the ell selected rows instead of building an O(n) symbolic vector.
    subs_list = _coord_substitutions(idx, spatial_coords=spatial_coords, coords=coords)
    return sp.Matrix([scalar_expr.subs(s) if s else scalar_expr for s in subs_list])


def _collect_free_symbols_and_indexed(expr: Any) -> tuple[set[sp.Basic], set[sp.Indexed]]:
    """Collect free_symbols and Indexed atoms from a SymPy expression or sequence."""
    if isinstance(expr, sp.Basic):
        return set(expr.free_symbols), set(expr.atoms(sp.Indexed))
    free: set[sp.Basic] = set()
    indexed: set[sp.Indexed] = set()
    for item in expr:
        sym_item = sp.sympify(item)
        free.update(sym_item.free_symbols)
        indexed.update(sym_item.atoms(sp.Indexed))
    return free, indexed


def discover_stencil(
    expr: Any, state_vars: Any
) -> tuple[np.ndarray, tuple[sp.Basic, ...]]:
    """Discover the minimal sorted subset of state variables referenced by ``expr``.

    Supports ``state_vars`` given either as a sequence/Matrix of SymPy symbols or
    ``Indexed`` atoms, or as a single ``sympy.IndexedBase``.

    Returns
    -------
    source_dofs:
        Sorted 1D array of active state indices in ``state_vars``.
    active_vars:
        Tuple of the corresponding active symbolic variables.
    """
    free, indexed = _collect_free_symbols_and_indexed(expr)

    if isinstance(state_vars, sp.IndexedBase):
        active_indices = sorted(
            {
                int(atom.indices[0])
                for atom in indexed
                if atom.base == state_vars and len(atom.indices) == 1
            }
        )
        source_dofs = np.asarray(active_indices, dtype=np.intp)
        active_vars = tuple(state_vars[int(i)] for i in source_dofs)
        return source_dofs, active_vars

    vars_tuple = normalize_symbols(state_vars)
    if not vars_tuple:
        return np.empty(0, dtype=np.intp), ()

    active_tokens = free | indexed
    active_indices = [i for i, var in enumerate(vars_tuple) if var in active_tokens]
    source_dofs = np.asarray(active_indices, dtype=np.intp)
    active_vars = tuple(vars_tuple[int(i)] for i in source_dofs)
    return source_dofs, active_vars


def discover_row_stencils(
    expr_list: Sequence[sp.Expr], state_vars: Any
) -> list[list[int]]:
    """Return sorted active state indices for each row of ``expr_list``."""
    vars_tuple = normalize_symbols(state_vars)
    var_to_col = {var: idx for idx, var in enumerate(vars_tuple)}
    has_indexed = any(isinstance(v, sp.Indexed) for v in vars_tuple)

    stencils: list[list[int]] = []
    for row_expr in expr_list:
        tokens: set[sp.Basic] = set(row_expr.free_symbols)
        if has_indexed:
            tokens.update(row_expr.atoms(sp.Indexed))
        cols = sorted(var_to_col[tok] for tok in tokens if tok in var_to_col)
        stencils.append(cols)
    return stencils
