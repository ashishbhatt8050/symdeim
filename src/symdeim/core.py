"""High-level SymDEIM class implementing offline symbolic restriction and online reconstruction."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import sympy as sp

from .codegen import compile_expression
from .diff import symbolic_hessian, symbolic_jacobian
from .selection import interpolation_matrix, select_indices, selection_matrix
from .symbolic import (
    _coord_substitutions,
    as_expression_list,
    discover_stencil,
    normalize_symbols,
    restrict_expression,
)


def _instantiate_scalar_jacobian(
    scalar_expr: sp.Expr,
    diff_vars: tuple[sp.Basic, ...],
    subs_list: list[dict[sp.Basic, Any]],
    *,
    simplify: bool,
) -> sp.Matrix:
    """Differentiate a scalar template wrt ``diff_vars`` before row substitution."""
    if not diff_vars:
        return sp.zeros(len(subs_list), 0)
    scalar_jac = symbolic_jacobian(scalar_expr, diff_vars, simplify=simplify)
    entries = list(scalar_jac)
    return sp.Matrix([[e.subs(s) if s else e for e in entries] for s in subs_list])


def _instantiate_scalar_hessian(
    scalar_expr: sp.Expr,
    diff_vars: tuple[sp.Basic, ...],
    subs_list: list[dict[sp.Basic, Any]],
    *,
    simplify: bool,
) -> list[sp.Matrix]:
    """Differentiate a scalar template twice wrt ``diff_vars`` before row substitution."""
    if not diff_vars:
        return [sp.zeros(0, 0) for _ in subs_list]
    scalar_hess = symbolic_hessian(scalar_expr, diff_vars, simplify=simplify)
    assert isinstance(scalar_hess, sp.Matrix)
    return [scalar_hess.subs(s) if s else scalar_hess.copy() for s in subs_list]


class SymDEIM:
    """Symbolic Discrete Empirical Interpolation Method (SymDEIM).

    Automates offline row restriction (E^T f), symbolic Jacobian/Hessian derivation,
    CSE-based numerical code generation, and online vector/tensor reconstruction.

    Parameters
    ----------
    basis:
        Empirical basis matrix U of shape (n, ell) obtained from POD snapshots.
    method:
        Interpolation index selection strategy: ``'qdeim'`` (default) or ``'greedy'``.
    coords:
        Optional spatial coordinate array of shape (n,) or (n, d) associated with the
        rows of ``basis``. When provided, scalar template expressions can be restricted
        directly at the selected interpolation nodes offline.
    """

    def __init__(
        self,
        basis: np.ndarray,
        method: str = "qdeim",
        coords: np.ndarray | None = None,
    ) -> None:
        self.basis = np.asarray(basis, dtype=float)
        self.method = method
        self.indices = select_indices(self.basis, method=method)
        self.n, self.ell = self.basis.shape
        self.projector = interpolation_matrix(self.basis, self.indices)
        self.coords = None if coords is None else np.asarray(coords, dtype=float)

        # Populated during compile() for inspection and testing.
        self.restricted_expr: sp.Matrix | None = None
        self.restricted_jacobian_expr: sp.Matrix | None = None
        self.restricted_hessian_expr: list[sp.Matrix] | sp.Matrix | None = None
        self.source_dofs: np.ndarray | None = None

    @property
    def selection_matrix(self) -> np.ndarray:
        """Boolean selection matrix E of shape (n, ell)."""
        return selection_matrix(self.n, self.indices)

    def reconstruct(self, restricted_values: np.ndarray) -> np.ndarray:
        """Reconstruct full-order approximation U (E^T U)^{-1} (E^T f) from restricted entries."""
        vals = np.asarray(restricted_values, dtype=float)
        return self.projector @ vals

    def _compile_scalar_unbound(
        self,
        scalar_expr: sp.Expr,
        coord_syms: tuple[sp.Basic, ...],
        param_syms: tuple[sp.Basic, ...],
        state_syms: tuple[sp.Basic, ...],
        wrt_syms: tuple[sp.Basic, ...],
        *,
        compute_jacobian: bool,
        compute_hessian: bool,
        backend: str,
        cse: bool,
        simplify: bool,
    ) -> Any:
        """Compile a scalar template when spatial coordinates are supplied at runtime."""
        spatial_bases = [sp.IndexedBase(f"_sym_coord_{k}") for k in range(len(coord_syms))]
        subs_list = [
            {sym: spatial_bases[k][r] for k, sym in enumerate(coord_syms)}
            for r in range(self.ell)
        ]
        row_exprs = sp.Matrix([scalar_expr.subs(s) for s in subs_list])
        self.restricted_expr = row_exprs

        arg_groups: list[Any] = []
        if state_syms:
            arg_groups.append(state_syms)
        arg_groups.extend(param_syms)
        arg_groups.extend(spatial_bases)

        def _slice_runtime_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
            n_fixed = (1 if state_syms else 0) + len(param_syms)
            if len(args) != n_fixed + len(coord_syms):
                raise TypeError(
                    f"Expected {n_fixed + len(coord_syms)} arguments, got {len(args)}."
                )
            fixed = list(args[:n_fixed])
            coord_vals = []
            for c_arg in args[n_fixed:]:
                arr = np.asarray(c_arg, dtype=float)
                if arr.ndim == 1 and arr.shape[0] == self.n and self.n != self.ell:
                    coord_vals.append(arr[self.indices])
                elif arr.ndim == 1 and arr.shape[0] == self.ell:
                    coord_vals.append(arr)
                else:
                    raise ValueError(
                        f"Expected spatial coordinate array of length {self.n} or {self.ell}, "
                        f"got shape {arr.shape}."
                    )
            return tuple(fixed + coord_vals)

        raw_f = compile_expression(
            row_exprs, arg_groups, backend=backend, cse=cse, output_shape=(self.ell,)
        )

        def eval_f(*args: Any) -> np.ndarray:
            return raw_f(*_slice_runtime_args(args))

        outputs: list[Callable[..., np.ndarray]] = [eval_f]

        if compute_jacobian:
            # Differentiate scalar_expr before spatial substitution so wrt=spatial_coords works.
            jac_expr = _instantiate_scalar_jacobian(
                scalar_expr, wrt_syms, subs_list, simplify=simplify
            )
            self.restricted_jacobian_expr = jac_expr
            raw_jac = compile_expression(
                jac_expr,
                arg_groups,
                backend=backend,
                cse=cse,
                output_shape=(self.ell, len(wrt_syms)),
            )

            def eval_jac(*args: Any) -> np.ndarray:
                return raw_jac(*_slice_runtime_args(args))

            outputs.append(eval_jac)

        if compute_hessian:
            hess_expr = _instantiate_scalar_hessian(
                scalar_expr, wrt_syms, subs_list, simplify=simplify
            )
            self.restricted_hessian_expr = hess_expr
            k_wrt = len(wrt_syms)
            raw_hess = compile_expression(
                hess_expr,
                arg_groups,
                backend=backend,
                cse=cse,
                output_shape=(self.ell, k_wrt, k_wrt),
            )

            def eval_hess(*args: Any) -> np.ndarray:
                return raw_hess(*_slice_runtime_args(args))

            outputs.append(eval_hess)

        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def compile(
        self,
        expr: Any,
        *,
        spatial_coords: Any = None,
        parameters: Any = None,
        state_vars: Any = None,
        coords: np.ndarray | None = None,
        wrt: Any = None,
        compute_jacobian: bool = False,
        compute_hessian: bool = False,
        compact_jacobian: bool = False,
        backend: str = "numpy",
        cse: bool = True,
        simplify: bool = False,
    ) -> Callable[..., np.ndarray] | tuple[Callable[..., np.ndarray], ...]:
        """Symbolically restrict ``expr`` to DEIM rows and compile numerical evaluators.

        Parameters
        ----------
        expr:
            Symbolic vector expression of length n, or a scalar template expression
            in ``spatial_coords`` and ``parameters``/``state_vars``.
        spatial_coords:
            Spatial coordinate symbol(s) for scalar template expressions.
        parameters:
            Parameter symbol(s) passed to the compiled callables.
        state_vars:
            State variable symbols (length n) or ``IndexedBase`` for state-dependent operators.
        coords:
            Optional (n,) or (n, d) spatial grid array overriding ``self.coords``.
        wrt:
            Variables for Jacobian/Hessian differentiation. Defaults to ``state_vars``
            if provided, otherwise ``parameters``.
        compute_jacobian:
            If True, also derive and compile the row-restricted Jacobian.
        compute_hessian:
            If True, also derive and compile the row-restricted Hessian.
        compact_jacobian:
            If True and ``state_vars`` is reduced to ``source_dofs``, return the compact
            (ell, len(source_dofs)) Jacobian instead of scattering into (ell, n).
        backend:
            Compilation target: ``'numpy'`` or ``'numba'``.
        cse:
            Whether to apply SymPy common subexpression elimination.
        simplify:
            Whether to algebraically simplify derivative expressions before codegen.

        Returns
        -------
        ``eval_f`` if neither derivative flag is set; otherwise a tuple
        ``(eval_f, [eval_jac], [eval_hess])``.
        """
        coord_syms = normalize_symbols(spatial_coords)
        param_syms = normalize_symbols(parameters)
        state_syms = normalize_symbols(state_vars)
        coords_eff = self.coords if coords is None else np.asarray(coords, dtype=float)

        is_vector = isinstance(expr, (sp.MatrixBase, list, tuple, np.ndarray))
        scalar_expr: sp.Expr | None = None
        coord_subs: list[dict[sp.Basic, Any]] | None = None
        if wrt is None:
            wrt_syms = state_syms if state_syms else param_syms
        else:
            wrt_syms = normalize_symbols(wrt)

        if not is_vector:
            scalar_expr = sp.sympify(expr)
            if (compute_jacobian or compute_hessian) and not wrt_syms:
                raise ValueError(
                    "Cannot differentiate without `wrt`, `state_vars`, or `parameters`."
                )

            if coord_syms and coords_eff is None:
                return self._compile_scalar_unbound(
                    scalar_expr,
                    coord_syms,
                    param_syms,
                    state_syms,
                    wrt_syms,
                    compute_jacobian=compute_jacobian,
                    compute_hessian=compute_hessian,
                    backend=backend,
                    cse=cse,
                    simplify=simplify,
                )

            coord_subs = _coord_substitutions(
                self.indices, spatial_coords=coord_syms, coords=coords_eff
            )
            restricted_expr = sp.Matrix(
                [scalar_expr.subs(s) if s else scalar_expr for s in coord_subs]
            )
        else:
            restricted_expr = restrict_expression(as_expression_list(expr), self.indices)

        self.restricted_expr = restricted_expr

        # Automatic input stencil discovery when state_vars are provided.
        source_dofs: np.ndarray | None = None
        active_state_vars: tuple[sp.Basic, ...] = ()
        if state_vars is not None:
            source_dofs, active_state_vars = discover_stencil(restricted_expr, state_vars)
            self.source_dofs = source_dofs
            n_full_state = (
                len(state_syms) if not isinstance(state_vars, sp.IndexedBase) else self.n
            )
        else:
            self.source_dofs = None
            n_full_state = 0

        arg_groups: list[Any] = []
        if state_vars is not None:
            arg_groups.append(active_state_vars)
        arg_groups.extend(param_syms)

        def _prepare_call_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
            if state_vars is None:
                return args
            if len(args) != 1 + len(param_syms):
                raise TypeError(
                    f"Expected {1 + len(param_syms)} arguments (state, *parameters), "
                    f"got {len(args)}."
                )
            u_in = np.asarray(args[0], dtype=float)
            assert source_dofs is not None
            if u_in.shape[0] == len(source_dofs):
                u_loc = u_in
            elif u_in.shape[0] == n_full_state:
                u_loc = u_in[source_dofs]
            else:
                raise ValueError(
                    f"Expected state input of leading dimension {len(source_dofs)} "
                    f"(stencil) or {n_full_state} (full), got {u_in.shape}."
                )
            return (u_loc, *args[1:])

        raw_f = compile_expression(
            restricted_expr, arg_groups, backend=backend, cse=cse, output_shape=(self.ell,)
        )

        def eval_f(*args: Any) -> np.ndarray:
            return raw_f(*_prepare_call_args(args))

        outputs: list[Callable[..., np.ndarray]] = [eval_f]

        # Determine whether differentiation is wrt state variables (use active stencil!).
        diff_is_state = (
            state_vars is not None
            and wrt is None
        )

        if compute_jacobian:
            if not wrt_syms and not diff_is_state:
                raise ValueError(
                    "Cannot compute Jacobian without `wrt`, `state_vars`, or `parameters`."
                )
            diff_vars = active_state_vars if diff_is_state else wrt_syms
            if scalar_expr is not None and coord_subs is not None:
                # Differentiate before substituting coords[indices] so wrt=spatial_coords works.
                jac_expr = _instantiate_scalar_jacobian(
                    scalar_expr, diff_vars, coord_subs, simplify=simplify
                )
            else:
                jac_expr = symbolic_jacobian(restricted_expr, diff_vars, simplify=simplify)
            self.restricted_jacobian_expr = jac_expr
            raw_jac = compile_expression(
                jac_expr,
                arg_groups,
                backend=backend,
                cse=cse,
                output_shape=(self.ell, len(diff_vars)),
            )

            if diff_is_state and not compact_jacobian:
                assert source_dofs is not None

                def eval_jac(*args: Any) -> np.ndarray:
                    j_loc = raw_jac(*_prepare_call_args(args))
                    j_full = np.zeros((self.ell, n_full_state), dtype=float)
                    if len(source_dofs) > 0:
                        j_full[:, source_dofs] = j_loc
                    return j_full

            else:

                def eval_jac(*args: Any) -> np.ndarray:
                    return raw_jac(*_prepare_call_args(args))

            outputs.append(eval_jac)

        if compute_hessian:
            if not wrt_syms and not diff_is_state:
                raise ValueError(
                    "Cannot compute Hessian without `wrt`, `state_vars`, or `parameters`."
                )
            diff_vars = active_state_vars if diff_is_state else wrt_syms
            if scalar_expr is not None and coord_subs is not None:
                hess_expr = _instantiate_scalar_hessian(
                    scalar_expr, diff_vars, coord_subs, simplify=simplify
                )
            else:
                hess_expr = symbolic_hessian(restricted_expr, diff_vars, simplify=simplify)
            self.restricted_hessian_expr = hess_expr
            k_loc = len(diff_vars)
            raw_hess = compile_expression(
                hess_expr,
                arg_groups,
                backend=backend,
                cse=cse,
                output_shape=(self.ell, k_loc, k_loc),
            )

            if diff_is_state and not compact_jacobian:
                assert source_dofs is not None

                def eval_hess(*args: Any) -> np.ndarray:
                    h_loc = raw_hess(*_prepare_call_args(args))
                    h_full = np.zeros((self.ell, n_full_state, n_full_state), dtype=float)
                    if len(source_dofs) > 0:
                        h_full[:, source_dofs[:, None], source_dofs[None, :]] = h_loc
                    return h_full

            else:

                def eval_hess(*args: Any) -> np.ndarray:
                    return raw_hess(*_prepare_call_args(args))

            outputs.append(eval_hess)

        return outputs[0] if len(outputs) == 1 else tuple(outputs)
