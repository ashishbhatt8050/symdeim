"""Optional pyMOR Operator adapter backed by SymDEIM symbolic manipulation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sps
import sympy as sp

from .codegen import compile_expression
from .core import SymDEIM
from .diff import symbolic_sparse_jacobian
from .mdeim import SparseMatrixDEIM, _as_basis_matrix
from .symbolic import as_expression_list, discover_stencil, normalize_symbols

try:
    from pymor.operators.interface import Operator
    from pymor.operators.numpy import NumpyMatrixOperator
    from pymor.parameters.base import Mu, Parameters
    from pymor.vectorarrays.numpy import NumpyVectorSpace

    HAS_PYMOR = True
    _PYMOR_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - tested when pyMOR is absent
    HAS_PYMOR = False
    _PYMOR_IMPORT_ERROR = exc


def _normalize_parameter_spec(
    parameters: Any,
) -> tuple[dict[str, tuple[sp.Basic, ...]], tuple[sp.Basic, ...]]:
    """Convert symbolic parameter specifications into name -> symbols mapping."""
    if parameters is None:
        return {}, ()
    if isinstance(parameters, Mapping):
        mapping: dict[str, tuple[sp.Basic, ...]] = {}
        flat: list[sp.Basic] = []
        for name in sorted(parameters.keys()):
            syms = normalize_symbols(parameters[name])
            if not syms:
                raise ValueError(f"Parameter {name!r} must map to at least one symbol.")
            mapping[str(name)] = syms
            flat.extend(syms)
        return mapping, tuple(flat)

    syms = normalize_symbols(parameters)
    mapping = {}
    flat_sorted: list[sp.Basic] = []
    for sym in sorted(syms, key=lambda s: str(s)):
        key = str(sym)
        mapping[key] = (sym,)
        flat_sorted.append(sym)
    return mapping, tuple(flat_sorted)


if HAS_PYMOR:

    def _extract_param_scalars(
        parameters_obj: Parameters,
        param_map: dict[str, tuple[sp.Basic, ...]],
        mu: Any,
    ) -> list[float]:
        if not parameters_obj:
            parameters_obj.assert_compatible(mu)
            return []
        if mu is not None and not isinstance(mu, Mu):
            mu = parameters_obj.parse(mu)
        parameters_obj.assert_compatible(mu)
        scalars: list[float] = []
        for p_name, syms in param_map.items():
            val = np.asarray(mu[p_name], dtype=float).ravel()
            for idx in range(len(syms)):
                scalars.append(float(val[idx]))
        return scalars

    def _normalize_state_symbols(state_vars: Any, owner_name: str) -> tuple[sp.Basic, ...]:
        """Validate explicit state variable sequence for pyMOR operators."""
        if isinstance(state_vars, sp.IndexedBase):
            raise TypeError(
                f"Pass an explicit sequence of state symbols (e.g. sp.symbols('u_:n') "
                f"or [u[i] for i in range(n)]) to {owner_name}."
            )
        return normalize_symbols(state_vars)

    def _align_sparse_jacobian_exprs(
        expr_list: list[sp.Expr],
        state_tuple: tuple[sp.Basic, ...],
        nz_rows: np.ndarray,
        nz_cols: np.ndarray,
    ) -> list[sp.Expr]:
        """Extract sparse Jacobian expressions ordered along ``(nz_rows, nz_cols)``."""
        rows, cols, derivs, _ = symbolic_sparse_jacobian(expr_list, state_tuple)
        if np.array_equal(rows, nz_rows) and np.array_equal(cols, nz_cols):
            return derivs
        expr_map = {(int(r), int(c)): d for r, c, d in zip(rows, cols, derivs)}
        return [expr_map.get((int(r), int(c)), sp.Integer(0)) for r, c in zip(nz_rows, nz_cols)]

    class _RestrictableMatrixOperator(NumpyMatrixOperator):
        """NumpyMatrixOperator supporting row restriction for EmpiricalInterpolatedOperator."""

        def restricted(self, dofs):
            dofs_arr = np.asarray(dofs, dtype=np.intp)
            sub = self.matrix[dofs_arr, :]
            if sps.issparse(sub):
                sub_coo = sub.tocoo()
                cols = np.unique(sub_coo.col).astype(np.intp)
                sub_restricted = sub.tocsc()[:, cols].tocsr() if len(cols) else sps.csr_matrix((len(dofs_arr), 0))
            else:
                cols = np.flatnonzero(np.any(sub != 0, axis=0)).astype(np.intp)
                sub_restricted = np.ascontiguousarray(sub[:, cols])
            return NumpyMatrixOperator(sub_restricted, name=f"{self.name}_restricted"), cols

    class SymDEIMOperator(Operator):
        """pyMOR ``Operator`` wrapping a symbolic SymPy vector expression.

        Provides automated evaluation (``apply``), symbolic row restriction with
        automatic ``free_symbols`` stencil discovery (``restricted`` / ``_restricted``),
        and exact compiled Jacobians returning ``NumpyMatrixOperator`` (``jacobian``).

        Parameters
        ----------
        expr:
            Symbolic vector expression (length m) defining the operator output.
        state_vars:
            State variables (length n) corresponding to ``source`` degrees of freedom.
        parameters:
            Optional mapping ``{param_name: symbol_or_symbols}`` or sequence of SymPy
            symbols mapped onto pyMOR ``Parameters``.
        backend:
            Code generation backend (``'numpy'`` or ``'numba'``).
        cse:
            Enable ``sympy.cse`` during compilation.
        sparse_jacobian:
            If True, ``jacobian`` returns a sparse CSR ``NumpyMatrixOperator``; if False,
            a dense array. When ``None`` (default), uses sparse assembly when ``n > 64``
            and Jacobian density is below 25%.
        name:
            Optional operator name.
        """

        linear = False
        _parameters_varargs_warning = False

        def __init__(
            self,
            expr: Any,
            state_vars: Any,
            parameter_symbols: Any = None,
            *,
            solver: Any = None,
            backend: str = "numpy",
            cse: bool = True,
            sparse_jacobian: bool | None = None,
            name: str | None = None,
            **kwargs: Any,
        ) -> None:
            if parameter_symbols is None and "parameters" in kwargs:
                parameter_symbols = kwargs.pop("parameters")
            if kwargs:
                raise TypeError(
                    f"SymDEIMOperator.__init__() got unexpected keyword argument(s): "
                    f"{', '.join(kwargs)}"
                )

            expr_list = as_expression_list(expr)
            state_tuple = _normalize_state_symbols(state_vars, "SymDEIMOperator")
            param_map, param_syms = _normalize_parameter_spec(parameter_symbols)

            expr = tuple(expr_list)
            state_vars = state_tuple
            parameter_symbols = param_map
            self.__auto_init(locals())
            self._param_map = param_map
            self._param_syms = param_syms
            self.source = NumpyVectorSpace(len(state_tuple))
            self.range = NumpyVectorSpace(len(expr_list))
            self.parameters_own = Parameters({k: len(v) for k, v in param_map.items()})

            arg_groups: list[Any] = [state_tuple, *param_syms]
            self._eval_f = compile_expression(
                list(self.expr),
                arg_groups,
                backend=backend,
                cse=cse,
                output_shape=(len(self.expr),),
            )

            jac_rows, jac_cols, jac_exprs, jac_shape = symbolic_sparse_jacobian(
                list(self.expr), state_tuple
            )
            self._jac_rows = jac_rows
            self._jac_cols = jac_cols
            self._jac_exprs = tuple(jac_exprs)
            self._jac_shape = jac_shape

            if sparse_jacobian is None:
                total = jac_shape[0] * jac_shape[1]
                self._use_sparse_jac = (
                    jac_shape[1] > 64 and total > 0 and (len(jac_exprs) / total) < 0.25
                )
            else:
                self._use_sparse_jac = bool(sparse_jacobian)

            if jac_exprs:
                self._eval_jac_nz = compile_expression(
                    jac_exprs,
                    arg_groups,
                    backend=backend,
                    cse=cse,
                    output_shape=(len(jac_exprs),),
                )
            else:
                self._eval_jac_nz = None

        def _extract_param_scalars(self, mu: Any) -> list[float]:
            return _extract_param_scalars(self.parameters, self._param_map, mu)

        def apply(self, U, mu=None):
            assert U in self.source
            param_vals = self._extract_param_scalars(mu)
            if len(U) == 0:
                return self.range.zeros(0)

            u_np = U.to_numpy()
            if len(U) == 1:
                out = self._eval_f(u_np[:, 0], *param_vals).reshape(self.range.dim, 1)
            else:
                out = self._eval_f(u_np, *param_vals)
            return self.range.make_array(out)

        def _restricted(self, dofs):
            """Symbolically slice expressions to ``dofs`` and discover ``source_dofs``."""
            dofs_arr = np.asarray(dofs, dtype=np.intp)
            if dofs_arr.ndim != 1:
                raise ValueError(f"Expected 1D `dofs`, got shape {dofs_arr.shape}.")
            if np.any(dofs_arr < 0) or np.any(dofs_arr >= self.range.dim):
                raise ValueError(
                    f"Restriction `dofs` out of range for dimension {self.range.dim}."
                )

            sliced_expr = [self.expr[int(d)] for d in dofs_arr]
            source_dofs, active_state_vars = discover_stencil(sliced_expr, self.state_vars)
            restricted_op = SymDEIMOperator(
                expr=sliced_expr,
                state_vars=active_state_vars,
                parameter_symbols=self._param_map,
                backend=self.backend,
                cse=self.cse,
                sparse_jacobian=False,
                name=f"{self.name}_restricted",
            )
            return restricted_op, source_dofs

        def restricted(self, dofs):
            """Restrict operator range to ``dofs`` and return ``(restricted_op, source_dofs)``."""
            return self._restricted(dofs)

        def jacobian(self, U, mu=None):
            """Compute exact analytical Jacobian as a ``NumpyMatrixOperator``."""
            assert U in self.source
            assert len(U) == 1
            param_vals = self._extract_param_scalars(mu)
            u_vec = U.to_numpy()[:, 0]

            if self._eval_jac_nz is None:
                mat = (
                    sps.csr_matrix(self._jac_shape, dtype=float)
                    if self._use_sparse_jac
                    else np.zeros(self._jac_shape, dtype=float)
                )
            else:
                nz_vals = self._eval_jac_nz(u_vec, *param_vals)
                if self._use_sparse_jac:
                    mat = sps.csr_matrix(
                        (nz_vals, (self._jac_rows, self._jac_cols)),
                        shape=self._jac_shape,
                        dtype=float,
                    )
                else:
                    mat = np.zeros(self._jac_shape, dtype=float)
                    mat[self._jac_rows, self._jac_cols] = nz_vals

            return _RestrictableMatrixOperator(
                mat,
                solver=self._jacobian_solver,
                name=f"{self.name}_jacobian",
            )

    class SymDEIMHyperReducedOperator(Operator):
        """Reduced pyMOR ``Operator`` combining vector SymDEIM residuals with SMDEIM Jacobians.

        Strictly separates offline precomputation from online evaluation so neither
        ``apply`` nor ``jacobian`` touches ``n``-dimensional arrays:

        * ``apply(U_r, mu)`` lifts only ``f_stencil`` states (``V_f_stencil @ u_r``),
          evaluates the ``ell_f`` compiled vector-DEIM entries, and multiplies by
          ``M_f_hat = V_L^T U_f (E_f^T U_f)^{-1}``.
        * ``jacobian(U_r, mu)`` lifts only ``jac_stencil`` states (``V_jac_stencil @ u_r``),
          evaluates the ``s`` compiled SMDEIM Jacobian entries, contracts
          ``sum_{j=1}^s c_j J_hat_j`` via ``smdeim.reconstruct_reduced``, and
          returns ``NumpyMatrixOperator(J_red)``.
        """

        linear = False
        _parameters_varargs_warning = False

        def __init__(
            self,
            basis: Any,
            f_deim: SymDEIM,
            smdeim: SparseMatrixDEIM,
            *,
            operator: SymDEIMOperator | None = None,
            expr: Any = None,
            state_vars: Any = None,
            parameter_symbols: Any = None,
            nz_exprs: Sequence[Any] | None = None,
            left_basis: Any | None = None,
            eval_f: Any = None,
            eval_jac: Any = None,
            backend: str | None = None,
            cse: bool | None = None,
            solver: Any = None,
            name: str | None = None,
            **kwargs: Any,
        ) -> None:
            if parameter_symbols is None and "parameters" in kwargs:
                parameter_symbols = kwargs.pop("parameters")
            if kwargs:
                raise TypeError(
                    f"SymDEIMHyperReducedOperator.__init__() got unexpected keyword "
                    f"argument(s): {', '.join(kwargs)}"
                )
            if not isinstance(f_deim, SymDEIM):
                raise TypeError(f"Expected `f_deim` to be a SymDEIM instance, got {type(f_deim).__name__}.")
            if not isinstance(smdeim, SparseMatrixDEIM):
                raise TypeError(
                    f"Expected `smdeim` to be a SparseMatrixDEIM instance, got {type(smdeim).__name__}."
                )

            v_r = _as_basis_matrix(basis, name="basis")
            v_l = v_r if left_basis is None else _as_basis_matrix(left_basis, name="left_basis")
            if f_deim.n != v_l.shape[0]:
                raise ValueError(
                    f"Vector DEIM dimension ({f_deim.n}) does not match left basis rows ({v_l.shape[0]})."
                )
            if smdeim.shape != (v_l.shape[0], v_r.shape[0]):
                raise ValueError(
                    f"SMDEIM shape {smdeim.shape} does not match basis shapes "
                    f"({v_l.shape[0]}, {v_r.shape[0]})."
                )

            if operator is not None:
                if not isinstance(operator, SymDEIMOperator):
                    raise TypeError(
                        f"Expected `operator` to be a SymDEIMOperator, got {type(operator).__name__}."
                    )
                eff_backend = operator.backend if backend is None else backend
                eff_cse = operator.cse if cse is None else cse
                resolved_expr = list(operator.expr) if expr is None else as_expression_list(expr)
                resolved_state_vars = (
                    operator.state_vars
                    if state_vars is None
                    else _normalize_state_symbols(state_vars, "SymDEIMHyperReducedOperator")
                )
                param_map, param_syms = (
                    (operator._param_map, operator._param_syms)
                    if parameter_symbols is None
                    else _normalize_parameter_spec(parameter_symbols)
                )
                if name is None:
                    name = f"{operator.name}_hyperreduced"
            else:
                eff_backend = "numpy" if backend is None else backend
                eff_cse = True if cse is None else cse
                param_map, param_syms = _normalize_parameter_spec(parameter_symbols)
                if (eval_f is None or (eval_jac is None and nz_exprs is None)) and (
                    expr is None or state_vars is None
                ):
                    raise ValueError(
                        "Provide either `operator`, both `expr` and `state_vars`, "
                        "or precompiled `eval_f` and `eval_jac`."
                    )
                resolved_expr = [] if expr is None else as_expression_list(expr)
                resolved_state_vars = (
                    ()
                    if state_vars is None
                    else _normalize_state_symbols(state_vars, "SymDEIMHyperReducedOperator")
                )

            if nz_exprs is not None:
                resolved_nz_exprs = as_expression_list(list(nz_exprs))
            elif eval_jac is not None:
                resolved_nz_exprs = []
            elif (
                operator is not None
                and hasattr(operator, "_jac_exprs")
                and np.array_equal(operator._jac_rows, smdeim.nz_rows)
                and np.array_equal(operator._jac_cols, smdeim.nz_cols)
            ):
                resolved_nz_exprs = list(operator._jac_exprs)
            else:
                resolved_nz_exprs = _align_sparse_jacobian_exprs(
                    resolved_expr, resolved_state_vars, smdeim.nz_rows, smdeim.nz_cols
                )

            self.__auto_init(locals())
            self._param_map = param_map
            self._param_syms = param_syms
            self.source = NumpyVectorSpace(v_r.shape[1])
            self.range = NumpyVectorSpace(v_l.shape[1])
            self.parameters_own = Parameters({k: len(v) for k, v in param_map.items()})

            if eval_f is None:
                self._eval_f = f_deim.compile(
                    resolved_expr,
                    state_vars=resolved_state_vars,
                    parameters=param_syms,
                    backend=eff_backend,
                    cse=eff_cse,
                )
            else:
                if f_deim.source_dofs is None:
                    raise ValueError(
                        "Precompiled `eval_f` requires `f_deim.source_dofs` to be populated."
                    )
                self._eval_f = eval_f

            if eval_jac is None:
                if len(resolved_state_vars) == 0 and operator is None and state_vars is None:
                    raise ValueError(
                        "Compiling SMDEIM Jacobian requires `state_vars` (or `operator`)."
                    )
                self._eval_jac = smdeim.compile(
                    resolved_nz_exprs,
                    state_vars=resolved_state_vars,
                    parameters=param_syms,
                    backend=eff_backend,
                    cse=eff_cse,
                )
            else:
                if smdeim.source_dofs is None:
                    raise ValueError(
                        "Precompiled `eval_jac` requires `smdeim.source_dofs` to be populated."
                    )
                self._eval_jac = eval_jac

            self.f_stencil = np.asarray(f_deim.source_dofs, dtype=np.intp).copy()
            self.jac_stencil = np.asarray(smdeim.source_dofs, dtype=np.intp).copy()
            self.V_f_stencil = np.ascontiguousarray(v_r[self.f_stencil, :])
            self.V_jac_stencil = np.ascontiguousarray(v_r[self.jac_stencil, :])
            self.projected_f_basis = np.ascontiguousarray(v_l.T @ f_deim.projector)
            self.projected_jac_basis = np.ascontiguousarray(smdeim.project_basis(v_l, v_r))

        def apply(self, U, mu=None):
            """Evaluate reduced vector-DEIM residual using only ``f_stencil`` states."""
            assert U in self.source
            param_vals = _extract_param_scalars(self.parameters, self._param_map, mu)
            if len(U) == 0:
                return self.range.zeros(0)

            u_np = U.to_numpy()
            if len(U) == 1:
                u_loc = self.V_f_stencil @ u_np[:, 0]
                f_sel = self._eval_f(u_loc, *param_vals)
                out = (self.projected_f_basis @ f_sel).reshape(self.range.dim, 1)
            else:
                u_loc = self.V_f_stencil @ u_np
                f_sel = self._eval_f(u_loc, *param_vals)
                if f_sel.ndim == 1:
                    out = np.broadcast_to(
                        (self.projected_f_basis @ f_sel)[:, None],
                        (self.range.dim, len(U)),
                    ).copy()
                else:
                    out = self.projected_f_basis @ f_sel
            return self.range.make_array(out)

        def jacobian(self, U, mu=None):
            """Assemble reduced SMDEIM Jacobian using only ``jac_stencil`` states."""
            assert U in self.source
            assert len(U) == 1
            param_vals = _extract_param_scalars(self.parameters, self._param_map, mu)
            u_loc = self.V_jac_stencil @ U.to_numpy()[:, 0]
            coeffs = self._eval_jac(u_loc, *param_vals)
            j_red = self.smdeim.reconstruct_reduced(coeffs, self.projected_jac_basis)
            return NumpyMatrixOperator(
                j_red,
                solver=self._jacobian_solver,
                name=f"{self.name}_jacobian",
            )

else:  # pragma: no cover - executed only when pyMOR is not installed

    class _MissingPyMORPlaceholder:
        """Placeholder raising a clear ImportError when optional `pymor` is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                f"{type(self).__name__} requires the optional 'pymor' package. "
                "Install it with `pip install symdeim[pymor]`."
            ) from _PYMOR_IMPORT_ERROR

    class SymDEIMOperator(_MissingPyMORPlaceholder):
        """Placeholder raising a clear ImportError when optional `pymor` is absent."""

    class SymDEIMHyperReducedOperator(_MissingPyMORPlaceholder):
        """Placeholder raising a clear ImportError when optional `pymor` is absent."""
