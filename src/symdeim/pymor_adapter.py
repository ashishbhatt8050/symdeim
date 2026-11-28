"""Optional pyMOR Operator adapter backed by SymDEIM symbolic manipulation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sps
import sympy as sp

from .codegen import compile_expression
from .diff import symbolic_sparse_jacobian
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
            if isinstance(state_vars, sp.IndexedBase):
                raise TypeError(
                    "Pass an explicit sequence of state symbols (e.g. sp.symbols('u_:n') "
                    "or [u[i] for i in range(n)]) to SymDEIMOperator."
                )
            state_tuple = normalize_symbols(state_vars)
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
            if not self.parameters:
                self.parameters.assert_compatible(mu)
                return []
            if mu is not None and not isinstance(mu, Mu):
                mu = self.parameters.parse(mu)
            self.parameters.assert_compatible(mu)
            scalars: list[float] = []
            for p_name, syms in self._param_map.items():
                val = np.asarray(mu[p_name], dtype=float).ravel()
                for idx in range(len(syms)):
                    scalars.append(float(val[idx]))
            return scalars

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

else:  # pragma: no cover - executed only when pyMOR is not installed

    class SymDEIMOperator:
        """Placeholder raising a clear ImportError when optional `pymor` is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "SymDEIMOperator requires the optional 'pymor' package. "
                "Install it with `pip install symdeim[pymor]`."
            ) from _PYMOR_IMPORT_ERROR
