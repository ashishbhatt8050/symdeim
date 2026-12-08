"""Common Subexpression Elimination (CSE) and numerical code generation."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp

from .symbolic import normalize_symbols


def apply_cse(expr: Any) -> tuple[list[tuple[sp.Symbol, sp.Expr]], list[sp.Expr]]:
    """Run SymPy common subexpression elimination on an expression or collection."""
    if isinstance(expr, sp.MatrixBase):
        exprs = list(expr)
    elif isinstance(expr, (list, tuple)):
        exprs = list(expr)
    else:
        exprs = [sp.sympify(expr)]
    return sp.cse(exprs)


def _resolve_backend(backend: str) -> str:
    norm = backend.strip().lower()
    if norm not in ("numpy", "numba"):
        raise ValueError(f"Unsupported backend {backend!r}. Expected 'numpy' or 'numba'.")
    return norm


def _prepare_arguments(
    expr_list: list[sp.Expr], arg_groups: Sequence[Any]
) -> tuple[list[sp.Expr], list[sp.Basic], list[tuple[str, int]]]:
    """Pack grouped symbolic variables into IndexedBase array arguments for lambdify."""
    subs_map: dict[sp.Basic, sp.Basic] = {}
    lambdify_args: list[sp.Basic] = []
    arg_specs: list[tuple[str, int]] = []

    for group_idx, group in enumerate(arg_groups):
        if isinstance(group, sp.IndexedBase):
            lambdify_args.append(group)
            arg_specs.append(("indexed", -1))
            continue

        if isinstance(group, sp.Basic):
            # Single scalar symbol
            lambdify_args.append(group)
            arg_specs.append(("scalar", 1))
            continue

        tokens = normalize_symbols(group)
        if len(tokens) == 0:
            dummy_sym = sp.Dummy(f"_empty_arg_{group_idx}")
            lambdify_args.append(dummy_sym)
            arg_specs.append(("empty", 0))
        else:
            base = sp.IndexedBase(f"_symdeim_arg_{group_idx}")
            for i, tok in enumerate(tokens):
                subs_map[tok] = base[i]
            lambdify_args.append(base)
            arg_specs.append(("vector", len(tokens)))

    if subs_map:
        has_indexed = any(isinstance(k, sp.Indexed) for k in subs_map)
        replaced: list[sp.Expr] = []
        for e in expr_list:
            tokens: set[sp.Basic] = set(e.free_symbols)
            if has_indexed:
                tokens.update(e.atoms(sp.Indexed))
            local_map = {tok: subs_map[tok] for tok in tokens if tok in subs_map}
            replaced.append(e.xreplace(local_map) if local_map else e)
        expr_list = replaced
    return expr_list, lambdify_args, arg_specs


def _convert_runtime_args(
    args: tuple[Any, ...], arg_specs: list[tuple[str, int]]
) -> tuple[list[Any], int | None]:
    """Normalize runtime call arguments and detect optional vector batch size."""
    if len(args) != len(arg_specs):
        raise TypeError(
            f"Expected {len(arg_specs)} argument(s), got {len(args)}."
        )

    converted: list[Any] = []
    batch_size: int | None = None

    for val, (kind, expected_len) in zip(args, arg_specs):
        if kind == "empty":
            converted.append(0.0)
        elif kind == "scalar":
            if isinstance(val, np.ndarray) and val.ndim == 0:
                converted.append(float(val.item()))
            else:
                converted.append(val)
        elif kind == "indexed":
            converted.append(np.asarray(val, dtype=float))
        else:
            arr = np.asarray(val, dtype=float)
            if arr.ndim == 1:
                if arr.shape[0] != expected_len:
                    raise ValueError(
                        f"Expected vector argument of length {expected_len}, got {arr.shape[0]}."
                    )
            elif arr.ndim == 2:
                if arr.shape[0] != expected_len:
                    raise ValueError(
                        f"Expected 2D argument with {expected_len} rows, got shape {arr.shape}."
                    )
                batch_size = arr.shape[1]
            else:
                raise ValueError(f"Expected 1D or 2D array argument, got ndim={arr.ndim}.")
            converted.append(arr)

    return converted, batch_size


def compile_expression(
    expr: Any,
    arg_groups: Sequence[Any],
    *,
    backend: str = "numpy",
    cse: bool = True,
    output_shape: tuple[int, ...] | None = None,
) -> Callable[..., np.ndarray]:
    """Compile a symbolic scalar, vector, matrix, or tensor expression to NumPy/Numba.

    Parameters
    ----------
    expr:
        Scalar ``sp.Expr``, vector/matrix ``sp.MatrixBase``, or list of expressions/matrices.
    arg_groups:
        Sequence of runtime argument descriptors. Each entry may be:
        - a single ``sp.Symbol`` (passed as a scalar),
        - a sequence/Matrix of symbols (passed as a single 1D/2D array), or
        - an ``sp.IndexedBase`` (passed as an array).
    backend:
        ``'numpy'`` or ``'numba'``.
    cse:
        Enable ``sympy.cse`` common subexpression elimination during lambdification.
    output_shape:
        Explicit output array shape for non-batched calls. Inferred if omitted.
    """
    target_backend = _resolve_backend(backend)

    # Flatten expr into a 1D list of SymPy expressions and infer shape.
    if isinstance(expr, sp.MatrixBase):
        inferred_shape = expr.shape
        expr_list = [sp.sympify(e) for e in expr]
    elif isinstance(expr, (list, tuple)) and expr and isinstance(expr[0], sp.MatrixBase):
        # List of (k, k) matrices -> (m, k, k)
        m = len(expr)
        r, c = expr[0].shape
        inferred_shape = (m, r, c)
        expr_list = [sp.sympify(entry) for mat in expr for entry in mat]
    elif isinstance(expr, (list, tuple)):
        inferred_shape = (len(expr),)
        expr_list = [sp.sympify(e) for e in expr]
    else:
        inferred_shape = ()
        expr_list = [sp.sympify(expr)]

    shape = output_shape if output_shape is not None else inferred_shape
    _, lambdify_args_dummy, arg_specs = _prepare_arguments([], arg_groups)

    if any(dim == 0 for dim in shape) or len(expr_list) == 0:
        def empty_callable(*args: Any) -> np.ndarray:
            _, batch_size = _convert_runtime_args(args, arg_specs)
            if batch_size is not None and len(shape) == 1:
                return np.zeros((shape[0], batch_size), dtype=float)
            return np.zeros(shape, dtype=float)

        return empty_callable

    expr_sub, lambdify_args, arg_specs = _prepare_arguments(expr_list, arg_groups)

    if target_backend == "numba":
        try:
            import numba  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The 'numba' backend requires the optional 'numba' package. "
                "Install it with `pip install symdeim[numba]`."
            ) from exc

        from sympy.printing.numpy import NumPyPrinter

        if cse:
            repls, reduced = sp.cse(expr_sub, symbols=sp.numbered_symbols("_cse_"))
        else:
            repls, reduced = [], expr_sub

        printer = NumPyPrinter()
        arg_names = [
            a.label.name if isinstance(a, sp.IndexedBase) else a.name
            for a in lambdify_args
        ]
        lines = [f"def _symdeim_numba_kernel({', '.join(arg_names)}):"]
        for sym, sub_expr in repls:
            lines.append(f"    {sym.name} = {printer.doprint(sub_expr)}")
        lines.append(f"    out = numpy.empty({len(reduced)}, dtype=numpy.float64)")
        for idx, r_expr in enumerate(reduced):
            lines.append(f"    out[{idx}] = {printer.doprint(r_expr)}")
        lines.append("    return out")

        namespace: dict[str, Any] = {"numpy": np, "np": np}
        exec("\n".join(lines), namespace)
        jitted_fn = numba.njit(namespace["_symdeim_numba_kernel"])

        def numba_callable(*args: Any) -> np.ndarray:
            conv_args, batch_size = _convert_runtime_args(args, arg_specs)
            if batch_size is not None and len(shape) == 1:
                out = np.empty((shape[0], batch_size), dtype=float)
                for col_idx in range(batch_size):
                    col_args = [
                        a[:, col_idx] if isinstance(a, np.ndarray) and a.ndim == 2 else a
                        for a in conv_args
                    ]
                    out[:, col_idx] = jitted_fn(*col_args)
                return out
            raw_res = jitted_fn(*conv_args)
            return raw_res.reshape(shape) if shape else raw_res.reshape(())

        return numba_callable

    # NumPy backend: lambdify flat list so batched inputs broadcast uniformly.
    raw_fn = sp.lambdify(lambdify_args, expr_sub, modules="numpy", cse=cse)

    def numpy_callable(*args: Any) -> np.ndarray:
        conv_args, batch_size = _convert_runtime_args(args, arg_specs)
        raw_res = raw_fn(*conv_args)
        if batch_size is not None and len(shape) == 1:
            # Broadcast any scalar/constant entries to match (batch_size,)
            target = np.empty((shape[0], batch_size), dtype=float)
            for idx, item in enumerate(raw_res):
                target[idx, :] = item
            return target
        arr = np.asarray(raw_res, dtype=float)
        return arr.reshape(shape) if shape else arr.reshape(())

    return numpy_callable
