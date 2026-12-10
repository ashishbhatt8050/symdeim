"""SymDEIM: Symbolic Discrete Empirical Interpolation and Automated Derivative Compilation."""

from .codegen import apply_cse, compile_expression
from .core import SymDEIM
from .diff import (
    symbolic_hessian,
    symbolic_jacobian,
    symbolic_sparse_jacobian,
    symbolic_sparse_jacobian_entries,
)
from .mdeim import SparseMatrixDEIM
from .pymor_adapter import HAS_PYMOR, SymDEIMHyperReducedOperator, SymDEIMOperator
from .selection import (
    greedy_deim,
    interpolation_matrix,
    qdeim,
    select_indices,
    selection_matrix,
)
from .symbolic import discover_row_stencils, discover_stencil, restrict_expression

__version__ = "0.1.0"

__all__ = [
    "SymDEIM",
    "SparseMatrixDEIM",
    "SymDEIMOperator",
    "SymDEIMHyperReducedOperator",
    "HAS_PYMOR",
    "__version__",
    "apply_cse",
    "compile_expression",
    "discover_row_stencils",
    "discover_stencil",
    "greedy_deim",
    "interpolation_matrix",
    "qdeim",
    "restrict_expression",
    "select_indices",
    "selection_matrix",
    "symbolic_hessian",
    "symbolic_jacobian",
    "symbolic_sparse_jacobian",
    "symbolic_sparse_jacobian_entries",
]
