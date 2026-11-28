# SymDEIM

**SymDEIM** (`symdeim`) is an open-source Python framework for **Symbolic Discrete Empirical Interpolation** and **automated analytical derivative compilation** in nonlinear model order reduction (MOR).

By combining empirical index selection (Greedy DEIM and QDEIM) with computer algebra via [SymPy](https://www.sympy.org/), `SymDEIM` performs row restriction ($\bm{E}^\top \bm{f}$) symbolically in an offline stage, automatically discovers input stencils via `free_symbols`, eliminates common subexpressions (`sympy.cse`), and compiles optimized numerical callables for function, Jacobian, and Hessian evaluation targeting NumPy or Numba.

## Key Features

- **Empirical Index Selection (`symdeim.selection`)**: Greedy DEIM (Chaturantabut & Sorensen, 2010) and QDEIM via column-pivoted QR factorization (Drmač & Gugercin, 2016).
- **Symbolic Row Restriction & Stencil Discovery (`symdeim.symbolic`)**: Slices symbolic expressions to selected interpolation rows and automatically extracts active state/parameter stencils via `free_symbols`.
- **Automated Derivative Derivation (`symdeim.diff`)**: Exact symbolic Jacobians and Hessians without finite-difference truncation error or manual tensor derivation.
- **CSE-Optimized Code Generation (`symdeim.codegen`)**: Common subexpression elimination (`sympy.cse`) and `sympy.lambdify` compilation targeting NumPy and optional Numba backends.
- **Drop-in `pyMOR` Adapter (`symdeim.pymor_adapter`)**: `SymDEIMOperator` subclasses `pymor.operators.interface.Operator`, automating `apply`, `restricted(dofs)` (stencil discovery), and exact analytical `jacobian` (`NumpyMatrixOperator`) for `EmpiricalInterpolatedOperator` and Newton solvers.

## Installation

Core installation:

```bash
pip install -e .
```

With optional backends (`numba`, `pymor`, or development tools):

```bash
pip install -e ".[numba,pymor,dev]"
```

## Quick Start

```python
import numpy as np
import sympy as sp
from symdeim import SymDEIM

# 1. Construct POD basis U of shape (n_spatial, ell) from snapshots
x_grid = np.linspace(-1.0, 1.0, 500)
mu_train = np.linspace(1.0, np.pi, 31)
snapshots = np.column_stack([
    (1.0 - x_grid) * np.cos(3.0 * np.pi * m * (x_grid + 1.0)) * np.exp(-(1.0 + x_grid) * m)
    for m in mu_train
])
U, _, _ = np.linalg.svd(snapshots, full_matrices=False)
U_deim = U[:, :10]

# 2. Initialize SymDEIM and select interpolation nodes
deim = SymDEIM(basis=U_deim, method="qdeim", coords=x_grid)

# 3. Define symbolic expression and compile row-restricted function + Jacobian
x, mu = sp.symbols("x mu")
f_expr = (1 - x) * sp.cos(3 * sp.pi * mu * (x + 1)) * sp.exp(-(1 + x) * mu)

eval_f, eval_jac = deim.compile(
    expr=f_expr,
    spatial_coords=[x],
    parameters=[mu],
    compute_jacobian=True,
    backend="numpy",
)

# 4. Online evaluation at unseen parameter
mu_test = 2.15
f_approx = deim.reconstruct(eval_f(mu_test))
jac_approx = deim.reconstruct(eval_jac(mu_test))
```

## `pyMOR` Integration

```python
import sympy as sp
from pymor.algorithms.ei import deim
from pymor.operators.ei import EmpiricalInterpolatedOperator
from symdeim.pymor_adapter import SymDEIMOperator

# Define symbolic vector operator f(u, mu)
# op = SymDEIMOperator(expr=f_vec, state_vars=u_syms, parameters={"mu": mu_sym})
# dofs, cb, _ = deim(snapshots_va, modes=10)
# ei_op = EmpiricalInterpolatedOperator(op, dofs, cb, triangular=False)
```

## Package Layout

```text
src/symdeim/
├── __init__.py       # Public exports (SymDEIM, selection helpers)
├── selection.py      # Greedy DEIM and QDEIM algorithms
├── symbolic.py       # Symbolic row restriction and stencil discovery
├── diff.py           # Symbolic Jacobian and Hessian derivation
├── codegen.py        # CSE + lambdify compilation (NumPy / Numba)
├── core.py           # High-level SymDEIM offline-online API
└── pymor_adapter.py  # Optional pyMOR Operator adapter (SymDEIMOperator)
examples/             # 1D, 2D, 5D benchmarks and pyMOR PDE integration
tests/                # pytest unit and integration tests
```

## Running Tests and Examples

```bash
pytest
python examples/benchmark_1d.py
python examples/benchmark_2d.py
python examples/benchmark_5d.py
python examples/pymor_pde_integration.py
```

## License

Released under the [MIT License](LICENSE).
