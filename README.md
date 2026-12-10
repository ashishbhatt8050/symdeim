# SymDEIM

**SymDEIM** (`symdeim` v0.1.0) is an open-source Python framework for **Symbolic Discrete Empirical Interpolation (DEIM/QDEIM)**, **Sparse Matrix DEIM (SMDEIM)**, and **automated $\mathcal{O}(\ell + s)$ symbolic derivative compilation** in nonlinear model order reduction (MOR).

By combining empirical interpolation index selection (Greedy DEIM and QDEIM) with computer algebra via [SymPy](https://www.sympy.org/), `SymDEIM` performs vector row restriction ($\mathbf{E}^\top \mathbf{f}$) and targeted $\mathcal{O}(s)$ sparse Jacobian entry differentiation directly on symbolic residuals *before* abstract syntax tree (AST) substitution and code generation. Active state/parameter dependencies (*stencils*) are extracted automatically via `free_symbols`, common subexpressions are factored using `sympy.cse`, and compact kernels are compiled to vectorized `NumPy` or LLVM just-in-time (JIT) `Numba` callables with native offline/online `pyMOR` integration.

## Key Features

- **Empirical Index Selection (`symdeim.selection`)**: Greedy DEIM (Chaturantabut & Sorensen, 2010) and column-pivoted QR-based QDEIM (Drmač & Gugercin, 2016) index selectors (`qdeim`, `greedy_deim`, `select_indices`), plus selection and interpolation matrices.
- **Symbolic Restriction & Stencil Discovery (`symdeim.symbolic`)**: Slice-first $\mathcal{O}(\ell)$ symbolic restriction (`restrict_expression`) and automatic active-input stencil discovery (`discover_stencil`, `discover_row_stencils`) supporting both symbol tuples and `sympy.IndexedBase` expressions.
- **Analytical & Targeted $\mathcal{O}(s)$ Differentiation (`symdeim.diff`)**: Exact symbolic Jacobians (`symbolic_jacobian`), full sparse Jacobians (`symbolic_sparse_jacobian`), targeted $\mathcal{O}(s)$ entry-only differentiation directly from residuals (`symbolic_sparse_jacobian_entries`), and Hessians (`symbolic_hessian`).
- **CSE-Optimized Code Generation (`symdeim.codegen`)**: Common subexpression elimination (`apply_cse`), local-token AST replacement, and kernel compilation (`compile_expression`) targeting `NumPy` and `Numba` (`@numba.njit`).
- **Sparse Matrix DEIM (`symdeim.mdeim`)**: `SparseMatrixDEIM` implements SMDEIM (Ştefănescu & Sandu, 2017) with fixed POD rank $s$ or energy threshold $\epsilon_{\mathrm{POD}}$ (`from_snapshots`), targeted $\mathcal{O}(s)$ residual compilation (`compile_from_residual`), offline Galerkin tensor projection (`project_basis`), and $\mathcal{O}(s\,r^2)$ reduced reconstruction (`reconstruct_reduced`).
- **Offline/Online `pyMOR` Integration (`symdeim.pymor_adapter`)**: `SymDEIMOperator` and `SymDEIMHyperReducedOperator` enforce strict $n$-independent online evaluation via `V_f_stencil`, `V_jac_stencil`, and pre-projected DEIM/SMDEIM bases, integrating directly with `pyMOR` nonlinear and time-stepping solvers.

## Dependencies and Installation

- **Python**: `>= 3.9` (verified on Python `3.14.4`)
- **Core dependencies**: `numpy>=1.22`, `scipy>=1.9`, `sympy>=1.11`
- **Optional extras**: `numba>=0.57`, `pymor>=2023.2`, `matplotlib>=3.6`, `pytest>=7.0`

Core installation:

```bash
pip install -e .
```

With optional backends (`numba`, `pymor`, and developer/plotting tools):

```bash
pip install -e ".[all,dev]"
```

## Quick Start

### 1. Scalar-Template Vector DEIM + Spatial Jacobian (`SymDEIM`)

```python
import numpy as np
import sympy as sp
from symdeim import SymDEIM

x_syms, mu_syms = sp.symbols("x_:5"), sp.symbols("mu_:5")
r_sq = sum((xk - mk) ** 2 for xk, mk in zip(x_syms, mu_syms))
f_expr = 1 / sp.sqrt(r_sq + sp.Float(0.1) ** 2)

deim = SymDEIM(basis=U, method="qdeim", coords=coords)
eval_f, eval_jac = deim.compile(
    expr=f_expr,
    spatial_coords=x_syms,
    parameters=mu_syms,
    wrt=x_syms,
    compute_jacobian=True,
    backend="numba",
)

f_approx = deim.reconstruct(eval_f(*mu_test))
jac_sel = eval_jac(*mu_test)  # exact (ell, 5) spatial Jacobian df/dx
```

### 2. Targeted $\mathcal{O}(s)$ SMDEIM + `pyMOR` Hyper-Reduced Operator

```python
from symdeim import SparseMatrixDEIM, SymDEIMHyperReducedOperator

smdeim = SparseMatrixDEIM.from_snapshots(
    jac_nz_snaps, nz_rows, nz_cols, (n, n), s=48, method="qdeim"
)
hr_op = SymDEIMHyperReducedOperator(
    basis=rb,
    f_deim=f_deim,
    smdeim=smdeim,
    expr=nl_expr,
    state_vars=u_syms,
    parameter_symbols={"mu1": mu1_sym, "mu2": mu2_sym},
    backend="numba",
)
# Online reduced calls (no n-dimensional lifting):
# hr_op.apply(u_r_va, mu=mu), hr_op.jacobian(u_r_va, mu=mu)
```

## Package Layout

```text
symdeim/
├── pyproject.toml
├── LICENSE
├── CITATION.cff
├── README.md
├── src/symdeim/
│   ├── __init__.py               # Public package exports
│   ├── selection.py              # Greedy DEIM and QDEIM index selectors
│   ├── symbolic.py               # O(ell) restriction and free_symbols stencil discovery
│   ├── diff.py                   # Dense, sparse, O(s) targeted entry, and Hessian diff
│   ├── codegen.py                # apply_cse and NumPy/Numba kernel compilation
│   ├── core.py                   # High-level SymDEIM offline-online API
│   ├── mdeim.py                  # SparseMatrixDEIM with targeted O(s) compilation
│   └── pymor_adapter.py          # SymDEIMOperator & SymDEIMHyperReducedOperator
├── examples/
│   ├── _plot_style.py            # Shared publication figure formatting helpers
│   ├── benchmark_5d.py           # Example 1: 5D kernel, CSE ablation, FD comparison
│   ├── benchmark_smdeim.py       # Example 2 (left): 1D PDE SMDEIM rank scaling
│   ├── pymor_pde_integration.py  # Example 2 (right): pyMOR 1D PDE Newton convergence
│   ├── benchmark_2d_allen_cahn.py# Example 3: 2D Allen-Cahn O(s) scaling & speedup
│   ├── benchmark_1d.py           # Supplementary 1D scalar DEIM demo
│   └── benchmark_2d.py           # Supplementary 2D scalar DEIM + spatial Jacobian demo
├── tests/
│   ├── test_selection.py
│   ├── test_symbolic_and_diff.py
│   ├── test_codegen_and_core.py
│   ├── test_mdeim.py
│   └── test_pymor_adapter.py
└── data/                         # Sample test/benchmark logs and generated PDF figures
```

## Running Tests and Reproducing Manuscript Benchmarks

Run the full automated test suite:

```bash
pytest -v
```

Run the three manuscript studies (and optionally regenerate the publication figures into `data/`):

```bash
python examples/benchmark_5d.py --save-dir data
python examples/benchmark_smdeim.py --save-dir data
python examples/pymor_pde_integration.py --save-dir data
python examples/benchmark_2d_allen_cahn.py --save-dir data
```

Sample outputs from `pytest -v` and all four manuscript benchmark scripts are included in `data/pytest_run.log` and `data/examples_run.log`.

## AI-Assisted Development Disclosure

Substantive parts of the `SymDEIM` codebase, unit and integration test suite (`tests/`), benchmark and plotting scripts (`examples/`), and documentation (`README.md`) were developed with the assistance of Google's Gemini AI model. Following generation, the author thoroughly reviewed, tested, verified, and edited all software implementations, numerical experiments, and documentation, and takes full responsibility for the accuracy and integrity of this repository.

## Citation and License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for software citation metadata.
