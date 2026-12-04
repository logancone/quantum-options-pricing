# unitary_pde: one PDE, three solvers

Write a linear 1D PDE once (as a SymPy equation), discretize it once, then solve
the **same** discrete problem three ways and compare:

| | Method | How it handles time | File |
|---|---|---|---|
| A | Crank–Nicolson | steps of size `dt` (approximate, error ~ dt²) | `solvers/crank_nicolson.py` |
| B | Exact propagator | $u(t) = e^{-iHt}u_0$ directly (no time error) | `solvers/exact_propagator.py` |
| C | Quantum circuit | QFT⁻¹ → phases → QFT, statevector simulation | `solvers/quantum_circuit.py` |

## The equation form

Every PDE must have the form

$$u_t = a(x)\,u_{xx} + b(x)\,u_x + c(x)\,u .$$

Central differences on a periodic grid ($N = 2^{n_\text{qubits}}$ points, spacing $h = L/N$)
turn it into $\frac{d\mathbf u}{dt} = A\mathbf u$, where row $i$ of $A$ is

$$\text{lower} = \frac{a_i}{h^2} - \frac{b_i}{2h},\qquad
\text{diag} = -\frac{2a_i}{h^2} + c_i,\qquad
\text{upper} = \frac{a_i}{h^2} + \frac{b_i}{2h}$$

and the grid wraps around (row 0's `lower` goes in the last column, row $N-1$'s `upper` in the first).
Setting $H = iA$ gives the Schrödinger form $i\frac{d\mathbf u}{dt} = H\mathbf u$.

**Unitary ⇔ $H$ Hermitian.** With central differences that means
$a$ is an imaginary constant, $b$ a real constant, and $c(x)$ imaginary. The code
checks $H = H^\dagger$ and refuses anything else (for example the heat equation $u_t = u_{xx}$).

| PDE | Equation | $a$ | $b$ | $c$ |
|---|---|---|---|---|
| Advection | $u_t = -v\,u_x$ | $0$ | $-v$ | $0$ |
| Free particle ($\hbar = 1$) | $\psi_t = \frac{i}{2m}\psi_{xx}$ | $\frac{i}{2m}$ | $0$ | $0$ |
| With potential | $\psi_t = \frac{i}{2m}\psi_{xx} - iV(x)\psi$ | $\frac{i}{2m}$ | $0$ | $-iV(x)$ |

## Adding a PDE

Write the equation the way it looks on paper; `pdes.extract_abc` finds $a, b, c$.
For example, a free particle with a constant drift $\psi_t = \frac{i}{2}\psi_{xx} - w\,\psi_x$:

```python
import numpy as np
import sympy as sp
from unitary_pde.pdes import PDESpec

x, t = sp.symbols("x t", real=True)
psi = sp.Function("psi")(x, t)          # always (x, t), in that order
w = sp.Symbol("w", real=True)

spec = PDESpec(
    name="drifting_particle",
    equation=sp.Eq(sp.Derivative(psi, t), sp.I / 2 * sp.Derivative(psi, (x, 2)) - w * sp.Derivative(psi, x)),
    u=psi,
    params={w: 1.5},                    # every symbol except x, t needs a number
    u0=lambda x: np.exp(-x**2 / 4),     # initial condition on the grid
    exact=None,                         # optional exact solution exact(x, t)
    x_min=-20.0,
    L=40.0,
)
```

Then run it with `run_comparison(spec, n_qubits=7, times=np.linspace(0, 2, 5), dt=0.005)`
from `compare.py`. To make it available on the command line, add a function that
returns the spec to `pdes.py` and list it in `BUILT_IN`.

## The three methods

**A: Crank–Nicolson.** Average the right-hand side over the old and new time levels:
$(I - \tfrac{\Delta t}{2}A)\,\mathbf u^{n+1} = (I + \tfrac{\Delta t}{2}A)\,\mathbf u^{n}$, one
linear solve per step (`L` is LU-factored once and reused). It conserves the norm exactly, but its phases are only
approximate, so the error versus B shrinks like $\Delta t^2$. Every output time must be a multiple of `dt`.

**B: Exact propagator.** Since $H$ doesn't depend on time, $\mathbf u(t) = e^{-iHt}\mathbf u_0$
exactly. `"expm"` builds the matrix exponential; `"eigh"` diagonalizes
$H = V\,\mathrm{diag}(E)\,V^\dagger$ and gives every eigenvector its phase $e^{-iE_nt}$.
The only error left is from the finite-difference $H$, so B is the reference.

**C: Quantum circuit.** For constant coefficients on a periodic grid, $H$ is *circulant*,
and the Fourier transform diagonalizes it exactly:
$e^{-iHt}\mathbf u = \text{ifft}\big(e^{-i\lambda t}\,\text{fft}(\mathbf u)\big)$ with $\lambda = \text{fft}(H_{:,0})$.
Qiskit's `QFTGate` is numpy's `ifft`, so the circuit is
`QFTGate(n).inverse()` → `DiagonalGate(e^{-iλt})` → `QFTGate(n)` on $n = \log_2 N$ qubits.
It uses the same $H$ as A and B, so it matches B to rounding (~1e-14).
A potential $V(x)$ makes $H$ non-circulant; that needs split-step / Trotterization (not implemented).

## Running `compare.py`

```
python compare.py --pde advection --n-qubits 6 --t-max 3 --n-times 7 --dt 0.005
python compare.py --pde free_particle --n-qubits 8 --t-max 2 --n-times 5 --dt 0.005
python compare.py --pde advection --convergence
```

Options: `--methods AB` (run a subset), `--reference B`, `--show` (open the plots).
Output goes to `results/<pde>_<YYYYmmdd-HHMMSS>/`:
`snapshots.png`, `errors.png`, `norm_drift.png`, `data.npz` (x, times, each method's states, exact)
and `summary.json` (inputs, a/b/c, metrics, circuit info, runtimes).

Tests: `python -m pytest -q` from the repository root.

## What to expect

For the advection baseline (6 qubits, `dt = 0.005`):

- **C = B to rounding** (~1e-14 relative).
- **A − B ≈ 2.5e-4**, and about 4× smaller each time `dt` is halved.
- **B − exact ≈ 0.13 at t = 3.** That is *not* a bug: with only 4 grid points per
  bump width, the finite-difference $H$ moves short waves too slowly (dispersion), so the
  bump lags and leaves small wiggles behind it. It shrinks like $h^2$ (try `--n-qubits 8`).
- **Norm drift ≲ 1e-13** for all three methods (they are all unitary).
- `--convergence` prints slopes ≈ 2 for both space ($h$) and time ($\Delta t$).

Method A factors its left-hand matrix once (`scipy.linalg.lu_factor`) and reuses
the factors every step (`lu_solve`), so each step is cheap. (The periodic corners
mean `L` is not tridiagonal, so the Thomas algorithm doesn't apply directly.)

## File map: where the original code went

| Original | New location |
|---|---|
| `crank_nicolson.py` grid (lines 33–37) | `discretize.build_grid` |
| `crank_nicolson.py` row loop (40–73) | `discretize.build_A` (Dirichlet → periodic, `answers` removed) |
| `crank_nicolson.py` `I, L, R` and time loop (76–86) | `solvers/crank_nicolson.solve` |
| `free_particle_periodic_ring.py` wrap-around branches (46–61) | `discretize.build_A` |
| `free_particle_periodic_ring.py` `eigh`, `c_n`, `psi_t` (67–84, 115) | `solvers/exact_propagator.solve(method="eigh")` |
| `free_particle_periodic_ring.py` Gaussian packet (70–76) | `pdes.free_particle` (σ² fixed) |
| `basic_quantum_pde_solver.py` circuit (24–30) | `solvers/quantum_circuit.build_circuit` / `solve` (QFT order fixed) |
| `basic_quantum_pde_solver.py` grid, Gaussian (7–22) | `discretize.build_grid`, `pdes.advection` |
| `finite_square_well.py` | not ported (reference only; uses columns `[:, idx]` for eigenvectors) |

The original files are unchanged.
