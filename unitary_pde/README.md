# unitary_pde: one PDE, three solvers

Write a linear 1D PDE once (as a SymPy equation), discretize it once, then solve
the **same** discrete problem three ways and compare:

|     | Method                                                | File                          |
| --- | ----------------------------------------------------- | ----------------------------- |
| A   | Crank–Nicolson, steps of size `dt` (error ~ dt²)      | `solvers/crank_nicolson.py`   |
| B   | Exact propagator $u(t) = e^{-iHt}u_0$ (the reference) | `solvers/exact_propagator.py` |
| C   | Quantum circuit QFT⁻¹ → phases → QFT (statevector)    | `solvers/quantum_circuit.py`  |

## The equation form

$$u_t = a(x)\,u_{xx} + b(x)\,u_x + c(x)\,u$$

Central differences on a periodic grid ($N = 2^{n_\text{qubits}}$ points, $h = L/N$) give
$\frac{d\mathbf u}{dt} = A\mathbf u$, and $H = iA$ gives $i\frac{d\mathbf u}{dt} = H\mathbf u$.
The PDE must be unitary ($H$ Hermitian): $a$ an imaginary constant, $b$ a real constant,
$c(x)$ imaginary. Method C also needs $H$ circulant (constant coefficients); otherwise it is skipped.

## Adding a PDE

```python
import numpy as np
import sympy as sp
from unitary_pde.pdes import PDESpec
from compare import run_comparison

x, t = sp.symbols("x t", real=True)
psi = sp.Function("psi")(x, t)          # always (x, t), in that order
w = sp.symbols("w", real=True)

spec = PDESpec(
    name="drifting_particle",
    equation=sp.Eq(sp.Derivative(psi, t), sp.I / 2 * sp.Derivative(psi, (x, 2)) - w * sp.Derivative(psi, x)),
    u=psi,
    params={w: 1.5},                    # every symbol except x, t needs a number
    u0=lambda x: np.exp(-x**2 / 4),
    exact=None,                         # optional exact solution exact(x, t)
    x_min=-20.0,
    L=40.0,
)
run_comparison(spec, n_qubits=7, times=np.linspace(0, 2, 5), dt=0.005)
```

To use it from the command line, add a function returning the spec to `pdes.py` and list it in `BUILT_IN`.

## Running

```
python compare.py --pde advection --n-qubits 6 --t-max 3 --n-times 7 --dt 0.005
python compare.py --pde free_particle --n-qubits 8 --t-max 2 --n-times 5 --dt 0.005
```

Prints, at the last time, each method's error vs B and vs the exact solution, its max
norm drift and its runtime. Tests: `python -m pytest -q` from the repository root.
