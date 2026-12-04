"""Run the three solvers on the same discretized PDE and print how they compare.

    A: Crank-Nicolson time stepping       (approximate in time)
    B: exact propagator e^{-iHt} u0       (the reference)
    C: quantum circuit QFT^-1, phases, QFT (statevector simulation)

Example:
    python compare.py --pde advection --n-qubits 6 --t-max 3 --n-times 7 --dt 0.005
"""

import argparse
import time

import numpy as np

from unitary_pde import pdes
from unitary_pde.discretize import discretize
from unitary_pde.solvers import crank_nicolson, exact_propagator, quantum_circuit


def rel_error(u, u_ref):
    return np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)


def run_comparison(spec, n_qubits, times, dt):
    """Discretize once, run each method, print the errors at the last time. Returns the states."""
    problem = discretize(spec, n_qubits)
    solvers = {
        "A: Crank-Nicolson": lambda: crank_nicolson.solve(problem, times, dt),
        "B: exact expm": lambda: exact_propagator.solve(problem, times),
        "C: quantum circuit": lambda: quantum_circuit.solve(problem, times),
    }
    if not quantum_circuit.is_circulant(problem.H):
        del solvers["C: quantum circuit"]
        print("skipped C: H is not circulant (needs split-step / Trotterization)")

    results, runtimes = {}, {}
    for name, solve in solvers.items():
        start = time.perf_counter()
        results[name] = solve()
        runtimes[name] = time.perf_counter() - start

    reference = results["B: exact expm"][-1]
    exact = spec.exact(problem.x, times[-1]) if spec.exact else None
    norm0 = np.linalg.norm(problem.u0)

    print(f"{spec.name}: N = {len(problem.x)}, t = {times[-1]:g}, dt (A) = {dt}")
    print(
        f"{'method':<20} {'err vs B':>10} {'err vs exact':>13} {'max norm drift':>15} {'runtime [s]':>12}"
    )
    for name, states in results.items():
        vs_exact = "-" if exact is None else f"{rel_error(states[-1], exact):.3e}"
        drift = max(abs(np.linalg.norm(u) - norm0) / norm0 for u in states)
        print(
            f"{name:<20} {rel_error(states[-1], reference):>10.3e} {vs_exact:>13} "
            f"{drift:>15.3e} {runtimes[name]:>12.3e}"
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare methods A, B, C on one PDE.")
    parser.add_argument("--pde", choices=sorted(pdes.BUILT_IN), default="advection")
    parser.add_argument(
        "--n-qubits", type=int, default=6, help="grid has N = 2^n_qubits points"
    )
    parser.add_argument("--t-max", type=float, default=3.0)
    parser.add_argument(
        "--n-times",
        type=int,
        default=7,
        help="output times = linspace(0, t_max, n_times)",
    )
    parser.add_argument(
        "--dt", type=float, default=0.005, help="time step for method A"
    )
    args = parser.parse_args()

    spec = pdes.BUILT_IN[args.pde]()
    run_comparison(
        spec, args.n_qubits, np.linspace(0, args.t_max, args.n_times), args.dt
    )
