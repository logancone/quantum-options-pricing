"""Run the three solvers on the same discretized PDE and compare them.

    A: Crank-Nicolson time stepping       (approximate in time)
    B: exact propagator e^{-iHt} u0       (the reference)
    C: quantum circuit QFT^-1, phases, QFT (statevector simulation)

All three get the SAME DiscreteProblem (same grid, same H, same u0), so any
difference between them comes from the time-solving method alone. Comparing
against the PDE's exact solution adds the spatial (finite-difference) error.

Examples:
    python compare.py --pde advection --n-qubits 6 --t-max 3 --n-times 7 --dt 0.005
    python compare.py --pde free_particle --n-qubits 8 --t-max 2 --n-times 5 --dt 0.005
    python compare.py --pde advection --convergence

Results go to results/<pde>_<YYYYmmdd-HHMMSS>/.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from unitary_pde import pdes
from unitary_pde.core import check_times, is_circulant, norm_h, rel_error
from unitary_pde.discretize import discretize
from unitary_pde.solvers import crank_nicolson, exact_propagator, quantum_circuit
from unitary_pde.solvers.crank_nicolson import steps_for_times

RESULTS_DIR = Path(__file__).parent / "results"

# One look per method, used in every figure. C is drawn dotted on top of B,
# because the two agree to rounding and would otherwise hide each other.
STYLES = {
    "A": {"color": "tab:blue", "linestyle": "-", "linewidth": 1.5},
    "B": {"color": "tab:orange", "linestyle": "-", "linewidth": 3.0, "alpha": 0.6},
    "C": {"color": "tab:green", "linestyle": ":", "linewidth": 2.0},
}
EXACT_STYLE = {"color": "black", "linestyle": "--", "linewidth": 1.0}


def run_method(letter: str, problem, times: np.ndarray, dt: float):
    """Run one solver. Only A needs dt; B and C compute each time directly."""
    if letter == "A":
        return crank_nicolson.solve(problem, times, dt)
    if letter == "B":
        return exact_propagator.solve(problem, times)
    if letter == "C":
        return quantum_circuit.solve(problem, times)
    raise ValueError(f"unknown method {letter}; use A, B or C")


def run_comparison(
    spec: pdes.PDESpec,
    n_qubits: int,
    times: np.ndarray,
    dt: float,
    methods=("A", "B", "C"),
    reference: str = "B",
    out_dir: Path | None = None,
    show: bool = False,
) -> dict:
    """Discretize once, run each method, compute errors, print a table, save plots and data.

    Returns a dict with the problem, results, exact states, metrics and output folder,
    so it can also be used from a notebook.
    """
    times = np.asarray(times, dtype=float)
    check_times(times)
    if "A" in methods:
        steps_for_times(times, dt)  # fail now (not after B and C ran) if a time isn't a multiple of dt

    # ------------------------------------------------------------ 1. Discretize once
    problem = discretize(spec, n_qubits)
    a, b, c = pdes.abc_expressions(spec)
    circulant = is_circulant(problem.H)

    print("=" * 72)
    print(f"PDE:        {spec.name}")
    print(f"Equation:   {pdes.latex(spec)}")
    print(f"Form:       u_t = a u_xx + b u_x + c u   with a = {a}, b = {b}, c = {c}")
    print(f"Parameters: {', '.join(f'{k} = {v}' for k, v in spec.params.items())}")
    print(f"Grid:       N = {len(problem.x)} ({n_qubits} qubits), h = {problem.h:.4g}, "
          f"domain [{spec.x_min}, {spec.x_min + spec.L}) periodic")
    print(f"Times:      {np.array2string(times, precision=4)}   dt (method A) = {dt}")
    print(f"H:          Hermitian (checked), circulant = {circulant}")
    print("=" * 72)

    # ------------------------------------------------------------ 2. Run each method on the same problem
    results = {}
    for letter in methods:
        try:
            results[letter] = run_method(letter, problem, times, dt)
            print(f"ran {results[letter].method:<22} in {results[letter].runtime_s:.3f} s")
        except NotImplementedError as error:
            print(f"skipped method {letter}: {error}")

    exact_states = None
    if spec.exact is not None:
        exact_states = np.array([spec.exact(problem.x, t) for t in times], dtype=complex)

    # ------------------------------------------------------------ 3. Metrics per method, per time
    norm0 = norm_h(problem.u0, problem.h)
    metrics = {}
    for letter, result in results.items():
        error_vs_ref = None
        if reference in results:
            ref_states = results[reference].states
            error_vs_ref = [rel_error(result.states[k], ref_states[k], problem.h) for k in range(len(times))]

        error_vs_exact = None
        if exact_states is not None:
            error_vs_exact = [rel_error(result.states[k], exact_states[k], problem.h) for k in range(len(times))]

        # Relative change of the norm since t = 0 (should be ~1e-12 or smaller: unitary)
        norm_drift = [abs(norm_h(u, problem.h) - norm0) / norm0 for u in result.states]

        metrics[letter] = {
            "method": result.method,
            "error_vs_reference": error_vs_ref,
            "error_vs_exact": error_vs_exact,
            "norm_drift": norm_drift,
            "runtime_s": result.runtime_s,
        }

    # ------------------------------------------------------------ 4. Summary table
    print_table(metrics, reference, times[-1])

    # ------------------------------------------------------------ 5. Figures
    title = f"{spec.name}: ${pdes.latex(spec)}$"
    figures = {
        "snapshots.png": plot_snapshots(problem, times, results, exact_states, title),
        "errors.png": plot_errors(times, metrics, reference, title),
        "norm_drift.png": plot_norm_drift(times, metrics, title),
    }

    # ------------------------------------------------------------ 6. Save
    if out_dir is None:
        out_dir = RESULTS_DIR / f"{spec.name}_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename, fig in figures.items():
        fig.savefig(out_dir / filename, dpi=150)

    arrays = {"x": problem.x, "times": times}
    for letter, result in results.items():
        arrays[f"states_{letter}"] = result.states
    if exact_states is not None:
        arrays["exact"] = exact_states
    np.savez(out_dir / "data.npz", **arrays)

    summary = {
        "inputs": {
            "pde": spec.name,
            "equation": pdes.latex(spec),
            "params": {str(k): v for k, v in spec.params.items()},
            "n_qubits": n_qubits,
            "N": len(problem.x),
            "h": problem.h,
            "x_min": spec.x_min,
            "L": spec.L,
            "times": times.tolist(),
            "dt": dt,
            "methods": list(methods),
            "reference": reference,
        },
        "coefficients": {"a": str(a), "b": str(b), "c": str(c)},
        "circulant": circulant,
        "metrics": metrics,
        "info": {letter: result.info for letter, result in results.items()},
    }
    with open(out_dir / "summary.json", "w") as file:
        json.dump(summary, file, indent=2, default=str)  # default=str: anything json can't write

    print(f"saved to {out_dir}")

    if show:
        plt.show()
    else:
        for fig in figures.values():
            plt.close(fig)

    # ------------------------------------------------------------ 7. Return everything
    return {
        "spec": spec,
        "problem": problem,
        "results": results,
        "exact": exact_states,
        "metrics": metrics,
        "out_dir": out_dir,
    }


def print_table(metrics: dict, reference: str, t_final: float) -> None:
    """One row per method: final errors (at the last time), max norm drift, runtime."""
    print()
    print(f"Summary at t = {t_final:g}")
    header = f"{'method':<22} {'err vs ' + reference:>12} {'err vs exact':>13} {'max norm drift':>15} {'runtime [s]':>12}"
    print(header)
    print("-" * len(header))
    for m in metrics.values():
        vs_ref = "-" if m["error_vs_reference"] is None else f"{m['error_vs_reference'][-1]:.3e}"
        vs_exact = "-" if m["error_vs_exact"] is None else f"{m['error_vs_exact'][-1]:.3e}"
        drift = f"{max(m['norm_drift']):.3e}"
        print(f"{m['method']:<22} {vs_ref:>12} {vs_exact:>13} {drift:>15} {m['runtime_s']:>12.3e}")
    print()


def plot_snapshots(problem, times, results, exact_states, title):
    """One subplot per time. Shows Re u if u0 is real (advection), else |u| (wave packets)."""
    real_valued = np.max(np.abs(problem.u0.imag)) < 1e-14
    quantity = np.real if real_valued else np.abs
    label = "Re u" if real_valued else "|u|"

    n_cols = min(4, len(times))
    n_rows = int(np.ceil(len(times) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), sharey=True, squeeze=False)

    for k, t in enumerate(times):
        ax = axes[k // n_cols][k % n_cols]
        for letter, result in results.items():
            ax.plot(problem.x, quantity(result.states[k]), label=result.method, **STYLES[letter])
        if exact_states is not None:
            ax.plot(problem.x, quantity(exact_states[k]), label="exact", **EXACT_STYLE)
        ax.set_title(f"t = {t:g}")
        ax.set_xlabel("x")
        ax.set_ylabel(label)

    # Hide unused subplots in the last row
    for k in range(len(times), n_rows * n_cols):
        axes[k // n_cols][k % n_cols].axis("off")

    axes[0][0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_errors(times, metrics, reference, title):
    """Log error vs time: left panel against the exact PDE solution, right against the reference."""
    fig, (ax_exact, ax_ref) = plt.subplots(1, 2, figsize=(11, 4))

    # Skip t = 0, where every error is 0 (log(0) can't be drawn)
    for letter, m in metrics.items():
        if m["error_vs_exact"] is not None:
            ax_exact.semilogy(times[1:], m["error_vs_exact"][1:], marker="o", label=m["method"], **STYLES[letter])
        if m["error_vs_reference"] is not None and letter != reference:
            ax_ref.semilogy(times[1:], m["error_vs_reference"][1:], marker="o", label=m["method"], **STYLES[letter])

    ax_exact.set_title("relative error vs exact solution")
    ax_ref.set_title(f"relative error vs method {reference}")
    for ax in (ax_exact, ax_ref):
        ax.set_xlabel("t")
        ax.set_ylabel(r"$\|u - u_{ref}\|_h / \|u_{ref}\|_h$")
        ax.grid(True, which="both", alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_norm_drift(times, metrics, title):
    """Log of |norm(t) - norm(0)| / norm(0). A drift of exactly 0 can't be drawn on a log axis and is left out."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for letter, m in metrics.items():
        ax.semilogy(times[1:], m["norm_drift"][1:], marker="o", label=m["method"], **STYLES[letter])
    ax.set_xlabel("t")
    ax.set_ylabel("relative norm drift")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def convergence_study(
    spec: pdes.PDESpec,
    n_qubits_list=(5, 6, 7, 8, 9),
    t_space: float = 0.5,
    n_qubits_time: int = 6,
    dt_list=(0.05, 0.025, 0.0125, 0.00625, 0.003125),
    t_time: float = 1.0,
    out_dir: Path | None = None,
    show: bool = False,
) -> dict:
    """Check that both error sources shrink like (step)^2.

    Space: method B (no time error) vs the exact solution at t = t_space, refining the grid.
           Only the finite-difference error in H is left, which should go like h^2.
    Time:  method A vs method B on one fixed grid, halving dt.
           Both use the same H, so only the Crank-Nicolson time error is left: ~ dt^2.
    """
    if spec.exact is None:
        raise ValueError("the space study needs spec.exact")

    # Space: B vs exact
    h_values = []
    space_errors = []
    for n_qubits in n_qubits_list:
        problem = discretize(spec, n_qubits)
        u = exact_propagator.solve(problem, np.array([0.0, t_space])).states[-1]
        h_values.append(problem.h)
        space_errors.append(rel_error(u, spec.exact(problem.x, t_space), problem.h))

    # Time: A vs B
    problem = discretize(spec, n_qubits_time)
    u_ref = exact_propagator.solve(problem, np.array([0.0, t_time])).states[-1]
    time_errors = []
    for dt in dt_list:
        u = crank_nicolson.solve(problem, np.array([0.0, t_time]), dt).states[-1]
        time_errors.append(rel_error(u, u_ref, problem.h))

    # Slope of the best-fit line through (log step, log error): error ~ C * step^slope
    space_slope = np.polyfit(np.log(h_values), np.log(space_errors), 1)[0]
    time_slope = np.polyfit(np.log(dt_list), np.log(time_errors), 1)[0]

    print(f"Convergence study: {spec.name}")
    print(f"  space (B vs exact at t = {t_space}):")
    for n_qubits, h, e in zip(n_qubits_list, h_values, space_errors):
        print(f"    n_qubits = {n_qubits}  h = {h:.4e}  error = {e:.3e}")
    print(f"    fitted slope = {space_slope:.3f}  (expect ~2)")
    print(f"  time (A vs B at t = {t_time}, n_qubits = {n_qubits_time}):")
    for dt, e in zip(dt_list, time_errors):
        print(f"    dt = {dt:.4e}  error = {e:.3e}")
    print(f"    fitted slope = {time_slope:.3f}  (expect ~2)")

    fig, (ax_space, ax_time) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, steps, errors, slope, xlabel, panel in (
        (ax_space, h_values, space_errors, space_slope, "h", f"space: B vs exact, t = {t_space}"),
        (ax_time, dt_list, time_errors, time_slope, r"$\Delta t$", f"time: A vs B, t = {t_time}"),
    ):
        steps = np.array(steps)
        ax.loglog(steps, errors, "o-", label=f"measured (slope {slope:.2f})")
        # Slope-2 reference line through the last (finest) point
        ax.loglog(steps, errors[-1] * (steps / steps[-1]) ** 2, "k--", label="slope 2")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("relative error")
        ax.set_title(panel)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(f"Convergence, {spec.name}: ${pdes.latex(spec)}$")
    fig.tight_layout()

    if out_dir is None:
        out_dir = RESULTS_DIR / f"{spec.name}_convergence_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "convergence.png", dpi=150)
    print(f"saved to {out_dir}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "h": h_values,
        "space_errors": space_errors,
        "space_slope": space_slope,
        "dt": list(dt_list),
        "time_errors": time_errors,
        "time_slope": time_slope,
        "out_dir": out_dir,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare methods A, B, C on one PDE.")
    parser.add_argument("--pde", choices=sorted(pdes.BUILT_IN), default="advection")
    parser.add_argument("--n-qubits", type=int, default=6, help="grid has N = 2^n_qubits points")
    parser.add_argument("--t-max", type=float, default=3.0)
    parser.add_argument("--n-times", type=int, default=7, help="output times = linspace(0, t_max, n_times)")
    parser.add_argument("--dt", type=float, default=0.005, help="time step for method A")
    parser.add_argument("--methods", default="ABC", help='which methods to run, e.g. "AB"')
    parser.add_argument("--reference", default="B")
    parser.add_argument("--show", action="store_true", help="open the plots in a window")
    parser.add_argument("--convergence", action="store_true", help="run the convergence study instead")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # draw to files only, never open a window

    spec = pdes.BUILT_IN[args.pde]()

    if args.convergence:
        convergence_study(spec, show=args.show)
    else:
        times = np.linspace(0, args.t_max, args.n_times)
        run_comparison(
            spec,
            n_qubits=args.n_qubits,
            times=times,
            dt=args.dt,
            methods=tuple(args.methods),
            reference=args.reference,
            show=args.show,
        )


if __name__ == "__main__":
    main()
