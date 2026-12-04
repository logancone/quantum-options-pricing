"""PDEs written as SymPy equations, and the code that reads a, b, c off them.

Every PDE here has the form

    u_t = a(x) u_xx + b(x) u_x + c(x) u

You write the equation the way it looks on paper (as a sympy.Eq), and
extract_abc() finds a, b, c for you. The solvers never see this file: they only
get the matrix H that discretize.py builds from a, b, c.

| PDE            | Equation                       | a        | b   | c       |
|----------------|--------------------------------|----------|-----|---------|
| Advection      | u_t = -v u_x                   | 0        | -v  | 0       |
| Free particle  | psi_t = (i/2m) psi_xx          | i/(2m)   | 0   | 0       |
| With potential | psi_t = (i/2m) psi_xx - i V psi | i/(2m)  | 0   | -i V(x) |

Convention: u must be written as sp.Function("u")(x, t), with x first, then t.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp


@dataclass
class PDESpec:
    """A PDE, its parameters, initial condition and (optionally) exact solution."""

    name: str
    equation: sp.Eq  # as on paper, e.g. Eq(Derivative(u, t) + v*Derivative(u, x), 0)
    u: sp.Function  # the unknown, u(x, t)
    params: dict[sp.Symbol, float]  # numbers for the symbols in the equation, e.g. {v: 2.0}
    u0: Callable[[np.ndarray], np.ndarray]  # initial condition u(x, 0)
    exact: Callable[[np.ndarray, float], np.ndarray] | None = None  # exact u(x, t), if known
    x_min: float = 0.0  # the periodic domain is [x_min, x_min + L)
    L: float = 10.0


def abc_expressions(spec: PDESpec) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Read the coefficients a, b, c off the equation, as SymPy expressions in x.

    Raises ValueError if the PDE is not of the form u_t = a u_xx + b u_x + c u
    (nonlinear, higher than 2nd order, time-dependent coefficients, a source term, ...).
    """
    u = spec.u
    x, t = u.args  # u is u(x, t)

    u_t = sp.Derivative(u, t)
    u_x = sp.Derivative(u, x)
    u_xx = sp.Derivative(u, (x, 2))

    # 1. Solve the equation for u_t, then multiply everything out
    solutions = sp.solve(spec.equation, u_t)
    if len(solutions) != 1:
        raise ValueError(f"could not solve {spec.equation} for u_t uniquely")
    rhs = sp.expand(solutions[0])

    # 2. Coefficients of u_xx, u_x and u
    a = rhs.coeff(u_xx)
    b = rhs.coeff(u_x)
    c = rhs.coeff(u)

    # A coefficient that itself contains u (like u in u*u_x) means the PDE is nonlinear
    for name, coef in (("a", a), ("b", b), ("c", c)):
        if coef.has(u):
            raise ValueError(f"{spec.name}: coefficient {name} = {coef} contains u (nonlinear PDE)")

    # Anything not of the form a u_xx + b u_x + c u is left over here
    # (e.g. u^2, u_xxx, or a source term f(x) with no u in it)
    leftover = sp.simplify(rhs - a * u_xx - b * u_x - c * u)
    if leftover != 0:
        raise ValueError(
            f"{spec.name}: the term(s) {leftover} don't fit u_t = a u_xx + b u_x + c u "
            "(nonlinear, order > 2, or a source term)"
        )

    # 3. Put in the parameter values, and check each coefficient depends only on x
    result = []
    for name, coef in (("a", a), ("b", b), ("c", c)):
        coef = sp.simplify(coef.subs(spec.params))
        extra = coef.free_symbols - {x}
        if t in extra:
            raise ValueError(f"{spec.name}: coefficient {name} = {coef} depends on t (not supported)")
        if extra:
            raise ValueError(f"{spec.name}: coefficient {name} = {coef} has symbols {extra} with no value in params")
        result.append(coef)

    return result[0], result[1], result[2]


def to_function(expr: sp.Expr, x: sp.Symbol) -> Callable:
    """Turn a SymPy expression in x into a numpy function of x.

    lambdify turns a constant like -2 into a function that returns the plain
    number -2 even when given an array, so we add 0*x to always get the shape of x.
    """
    f = sp.lambdify(x, expr, "numpy")

    def evaluate(x_values):
        x_values = np.asarray(x_values)
        return f(x_values) + 0 * x_values

    return evaluate


def extract_abc(spec: PDESpec) -> tuple[Callable, Callable, Callable]:
    """The coefficients a(x), b(x), c(x) as numpy functions (what discretize.py needs)."""
    x = spec.u.args[0]
    a, b, c = abc_expressions(spec)
    return to_function(a, x), to_function(b, x), to_function(c, x)


def latex(spec: PDESpec) -> str:
    """The equation as LaTeX, for plot titles."""
    return sp.latex(spec.equation)


# ---------------------------------------------------------------- built-in PDEs


def advection(
    v: float = 2.0,
    L: float = 10.0,
    x_min: float = 0.0,
    center: float | None = None,
    width: float | None = None,
) -> PDESpec:
    """Advection u_t + v u_x = 0: the initial shape slides right at speed v.

    Initial condition: Gaussian bump u0 = exp(-(x - x_c)^2 / (2 w^2)),
    default x_c = middle of the domain, w = L/16.
    Exact solution on the ring: u(x, t) = u0(x - v t), wrapped back into the domain.
    """
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    v_sym = sp.Symbol("v", real=True)
    equation = sp.Eq(sp.Derivative(u, t) + v_sym * sp.Derivative(u, x), 0)

    x_c = x_min + L / 2 if center is None else center
    w = L / 16 if width is None else width

    def u0(x):
        return np.exp(-((x - x_c) ** 2) / (2 * w**2))

    def exact(x, t):
        # Shift back by v t, then wrap into [x_min, x_min + L) because the domain is a ring
        return u0(x_min + ((x - v * t - x_min) % L))

    return PDESpec(
        name="advection",
        equation=equation,
        u=u,
        params={v_sym: v},
        u0=u0,
        exact=exact,
        x_min=x_min,
        L=L,
    )


def free_particle(
    m: float = 1.0,
    sigma: float = 1.0,
    k0_cycles: int = 6,
    L: float = 40.0,
    x_min: float = -20.0,
) -> PDESpec:
    """Free Schrodinger particle psi_t = (i / 2m) psi_xx (hbar = 1).

    Initial condition: Gaussian wave packet of width sigma moving right,
        psi0 = (2 pi sigma^2)^{-1/4} exp(-x^2 / (4 sigma^2) + i k0 x),
    with k0 = 2 pi k0_cycles / L so that e^{i k0 x} fits a whole number of
    times around the ring.

    Exact solution (free space, tau = t / (2 m sigma^2)):
        psi = (2 pi sigma^2)^{-1/4} / sqrt(1 + i tau)
              * exp(-(x - k0 t / m)^2 / (4 sigma^2 (1 + i tau)) + i k0 (x - k0 t / (2m)))

    The exact solution is for an infinite line, NOT the ring. It is only valid while
    the packet stays well inside [x_min, x_min + L), away from the edges.
    """
    x, t = sp.symbols("x t", real=True)
    psi = sp.Function("psi")(x, t)
    m_sym = sp.Symbol("m", positive=True)
    equation = sp.Eq(sp.Derivative(psi, t), sp.I / (2 * m_sym) * sp.Derivative(psi, (x, 2)))

    k0 = 2 * np.pi * k0_cycles / L
    prefactor = (2 * np.pi * sigma**2) ** (-0.25)

    def u0(x):
        # Note: divide x^2 by (4 sigma^2); the old ring script had -(x**2)/4 * sigma**2
        return prefactor * np.exp(-(x**2) / (4 * sigma**2) + 1j * k0 * x)

    def exact(x, t):
        tau = t / (2 * m * sigma**2)
        spread = 1 + 1j * tau
        center = k0 * t / m  # the packet moves at the group velocity k0 / m
        return (
            prefactor
            / np.sqrt(spread)
            * np.exp(-((x - center) ** 2) / (4 * sigma**2 * spread) + 1j * k0 * (x - k0 * t / (2 * m)))
        )

    return PDESpec(
        name="free_particle",
        equation=equation,
        u=psi,
        params={m_sym: m},
        u0=u0,
        exact=exact,
        x_min=x_min,
        L=L,
    )


BUILT_IN = {"advection": advection, "free_particle": free_particle}
