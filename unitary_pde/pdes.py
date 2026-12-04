"""PDEs written as SymPy equations, and the code that reads a, b, c off them.

Every PDE here has the form

    u_t = a(x) u_xx + b(x) u_x + c(x) u

Convention: u must be written as sp.Function("u")(x, t), with x first, then t.
Make other symbols with sp.symbols, not sp.Symbol: Pylance's SymPy stubs wrongly reject 2 * sp.Symbol(...).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp


@dataclass
class PDESpec:
    """A PDE, its parameters, initial condition and (optionally) exact solution."""

    name: str
    equation: sp.Basic  # as on paper, e.g. Eq(Derivative(u, t) + v*Derivative(u, x), 0)
    u: Any  # the unknown, sp.Function("u")(x, t) (Any: Pylance's SymPy stubs mistype it)
    params: dict[
        sp.Symbol, float
    ]  # numbers for the symbols in the equation, e.g. {v: 2.0}
    u0: Callable[[np.ndarray], np.ndarray]  # initial condition u(x, 0)
    exact: Callable[[np.ndarray, float], np.ndarray] | None = (
        None  # exact u(x, t), if known
    )
    x_min: float = 0.0  # the periodic domain is [x_min, x_min + L)
    L: float = 10.0


def extract_abc(spec: PDESpec) -> list[Callable]:
    """The coefficients a(x), b(x), c(x) of u_xx, u_x, u, as numpy functions of x."""
    u = spec.u
    x, t = u.args
    rhs = sp.expand(sp.solve(spec.equation, sp.Derivative(u, t))[0]).subs(spec.params)
    coefficients = [
        rhs.coeff(term) for term in (sp.Derivative(u, (x, 2)), sp.Derivative(u, x), u)
    ]

    def as_numpy(coef):
        f = sp.lambdify(x, coef, "numpy")
        # + 0*x so a constant coefficient still comes back as an array the shape of x
        return lambda xs: f(xs) + 0 * xs

    return [as_numpy(coef) for coef in coefficients]


# ---------------------------------------------------------------- built-in PDEs


def advection(v: float = 2.0, L: float = 10.0) -> PDESpec:
    """Advection u_t + v u_x = 0: a Gaussian bump slides right at speed v around the ring."""
    x, t = sp.symbols("x t", real=True)
    u = sp.Function("u")(x, t)
    v_sym = sp.symbols("v", real=True)

    def u0(x):
        return np.exp(-((x - L / 2) ** 2) / (2 * (L / 16) ** 2))

    def exact(x, t):
        return u0((x - v * t) % L)  # shift back by v t, wrapped into [0, L)

    return PDESpec(
        name="advection",
        equation=sp.Eq(sp.Derivative(u, t) + v_sym * sp.Derivative(u, x), 0),
        u=u,
        params={v_sym: v},
        u0=u0,
        exact=exact,
        L=L,
    )


def free_particle(
    m: float = 1.0, sigma: float = 1.0, k0_cycles: int = 6, L: float = 40.0
) -> PDESpec:
    """Free Schrodinger particle psi_t = (i / 2m) psi_xx (hbar = 1), Gaussian packet moving right.

    The exact solution is for an infinite line, so it is only valid while the
    packet stays well inside [-L/2, L/2).
    """
    x, t = sp.symbols("x t", real=True)
    psi = sp.Function("psi")(x, t)
    m_sym = sp.symbols("m", positive=True)

    k0 = (
        2 * np.pi * k0_cycles / L
    )  # e^{i k0 x} fits a whole number of times around the ring
    prefactor = (2 * np.pi * sigma**2) ** (-0.25)

    def u0(x):
        return prefactor * np.exp(-(x**2) / (4 * sigma**2) + 1j * k0 * x)

    def exact(x, t):
        spread = 1 + 1j * t / (2 * m * sigma**2)
        center = k0 * t / m
        return (
            prefactor
            / np.sqrt(spread)
            * np.exp(
                -((x - center) ** 2) / (4 * sigma**2 * spread)
                + 1j * k0 * (x - k0 * t / (2 * m))
            )
        )

    return PDESpec(
        name="free_particle",
        equation=sp.Eq(
            sp.Derivative(psi, t),
            sp.I / (2 * m_sym) * sp.Derivative(psi, (x, 2)),
        ),
        u=psi,
        params={m_sym: m},
        u0=u0,
        exact=exact,
        x_min=-L / 2,
        L=L,
    )


BUILT_IN = {"advection": advection, "free_particle": free_particle}
