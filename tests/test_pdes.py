"""Phase 3 checks: reading a, b, c off SymPy equations, and the built-in PDEs."""

import numpy as np
import pytest
import sympy as sp

from unitary_pde import pdes
from unitary_pde.core import rel_error
from unitary_pde.discretize import discretize
from unitary_pde.solvers import exact_propagator

x, t = sp.symbols("x t", real=True)
u = sp.Function("u")(x, t)
u_t = sp.Derivative(u, t)
u_x = sp.Derivative(u, x)
u_xx = sp.Derivative(u, (x, 2))


def make_spec(name, equation, params=None):
    """A PDESpec with a simple Gaussian initial condition, for testing extract_abc."""
    return pdes.PDESpec(
        name=name,
        equation=equation,
        u=u,
        params=params or {},
        u0=lambda x: np.exp(-((x - 5) ** 2)),
    )


def test_advection_abc():
    spec = pdes.advection(v=2.0)
    a, b, c = pdes.abc_expressions(spec)
    assert (complex(a), complex(b), complex(c)) == (0, -2, 0)
    a, b, c = pdes.extract_abc(spec)
    x_values = np.linspace(0, 1, 5)
    # Constants must still come back as arrays the shape of x
    assert a(x_values).shape == (5,)
    assert np.all(b(x_values) == -2.0)


def test_free_particle_abc():
    spec = pdes.free_particle(m=2.0)
    a, b, c = pdes.abc_expressions(spec)
    assert sp.simplify(a - sp.I / 4) == 0  # i / (2m) with m = 2
    assert b == 0 and c == 0


def test_potential_abc():
    # psi_t = (i/2) psi_xx - i x^2 psi  ->  c(x) = -i x^2
    spec = make_spec("harmonic", sp.Eq(u_t, sp.I / 2 * u_xx - sp.I * x**2 * u))
    a, b, c = pdes.abc_expressions(spec)
    assert sp.simplify(c + sp.I * x**2) == 0


def test_nonlinear_raises():
    with pytest.raises(ValueError):
        pdes.abc_expressions(make_spec("u squared", sp.Eq(u_t, u**2)))
    with pytest.raises(ValueError, match="contains u"):
        pdes.abc_expressions(make_spec("burgers", sp.Eq(u_t, -u * u_x)))


def test_third_order_raises():
    with pytest.raises(ValueError):
        pdes.abc_expressions(make_spec("kdv-like", sp.Eq(u_t, sp.Derivative(u, (x, 3)))))


def test_missing_param_raises():
    v = sp.Symbol("v")
    with pytest.raises(ValueError, match="no value"):
        pdes.abc_expressions(make_spec("advection", sp.Eq(u_t, -v * u_x)))  # no params given


def test_heat_equation_is_rejected():
    # u_t = u_xx is a fine PDE, but not unitary: H is not Hermitian
    spec = make_spec("heat", sp.Eq(u_t, u_xx))
    with pytest.raises(ValueError, match="not Hermitian"):
        discretize(spec, n_qubits=5)


def test_advection_exact_at_t0_is_u0():
    spec = pdes.advection()
    x_values = np.linspace(spec.x_min, spec.x_min + spec.L, 50, endpoint=False)
    assert np.allclose(spec.exact(x_values, 0.0), spec.u0(x_values))


def test_advection_exact_wraps_around():
    # After one full trip (v t = L) the bump is back where it started
    spec = pdes.advection(v=2.0, L=10.0)
    x_values = np.linspace(0, 10, 50, endpoint=False)
    assert np.allclose(spec.exact(x_values, 5.0), spec.u0(x_values))


def test_free_particle_exact_at_t0_is_u0():
    spec = pdes.free_particle()
    x_values = np.linspace(spec.x_min, spec.x_min + spec.L, 50, endpoint=False)
    assert np.allclose(spec.exact(x_values, 0.0), spec.u0(x_values))


def test_free_particle_exact_matches_method_B():
    # Only FD dispersion separates them: ~5e-3 at t = 1 with N = 256
    spec = pdes.free_particle()
    problem = discretize(spec, n_qubits=8)
    u = exact_propagator.solve(problem, np.array([0.0, 1.0])).states[-1]
    assert rel_error(u, spec.exact(problem.x, 1.0), problem.h) < 1e-2


def test_discretize_builds_problem():
    spec = pdes.advection()
    problem = discretize(spec, n_qubits=6)
    assert problem.H.shape == (64, 64)
    assert problem.u0.dtype == complex
    assert problem.L == spec.L and problem.name == "advection"


def test_latex():
    assert "partial" in pdes.latex(pdes.advection())
