"""Phase 1 checks for core.py and discretize.py.

The PDE coefficients here are hand-written lambdas. Phase 3 replaces them with
PDEs built from SymPy equations in pdes.py.
"""

import numpy as np
import pytest

from unitary_pde.core import check_hermitian, check_times, is_circulant, norm_h, rel_error
from unitary_pde.discretize import build_A, build_grid, build_H

# Advection u_t = -v u_x  ->  a = 0, b = -v, c = 0
v = 2.0
adv_a = lambda x: 0.0  # noqa: E731
adv_b = lambda x: -v  # noqa: E731
adv_c = lambda x: 0.0  # noqa: E731

# Free particle psi_t = (i / 2m) psi_xx  ->  a = i/(2m), b = 0, c = 0
m = 1.0
fp_a = lambda x: 1j / (2 * m)  # noqa: E731
fp_b = lambda x: 0.0  # noqa: E731
fp_c = lambda x: 0.0  # noqa: E731


def test_build_grid():
    x, h = build_grid(x_min=0.0, L=10.0, n_qubits=6)
    assert len(x) == 64
    assert h == 10.0 / 64
    assert x[0] == 0.0
    # Periodic: the last point is one step short of x_min + L
    assert np.isclose(x[-1], 10.0 - h)


def test_advection_H_hermitian_and_circulant():
    x, h = build_grid(0.0, 10.0, 6)
    H = build_H(x, h, adv_a, adv_b, adv_c)
    check_hermitian(H)  # raises if not
    assert is_circulant(H)


def test_advection_eigenvalues():
    # Expected: lambda = v sin(k h) / h for k = 2*pi*fftfreq(N, d=h)
    x, h = build_grid(0.0, 10.0, 6)
    H = build_H(x, h, adv_a, adv_b, adv_c)
    k = 2 * np.pi * np.fft.fftfreq(len(x), d=h)
    expected = v * np.sin(k * h) / h
    computed = np.linalg.eigvalsh(H)
    assert np.allclose(np.sort(computed), np.sort(expected), atol=1e-10)


def test_free_particle_eigenvalues():
    # Expected: lambda = (1 - cos(k h)) / (m h^2)
    x, h = build_grid(-20.0, 40.0, 7)
    H = build_H(x, h, fp_a, fp_b, fp_c)
    assert is_circulant(H)
    k = 2 * np.pi * np.fft.fftfreq(len(x), d=h)
    expected = (1 - np.cos(k * h)) / (m * h**2)
    computed = np.linalg.eigvalsh(H)
    assert np.allclose(np.sort(computed), np.sort(expected), atol=1e-10)


def test_build_A_row0_wraps():
    x, h = build_grid(0.0, 10.0, 4)
    N = len(x)
    # Free particle: all three stencil entries are nonzero (advection's diagonal is 0)
    A = build_A(x, h, fp_a, fp_b, fp_c)
    # Row 0: u_{-1} wraps to column N-1
    assert set(np.nonzero(A[0])[0]) == {0, 1, N - 1}
    # Row N-1: u_N wraps to column 0
    assert set(np.nonzero(A[N - 1])[0]) == {0, N - 2, N - 1}


def test_heat_equation_is_not_hermitian():
    # u_t = u_xx  ->  a = 1 (real), not unitary
    x, h = build_grid(0.0, 10.0, 5)
    with pytest.raises(ValueError, match="not Hermitian"):
        build_H(x, h, lambda x: 1.0, lambda x: 0.0, lambda x: 0.0)


def test_potential_term_is_hermitian_but_not_circulant():
    # c(x) = -i V(x) with V(x) = x: still unitary, but no longer constant-coefficient
    x, h = build_grid(0.0, 10.0, 5)
    H = build_H(x, h, fp_a, fp_b, lambda x: -1j * x)
    assert not is_circulant(H)


def test_norm_and_rel_error():
    h = 0.5
    u = np.array([1.0, 1j, -1.0, 0.0])
    assert np.isclose(norm_h(u, h), np.sqrt(0.5 * 3))
    assert rel_error(u, u, h) == 0.0
    assert np.isclose(rel_error(2 * u, u, h), 1.0)


def test_check_times():
    check_times(np.linspace(0, 3, 7))
    with pytest.raises(ValueError):
        check_times(np.array([0.5, 1.0]))  # does not start at 0
    with pytest.raises(ValueError):
        check_times(np.array([0.0, 2.0, 1.0]))  # not sorted
    with pytest.raises(ValueError):
        check_times(np.zeros((2, 2)))  # not 1D
