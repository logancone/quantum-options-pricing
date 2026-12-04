from collections.abc import Callable

import numpy as np


def crank_nicolson_method(
    x_l: float,
    y_l: float,
    x_r: float,
    y_r: float,
    N: int,
    a: Callable,
    b: Callable,
    c: Callable,
    f: Callable,
    u0: Callable,
    dt: float,
    T: float,
):
    """Runs the finite difference method.
    Expects form y'' + P(x)y' + Q(x)y = f(x)

    Args:
        x_l (float): The leftmost x value from the boundary condition.
        y_l (float): The leftmore y value from the boundary condition.
        x_r (float): The rightmost x value from the boundary condition.
        y_r (float): The rightmost y value from the boundary condition.
        n (int): Number of steps (higher = more details)
        P (Callable): The P(x) function from diff eq. Takes in one val and returns one val.
        Q (Callable): The Q(x) function from diff eq. Takes in one val and returns one val.
        f (Callable): The f(x) function from diff eq. Takes in one val and returns one val.
    """
    h = (x_r - x_l) / N

    x = []
    for i in range(N + 1):
        x.append(x_l + (i * h))
    assert x[-1] == x_r

    equations = []
    answers = []

    # i is the true index (starting at 1)
    for i in range(1, N):
        # Constant part of du/dt for this row (source term, plus boundary values below)
        answer = f(x[i])

        eq = [0.0] * (N - 1)

        # Stencil coefficients for u_{i-1}, u_i, u_{i+1}
        lower = a(x[i]) / h**2 - b(x[i]) / (2 * h)
        diag = -2 * a(x[i]) / h**2 + c(x[i])
        upper = a(x[i]) / h**2 + b(x[i]) / (2 * h)

        # If index is 0, just send constant to the answer side because it is known (left end condition)
        if i - 1 == 0:
            answer += lower * y_l
        else:
            # Index at i-2 because you need to subtract 1 due to 0-indexing and another 1 due to i-1
            eq[i - 2] = lower

        eq[i - 1] = diag

        # If index is n, send constant to the answer side because it is known (right end condition)
        if i == N - 1:
            answer += upper * y_r
        else:
            eq[i] = upper

        equations.append(eq)
        answers.append(answer)

    A = np.array(equations)
    answers = np.array(answers)

    I = np.eye(N - 1)
    L = I - (dt / 2) * A
    R = I + (dt / 2) * A

    u = np.array([u0(x[i]) for i in range(1, N)])

    for step in range(round(T / dt)):
        rhs = R @ u + dt * answers
        u = np.linalg.solve(L, rhs)

    return u


if __name__ == "__main__":
    s = crank_nicolson_method(
        0,
        0,
        1,
        0,
        600,
        lambda x: 1,
        lambda x: 0,
        lambda x: 0,
        lambda x: 0,
        lambda x: np.sin(np.pi * x),
        0.01,
        2,
    )

    print(s)
