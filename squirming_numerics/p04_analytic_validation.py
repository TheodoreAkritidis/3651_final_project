"""Analytical validation for Problem 4 (alpha = beta = 1).

This module derives the boundary-condition coefficients, constructs the
surface stresses, evaluates the force-free integral, and solves for U.
"""

import sympy as sp


def derive_coefficients():
    """Solve A x = b for (C1, D1, C2, D2, C3, D3), retaining U."""
    u = sp.symbols("u")
    matrix = sp.Matrix(
        [
            [1, 1, 0, 0, 0, 0],
            [-1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 3],
        ]
    )
    rhs = sp.Matrix([u, 2 - 2 * u, 0, 1, 0, 2])
    coefficients = matrix.inv() * rhs
    return u, coefficients


def derive_force(u, coefficients):
    """Return the simplified vertical force as a symbolic function of U."""
    c1, d1, c2, d2, c3, d3 = coefficients
    theta, radius = sp.symbols("theta radius", real=True, positive=True)

    vr = (
        (c1 / radius + d1 / radius**3) * sp.cos(theta)
        + sp.Rational(1, 4) * (c2 / radius**2 + d2 / radius**4)
        * (1 + 3 * sp.cos(2 * theta))
        + sp.Rational(1, 4) * (c3 / radius**3 + d3 / radius**5)
        * sp.cos(theta) * (-1 + 5 * sp.cos(2 * theta))
    )
    vtheta = (
        (-c1 / (2 * radius) + d1 / (2 * radius**3)) * sp.sin(theta)
        + d2 / (2 * radius**4) * sp.sin(2 * theta)
        + sp.Rational(1, 16)
        * (c3 / radius**3 + 3 * d3 / radius**5)
        * sp.sin(theta)
        * (3 + 5 * sp.cos(2 * theta))
    )
    pressure = (
        c1 * sp.cos(theta) / radius**2
        + c2 / (2 * radius**3) * (1 + 3 * sp.cos(2 * theta))
        + sp.Rational(5, 16)
        * c3
        / radius**4
        * (3 * sp.cos(theta) + 5 * sp.cos(3 * theta))
    )

    sigma_rr = -pressure + 2 * sp.diff(vr, radius)
    sigma_theta_r = (
        sp.diff(vtheta, radius)
        - vtheta / radius
        + sp.diff(vr, theta) / radius
    )
    sigma_z = sigma_rr * sp.cos(theta) - sigma_theta_r * sp.sin(theta)
    force_integrand = sigma_z.subs(radius, 1) * sp.sin(theta)
    return sp.simplify(
        2 * sp.pi * sp.integrate(force_integrand, (theta, 0, sp.pi))
    )


def main():
    u, coefficients = derive_coefficients()
    force = derive_force(u, coefficients)
    speed = sp.solve(sp.Eq(force, 0), u)[0]
    final_coefficients = [sp.simplify(value.subs(u, speed)) for value in coefficients]

    print("Coefficients (C1, D1, C2, D2, C3, D3) as functions of U:")
    print(tuple(coefficients))
    print("Vertical force F_z(U):")
    print(force)
    print("Force-free speed U:")
    print(speed)
    print("Coefficients at the force-free speed:")
    print(tuple(final_coefficients))


if __name__ == "__main__":
    main()
