import numpy as np
import time

def gaussian_elimination(A, rhs):
    # Copy them so the original matrix and rhs are not modified
    A = np.array(A, dtype=float, copy=True)
    rhs = np.array(rhs, dtype=float, copy=True)

    n = len(rhs)

    # Forward elimination
    for pivot_col in range(n - 1):
        # Find the largest available pivot in this column
        pivot_row = pivot_col + np.argmax(
            np.abs(A[pivot_col:, pivot_col])
        )

        if abs(A[pivot_row, pivot_col]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular")

        # Move the selected pivot row into position
        if pivot_row != pivot_col:
            A[[pivot_col, pivot_row]] = A[[pivot_row, pivot_col]]
            rhs[[pivot_col, pivot_row]] = rhs[[pivot_row, pivot_col]]

        # Eliminate entries below the pivot
        for row in range(pivot_col + 1, n):
            factor = A[row, pivot_col] / A[pivot_col, pivot_col]

            A[row, pivot_col:] -= factor * A[pivot_col, pivot_col:]
            rhs[row] -= factor * rhs[pivot_col]

            A[row, pivot_col] = 0.0

    if abs(A[n - 1, n - 1]) < 1e-12:
        raise ValueError("Matrix is singular or nearly singular")

    # Back substitution
    solution = np.zeros(n)

    for row in range(n - 1, -1, -1):
        known_part = np.dot(
            A[row, row + 1:],
            solution[row + 1:]
        )

        solution[row] = (
            rhs[row] - known_part
        ) / A[row, row]

    return solution

# successive over relaxation, which is Gauss-Seidel with each update weighted by omega
# plain Gauss-Seidel (omega = 1) never settles on the C1, D1 rows because its iteration matrix has an eigenvalue of -1
# SOR converges there for any omega between 0 and 1, and omega near 0.83 converges fastest
def sor(A, rhs, omega=0.8, tolerance=1e-5, max_iterations=100000):
    n = len(rhs)

    x = np.zeros(n)

    for iteration in range(1, max_iterations + 1):
        x_old = x.copy()

        for i in range(n):
            # New values from the current iteration
            lower_sum = np.dot(A[i, :i], x[:i])

            # Old values from the previous iteration
            upper_sum = np.dot(
                A[i, i + 1:],
                x_old[i + 1:]
            )

            gauss_seidel_value = (
                rhs[i] - lower_sum - upper_sum
            ) / A[i, i]

            # keep (1 - omega) of the old value and take omega of the Gauss-Seidel value
            x[i] = (1 - omega) * x_old[i] + omega * gauss_seidel_value

        difference = np.linalg.norm(
            x - x_old,
            ord=np.inf
        )

        if difference < tolerance:
            return x.copy(), iteration

    raise RuntimeError("SOR did not converge")


# U is not known until problem 3, so it is passed in as a number instead of a symbol
# the solution comes out in the order [C1, D1, C2, D2, C3, D3]
def build_system(U, alpha = 1, beta = 1):
    A = np.array([
        [1, 1, 0, 0, 0, 0],
        [-1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1, 3],
    ], dtype=float)
    rhs = np.array([U, 2 - 2*U, 0, alpha, 0, 2*beta], dtype=float)
    return A, rhs

# condition number ||A|| * ||A^-1|| in the chosen norm
# the inverse is built one column at a time by solving A x = e_j with the direct method above
def condition_number(A, norm_ord = np.inf):
    n = len(A)
    A_inv = np.column_stack([gaussian_elimination(A, np.eye(n)[:, j]) for j in range(n)])
    return np.linalg.norm(A, norm_ord) * np.linalg.norm(A_inv, norm_ord)

