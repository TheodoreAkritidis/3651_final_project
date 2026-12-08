import numpy as np
import time
import sympy as sp

#Solves Ax = b using gaussian elimination and partial pivoting
def gaussian_elimination(A):

    n = len(A)

    for i in range(n - 1):
        p = i

        while p < n and A[p,i] == 0:
            p += 1

            if p == n:
                print("No unique solution")
                return None

        if p != i:
            A[[i, p]] = A[[p,i]]

        for j in range(i + 1, n):
            multiplier = A[j, i] / A[i, i]

            for k in range(i, n+1):
                A[j, k] = (A[j, k] - multiplier * A[i, k])

    if A[n - 1, n - 1] == 0:
        print("No unique solution")
        return None

    x = [0] * n

    x[n - 1] = A[n - 1, n] / A[n - 1, n - 1]

    for i in range(n - 2, -1, -1):
        total = 0.0

        for j in range(i + 1, n):
            total += A[i, j] * x[j]

            x[i] = (A[i, n] - total) / A[i, i]

    return x


alpha = 1
beta = 1
U = sp.symbols("U") #C1 and D1 are dependent on U

A = np.array([
    [1, 1, 0, 0, 0, 0, U],
    [-1, 1, 0, 0, 0 ,0, 2 - 2*U],
    [0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, alpha],
    [0, 0, 0, 0, 1, 1, beta],
    [0, 0, 0, 0, 1, 3, 2*beta]

])

#prints in order of [C1, D1, C2, D2, C3, D3]
#will put C1 and D1 in terms of U
print(gaussian_elimination(A))
