# Code for the root finding method. I chose secant method
from collections.abc import Callable

def secant(p0 : float, p1 : float, tol: float, n : int, f : Callable[[float], float]) -> float:
    count: int = 2
    p: float = 0
    q0 : float = f(p0)
    q1 : float = f(p1)
    while(count < n):
        p = p1 - q1 * (p1-p0)/(q1-q0)
        if (abs(p-p1) <= tol):
            return p
        else:
            p0 = p1
            q0 = q1
            p1 = p
            q1 = f(p)
            count += 1
    print(f"Method failed after {n - 1} interations. n = {n}")
    return p