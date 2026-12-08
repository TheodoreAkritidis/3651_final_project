# Code for the root finding method. I chose secant method because no need for the 
# derivative and faster convergence than the fixed point or bisection
#from typing import List
from collections.abc import Callable

def secant(p0 : float, p1 : float, tol: float, n : int, f : Callable[[float], float]) -> float:
    count: int = 2
    p: float = 0
    q0 : float = f(p0)
    q1 : float = f(p1)
    # Useful for error bound calculations, not sure if they're needed yet
    #p_val : List[float] = []
    #iterations : List[int] = []
    while(count < n):
        p = p1 - q1 * (p1-p0)/(q1-q0)
        #p_val.append(p)
        #iterations.append(count)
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