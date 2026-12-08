# Code for the quadrature method, I chose simpsons 
from collections.abc import Callable

def composite_simpsons(a : float, b : float, n : int, f : Callable[[float], float])->float:
    h = (b-a)/ n
    x0 = f(a) + f(b)
    x1 = 0
    x2 = 0
    for j in range(1, n):
        x = a + (j * h)
        if(j % 2 == 0):
            x2 = x2 + f(x)
        else:
            x1 = x1 + f(x)
    return h * (x0 + (2 * x2) + (4 * x1)) / 3