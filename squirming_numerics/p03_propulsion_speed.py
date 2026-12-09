# Runner code to find the propulsion speed
import p03_quadrature as quad
import p03_root_finding as root
import p02c_forces as forces
import p01_linear_system as ls
import math
from typing import Final, List

MAX_ITERATIONS : Final[int] = 10000 
TOL : Final[float] = 1e-5
#integral bounds
A : Final[float] = 0 
B : Final[float] = math.pi
# Simpsons rule n
N : Final[int] = 32 
H_OPT : Final[float] = 2.7e-4

def root_finding_equation(u : float)->float:
    mat_A, rhs = ls.build_system(u, 1, 1)
    coefficients : List[int] = ls.gaussian_elimination(mat_A, rhs) #values from question 1; will depend on U; shouldn't the return type be a float not an int???

    def integrand(theta : float)-> float:
        sigma_rr : float = forces.sigmarr(1.0, theta, coefficients, H_OPT)
        sigma_tr : float = forces.sigmatr(1.0, theta, coefficients, H_OPT) 
        return (sigma_rr * math.cos(theta) - sigma_tr * math.sin(theta)) * math.sin(theta)

    return math.pi * 2 * quad.composite_simpsons(A, B, N, integrand)

if __name__ == "__main__":
    propulsion_speed : float
    p0 : float = 0.0 # initial guess
    p1 : float = 1.0 # second initial guess
    
    propulsion_speed = root.secant(p0, p1, TOL, MAX_ITERATIONS, root_finding_equation)
    print(propulsion_speed)
