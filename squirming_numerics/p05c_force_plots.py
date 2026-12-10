import numpy as np
import matplotlib.pyplot as plt

from p00_equations import analytical_sigmarr, analytical_sigmatr
from p01_linear_system import build_system, gaussian_elimination
from p02b_five_point import forward_5_point
from p02c_forces import sigmarr, sigmatr
from p05b_interpolation import clamped_spline, evaluate_spline

combos = [(-1,5), (0,0), (1,5),]

U = 2/3
r = 1
h = 1e-3
theta_values = np.linspace(0, np.pi, 200)
theta_sample = np.linspace(0, np.pi, 10)


for alpha, beta in combos:

    #Building the system
    A, rhs = build_system(U, alpha, beta)

    coefficients = gaussian_elimination(A, rhs)
    c1, d1, c2, d2, c3, d3 = coefficients

    print(f"\nalpha = {alpha}, beta = {beta}")

    #Analytical stresses used for comparasion

    rr_exact = analytical_sigmarr(r, theta_values,c1, d1, c2, d2, c3, d3)

    tr_exact = analytical_sigmatr(r, theta_values, c1, d1, c2, d2, c3, d3)

    #Numerical stresses at sample points

    rr_sample = np.array([sigmarr(r, theta, coefficients)
        for theta in theta_sample])

    tr_sample = np.array([sigmatr(r, theta, coefficients)
        for theta in theta_sample])

    #Defining functions as a function of theta

    def rr_stress(theta):
        return sigmarr(r, theta, coefficients)

    def tr_stress(theta):
        return sigmatr(r, theta, coefficients)

    #Finding endpoints for clamped spline

    # Radial endpoint slopes
    rr_FP0 = forward_5_point(rr_stress, theta_sample[0], h)
    rr_FPN = forward_5_point(rr_stress, theta_sample[-1], h)

    # Tangential endpoint slopes
    tr_FP0 = forward_5_point(tr_stress, theta_sample[0], h)
    tr_FPN = forward_5_point(tr_stress, theta_sample[-1], h)

    #construct clamped cubic spline

    #For the radial spline
    a_rr, b_rr, c_rr, d_rr = clamped_spline(theta_sample, rr_sample, rr_FP0, rr_FPN)

    rr_spline = evaluate_spline(theta_values, theta_sample, a_rr, b_rr, c_rr, d_rr)

    #For the tangential spline
    a_tr, b_tr, c_tr, d_tr = clamped_spline(theta_sample, tr_sample, tr_FP0, tr_FPN)

    tr_spline = evaluate_spline(theta_values, theta_sample, a_tr, b_tr, c_tr, d_tr)

    #Comparing intermediate values

    theta_intermediate = (theta_sample[:-1] + theta_sample[1:])/2

    rr_spline_intermediate = evaluate_spline(theta_intermediate,
        theta_sample, a_rr, b_rr, c_rr, d_rr)

    tr_spline_intermediate = evaluate_spline(theta_intermediate,
        theta_sample, a_tr, b_tr, c_tr, d_tr)

    rr_exact_intermediate = analytical_sigmarr(r, theta_intermediate,
        c1, d1, c2, d2, c3, d3)

    tr_exact_intermediate = analytical_sigmatr(r, theta_intermediate,
       c1, d1, c2, d2, c3, d3)

    #error functions
    rr_error = np.abs(rr_spline_intermediate - rr_exact_intermediate)
    tr_error = np.abs(tr_spline_intermediate - tr_exact_intermediate)

    print(f"Maximum radial midpoint error: {np.max(rr_error):.6f}")
    print(f"Maximum tangential midpoint error: {np.max(tr_error):.6f}")


    #Plotting the cubic splines and original

    #Radial component
    plt.figure()

    plt.plot(
        theta_values, rr_exact,
        label="Analytical radial stress"
    )

    plt.plot(
        theta_values, rr_spline, "--",
        label="Clamped spline"
    )

    plt.scatter(
        theta_sample, rr_sample,
        color="black", s=20,
        label="Numerical sample points"
    )

    plt.xlabel("θ (radians)")
    plt.ylabel("Radial stress σrr")
    plt.title(f"Radial stress: α = {alpha}, β = {beta}")
    plt.grid(True)
    plt.legend()
    plt.show()

    #Tangential component
    plt.figure()

    plt.plot(
        theta_values, tr_exact,
        label="Analytical tangential stress"
    )

    plt.plot(
        theta_values, tr_spline, "--",
        label="Clamped spline"
    )

    plt.scatter(
        theta_sample, tr_sample,
        color="black", s=20,
        label="Numerical sample points"
    )

    plt.xlabel("θ (radians)")
    plt.ylabel("Tangential stress σθr")
    plt.title(f"Tangential stress: α = {alpha}, β = {beta}")
    plt.grid(True)
    plt.legend()
    plt.show()

