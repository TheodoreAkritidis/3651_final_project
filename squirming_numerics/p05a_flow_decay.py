import numpy as np
import matplotlib.pyplot as plt
from p00_equations import vr, vtheta, velocity_magnitude, threshold_equation
from p01_linear_system import build_system, gaussian_elimination
from p02b_five_point import forward_5_point
from p03_root_finding import secant
from p05b_interpolation import clamped_spline, evaluate_spline
from p03_propulsion_speed import root_finding_equation

alpha_values = [-1, 0, 1]
beta_values = [-5, 0, 5]
theta_front = np.pi/2
theta_back = -np.pi/2
v_target = 0.01
h = 1.7e-4 # theoretical optimal five point step from part 2b

#Points to plot curve
# the surface of the squirmer is r = 1, so the grid starts there
r_values = np.linspace(1, 10, 200)

#Points to plot the spline
r_sample = np.linspace(1, 10, 15)




#returns the 9 different combinations of coefficients for the alpha, beta values
for alpha in alpha_values:
    for beta in beta_values:

        # the propulsion speed is found the same way as problem 3, using this alpha and beta in the boundary conditions
        U = secant(0.0, 1.0, 1e-5, 10000, lambda u: root_finding_equation(u, alpha, beta))

        #builds the system
        mat_A, rhs = build_system(U, alpha, beta)

        #stores coefficients as each value
        coefficients = gaussian_elimination(mat_A, rhs)
        c1, d1, c2, d2, c3, d3 = coefficients



        print(f"\nalpha = {alpha}, beta = {beta}, U = {U:.6f}")

        #front velocity magnitude
        magnitude_front = velocity_magnitude(r_values, theta_front, c1, d1, c2, d2, c3, d3)

        #back velocity magnitude
        magnitude_back = velocity_magnitude(r_values, theta_back, c1, d1, c2, d2, c3, d3)


        #Root Finding Method

        #changes equations to take only r as input for root finding
        def f_front(r):
            return threshold_equation(r, theta_front, c1, d1, c2, d2, c3, d3, v_target)

        def f_back(r):
            return threshold_equation(r, theta_back, c1, d1, c2, d2, c3, d3, v_target)


        if alpha == 0 and beta == -5:
            r0, r1 = 2, 2.5

        elif alpha == 0 and beta == 0:
            r0, r1 = 3, 4

        elif alpha == 0 and beta == 5:
            r0, r1 = 4, 5

        else:
            r0, r1 = 7, 8

        r_front = secant(r0, r1, 1e-6, 100, f_front)
        r_back = secant(r0, r1, 1e-6, 100, f_back)

        print(f"Front threshold: r = {r_front:.4f}")
        print(f"Back threshold:  r = {r_back:.4f}")





        #Building the clamped cubic spline




        r_sample = np.linspace(1, r_front, 10)

        #magnitudes of the points used to construct the spline
        magnitude_sample =velocity_magnitude(r_sample, theta_front,
            c1, d1, c2, d2, c3, d3)

        #magnitude as a function of r
        def magnitude_r(r):
            return velocity_magnitude(r,
                theta_front, c1, d1, c2, d2, c3, d3)

        #Calculating the two end nodes
        FP0 = forward_5_point(magnitude_r, r_sample[0], h)
        FPN = forward_5_point(magnitude_r, r_sample[-1], h)

        #Constructing the spline
        a, b, c, d = clamped_spline(r_sample, magnitude_sample, FP0, FPN)

        print("\nSpline equations:")

        for i in range(len(r_sample) - 1):

            print(f"\nInterval: [{r_sample[i]:.4f}, {r_sample[i + 1]:.4f}]")

            print(
                f"S_{i}(r) = {a[i]:.6f}"
                f" + ({b[i]:.6f})(r - {r_sample[i]:.4f})"
                f" + ({c[i]:.6f})(r - {r_sample[i]:.4f})^2"
                f" + ({d[i]:.6f})(r - {r_sample[i]:.4f})^3"
            )

        r_spline = np.linspace(1, r_front, 10)

        magnitude_spline = evaluate_spline(r_spline, r_sample,
        a, b, c, d)

        #r test values
        r_intermediate = (r_sample[:-1] + r_sample[1:]) / 2

        spline_intermediate = evaluate_spline(r_intermediate, r_sample, a, b, c, d)

        direct_intermediate = velocity_magnitude(r_intermediate, theta_front,
            c1, d1, c2, d2, c3, d3)

        errors = np.abs(direct_intermediate - spline_intermediate)
        print(errors, f"Maximum absolute spline error: {np.max(errors):.6f}")

        plt.figure()

        # Original velocity magnitudes
        plt.plot(
            r_values, magnitude_front,
            label="Front: θ = π/2"
        )

        plt.plot(
            r_values, magnitude_back, "--",
            label="Back: θ = -π/2"
        )

        # Clamped cubic spline
        plt.plot(
            r_spline, magnitude_spline, ":",
            label="Clamped cubic spline"
        )

        # Points used to construct the spline
        plt.scatter(
            r_sample, magnitude_sample,
            color="black", s=20,
            label="Spline sample points"
        )

        # Threshold distance
        plt.scatter(
            r_front, v_target,
            color="red", s=30,
            label="Threshold distance"
        )

        plt.axhline(
            v_target, color="gray", linestyle=":",
            label="Target velocity"
        )

        plt.xlabel("Distance r")
        plt.ylabel("Velocity magnitude")
        plt.xlim(1, 10)
        plt.title(f"Velocity magnitude: α = {alpha}, β = {beta}")
        plt.grid(True)
        plt.legend()
        plt.show()






