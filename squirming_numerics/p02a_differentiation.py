import numpy as np

# forward differentiation is chosen here because r = 1 is the boundary, so smaller values than 1 dont make sense contextually
def forward_3_point_difference(f, r, theta, h, var = 'r'):
    if var == 'r':
        numer = -3*f(r, theta) + 4*f(r+h, theta) - f(r+2*h, theta)
    elif var == 'theta':
        numer = -3*f(r, theta) + 4*f(r, theta + h) - f(r, theta + 2*h)
    else:
        raise ValueError("var (differentiating variable) must be 'r' or 'theta'.")
    return numer / (2 * h)

def vr(r, theta, c1, c2, c3, d1, d2, d3):
    term1 = (c1 / r + d1 / (r**3)) * np.cos(theta)
    term2 = 0.25 * (c2 / (r**2) + d2 / (r**4)) * (1.0 + 3.0 * np.cos(2.0 * theta))
    term3 = 0.25 * (c3 / (r**3) + d3 / (r**5)) * np.cos(theta) * (-1.0 + 5.0 * np.cos(2.0 * theta))
    return term1 + term2 + term3


def analytical_dvr_dr(r, theta, c1, c2, c3, d1, d2, d3):
    term1 = (-c1/(r ** 2) - 3 * d1/(r ** 4)) * np.cos(theta)
    term2 = -0.5 * (c2/(r ** 3) + 2 * d2/(r ** 5)) * (1 + 3 * np.cos(2 * theta))
    term3 = -0.25 * (3 * c3/(r ** 4) + 5 * d3/(r ** 6)) * np.cos(theta) * (-1 + 5 * np.cos(2 * theta))
    return term1 + term2 + term3


def find_optimal_h_2a(f, exact_deriv, r0 = 1.0, theta0 = np.pi/4, var = 'r'):
    h_vals = np.logspace(-16, -1, 200)
    approx_vals = np.array([forward_3_point_difference(f, r0, theta0, h, var) for h in h_vals])
    errors = np.abs(approx_vals - exact_deriv)

    best_idx = int(np.argmin(errors))
    return {
        "h_opt": float(h_vals[best_idx]),
        "min_error": float(errors[best_idx]),
        "h_vals": h_vals,
        "errors": errors,
    }