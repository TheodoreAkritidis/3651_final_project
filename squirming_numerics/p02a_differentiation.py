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