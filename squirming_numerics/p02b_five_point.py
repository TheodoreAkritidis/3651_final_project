import numpy as np


# single variable forward five point formula, using f at x, x+h, x+2h, x+3h and x+5h
# it is forward for the same reason as part a, since r = 1 is the boundary
def forward_5_point(f, x, h):
    numer = -122*f(x) + 225*f(x + h) - 150*f(x + 2*h) + 50*f(x + 3*h) - 3*f(x + 5*h)
    return numer / (60 * h)


# the two variable version holds one variable fixed and applies the single variable formula to the other
def forward_5_point_difference(f, r, theta, h, var = 'r'):
    if var == 'r':
        return forward_5_point(lambda x: f(x, theta), r, h)
    elif var == 'theta':
        return forward_5_point(lambda x: f(r, x), theta, h)
    raise ValueError("var (differentiating variable) must be 'r' or 'theta'.")


# upper bound on the total error from the triangle inequality
# the truncation part bounds each Lagrange remainder by M5, which gives (225 + 4800 + 12150 + 9375) / 7200 = 59/16
# the round off part assumes every stored f value is off by eps * f_max in the worst direction
def error_bound_5_point(h, M5, f_max, eps=np.finfo(float).eps):
    truncation = 59 * h**4 * M5 / 16
    roundoff = 550 * eps * f_max / (60 * h)
    return truncation + roundoff


def find_optimal_h_2b(f, exact_deriv, r0 = 1.0, theta0 = np.pi/4, var = 'r'):
    h_vals = np.logspace(-16, -1, 200)
    approx_vals = np.array([forward_5_point_difference(f, r0, theta0, h, var) for h in h_vals])
    errors = np.abs(approx_vals - exact_deriv)

    best_idx = int(np.argmin(errors))
    return {
        "h_opt": float(h_vals[best_idx]),
        "min_error": float(errors[best_idx]),
        "h_vals": h_vals,
        "errors": errors,
    }
