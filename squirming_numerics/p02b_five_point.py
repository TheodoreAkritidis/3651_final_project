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

# upper bound on the total error, which is the truncation bound plus the round off bound
# the truncation bound is (26550/7200)*h^4*M5, where 26550 adds up |a_k|*k^5 over the four shifted samples and 7200 is 60*5!
# the round off bound is (550/60)*eps*f_max/h, where 550 is the sum of the absolute coefficients
# M5 bounds |f'''''| on [x, x+5h] and f_max bounds |f| there
def error_bound_5_point(h, M5, f_max, eps = np.finfo(float).eps):
    return 26550 * h**4 * M5 / 7200 + 550 * eps * f_max / (60 * h)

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
