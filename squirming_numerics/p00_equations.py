import numpy as np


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
