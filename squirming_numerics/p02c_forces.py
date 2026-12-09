import numpy as np

from squirming_numerics.p00_equations import vr, vtheta, pressure
from squirming_numerics.p02b_five_point import forward_5_point_difference


# from part 2b
h_opt = 2.7e-4

# coefficients is the problem 1 solution, in the order build_system solves for: [C1, D1, C2, D2, C3, D3]
# vr, vtheta and pressure take them as (c1, c2, c3, d1, d2, d3), so they are unpacked and reordered here
# did this to match existing code


# sigma_rr = -p + 2 dvr/dr
def sigmarr(r, theta, coefficients, h = h_opt):
    c1, d1, c2, d2, c3, d3 = coefficients
    vr_f = lambda R, T: vr(R, T, c1, c2, c3, d1, d2, d3)

    dvr_dr = forward_5_point_difference(vr_f, r, theta, h, 'r')
    return -pressure(r, theta, c1, c2, c3, d1, d2, d3) + 2 * dvr_dr

# sigma_theta_r = dvtheta/dr - vtheta/r + (1/r) dvr/dtheta
def sigmatr(r, theta, coefficients, h = h_opt):
    c1, d1, c2, d2, c3, d3 = coefficients
    vr_f = lambda R, T: vr(R, T, c1, c2, c3, d1, d2, d3)
    vtheta_f = lambda R, T: vtheta(R, T, c1, c2, c3, d1, d2, d3)

    dvtheta_dr = forward_5_point_difference(vtheta_f, r, theta, h, 'r')
    dvr_dtheta = forward_5_point_difference(vr_f, r, theta, h, 'theta')
    return dvtheta_dr - vtheta_f(r, theta) / r + dvr_dtheta / r

# cap_sigma_z = sigmarr * cos(theta) - sigmatr * sin(theta)
def cap_sigma_z(r, theta, coefficients, h = h_opt):
    return sigmarr(r, theta, coefficients, h) * np.cos(theta) - sigmatr(r, theta, coefficients, h) * np.sin(theta)