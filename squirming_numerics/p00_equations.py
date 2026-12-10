import numpy as np


def vr(r, theta, c1, d1, c2, d2, c3, d3):
    term1 = (c1 / r + d1 / (r**3)) * np.cos(theta)
    term2 = 0.25 * (c2 / (r**2) + d2 / (r**4)) * (1.0 + 3.0 * np.cos(2.0 * theta))
    term3 = 0.25 * (c3 / (r**3) + d3 / (r**5)) * np.cos(theta) * (-1.0 + 5.0 * np.cos(2.0 * theta))
    return term1 + term2 + term3

def vtheta(r, theta, c1, c2, c3, d1, d2, d3):
    term1 = (-0.5 * c1 / r + 0.5 * d1 / (r**3)) * np.sin(theta)
    term2 = 0.5 * (d2 / (r**4)) * np.sin(2.0 * theta)
    term3 = (1.0 / 16.0) * (c3 / (r**3) + 3.0 * d3 / (r**5)) * np.sin(theta) * (3.0 + 5.0 * np.cos(2.0 * theta))
    return term1 + term2 + term3

def pressure(r, theta, c1, c2, c3, d1, d2, d3):
    term1 = (c1 / (r**2)) * np.cos(theta)
    term2 = (c2 / (2.0 * r**3)) * (1.0 + 3.0 * np.cos(2.0 * theta))
    term3 = (5.0 * c3 / (16.0 * r**4)) * (3.0 * np.cos(theta) + 5.0 * np.cos(3.0 * theta))
    return term1 + term2 + term3

def analytical_dvr_dr(r, theta, c1, d1, c2, d2, c3, d3):
    term1 = (-c1/(r ** 2) - 3 * d1/(r ** 4)) * np.cos(theta)
    term2 = -0.5 * (c2/(r ** 3) + 2 * d2/(r ** 5)) * (1 + 3 * np.cos(2 * theta))
    term3 = -0.25 * (3 * c3/(r ** 4) + 5 * d3/(r ** 6)) * np.cos(theta) * (-1 + 5 * np.cos(2 * theta))
    return term1 + term2 + term3

def vtheta(r, theta, c1, d1, c2, d2, c3, d3):
    term1 = (-0.5*c1 /r + 0.5* d1 / r**3) * np.sin(theta)
    term2 = 0.5* d2 / r**4 * np.sin(2 * theta)
    term3 = (1/16) * (c3/r**3 + 3*d3 / r**5) \
            * np.sin(theta) * (3 + 5 * np.cos(2 * theta))
    return term1 + term2 + term3

def analytical_dvtheta_dr(r, theta, c1, d1, c2, d2, c3, d3):
    term1 = ( 0.5 * c1 / r**2 - 1.5 * d1 / r**4) * np.sin(theta)
    term2 = -2 * d2 / r**5 * np.sin(2 * theta)
    term3 = ((1 / 16) * (-3 * c3 / r**4- 15 * d3 / r**6) *
             np.sin(theta) * (3 + 5 * np.cos(2 * theta)))
    return term1 + term2 + term3

def analytical_dvr_dtheta(r, theta, c1, d1, c2, d2, c3, d3):

    term1 = -(c1 / r + d1 / r**3) * np.sin(theta)
    term2 = -1.5 * (c2 / r**2 + d2 / r**4) * np.sin(2 * theta)
    term3 = 0.25 * (c3 / r**3 + d3 / r**5) * (
        -np.sin(theta) * (-1 + 5 * np.cos(2 * theta))
        - 10 * np.cos(theta) * np.sin(2 * theta))
    return term1 + term2 + term3

def pressure(r, theta, c1, c2, c3, d1, d2, d3):
    term1 = (c1 / (r**2)) * np.cos(theta)
    term2 = (c2 / (2.0 * r**3)) * (1.0 + 3.0 * np.cos(2.0 * theta))
    term3 = (5.0 * c3 / (16.0 * r**4)) * (3.0 * np.cos(theta) + 5.0 * np.cos(3.0 * theta))
    return term1 + term2 + term3

def analytical_sigmarr(r, theta, c1, d1, c2, d2, c3, d3):

    p = pressure(r, theta, c1, d1, c2, d2, c3, d3)
    dvr_dr = analytical_dvr_dr(
        r, theta, c1, d1, c2, d2, c3, d3 )
    return -p + 2 * dvr_dr

def analytical_sigmatr(r, theta, c1, d1, c2, d2, c3, d3):

    vtheta_velocity = vtheta(r, theta, c1, d1, c2, d2, c3, d3)
    dvtheta_dr = analytical_dvtheta_dr(r, theta, c1, d1, c2, d2, c3, d3)
    dvr_dtheta = analytical_dvr_dtheta(r, theta, c1, d1, c2, d2, c3, d3)

    return dvtheta_dr - vtheta_velocity / r + dvr_dtheta / r
#Calculates the magnitude of the velocity function
#used in part 5
def velocity_magnitude(r, theta, c1, d1, c2, d2, c3, d3):

    vr_velocity = vr(r, theta, c1, d1, c2, d2, c3, d3)
    vtheta_velocity = vtheta(r, theta, c1, d1, c2, d2, c3, d3)

    return np.sqrt(vr_velocity ** 2 + vtheta_velocity ** 2)

#threshold equation given ||v|| - v_target = 0, used to solve for r
#used in part5
def threshold_equation(r, theta, c1, d1, c2, d2, c3, d3, v_target):

    magnitude = velocity_magnitude(r, theta, c1, d1, c2, d2, c3, d3)

    return magnitude - v_target