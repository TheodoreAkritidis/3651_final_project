import numpy as np

def clamped_spline(x, a, FPO, FPN):
   n = len(x) - 1


   h = [0] * n
   alpha = [0] * (n + 1)


   for i in range(n):
       h[i] = x[i + 1] - x[i]


   alpha[0] = 3 * (a[1] - a[0]) / h[0] - 3 * FPO
   alpha[n] = 3 * FPN - 3 * (a[n] - a[n - 1]) / h[n - 1]


   for i in range(1, n):
       alpha[i] = (3 / h[i]) * (a[i + 1] - a[i]) \
                  - (3 / h[i - 1]) * (a[i] - a[i - 1])


   l = [0] * (n + 1)
   mu = [0] * (n + 1)
   z = [0] * (n + 1)


   l[0] = 2 * h[0]
   mu[0] = 0.5
   z[0] = alpha[0] / l[0]


   for i in range(1, n):
       l[i] = 2 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
       mu[i] = h[i] / l[i]
       z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]


   l[n] = h[n - 1] * (2 - mu[n - 1])
   z[n] = (alpha[n] - h[n - 1] * z[n - 1]) / l[n]


   c = [0] * (n + 1)
   b = [0] * n
   d = [0] * n
   c[n] = z[n]


   for j in range(n - 1, -1, -1):
       c[j] = z[j] - mu[j] * c[j + 1]
       b[j] = ((a[j + 1] - a[j]) / h[j]
               - h[j] * (c[j + 1] + 2 * c[j]) / 3)
       d[j] = (c[j + 1] - c[j]) / (3 * h[j])


   return a, b, c, d


def evaluate_spline(r_values, r_sample, a, b, c, d):
    spline_values =[]

    for r in r_values:

        i = np.searchsorted(r_sample, r, side = "right") - 1

        i = min(i, len(r_sample) - 2)

        difference = r - r_sample[i]

        value = (a[i] + b[i]*difference + c[i]*difference**2 + d[i]*difference**3)

        spline_values.append(value)

    return np.array(spline_values)