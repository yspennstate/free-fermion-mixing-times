"""Exact distance of the paired state in the Ising-bond chain at large L.

L/2 pairs carry bias s_plus^2 and L/2 pairs bias s_minus^2, so the output
spectrum is a product law and its distance to uniform is a double binomial sum.
Compared with erf(sqrt(L (s_plus^4 + s_minus^4) / 2) / sqrt(8)), and with the
value obtained if sin(2 t omega) / (2 omega) replaces sin(t omega) / omega.
"""
from math import erf, exp, lgamma, log, pi, sqrt

import numpy as np


def binom_log(n):
    k = np.arange(n + 1)
    return k, np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in k]) - n * log(2)


def exact(L, b1, b2):
    n = L // 2
    k, lu = binom_log(n)
    out = []
    for b in (b1, b2):
        lr = k * np.log1p(b) + (n - k) * np.log1p(-b)
        out.append((lu, lr))
    keep = lu > -60
    (lu1, lr1), (lu2, lr2) = out
    base = np.add.outer(lu1[keep], lu2[keep])
    ratio = np.add.outer(lr1[keep], lr2[keep])
    return 0.5 * float(np.sum(np.abs(np.exp(base + ratio) - np.exp(base))))


gamma, g = 1.0, 1.0
omega = sqrt(4 * g * g - gamma * gamma)
for k in (1, 2):
    for phase in (0.5, 0.0, 0.25):
        t = (k + phase) * pi / omega
        L = 2 * int(round(exp(4 * gamma * t) / 2))
        if L > 400000:
            continue
        u = gamma * np.sin(omega * t) / omega
        sp = exp(-gamma * t) * (sqrt(1 + u * u) + abs(u))
        sm = exp(-gamma * t) * (sqrt(1 + u * u) - abs(u))
        x = gamma * t - log(L) / 4
        v = gamma * np.sin(2 * omega * t) / (2 * omega)
        own = erf(exp(-2 * x) * sqrt(1 + 8 * u ** 2 + 8 * u ** 4) / sqrt(8))
        other = erf(exp(-2 * x) * sqrt(1 + 8 * v ** 2 + 8 * v ** 4) / sqrt(8))
        print('L', L, 'omega t / pi', round(k + phase, 3), 'exact', round(exact(L, sp * sp, sm * sm), 5),
              'formula', round(own, 5), 'with 2t', round(other, 5))
print('ALLDONE')
