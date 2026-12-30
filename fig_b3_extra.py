"""Finite-size bounds for random states, and the worst-state bracket."""
from math import erf, exp, lgamma, log, sqrt

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'lines.linewidth': 1.1, 'legend.frameon': False})


def h(q):
    return -q * log(q) - (1 - q) * log(1 - q)


# typical time for balanced gain and loss: 2 h(q) = log 2, q = (1 - exp(-t))/2
lo, hi = 1e-6, 3.0
for _ in range(80):
    mid = (lo + hi) / 2
    if 2 * h((1 - exp(-mid)) / 2) < log(2):
        lo = mid
    else:
        hi = mid
tstar = lo
q = (1 - exp(-tstar)) / 2
V = 2 * q * (1 - q) * log((1 - q) / q) ** 2
Hp = exp(-tstar) * log((1 - q) / q)
w = sqrt(V) / Hp
print('t* =', tstar, 'w =', w)


def bounds(L, t):
    n = 2 * L
    q = (1 - exp(-t)) / 2
    k = np.arange(n + 1)
    lc = np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in k])
    info = -(k * log(q) + (n - k) * log(1 - q))
    prob = np.exp(lc - info)
    order = np.argsort(info)
    info, cum = info[order], np.concatenate([[0.0], np.cumsum(prob[order])])
    bs = np.linspace(0, 40, 4001)
    low = cum[np.searchsorted(info, L * log(2) - bs, side='right')] - np.exp(-bs)
    up = cum[np.searchsorted(info, L * log(2) + bs, side='left')] + np.exp(-bs / 2) / 2
    return max(0.0, float(low.max())), min(1.0, float(up.min()))


zs = np.linspace(-3, 3, 121)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for L, c in ((100, '0.72'), (1000, '0.45'), (20000, '0.0')):
    vals = np.array([bounds(L, max(1e-4, tstar + w * z / sqrt(L))) for z in zs])
    ax.plot(zs, vals[:, 1], color=c, label=r'$L=%d$' % L)
    ax.plot(zs, vals[:, 0], color=c, ls='--')
    for z in (-1.0, 0.0, 1.0):
        print(L, z, bounds(L, tstar + w * z / sqrt(L)))
ax.plot(zs, [0.5 * (1 - erf(z / sqrt(2))) for z in zs], color='tab:red', ls=':', label=r'$\Phi(-z)$')
ax.set_xlabel(r'$z=(t-t_\ast)\sqrt{L}/w$')
ax.set_ylabel('bounds on the mean distance')
ax.set_ylim(0, 1.02)
ax.legend()
fig.tight_layout()
fig.savefig('fig_bounds.pdf')
plt.close(fig)


def bracket(lam2):
    lower = erf(sqrt(lam2 / 8))
    parity = min(1.0, 0.5 * sqrt(np.expm1(lam2)))
    anyst = min(1.0, 0.5 * sqrt(np.expm1(lam2) + sqrt(np.expm1(2 * lam2))))
    return lower, parity, anyst


xs = np.linspace(-0.5, 1.5, 400)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.6), sharey=True)
vals = np.array([bracket(exp(-4 * x)) for x in xs])
a1.fill_between(xs, vals[:, 0], vals[:, 1], color='0.88', lw=0)
a1.plot(xs, vals[:, 0], color='0.0', label='paired state')
a1.plot(xs, vals[:, 1], color='tab:red', label='bound, fixed parity')
a1.plot(xs, vals[:, 2], color='tab:red', ls='--', label='bound, any state')
a1.set_xlabel(r'$x=\gamma t-\frac{1}{4}\log L$')
a1.set_ylabel('largest distance, limit')
a1.set_title('gain and loss', fontsize=9)
a1.legend(fontsize=7)

gamma, g, L = 1.0, 1.0, 10 ** 12
om = sqrt(4 * g * g - 1)
low, up = [], []
for x in xs:
    t = x + log(L) / 4
    u = np.sin(om * t) / om
    lo_, pa_, _ = bracket(exp(-4 * x) * (1 + 8 * u * u + 8 * u ** 4))
    low.append(lo_)
    up.append(pa_)
a2.fill_between(xs, low, up, color='0.88', lw=0)
a2.plot(xs, low, color='0.0')
a2.plot(xs, up, color='tab:red')
a2.set_xlabel(r'$x=\gamma t-\frac{1}{4}\log L$')
a2.set_title(r'Ising bonds, $g=\gamma$, $L=10^{12}$', fontsize=9)
fig.tight_layout()
fig.savefig('fig_bracket.pdf')
plt.close(fig)
print('ALLDONE')
