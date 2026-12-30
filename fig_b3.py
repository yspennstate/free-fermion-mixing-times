"""Figures for the two chains, from b3_data.npz and closed formulas."""
from math import log

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'lines.linewidth': 1.1, 'legend.frameon': False})
z = np.load('b3_data.npz')
ts = z['ts']


def H(q):
    return -q * np.log(q) - (1 - q) * np.log(1 - q)


def svals(t, g, gamma=1.0):
    d = complex(gamma ** 2 - 4 * g ** 2) ** 0.5
    u = gamma * t if abs(d) < 1e-12 else (gamma * np.sinh(d * t) / d).real
    r = np.sqrt(1 + u * u)
    return np.exp(-gamma * t) * (r + abs(u)), np.exp(-gamma * t) * (r - abs(u))


# Figure 1: random states under gain and loss
fig, ax = plt.subplots(figsize=(4.6, 3.0))
q = (1 - np.exp(-ts)) / 2
tstar = float(np.interp(log(2) / 2, H(q), ts))
for L, c in ((6, '0.72'), (8, '0.45'), (10, '0.0')):
    ax.plot(ts, z['D%d' % L], color=c, label=r'random state, $L=%d$' % L)
    ax.plot(ts, z['P%d' % L], color=c, ls='--', label=r'paired state, $L=%d$' % L)
ax.axvline(tstar, color='tab:red', lw=0.8, ls=':')
ax.text(tstar + 0.012, 0.93, r'$t_\ast$', color='black')
ax.set_xlabel(r'$\gamma t$')
ax.set_ylabel('distance to equilibrium')
ax.set_ylim(0, 1.02)
ax.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig('fig_states.pdf')
plt.close(fig)

# Figure 2: paired-state profile against the limit
xs = z['xs']
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for L, c in ((64, '0.65'), (1024, '0.35'), (65536, '0.0')):
    ax.plot(xs, z['Q%d' % L], color=c, label=r'$L=%d$' % L)
ax.plot(xs, z['lim'], color='tab:red', ls='--', label=r'$\mathrm{erf}(e^{-2x}/\sqrt{8})$')
ax.set_xlabel(r'$x=\gamma t-\frac{1}{4}\log L$')
ax.set_ylabel('paired-state distance')
ax.legend()
fig.tight_layout()
fig.savefig('fig_paired.pdf')
plt.close(fig)

# Figure 3: singular values and entropy for the Ising bond
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.5))
tt = np.linspace(1e-3, 3.0, 3000)
cases = ((1.0, '0.0', r'$g=\gamma$'), (0.5, '0.55', r'$g=\gamma/2$'), (0.25, 'tab:red', r'$g=\gamma/4$'))
for g, c, lab in cases:
    sp = np.array([svals(t, g) for t in tt])
    a1.plot(tt, sp[:, 0], color=c, label=lab)
    a1.plot(tt, sp[:, 1], color=c, ls='--')
    a2.plot(tt, H(np.clip((1 - sp) / 2, 1e-15, 0.5)).sum(axis=1) / log(2), color=c, label=lab)
a1.set_xlabel(r'$\gamma t$')
a1.set_ylabel(r'$s_\pm(t)$')
a1.legend(fontsize=7.5)
a2.set_xlabel(r'$\gamma t$')
a2.set_ylabel(r'$H(t)/\log 2$')
a2.axhline(1, color='0.6', lw=0.7, ls=':')
fig.tight_layout()
fig.savefig('fig_bond.pdf')
plt.close(fig)

for g in (1.0, 0.5, 0.25):
    sp = np.array([svals(t, g) for t in tt])
    ent = H(np.clip((1 - sp) / 2, 1e-15, 0.5)).sum(axis=1)
    print('typical time at g =', g, round(float(tt[np.argmax(ent >= log(2))]), 4))
print('typical time, gain and loss', round(tstar, 4))
