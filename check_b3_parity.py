"""Second-moment bounds for general and fixed-parity pure states, L = 2..5.

d Tr(sigma^2) - 1 <= sqrt(R) - 1 (fixed parity) and <= sqrt(R) - 1 + sqrt(R - 1)
(any state), R = prod(1 + s_i^4). Also a gradient ascent over fixed-parity states
to see how close the maximum comes to the paired state.
"""
from math import sqrt

import numpy as np

exec(open('check_b3.py').read().split('data = {}')[0])

rng = np.random.default_rng(31)


def chi2(v, tables, q):
    s = channel(np.outer(v, v.conj()), tables, q)
    return len(v) * float(np.vdot(s, s).real) - 1, s


for L in (2, 3, 4, 5):
    d = 2 ** L
    tables = pauli_tables(L)
    even = np.array([bin(i).count('1') % 2 == 0 for i in range(d)])
    worst_any, worst_par, ratio = -1.0, -1.0, 0.0
    for trial in range(60):
        s = np.sort(rng.random(2 * L) ** rng.choice([0.2, 1.0, 3.0]))[::-1]
        q = (1 - s) / 2
        R = float(np.prod(1 + s ** 4))
        b = s[0::2] * s[1::2]
        paired = float(np.prod(1 + b ** 2)) - 1
        for parity in (True, False):
            v = rng.normal(size=d) + 1j * rng.normal(size=d)
            if parity:
                v = v * even
            v /= np.linalg.norm(v)
            # power-type ascent: move v to the top eigenvector of the adjoint image
            best = 0.0
            for _ in range(60):
                val, sig = chi2(v, tables, q)
                best = max(best, val)
                G = channel(sig, tables, q)
                if parity:
                    G = G[np.ix_(even, even)]
                    ev, U = np.linalg.eigh(G)
                    v = np.zeros(d, complex)
                    v[even] = U[:, -1]
                else:
                    ev, U = np.linalg.eigh(G)
                    v = U[:, -1]
            val, _ = chi2(v, tables, q)
            best = max(best, val)
            if parity:
                worst_par = max(worst_par, best - (sqrt(R) - 1))
                ratio = max(ratio, best / paired if paired > 1e-9 else 0.0)
            else:
                worst_any = max(worst_any, best - (sqrt(R) - 1 + sqrt(R - 1)))
    print('L', L, 'max of value minus bound: parity', worst_par, 'any', worst_any,
          '| largest ascent value over paired value', round(ratio, 4))
print('ALLDONE')
