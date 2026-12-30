"""Exact finite-size checks and figure data for the two dissipative fermion chains.

1. Lindbladian versus the exterior-power formula (L = 2, 3).
2. Random pure states under balanced gain and loss (L = 6, 8, 10), exact output
   spectrum, compared with the finite-size bounds.
3. The doubled-copy purity bound and the paired-state lower bound on random
   parameters.
4. Paired-state distance at large L against erf(exp(-2x)/sqrt(8)).

Writes b3_data.npz and prints every number it checks.
"""
import itertools
from math import erf, exp, lgamma, log, sqrt

import numpy as np

rng = np.random.default_rng(1230)


def majoranas(L):
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]], complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    I = np.eye(2, dtype=complex)
    ws = []
    for j in range(L):
        for P in (X, Y):
            m = np.eye(1, dtype=complex)
            for k in range(L):
                m = np.kron(m, Z if k < j else (P if k == j else I))
            ws.append(m)
    return ws


def expm_eig(A, t):
    """Matrix exponential by Taylor series with scaling and squaring."""
    M = A * t
    n = np.linalg.norm(M, 1)
    k = max(0, int(np.ceil(np.log2(n / 0.25))) if n > 0.25 else 0)
    M = M / 2 ** k
    E = np.eye(len(M), dtype=M.dtype)
    T = np.eye(len(M), dtype=M.dtype)
    for r in range(1, 20):
        T = np.einsum('ij,jk->ik', T, M) / r
        E = E + T
    for _ in range(k):
        E = np.einsum('ij,jk->ik', E, E)
    return E


def lindblad_check(L, model, g, gamma, t):
    d = 2 ** L
    w = majoranas(L)
    par = np.eye(1, dtype=complex)
    for _ in range(L):
        par = np.kron(par, np.diag([1.0, -1.0]))
    a = [1j * par @ x for x in w]
    n = 2 * L
    A = np.zeros((n, n))
    if model == 'top':
        H = sum(-1j * g * w[2 * j + 1] @ w[(2 * j + 2) % n] for j in range(L))
        jumps = [sqrt(gamma) * w[2 * j] for j in range(L)]
        for j in range(L):
            e, o = 2 * j + 1, (2 * j + 2) % n
            A[o, e] += 2 * g
            A[e, o] -= 2 * g
            A[2 * j, 2 * j] -= 2 * gamma
    else:
        K = rng.normal(size=(n, n))
        K = K - K.T
        H = sum(0.25j * K[i, j] * w[i] @ w[j] for i in range(n) for j in range(n))
        cs = [(w[2 * j] - 1j * w[2 * j + 1]) / 2 for j in range(L)]
        jumps = [sqrt(gamma) * c for c in cs] + [sqrt(gamma) * c.conj().T for c in cs]
        # derivative of a_l under i-commutator, read off numerically
        for l in range(n):
            img = -1j * (H @ a[l] - a[l] @ H)
            for i in range(n):
                A[i, l] += (np.trace(a[i] @ img) / d).real
            A[l, l] -= gamma
    Id = np.eye(d)
    Lsup = -1j * (np.kron(H, Id) - np.kron(Id, H.T))
    for J in jumps:
        JJ = J.conj().T @ J
        Lsup = Lsup + np.kron(J, J.conj()) - 0.5 * np.kron(JJ, Id) - 0.5 * np.kron(Id, JJ.T)
    E = expm_eig(Lsup, t)
    B = expm_eig(A, t)
    subsets = [S for k in range(n + 1) for S in itertools.combinations(range(n), k)]

    def string(S):
        m = np.eye(d, dtype=complex)
        for i in S:
            m = m @ a[i]
        return m

    strings = {S: string(S) for S in subsets}
    worst = 0.0
    for S in subsets:
        out = np.einsum('ij,j->i', E, strings[S].reshape(-1)).reshape(d, d)
        pred = np.zeros((d, d), complex)
        for T in subsets:
            if len(T) == len(S):
                c = np.linalg.det(B[np.ix_(T, S)]) if S else 1.0
                pred = pred + c * strings[T]
        worst = max(worst, np.abs(out - pred).max())
    return worst


def pauli_tables(L):
    """For each Majorana w_i: flip mask and phase, w|b> = ph[b] |b ^ mask>."""
    out = []
    for m in majoranas(L):
        col = np.arange(2 ** L)
        row = np.argmax(np.abs(m), axis=0)
        mask = int(row[0])
        ph = m[row, col]
        out.append((mask, ph))
    return out


def channel(rho, tables, q):
    d = rho.shape[0]
    idx = np.arange(d)
    for (mask, ph), qi in zip(tables, q):
        p = idx ^ mask
        ph2 = ph[p]
        flipped = rho[np.ix_(p, p)] * ph2[:, None] * ph2.conj()[None, :]
        rho = (1 - qi) * rho + qi * flipped
    return rho


def dist(rho):
    d = rho.shape[0]
    ev = np.linalg.eigvalsh(rho)
    return 0.5 * float(np.abs(ev - 1.0 / d).sum())


def info_law(L, q):
    """Law of -log p_X for 2L Majoranas all flipped with probability q."""
    n = 2 * L
    k = np.arange(n + 1)
    lp = np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in k])
    info = -(k * log(q) + (n - k) * log(1 - q))
    prob = np.exp(lp - info)
    return info, prob


def paired_tv(L, b):
    k = np.arange(L + 1)
    lc = np.array([lgamma(L + 1) - lgamma(i + 1) - lgamma(L - i + 1) for i in k])
    lu = lc - L * log(2)
    lr = k * np.log1p(b) + (L - k) * np.log1p(-b)
    return 0.5 * float(np.sum(np.abs(np.exp(lr + lu) - np.exp(lu))))


data = {}
print('Lindbladian against exterior powers, largest entry of the difference')
for L in (2, 3):
    for model, g, gamma, t in (('gl', 0.0, 1.0, 0.7), ('top', 1.0, 1.0, 0.6),
                               ('top', 0.25, 1.0, 1.1), ('top', 0.5, 1.0, 0.9)):
        print(L, model, g, gamma, t, lindblad_check(L, model, g, gamma, t))

print('random pure states, gain and loss, gamma = 1')
ts = np.linspace(0.02, 1.2, 40)
data['ts'] = ts
for L in (6, 8, 10):
    d = 2 ** L
    tables = pauli_tables(L)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    rho0 = np.outer(v, v.conj())
    Ds, Dp, viol = [], [], 0.0
    for t in ts:
        q = (1 - exp(-t)) / 2
        D = dist(channel(rho0, tables, [q] * (2 * L)))
        Ds.append(D)
        Dp.append(paired_tv(L, exp(-2 * t)))
        info, prob = info_law(L, q)
        for b in (0.5, 1.0, 2.0, 3.0, log(L)):
            lo = prob[info <= L * log(2) - b].sum() - exp(-b)
            hi = prob[info < L * log(2) + b].sum() + exp(-b / 2) / 2
            viol = max(viol, lo - D)
            # the upper bound holds for the mean, so a single draw is only reported
    data['D%d' % L] = np.array(Ds)
    data['P%d' % L] = np.array(Dp)
    print(L, 'largest violation of the lower bound', viol)
    print(L, 'distance at t = 0.1, 0.25, 0.5, 1.0',
          [round(float(np.interp(x, ts, Ds)), 4) for x in (0.1, 0.25, 0.5, 1.0)])

print('mean over 40 states against the upper bound, L = 8')
L, d = 8, 256
tables = pauli_tables(L)
for t in (0.1, 0.25, 0.5, 0.9):
    q = (1 - exp(-t)) / 2
    vals = []
    for _ in range(40):
        v = rng.normal(size=d) + 1j * rng.normal(size=d)
        v /= np.linalg.norm(v)
        vals.append(dist(channel(np.outer(v, v.conj()), tables, [q] * (2 * L))))
    info, prob = info_law(L, q)
    hi = min(prob[info < L * log(2) + b].sum() + exp(-b / 2) / 2 for b in np.linspace(0, 12, 481))
    lo = max(prob[info <= L * log(2) - b].sum() - exp(-b) for b in np.linspace(0, 12, 481))
    print(t, 'lower', round(float(lo), 4), 'mean', round(float(np.mean(vals)), 4), 'upper', round(float(hi), 4))

print('purity bound and paired lower bound, unequal rates, L = 4')
L = 4
tables = pauli_tables(L)
worst_up, worst_lo = -1.0, -1.0
for trial in range(400):
    s = np.sort(rng.random(2 * L) ** rng.choice([0.2, 1.0, 3.0]))[::-1]
    q = (1 - s) / 2
    W = float(np.sum(s ** 4))
    R = float(np.prod(1 + s ** 4))
    up = 0.5 * sqrt(sqrt(R) - 1 + sqrt(R - 1))
    kind = trial % 3
    if kind == 0:
        v = rng.normal(size=16) + 1j * rng.normal(size=16)
    elif kind == 1:
        v = np.zeros(16, complex)
        v[rng.integers(16)] = 1
    else:
        v = np.zeros(16, complex)
        v[rng.choice(16, 2, replace=False)] = rng.normal(size=2) + 1j * rng.normal(size=2)
    v /= np.linalg.norm(v)
    # tables[i] acts on Majorana i; rates are attached in sorted order
    D = dist(channel(np.outer(v, v.conj()), tables, q))
    worst_up = max(worst_up, D - up)
    e0 = np.zeros(16, complex)
    e0[0] = 1
    Dpair = dist(channel(np.outer(e0, e0.conj()), tables, q))
    worst_lo = max(worst_lo, (1 - exp(-(W - s[0] ** 4) / 16)) - Dpair)
print('largest D - upper bound', worst_up, ' largest lower bound - D(paired)', worst_lo)

print('paired state at log(L)/4 + x against erf(exp(-2x)/sqrt(8))')
xs = np.linspace(-0.6, 1.0, 81)
data['xs'] = xs
data['lim'] = np.array([erf(exp(-2 * x) / sqrt(8)) for x in xs])
for L in (64, 1024, 65536):
    vals = []
    for x in xs:
        b = exp(-2 * (log(L) / 4 + x))
        vals.append(paired_tv(L, min(b, 1 - 1e-12)))
    data['Q%d' % L] = np.array(vals)
    print(L, 'largest gap to the limit', float(np.max(np.abs(data['Q%d' % L] - data['lim']))))

np.savez('b3_data.npz', **data)
print('ALLDONE')
