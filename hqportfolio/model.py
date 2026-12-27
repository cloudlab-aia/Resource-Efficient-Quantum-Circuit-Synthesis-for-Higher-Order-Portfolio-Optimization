"""M2 - model: from market data to the cost polynomial of the decision bits.

A polynomial is a dict {sorted tuple of bits: coefficient}; () is the constant.
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from . import data

TRADING_DAYS = 252.0
GAMMA = 3.0             # relative risk aversion
PENALTY_FACTOR = 50.0   # budget penalty relative to the size of the utility terms


# --------------------------------------------------------------------------- #
# Moments and preferences
# --------------------------------------------------------------------------- #
def moments(returns, horizon=1):
    """Mean and central co-moments of orders 2, 3 and 4 of the return over
    `horizon` days, for independent daily returns that are added up.

    All four are divided by the horizon and multiplied by 252; a common factor
    does not change the best portfolio. For more than one day the fourth moment
    also contains products of covariances."""
    mu = returns.mean(axis=0)
    X = returns - mu
    T = len(X)
    c = np.einsum('ti,tj->ij', X, X) / T
    S = np.einsum('ti,tj,tk->ijk', X, X, X) / T
    K = np.einsum('ti,tj,tk,tl->ijkl', X, X, X, X) / T
    K = K + (horizon - 1) * (np.einsum('ij,kl->ijkl', c, c) + np.einsum('ik,jl->ijkl', c, c)
                             + np.einsum('il,jk->ijkl', c, c))
    return tuple(TRADING_DAYS * m for m in (mu, c, S, K))


def preference_weights(gamma=GAMMA, hm=1.0):
    """Weights of variance, skewness and kurtosis for constant relative risk
    aversion; hm multiplies the two higher-order weights."""
    return gamma, hm * gamma * (gamma + 1), hm * gamma * (gamma + 1) * (gamma + 2)


def sparsify(T, keep):
    """Keep the fraction `keep` of distinct asset-level entries with largest
    magnitude, preserving the symmetry of the tensor."""
    if keep >= 1.0:
        return T
    r, k = T.shape[0], T.ndim
    idx = list(itertools.combinations_with_replacement(range(r), k))
    vals = np.array([abs(T[t]) for t in idx])
    nkeep = max(1, int(round(keep * len(idx))))
    out = np.zeros_like(T)
    for o in np.argsort(-vals)[:nkeep]:
        for perm in set(itertools.permutations(idx[o])):
            out[perm] = T[perm]
    return out


# --------------------------------------------------------------------------- #
# Integer positions as bits
# --------------------------------------------------------------------------- #
def bits_per_asset(prices, budget, rule='ceil', bmax=None):
    """Bits needed to count up to u = floor(budget / price) shares.

    'ceil' covers every affordable number of shares, 'floor' stays below it;
    bmax caps the number of bits per asset."""
    M = []
    for p in prices:
        u = int(np.floor(budget / p))
        rounding = {'ceil': np.ceil, 'floor': np.floor}[rule]
        m = max(int(rounding(np.log2(1 + u))) if u >= 1 else 1, 1)
        M.append(m if bmax is None else min(m, bmax))
    return M


def asset_bits(M):
    """Bits of each asset."""
    ends = list(itertools.accumulate(M))
    return [list(range(end - m, end)) for m, end in zip(M, ends)]


def weight_matrix(prices, budget, M):
    """A with portfolio weights w = A y for the decision bits y."""
    A = np.zeros((len(prices), int(sum(M))))
    a = 0
    for i, m_i in enumerate(M):
        for m in range(m_i):
            A[i, a] = prices[i] * (2 ** m) / budget
            a += 1
    return A


def decode(index, M):
    """Number of shares per asset encoded in a basis index."""
    z, a = [], 0
    for m_i in M:
        z.append(sum(((index >> (a + m)) & 1) << m for m in range(m_i)))
        a += m_i
    return np.array(z)


def encode(z, M):
    """Basis index of a vector of share numbers (inverse of decode)."""
    index, a = 0, 0
    for zi, m_i in zip(z, M):
        for m in range(m_i):
            index |= ((int(zi) >> m) & 1) << (a + m)
        a += m_i
    return index


def all_bits(n):
    """All 2^n bit strings, one per row, in basis-index order."""
    return ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)


# --------------------------------------------------------------------------- #
# Cost polynomial
# --------------------------------------------------------------------------- #
def _combos(n, k):
    if k > n:
        return np.zeros((0, k), dtype=int)
    return np.array(list(itertools.combinations(range(n), k)), dtype=int).reshape(-1, k)


def multilinear(lin, Q, T3=None, T4=None):
    """Coefficients of  lin.y + y'Qy + T3(y,y,y) + T4(y,y,y,y)  using y^2 = y.

    Q, T3 and T4 must be symmetric."""
    n = len(lin)
    coef = {}

    def put(keys, vals):
        for k, v in zip(map(tuple, keys.tolist()), vals):
            if abs(v) > 0.0:
                coef[k] = coef.get(k, 0.0) + float(v)

    d = np.arange(n)
    v1 = lin + Q[d, d]
    if T3 is not None:
        v1 = v1 + T3[d, d, d]
    if T4 is not None:
        v1 = v1 + T4[d, d, d, d]
    put(d[:, None], v1)

    c2 = _combos(n, 2)
    if len(c2):
        a, b = c2.T
        v2 = 2 * Q[a, b]
        if T3 is not None:
            v2 = v2 + 3 * (T3[a, a, b] + T3[a, b, b])
        if T4 is not None:
            v2 = v2 + 4 * (T4[a, a, a, b] + T4[a, b, b, b]) + 6 * T4[a, a, b, b]
        put(c2, v2)

    c3 = _combos(n, 3)
    if len(c3) and (T3 is not None or T4 is not None):
        a, b, c = c3.T
        v3 = np.zeros(len(c3))
        if T3 is not None:
            v3 += 6 * T3[a, b, c]
        if T4 is not None:
            v3 += 12 * (T4[a, a, b, c] + T4[a, b, b, c] + T4[a, b, c, c])
        put(c3, v3)

    c4 = _combos(n, 4)
    if len(c4) and T4 is not None:
        put(c4, 24 * T4[c4[:, 0], c4[:, 1], c4[:, 2], c4[:, 3]])
    return coef


def penalty_weight(mu, c, gamma=GAMMA):
    """Nominal weight of the budget penalty."""
    return PENALTY_FACTOR * (np.max(np.abs(mu)) + gamma * np.max(np.abs(c)))


def cost_polynomial(mu, c, S, K, A, gamma=GAMMA, hm=1.0, lam=None,
                    higher_order=True, keep=1.0):
    """f(y) = -U(Ay) + lam (sum of weights - 1)^2 as a polynomial in the bits."""
    l2, l3, l4 = preference_weights(gamma, hm)
    if lam is None:
        lam = penalty_weight(mu, c, gamma)
    lin = -(A.T @ mu)
    Q = 0.5 * l2 * (A.T @ c @ A)
    T3 = T4 = None
    if higher_order:
        T3 = -(l3 / 6.0) * np.einsum('ijk,ia,jb,kc->abc', sparsify(S, keep), A, A, A,
                                     optimize=True)
        T4 = (l4 / 24.0) * np.einsum('ijkl,ia,jb,kc,ld->abcd', sparsify(K, keep), A, A, A, A,
                                     optimize=True)
    s = A.sum(axis=0)
    poly = multilinear(lin - 2 * lam * s, Q + lam * np.outer(s, s), T3, T4)
    poly[()] = poly.get((), 0.0) + lam
    return poly


def evaluate(poly, n, bits=None):
    """Value of the polynomial for every bit string."""
    bits = all_bits(n) if bits is None else bits
    E = np.zeros(len(bits))
    for S, v in poly.items():
        E += v * np.prod(bits[:, list(S)], axis=1) if S else v
    return E


# --------------------------------------------------------------------------- #
# Additional rules: penalties that vanish on the portfolios that satisfy them
# --------------------------------------------------------------------------- #
def add_square(poly, coeffs, target, lam):
    """poly += lam (sum_v coeffs[v] y_v - target)^2, in place."""
    items = sorted(coeffs.items())
    for v, a in items:
        poly[(v,)] = poly.get((v,), 0.0) + lam * (a * a - 2 * target * a)
    for (u, a), (v, b) in itertools.combinations(items, 2):
        poly[(u, v)] = poly.get((u, v), 0.0) + lam * 2 * a * b
    poly[()] = poly.get((), 0.0) + lam * target * target


def add_exactly(poly, n, M, k, lam):
    """poly += lam (number of assets held - k)^2, in place. No extra bits.

    An asset is held if any of its bits is 1, that is, 1 - prod (1 - y). With two
    bits per asset the square contains products of up to four bits. Returns n."""
    held = [{S: (-1.0) ** (len(S) + 1) for size in range(1, len(own) + 1)
             for S in itertools.combinations(own, size)} for own in asset_bits(M)]
    for h in held:                              # held^2 = held
        for S, v in h.items():
            poly[S] = poly.get(S, 0.0) + lam * (1 - 2 * k) * v
    for g, h in itertools.combinations(held, 2):
        for S, u in g.items():
            for T, v in h.items():
                poly[S + T] = poly.get(S + T, 0.0) + 2 * lam * u * v
    poly[()] = poly.get((), 0.0) + lam * k * k
    return n


def add_at_most(poly, n, M, k, lam):
    """At most k assets held, with products of two bits only: one extra bit per
    asset marks it, k assets are marked, and only marked assets may be held. A
    marked asset can still have no shares. Returns new n."""
    a = 0
    for i, m_i in enumerate(M):
        for _ in range(m_i):
            poly[(a,)] = poly.get((a,), 0.0) + lam
            poly[(a, n + i)] = poly.get((a, n + i), 0.0) - lam
            a += 1
    add_square(poly, {n + i: 1.0 for i in range(len(M))}, float(k), lam)
    return n + len(M)


def add_upper_bound(poly, n, coeffs, bound, lam, resolution):
    """sum_v coeffs[v] y_v <= bound through binary slack bits. Returns new n."""
    nb = int(np.ceil(np.log2(1 + bound / resolution)))
    extended = dict(coeffs)
    for j in range(nb):
        extended[n + j] = (2 ** j) * resolution
    add_square(poly, extended, bound, lam)
    return n + nb


# --------------------------------------------------------------------------- #
# Problem instance
# --------------------------------------------------------------------------- #
@dataclass
class Instance:
    names: list
    prices: np.ndarray
    budget: float
    M: list                 # bits per asset
    n: int                  # decision bits
    A: np.ndarray           # weights w = A y
    mu: np.ndarray
    c: np.ndarray
    S: np.ndarray
    K: np.ndarray
    gamma: float
    hm: float
    poly: dict = field(repr=False)

    @property
    def lam(self):
        return penalty_weight(self.mu, self.c, self.gamma)


def make_instance(names, rule='ceil', bmax=3, gamma=GAMMA, hm=1.0, keep=1.0,
                  higher_order=True, window=None, lam=None, horizon=1):
    """Instance for the named assets; the budget is the sum of their prices."""
    prices, returns = data.select(names, window)
    mu, c, S, K = moments(returns, horizon)
    budget = float(prices.sum())
    M = bits_per_asset(prices, budget, rule=rule, bmax=bmax)
    A = weight_matrix(prices, budget, M)
    poly = cost_polynomial(mu, c, S, K, A, gamma=gamma, hm=hm, lam=lam,
                           higher_order=higher_order, keep=keep)
    return Instance(list(names), prices, budget, M, A.shape[1], A, mu, c, S, K,
                    gamma, hm, poly)
