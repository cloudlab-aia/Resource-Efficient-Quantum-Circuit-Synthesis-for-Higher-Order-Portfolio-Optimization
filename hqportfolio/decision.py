"""M4 - decision: feasible portfolios, utility, improvement, baselines, measures."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student

from . import model

MIN_INVESTED = 0.8      # a feasible portfolio invests at least 80 % of the budget
EPS = 1e-9


# --------------------------------------------------------------------------- #
# Utility and feasibility
# --------------------------------------------------------------------------- #
def utility(W, inst, S=None, K=None, hm=None, higher_order=True):
    """Fourth-order utility of each row of portfolio weights W."""
    hm = inst.hm if hm is None else hm
    l2, l3, l4 = model.preference_weights(inst.gamma, hm)
    U = W @ inst.mu - l2 / 2 * np.einsum('ni,ij,nj->n', W, inst.c, W)
    if higher_order:
        S = inst.S if S is None else S
        K = inst.K if K is None else K
        r = W.shape[1]
        W2 = (W[:, :, None] * W[:, None, :]).reshape(len(W), r * r)
        U = U + l3 / 6 * np.einsum('ni,ni->n', W2 @ S.reshape(r * r, r), W)
        U = U - l4 / 24 * np.einsum('ni,ni->n', W2 @ K.reshape(r * r, r * r), W2)
    return U


def is_feasible(capital, budget):
    return (capital <= budget + EPS) & (capital >= MIN_INVESTED * budget)


@dataclass
class Table:
    """Every representable portfolio, used as the exact reference."""
    bits: np.ndarray
    W: np.ndarray
    capital: np.ndarray
    feasible: np.ndarray
    utility: np.ndarray
    ratio: np.ndarray       # utility ratio of the paper, 0 if infeasible
    best: int               # basis index of the best feasible portfolio


def approximation_ratio(U, feasible):
    """Utility ratio of the paper: 1 for the best feasible portfolio, 0 for the worst."""
    lo, hi = U[feasible].min(), U[feasible].max()
    return np.where(feasible, (U - lo) / (hi - lo), 0.0)


def best_feasible(U, feasible):
    return int(np.argmax(np.where(feasible, U, -np.inf)))


def enumerate_portfolios(inst):
    bits = model.all_bits(inst.n)
    W = bits @ inst.A.T
    capital = W.sum(axis=1) * inst.budget
    feasible = is_feasible(capital, inst.budget)
    U = utility(W, inst)
    return Table(bits, W, capital, feasible, U, approximation_ratio(U, feasible),
                 best_feasible(U, feasible))


# --------------------------------------------------------------------------- #
# Choice and improvement of the measured strings
# --------------------------------------------------------------------------- #
def decide(inst, samples):
    """Discard measured strings outside the feasible set, keep the one of
    highest utility and improve it with single-bit changes that stay feasible.

    Returns (shares per asset, shares before the improvement) or (None, None)
    when no measured string is feasible."""
    def evaluate(indices):
        Z = np.array([model.decode(int(i), inst.M) for i in indices])
        W = Z * inst.prices / inst.budget
        U = np.where(is_feasible(Z @ inst.prices, inst.budget), utility(W, inst), -np.inf)
        k = int(np.argmax(U))
        return int(indices[k]), U[k]

    x, u = evaluate(np.unique(samples))
    if np.isneginf(u):
        return None, None
    first = x
    while True:
        y, v = evaluate(x ^ (1 << np.arange(inst.n)))
        if v <= u:
            return model.decode(x, inst.M), model.decode(first, inst.M)
        x, u = y, v


def ascent(U, feasible, n, x):
    """Same improvement step on tabulated utilities."""
    while True:
        y = x ^ (1 << np.arange(n))
        y = y[feasible[y]]
        if len(y) == 0 or U[y].max() <= U[x]:
            return int(x)
        x = int(y[np.argmax(U[y])])


# --------------------------------------------------------------------------- #
# Classical baselines
# --------------------------------------------------------------------------- #
TEMPERATURES = (0.03, 0.01)     # start and end; see tune_annealing in experiments/quality.py


def anneal(cost, n, evaluations, seed, temperatures=TEMPERATURES):
    """Simulated annealing on the cost with single-bit flips and geometric
    cooling. The temperatures are relative to the range of the cost.
    Returns every string evaluated, in order, whether accepted or not."""
    rng = np.random.default_rng(seed)
    start, end = temperatures
    span = cost.max() - cost.min()
    x = int(rng.integers(1 << n))
    e = cost[x]
    evaluated = [x]
    for t in range(evaluations - 1):
        temperature = span * start * (end / start) ** (t / max(evaluations - 2, 1))
        y = x ^ (1 << int(rng.integers(n)))
        evaluated.append(y)
        d = cost[y] - e
        if d <= 0 or rng.random() < np.exp(-d / temperature):
            x, e = y, cost[y]
    return np.array(evaluated)


def _to_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    return np.maximum(v - (css[rho] - 1) / (rho + 1.0), 0)


def greedy(inst):
    """Continuous mean-variance portfolio, rounded down to whole shares; the
    remaining cash buys the best affordable share until none is affordable."""
    r, p, C = len(inst.prices), inst.prices, inst.budget
    w = np.full(r, 1.0 / r)
    step = 1.0 / (inst.gamma * np.linalg.eigvalsh(inst.c)[-1])
    for _ in range(5000):                       # projected gradient, converged
        w = _to_simplex(w + step * (inst.mu - inst.gamma * inst.c @ w))
    zmax = np.array([(1 << m) - 1 for m in inst.M])
    z = np.minimum(np.floor(w * C / p + EPS).astype(int), zmax)
    while True:
        cash = C - p @ z
        options = [i for i in range(r) if p[i] <= cash and z[i] < zmax[i]]
        if not options:
            return z
        gain = inst.mu - inst.gamma * (inst.c @ (p * z / C))
        z[max(options, key=lambda i: gain[i])] += 1


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #
def expected_best_of(probs, values, shots):
    """Expected maximum of `values` over `shots` independent samples (exact)."""
    order = np.argsort(-values)
    v, q = values[order], probs[order]
    tail = np.clip(1.0 - np.concatenate([[0.0], np.cumsum(q)[:-1]]), 0, 1)
    following = np.clip(tail - q, 0, 1)
    return float((tail ** shots - following ** shots) @ v)


def mean_ci(x):
    """[mean, half-width of its 95 % confidence interval (Student's t)]."""
    x = np.asarray(x, float)
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return [float(x.mean()), float(half)]
