"""M3 - exact (noise-free) QAOA simulation and training with NumPy."""
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

BLOCK = 5       # qubits rotated together in one matrix product


@lru_cache(maxsize=None)
def _distance(k):
    """Number of differing bits between all pairs of k-bit strings."""
    x = np.arange(1 << k)
    return np.array([[bin(a ^ b).count('1') for b in x] for a in x])


def _mix(psi, n, beta):
    """exp(-i beta X) on every qubit.

    Each step rotates the lowest k qubits and moves them to the top, so the
    original qubit order is restored after the last block."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    left = n
    while left:
        k = min(BLOCK, left)
        d = _distance(k)
        psi = (psi.reshape(-1, 1 << k) @ (c ** (k - d) * s ** d)).T.ravel()
        left -= k
    return psi


def normalize(cost):
    """Shift and scale the cost table to zero mean and unit variance.
    Returns (normalized table, mean, standard deviation)."""
    sd = cost.std()
    return (cost - cost.mean()) / sd, float(cost.mean()), float(sd)


def probabilities(cost, n, gammas, betas):
    """Output distribution of the QAOA circuit for a (normalized) cost table."""
    psi = np.full(1 << n, (1 << n) ** -0.5, dtype=complex)
    for gamma, beta in zip(gammas, betas):
        psi = _mix(psi * np.exp(-1j * gamma * cost), n, beta)
    return np.abs(psi) ** 2


def _sum_x(psi, n):
    """The sum of the X operators of all qubits, applied to psi."""
    out = np.zeros_like(psi)
    for a in range(n):
        out += psi.reshape(-1, 2, 1 << a)[:, ::-1].ravel()
    return out


def expected_cost(theta, cost, n):
    """Expected cost for the angles theta = (gammas, betas), and its derivatives.

    The derivatives are collected while the circuit is undone layer by layer,
    which takes about as long as three simulations, whatever the depth."""
    gammas, betas = np.split(theta, 2)
    psi = np.full(1 << n, (1 << n) ** -0.5, dtype=complex)
    for gamma, beta in zip(gammas, betas):
        psi = _mix(psi * np.exp(-1j * gamma * cost), n, beta)
    phi = cost * psi
    expected, slope, p = np.vdot(psi, phi).real, np.zeros_like(theta), len(gammas)
    for k in reversed(range(p)):
        slope[p + k] = 2 * np.vdot(phi, _sum_x(psi, n)).imag
        psi, phi = _mix(psi, n, -betas[k]), _mix(phi, n, -betas[k])
        slope[k] = 2 * np.vdot(phi, cost * psi).imag
        undo = np.exp(1j * gammas[k] * cost)
        psi, phi = psi * undo, phi * undo
    return float(expected), slope


def train(cost, n, p, restarts=3, seed=0, maxiter=300):
    """Minimize the expected cost over the 2p angles with L-BFGS-B from one
    linear ramp and `restarts` random points.

    Returns (gammas, betas, best expected cost, number of evaluations of the
    expected cost and its derivatives)."""
    rng = np.random.default_rng(seed)
    k = np.arange(1, p + 1) / (p + 1)
    starts = [np.concatenate([0.75 * k, 0.75 * (1 - k)])]
    starts += [rng.uniform(0, np.pi / 2, size=2 * p) for _ in range(restarts)]
    best, evaluations = None, 0
    for theta0 in starts:
        res = minimize(expected_cost, theta0, args=(cost, n), jac=True, method='L-BFGS-B',
                       options={'maxiter': maxiter})
        evaluations += res.nfev
        if best is None or res.fun < best.fun:
            best = res
    return best.x[:p], best.x[p:], float(best.fun), int(evaluations)
