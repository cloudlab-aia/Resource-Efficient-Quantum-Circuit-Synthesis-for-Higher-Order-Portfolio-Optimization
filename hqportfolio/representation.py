"""M2 - two representations of the same cost polynomial.

Plaquette form : one Ising term per group of up to four bits, no auxiliary qubits.
Quadratized form: products of two bits are replaced by auxiliary bits until
                  only one- and two-bit terms remain.
"""
import numpy as np

from .model import all_bits

ZERO = 1e-14


# --------------------------------------------------------------------------- #
# Plaquette (Ising) form
# --------------------------------------------------------------------------- #
def to_ising(poly):
    """Substitute y = (1 - z)/2. Returns ({bits: coupling}, constant)."""
    constant, J = 0.0, {}
    for S, alpha in poly.items():
        k = len(S)
        part = alpha / 2.0 ** k
        constant += part
        for mask in range(1, 1 << k):
            U = tuple(S[b] for b in range(k) if (mask >> b) & 1)
            J[U] = J.get(U, 0.0) + (-1) ** len(U) * part
    return {U: v for U, v in J.items() if abs(v) > ZERO}, constant


def ising_values(J, n):
    """Energy of every bit string (without the constant)."""
    z = 1 - 2 * all_bits(n).astype(np.int64)
    E = np.zeros(len(z))
    for U, v in J.items():
        E += v * np.prod(z[:, list(U)], axis=1)
    return E


def terms_by_size(J):
    """{k: number of terms that couple k bits}."""
    out = {}
    for U in J:
        out[len(U)] = out.get(len(U), 0) + 1
    return out


# --------------------------------------------------------------------------- #
# Quadratized form (Rosenberg substitution, auxiliary bits shared)
# --------------------------------------------------------------------------- #
def substitution_pairs(poly, n):
    """Choice of the pairs of bits that receive an auxiliary bit.

    A product of three bits is split into a pair and a bit, one of four bits into
    two pairs. Starting from all pairs, the least used ones are discarded as long
    as every product can still be split. If all products are present, the n pairs
    of neighbors (0,1), (1,2), ..., (n-1,0) are discarded. No choice discards more.

    Returns (list of pairs, {product: pairs that split it})."""
    splits, users = {}, {}
    for S in poly:
        if len(S) == 3:
            a, b, c = S
            splits[S] = (((a, b),), ((a, c),), ((b, c),))
        elif len(S) == 4:
            a, b, c, d = S
            splits[S] = (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c)))
        elif len(S) > 4:
            raise ValueError('products of more than four bits are not supported')
    for S, options in splits.items():
        for option in options:
            for pair in option:
                users.setdefault(pair, []).append(S)
    active = set(users)

    def possible(S):
        return next((o for o in splits[S] if all(pair in active for pair in o)), None)

    def neighbors(pair):
        return (pair[1] - pair[0]) % n in (1, n - 1)

    for pair in sorted(users, key=lambda q: (len(users[q]), not neighbors(q), q)):
        active.discard(pair)
        if not all(possible(S) for S in users[pair]):
            active.add(pair)
    chosen = {S: possible(S) for S in splits}
    return sorted({pair for option in chosen.values() for pair in option}), chosen


def quadratize(poly, n, strength=1.0):
    """Equivalent polynomial of degree two. Returns (polynomial, total bits).

    A penalty forces each auxiliary bit to equal the product of its two parents.
    Its weight is the sum of the magnitudes of the coefficients that use the
    auxiliary bit, the most that a wrong value could gain. With a strength below
    one the weight is reduced, and the two polynomials may not be equivalent."""
    pairs, chosen = substitution_pairs(poly, n)
    aux = {pair: n + k for k, pair in enumerate(pairs)}
    weight = dict.fromkeys(pairs, 0.0)
    for S, used in chosen.items():
        for pair in used:
            weight[pair] += strength * abs(poly[S])
    out = {}

    def add(S, v):
        S = tuple(sorted(S))
        out[S] = out.get(S, 0.0) + v

    for (a, b), w in aux.items():
        for S, v in (((a, b), 1.0), ((a, w), -2.0), ((b, w), -2.0), ((w,), 3.0)):
            add(S, weight[a, b] * v)
    for S, v in poly.items():
        if len(S) <= 2:
            add(S, v)
        else:
            single = [a for a in S if not any(a in pair for pair in chosen[S])]
            add([aux[pair] for pair in chosen[S]] + single, v)
    return {S: v for S, v in out.items() if abs(v) > ZERO}, n + len(aux)
