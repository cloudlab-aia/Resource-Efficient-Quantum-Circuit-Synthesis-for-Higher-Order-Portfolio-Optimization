"""M3 - order of the plaquettes: routes of CNOT gates that visit every term.

While a route runs, each qubit holds the parity (sum modulo 2) of a group of
bits. A term is rotated when its parity first appears on a qubit, and at the end
every qubit holds its own bit again. A route is a list of (control, target).

Qubits walk from plaquette to plaquette. The bits are arranged in chains, and
while a qubit walks, the qubits it uses as controls hold the parities of
neighbors, x_a + x_b, and the last one of each chain its own bit. Adding such a
parity to a qubit that holds, say, x_a + x_c + x_d + x_t replaces x_a by x_b. The
new plaquette shares three of its four edges with the old one and costs a single
CNOT gate.

one_by_one   one qubit walks after the other: fewest gates
halves       half of the qubits walk at the same time: less depth
term_by_term every plaquette on its own, for comparison
by_layers    for pairs of bits only: as many pairs as possible at the same time

Terms are sorted tuples of bits. Chains are lists of bits in increasing order,
for example the bits of each asset; by default there is one chain with all bits.
"""
from collections import Counter, defaultdict
from math import comb

import numpy as np

SMALL = 8           # `halves` does not split problems of up to this many bits
WINDOW = 10         # steps by which the starting point of a walk may be shifted


def visit(route, n, terms):
    """[(control, target, term rotated after this gate or None)].

    Fails if a term is never visited or a qubit does not recover its bit."""
    parity = [1 << a for a in range(n)]
    pending = {sum(1 << a for a in U): U for U in terms if len(U) > 1}
    steps = []
    for c, t in route:
        parity[t] ^= parity[c]
        steps.append((c, t, pending.pop(parity[t], None)))
    if pending or parity != [1 << a for a in range(n)]:
        raise ValueError('incomplete route')
    return steps


# --------------------------------------------------------------------------- #
# Walks over all groups of one chain
#
# Step j of a walk uses the control that holds places j and j+1, so it moves one
# element of the group from one of these places to the other. The place after the
# last bit is empty: groups with fewer bits are completed with it.
# --------------------------------------------------------------------------- #
def _steps(walk):
    out = []
    for S, T in zip(walk, walk[1:]):
        j, k = sorted(set(S) ^ set(T))
        assert k == j + 1
        out.append(j)
    return out


def _triples(M):
    """All groups of three of M places (M even)."""
    if M == 4:
        return [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    L, u, v = M - 2, M - 2, M - 1
    out = _triples(L)                                   # ends at (L-3, L-2, L-1)
    out += [(L - 3, L - 2, u), (L - 3, L - 1, u), (L - 2, L - 1, u),
            (L - 2, L - 1, v), (L - 3, L - 1, v), (L - 3, L - 2, v)]
    a = L - 4
    out += [(a, L - 2, v), (a, L - 3, v), (a, L - 3, u),
            (a, L - 2, u), (a, L - 1, u), (a, L - 1, v)]
    c = v
    for a in range(L - 5, -1, -1):
        out += [(a, b, c) for b in range(L - 1, a, -1)]
        c = u + v - c
        out += [(a, b, c) for b in range(a + 1, L)]
    return out + [(a, u, v) for a in range(L)]


def _pairs(d):
    """All pairs of d places (d even) from (d-3, d-2) to (0, 1). About d/2 of them
    are visited twice, which cannot be avoided."""
    out = [(d - 3, d - 2), (d - 3, d - 1), (d - 2, d - 1), (d - 3, d - 1)]
    for a in range(d - 4, -1, -1):
        if a % 2 == 0:
            out += [(a, b) for b in range(d - 1, a, -1)]
        else:
            out += [(a, a + 2), (a, a + 1)] + [(a, b) for b in range(a + 2, d)]
    return out


def up_to_three(d):
    """Steps of a closed walk over all groups of one, two and three of d bits."""
    walk = [(a,) for a in range(d, -1, -1)]
    if d == 2:
        walk += [(0, 1, 2)]
    elif d > 2:
        walk += _triples(d + 1) if d % 2 else _triples(d) + [(a, b, d) for a, b in _pairs(d)]
    return _steps(walk + [(d,)])


def up_to_two(d):
    """The same for groups of one and two bits."""
    if d == 1:
        return [0, 0]
    walk, first = ([(1, 2), (0, 2), (0, 1), (0, 2)], 3) if d % 2 else ([(0, 1)], 2)
    for b in range(first, d + 1):
        if (b - first) % 2 == 0:
            walk += [(a, b) for a in range(b)]
        else:
            walk += [(b - 2, b), (b - 1, b)] + [(a, b) for a in range(b - 2, -1, -1)]
    return [walk[0][0]] + _steps(walk) + [walk[-1][0]]


def only_three(d):
    """The same for groups of three bits."""
    if d == 3:
        return [2, 0, 0, 2]
    if d % 2:
        walk = [(a,) for a in range(d, -1, -1)] + _triples(d - 1)
        walk += [(a, b, d - 1) for a, b in _pairs(d - 1)] + [(d - 1,), (d,)]
    else:
        walk = [(d,), (d - 1,)] + _triples(d)[::-1] + [(a,) for a in range(d + 1)]
    return _steps(walk)


# --------------------------------------------------------------------------- #
# Walk over any set of groups
# --------------------------------------------------------------------------- #
def _bits(x):
    return [j for j in range(int(x).bit_length()) if (int(x) >> j) & 1]


def nearest_first(groups, chains):
    """Closed walk that always goes to the pending group that needs fewest gates."""
    code = {}                       # controls whose parities add up to each bit
    for chain in chains:
        total = 0
        for a in reversed(chain):
            total |= 1 << a
            code[a] = np.uint64(total)
    points = np.array([np.bitwise_xor.reduce([code[a] for a in S]) for S in groups], np.uint64)
    here, out = np.uint64(0), []
    while len(points):
        k = int(np.argmin(np.bitwise_count(points ^ here)))
        out += _bits(points[k] ^ here)
        here = points[k]
        points = np.delete(points, k)
    return out + _bits(here)


def closed_walk(groups, chains, mirror=False):
    """Controls that take a qubit through all the groups and back to its own bit.

    `mirror` reverses the places of a walk over groups of up to two bits. If every
    other qubit does it, the controls are used more evenly."""
    if not groups:
        return []
    if len(chains) == 1:
        chain, sizes = chains[0], Counter(map(len, groups))
        d = len(chain)
        if sizes == {k: comb(d, k) for k in (1, 2, 3) if k <= d}:
            return [chain[j] for j in up_to_three(d)]
        if sizes == {1: d, 2: comb(d, 2)}:
            return [chain[d - 1 - j if mirror else j] for j in up_to_two(d)]
        if sizes == {3: comb(d, 3)}:
            return [chain[j] for j in only_three(d)]
    return nearest_first(groups, chains)


# --------------------------------------------------------------------------- #
# One qubit after the other
# --------------------------------------------------------------------------- #
def _link(chain):
    """Gates after which the qubits of a chain hold the parities of neighbors."""
    return [(b, a) for a, b in zip(chain, chain[1:])]


def one_by_one(terms, n, chains=None):
    """The qubits walk from the last to the first, each one over the terms in which
    it is the last bit."""
    chains = [list(range(n))] if chains is None else chains
    groups = defaultdict(list)
    for U in terms:
        if len(U) > 1:
            groups[U[-1]].append(U[:-1])
    route = [gate for chain in chains[:-1] for gate in _link(chain)] + _link(chains[-1][:-1])
    while chains:
        chains, own = chains[:-1], chains[-1]
        while own:
            own, t = own[:-1], own[-1]
            route += [(c, t) for c in closed_walk(groups[t], chains + [own] if own else chains)]
            route += _link(own[-2:])                    # the next qubit recovers its bit
        if chains:
            route += _link(chains[-1][-2:])
    return route


def term_by_term(terms, n):
    """Every plaquette on its own, in dictionary order: its parity is collected on the
    last qubit and removed again. The compiler cancels part of these gates."""
    route = []
    for U in sorted(terms):
        ladder = list(zip(U, U[1:]))
        route += ladder + ladder[::-1]
    return route


def dense_length(n):
    """CNOT gates of `one_by_one` when all terms of up to four bits are present:
    one per term, plus about n^2/8 + 2n."""
    return (comb(n, 2) + comb(n, 3) + comb(n, 4) + n // 2 + sum(d // 2 for d in range(2, n, 2))
            + 2 * (n - 2))


# --------------------------------------------------------------------------- #
# Half of the qubits at the same time
# --------------------------------------------------------------------------- #
class Schedule:
    """CNOT gates, each with the layer in which it runs."""

    def __init__(self, n):
        self.gates, self.last = [], [0] * n

    def add(self, gates, layer=0):
        for c, t in gates:
            k = max(layer, self.last[c], self.last[t])
            self.last[c] = self.last[t] = k + 1
            self.gates.append((k, c, t))

    def together(self, walks):
        """Walks {target: controls} at the same time. In each layer the targets with
        most gates left choose first, and a target waits if its control is busy."""
        jobs = {t: controls[::-1] for t, controls in spread(walks).items()}
        layer = 0
        while jobs:
            layer = max(layer, min(self.last[t] for t in jobs))
            for t in sorted(jobs, key=lambda t: -len(jobs[t])):
                c = jobs[t][-1]
                if self.last[t] <= layer and self.last[c] <= layer:
                    self.add([(c, t)], layer)
                    jobs[t].pop()
            jobs = {t: controls for t, controls in jobs.items() if controls}
            layer += 1

    def route(self):
        return [(c, t) for _, c, t in sorted(self.gates, key=lambda gate: gate[0])]


def spread(walks):
    """Closed walks that start at different points, evenly spaced, so that the
    targets rarely need the same control at the same time. A walk is entered at a
    point close to the desired one that takes few extra gates to reach."""
    walks, out = {t: controls for t, controls in walks.items() if controls}, {}
    for i, (t, controls) in enumerate(walks.items()):
        position = [0]
        for c in controls:
            position.append(position[-1] ^ (1 << c))
        goal = i * len(controls) // len(walks)
        k = min(range(max(0, goal - WINDOW), min(len(controls), goal + WINDOW + 1)),
                key=lambda k: (position[k].bit_count(), abs(k - goal)))
        enter = _bits(position[k])
        out[t] = enter + controls[k:] + controls[:k] + enter
    return out


def _zigzags(B):
    """Lists of chains over B in which every pair is a pair of neighbors once."""
    m = len(B) + len(B) % 2
    for r in range(m // 2):
        order = [(r + (-1) ** (i + 1) * ((i + 1) // 2)) % m for i in range(m)]
        cut = order.index(len(B)) if len(B) < m else m  # odd: one place is a dummy
        yield [[B[i] for i in part] for part in (order[:cut], order[cut + 1:]) if part]


def halves(terms, n, chains=None):
    """While the first half holds parities of neighbors, every qubit of the second
    half walks over the terms in which it is the only bit of its half. Terms with
    two bits in the second half are visited with pairs of them on its qubits. Then
    the halves change roles for the terms with three bits in the second half, and
    finally each half is treated in the same way, both at the same time."""
    plan = Schedule(n)

    def cover(chains, terms):
        Q = [a for chain in chains for a in chain]
        if len(Q) <= SMALL:
            plan.add(one_by_one(terms, n, chains))
            return
        if len(chains) == 1:
            m = (len(Q) + 1) // 2
            first, second = [Q[:m]], [Q[m:]]
        else:
            m = (len(chains) + 1) // 2
            first, second = chains[:m], chains[m:]
        B = {b for chain in second for b in chain}
        needed = defaultdict(list)      # bits held by the walking qubit: groups to visit
        for U in terms:
            b, a = tuple(x for x in U if x in B), tuple(x for x in U if x not in B)
            if a and len(b) in (1, 2):
                needed[b].append(a)
            elif a and len(b) == 3:
                needed[a].append(b)
        up, down = ([gate for chain in half for gate in _link(chain)] for half in (first, second))
        plan.add(up)
        plan.together({t: closed_walk(needed[t,], first) for t in sorted(B)})
        for parts in _zigzags(sorted(B)):
            walks = {}
            for part in parts:
                for t, other in zip(part, part[1:]):
                    walks[t] = closed_walk(needed[min(t, other), max(t, other)], first,
                                           mirror=len(walks) % 2 == 1)
            if any(walks.values()):
                pairs = [gate for part in parts for gate in _link(part)]
                plan.add(pairs)
                plan.together(walks)
                plan.add(pairs[::-1])
        plan.add(up[::-1])
        plan.add(down)
        plan.together({t: closed_walk(needed[t,], second) for chain in first for t in chain})
        plan.add(down[::-1])
        cover(first, [U for U in terms if not B & set(U)])
        cover(second, [U for U in terms if B >= set(U)])

    cover([list(range(n))] if chains is None else chains, [U for U in terms if len(U) > 1])
    return plan.route()


# --------------------------------------------------------------------------- #
# Pairs of bits only
# --------------------------------------------------------------------------- #
def by_layers(terms, n):
    """Two CNOT gates per pair. Each pair, busiest qubits first, goes to the first
    layer in which both of its qubits are free."""
    pairs = [U for U in terms if len(U) > 1]
    degree = np.bincount(np.array(pairs, int).ravel(), minlength=n)
    busy, layers = [set() for _ in range(n)], defaultdict(list)
    for a, b in sorted(pairs, key=lambda U: (-max(degree[list(U)]), -min(degree[list(U)]), U)):
        k = 0
        while k in busy[a] or k in busy[b]:
            k += 1
        busy[a].add(k)
        busy[b].add(k)
        layers[k].append((a, b))
    return [pair for k in sorted(layers) for pair in 2 * layers[k]]
