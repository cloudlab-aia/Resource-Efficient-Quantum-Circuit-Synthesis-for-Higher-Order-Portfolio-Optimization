"""Scalability: qubits and gates of one cost layer in both representations.

dense       every product of up to four bits is present
isolated    the same with every plaquette on its own, before any ordering
portfolios  portfolios of 2 to 24 assets that keep 10 % of the co-moments
graysynth   the dense layer built by a general-purpose synthesis algorithm
universes   qubits of the problems that quality.py solves

The plaquette circuit has two versions: `one_by_one`, with fewest gates, and
`halves`, with less depth (see hqportfolio/routes.py).
"""
from itertools import combinations
from math import comb

import common
import numpy as np

from hqportfolio import circuit, data, model, routes
from hqportfolio import representation as rep

BMAX = 2                    # bits per asset
KEEP = 0.10                 # fraction of co-moments
FORMS = ('one_by_one', 'halves', 'quadratized')


def layer(poly, n, form, chains=None):
    """Compiled resources of the cost layer of a polynomial."""
    if form == 'quadratized':
        poly, n = rep.quadratize(poly, n)
    J, _ = rep.to_ising(poly)
    route = (routes.by_layers(J, n) if form == 'quadratized' else
             getattr(routes, form)(J, n, chains))
    return circuit.resources(J, n, route)


def all_products(n):
    rng = np.random.default_rng(n)
    return {S: float(rng.uniform(0.5, 1.5)) for k in (1, 2, 3, 4)
            for S in combinations(range(n), k)}


def dense(task):
    n, form = task
    out = layer(all_products(n), n, form)
    # formulas of the paper; the compiler may save a few gates more
    n2, terms = comb(n, 2), comb(n, 2) + comb(n, 3) + comb(n, 4)
    if form == 'quadratized':
        pairs = terms + 2 * n2 - 2 * n
        assert (out['qubits'], out['terms'], out['cnot']) == (n2, pairs, 2 * pairs)
    else:
        assert out['qubits'] == n and out['terms'] == terms
        if form == 'one_by_one':
            assert routes.dense_length(n) - 2 == out['cnot']
    return out


def isolated(n):
    """Two gates per plaquette are left when the compiler has done its work."""
    J, _ = rep.to_ising(all_products(n))
    out = circuit.resources(J, n, routes.term_by_term(J, n))
    assert out['cnot'] == 2 * out['terms']
    return dict(n=n, **out)


def portfolio(task):
    r, form = task
    names = data.random_universe(r, 0) if r < 24 else data.market()[0]
    options = dict(higher_order=False) if form == 'mean_variance' else dict(keep=KEEP)
    inst = model.make_instance(names, bmax=BMAX, **options)
    if form == 'mean_variance':         # already quadratic
        J, _ = rep.to_ising(inst.poly)
        return circuit.resources(J, inst.n, routes.by_layers(J, inst.n))
    return layer(inst.poly, inst.n, form, model.asset_bits(inst.M))


def graysynth(n):
    from qiskit.synthesis import synth_cnot_phase_aam
    row = dict(n=n)
    for tag, (poly, bits) in (('plaquettes', (all_products(n), n)),
                              ('quadratized', rep.quadratize(all_products(n), n))):
        terms = list(rep.to_ising(poly)[0])
        table = np.zeros((bits, len(terms)), dtype=int)
        for j, U in enumerate(terms):
            table[list(U), j] = 1
        row[tag] = circuit.count(synth_cnot_phase_aam(table.tolist(), [0.2] * len(terms), 2))
    return row


def universe(task):
    r, seed = task
    inst = model.make_instance(data.random_universe(r, seed))
    return dict(r=r, seed=seed, plaquettes=inst.n, quadratized=rep.quadratize(inst.poly, inst.n)[1])


def table(func, sizes, forms, key):
    """One row per size with the resources of every form. Largest circuits first:
    compiling one with 48 bits takes about 20 minutes."""
    tasks = [(size, form) for size in sorted(sizes, reverse=True) for form in forms]
    cells = dict(zip(tasks, common.parallel(func, tasks)))
    return [{key: size, **{form: cells[size, form] for form in forms}} for size in sorted(sizes)]


def main():
    quick = common.QUICK
    assets = (2, 4) if quick else (2, 4, 6, 8, 10, 12, 16, 20, 24)
    out = dict(dense=table(dense, (6, 8, 9) if quick else (6, 8, 10, 12, 14, 16, 18, 20, 24, 48),
                           FORMS, 'n'),
               isolated=common.parallel(isolated, [8] if quick else [24, 16, 12, 8]),
               portfolios=table(portfolio, assets, FORMS + ('mean_variance',), 'r'),
               graysynth=common.parallel(graysynth, [6] if quick else [6, 8, 10, 12]),
               universes=common.parallel(universe, [(r, s) for r, k in ((4, 20), (5, 10), (6, 10))
                                                    for s in common.universes(k, 0)]))
    common.save('scaling', out)


if __name__ == '__main__':
    main()
