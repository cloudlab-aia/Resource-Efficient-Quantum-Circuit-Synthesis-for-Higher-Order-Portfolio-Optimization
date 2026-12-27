"""Rules of a portfolio: the budget, limits, and an exact number of assets.

penalty    exact minimizer of the penalized cost for several penalty weights,
           with an equality penalty and with slack bits of increasing resolution
rules      four rules added to the mean-variance circuit: extra qubits and CNOT
           gates, and probability that a sampled string satisfies them; the rule
           on the exact number of assets is written in both representations
growth     the same rule with four to eight assets, exactly half of them held
resources  compiled circuits of that rule for up to 24 assets
"""
import common
import numpy as np

from hqportfolio import circuit, data, decision, model, qaoa, routes
from hqportfolio import representation as rep

MULTIPLIERS = (0.1, 1.0, 10.0, 100.0)       # relative to the nominal weight
EXTRA_SLACK = (0, 2, 4, 6)                  # bits added to the coarsest slack register
STRENGTHS = (1.0, 1 / 2, 1 / 3)             # auxiliary penalties of the quadratized rule
BMAX, HELD, DEPTH = 2, 2, 2 if common.QUICK else 4


def penalty(task):
    r, seed = task
    inst = model.make_instance(data.random_universe(r, seed))
    exact = decision.enumerate_portfolios(inst)
    invested = exact.W.sum(axis=1)

    def outcome(deviation, m):
        x = int(np.argmin(-exact.utility + m * inst.lam * deviation ** 2))
        return dict(within_budget=bool(exact.capital[x] <= inst.budget + decision.EPS),
                    feasible=bool(exact.feasible[x]), ratio=float(exact.ratio[x]),
                    best=x == exact.best, overspend=float(exact.capital[x] / inst.budget - 1))

    row = dict(r=r, seed=seed, equality={m: outcome(invested - 1, m) for m in MULTIPLIERS})
    coarse = float(inst.A.sum(axis=0).min())            # weight of one cheapest share
    base = int(np.ceil(np.log2(1 + 1 / coarse)))
    row['slack_bits'] = base
    for extra in EXTRA_SLACK:
        step, bits = coarse / 2 ** extra, base + extra
        slack = np.clip(np.round((1 - invested) / step), 0, 2 ** bits - 1) * step
        row[f'slack+{extra}'] = {m: outcome(invested + slack - 1, m) for m in MULTIPLIERS}
    return row


def summarize_penalty(rows):
    out = dict(universes=len(rows), slack_bits=float(np.mean([x['slack_bits'] for x in rows])))
    for tag in ['equality'] + [f'slack+{e}' for e in EXTRA_SLACK]:
        out[tag] = {m: dict({k: float(np.mean([x[tag][m][k] for x in rows]))
                             for k in ('within_budget', 'feasible', 'ratio', 'best')},
                            largest_overspend=float(max(x[tag][m]['overspend'] for x in rows)))
                    for m in MULTIPLIERS}
    return out


# --------------------------------------------------------------------------- #
def layer(J, n, M=None, route=routes.one_by_one):
    """Compiled resources of the cost layer. With the bits per asset M the circuit is
    built with plaquettes; otherwise all terms are pairs of bits."""
    return circuit.resources(J, n, routes.by_layers(J, n) if M is None else
                             route(J, n, model.asset_bits(M)))


def rules(seed):
    """Rules added to the mean-variance circuit of four assets, two bits each."""
    names = data.random_universe(4, seed)
    options = dict(bmax=BMAX, higher_order=False)
    inst = model.make_instance(names, **options)
    n, M, lam = inst.n, inst.M, inst.lam
    weight = inst.A.sum(axis=0)                         # portfolio weight of each bit
    owner = np.repeat(np.arange(len(M)), M)             # asset of each bit
    Z = np.array([model.decode(i, M) for i in range(1 << n)])
    W, held = Z * inst.prices / inst.budget, (Z > 0).sum(axis=1)
    sectors = [data.SECTORS[x] for x in names]
    largest = max(sorted(set(sectors)), key=sectors.count)      # sector with most assets
    inside = np.array([s == largest for s in sectors])

    # rule: strings that satisfy it
    satisfied = dict(budget=W.sum(axis=1) <= 1 + decision.EPS,
                     sector=W[:, inside].sum(axis=1) <= 0.5 + decision.EPS,
                     at_most=held <= HELD, exactly=held == HELD)
    feasible = decision.is_feasible(Z @ inst.prices, inst.budget)
    # circuit: polynomial, number of bits
    circuits = dict(base=(inst.poly, n))
    poly = dict(model.make_instance(names, lam=0.0, **options).poly)    # replaces the equality
    circuits['budget'] = (poly, model.add_upper_bound(poly, n, dict(enumerate(weight)), 1.0, lam,
                                                      weight.min()))
    poly, part = dict(inst.poly), {a: float(weight[a]) for a in range(n) if inside[owner[a]]}
    circuits['sector'] = (poly, model.add_upper_bound(poly, n, part, 0.5, lam, min(part.values())))
    poly = dict(inst.poly)
    circuits['at_most'] = (poly, model.add_at_most(poly, n, M, HELD, lam))
    poly = dict(inst.poly)
    circuits['exactly'] = (poly, model.add_exactly(poly, n, M, HELD, lam))
    for s in STRENGTHS:
        circuits[f'exactly_quadratized_{s:.2f}'] = rep.quadratize(poly, n, s)

    out = dict(seed=seed, names=names, sector_assets=int(inside.sum()))
    forms = {tag: (rep.to_ising(poly)[0], bits) for tag, (poly, bits) in circuits.items()}
    J = forms['exactly'][0]
    forms['exactly_pairs'] = ({U: v for U, v in J.items() if len(U) <= 2}, n)
    for tag, (J, bits) in forms.items():
        cost, _, sd = qaoa.normalize(rep.ising_values(J, bits))
        g, b, _, _ = qaoa.train(cost, bits, DEPTH, seed=seed)
        q = qaoa.probabilities(cost, bits, g, b).reshape(-1, 1 << n).sum(axis=0)
        out[tag] = dict(layer(J, bits, M if tag == 'exactly' else None),
                        higher_order_terms=sum(len(U) > 2 for U in J),
                        satisfied={k: float(q[ok].sum()) for k, ok in satisfied.items()},
                        useful={k: float(q[ok & feasible].sum()) for k, ok in satisfied.items()})
        if tag == 'exactly':
            out[tag]['smallest_angle'] = float(min(2 * abs(x) / sd * abs(J[U])
                                                   for x in g for U in J if len(U) > 2))
    # part of the variance of the quadratized cost that the auxiliary penalties cause
    q, bits = circuits['exactly_quadratized_1.00']
    without = model.evaluate(rep.quadratize(poly, n, 0.0)[0], bits)
    out['penalty_variance'] = float(np.var(model.evaluate(q, bits) - without) /
                                    np.var(model.evaluate(q, bits)))
    out['random'] = dict(satisfied={k: float(ok.mean()) for k, ok in satisfied.items()},
                         useful={k: float((ok & feasible).mean()) for k, ok in satisfied.items()})
    return out


def summarize_rules(rows):
    mean = decision.mean_ci
    out = dict(universes=len(rows), base=dict(qubits=mean([x['base']['qubits'] for x in rows]),
                                              cnot=mean([x['base']['cnot'] for x in rows])))
    for tag, key in (('budget', 'budget'), ('sector', 'sector'), ('at_most', 'at_most'),
                     ('exactly', 'exactly'), ('exactly_pairs', 'exactly'),
                     *((f'exactly_quadratized_{s:.2f}', 'exactly') for s in STRENGTHS)):
        out[tag] = dict(
            extra_qubits=mean([x[tag]['qubits'] - x['base']['qubits'] for x in rows]),
            extra_cnot=mean([x[tag]['cnot'] - x['base']['cnot'] for x in rows]),
            higher_order_terms=mean([x[tag]['higher_order_terms'] for x in rows]),
            # satisfied: the rule holds; useful: and the portfolio is feasible
            **{measure: dict(with_rule=mean([x[tag][measure][key] for x in rows]),
                             without_rule=mean([x['base'][measure][key] for x in rows]),
                             random=mean([x['random'][measure][key] for x in rows]))
               for measure in ('satisfied', 'useful')})
    out['at_most']['exactly'] = mean([x['at_most']['satisfied']['exactly'] for x in rows])
    out['penalty_variance'] = mean([x['penalty_variance'] for x in rows])
    out['exactly']['smallest_angle'] = min(x['exactly']['smallest_angle'] for x in rows)
    return out


def growth(task):
    """Samples that hold exactly half of r assets, for one form of the rule."""
    r, seed, form = task
    inst = model.make_instance(data.random_universe(r, seed), bmax=BMAX, higher_order=False)
    n, M, k = inst.n, inst.M, r // 2
    y, owner = model.all_bits(n), np.repeat(np.arange(r), M)
    held = sum(y[:, owner == i].any(axis=1).astype(int) for i in range(r))
    feasible = decision.is_feasible((y @ inst.A.T).sum(axis=1) * inst.budget, inst.budget)
    poly, bits = dict(inst.poly), n
    if form == 'marks':
        bits = model.add_at_most(poly, n, M, k, inst.lam)
    elif form in ('plaquettes', 'quadratized'):
        model.add_exactly(poly, n, M, k, inst.lam)
        if form == 'quadratized':
            poly, bits = rep.quadratize(poly, n)
    q = np.full(1 << n, 0.5 ** n)
    if form != 'random':
        cost, _, _ = qaoa.normalize(rep.ising_values(rep.to_ising(poly)[0], bits))
        g, b, _, _ = qaoa.train(cost, bits, DEPTH, seed=seed)
        q = qaoa.probabilities(cost, bits, g, b).reshape(-1, 1 << n).sum(axis=0)
    return dict(r=r, seed=seed, form=form, qubits=bits, satisfied=float(q[held == k].sum()),
                useful=float(q[(held == k) & feasible].sum()))


def growth_tasks():
    """Largest circuits first. The two forms with extra qubits stop at five assets,
    which already take 15 qubits."""
    tasks = []
    for r, count in ((8, 10), (5, 10), (7, 10), (6, 10), (4, 20)):
        if common.QUICK and r > 5:
            continue
        forms = ('base', 'plaquettes', 'random') + (('marks', 'quadratized') if r < 6 else ())
        tasks += [(r, s, form) for form in forms for s in common.universes(count, 0)]
    return tasks


def summarize_growth(rows):
    out = {}
    for form in ('plaquettes', 'marks', 'quadratized', 'base', 'random'):
        out[form] = {}
        for r in sorted({x['r'] for x in rows if x['form'] == form}):
            sub = [x for x in rows if x['form'] == form and x['r'] == r]
            out[form][r] = dict(universes=len(sub), qubits=max(x['qubits'] for x in sub), **{
                k: decision.mean_ci([x[k] for x in sub]) for k in ('satisfied', 'useful')})
    return out


def resources(r):
    """Compiled resources of 'exactly k assets' with r assets, two bits each."""
    names = data.random_universe(r, 0) if r < 24 else data.market()[0]
    inst = model.make_instance(names, bmax=BMAX, higher_order=False)
    n, k = inst.n, r // 2
    row = dict(r=r, n=n, mean_variance=layer(rep.to_ising(inst.poly)[0], n))
    poly = dict(inst.poly)
    model.add_exactly(poly, n, inst.M, k, inst.lam)
    J, _ = rep.to_ising(poly)
    row['plaquettes'] = layer(J, n, inst.M)
    row['plaquettes_halves'] = layer(J, n, inst.M, routes.halves)
    q, bits = rep.quadratize(poly, n)
    row['quadratized'] = layer(rep.to_ising(q)[0], bits)
    poly = dict(inst.poly)
    bits = model.add_at_most(poly, n, inst.M, k, inst.lam)
    row['marks'] = layer(rep.to_ising(poly)[0], bits)
    return row


def main():
    grid = [(4, s) for s in common.universes(200, 2000)] + \
           [(5, s) for s in common.universes(100, 3000)]
    pen = common.parallel(penalty, grid)
    rul = common.parallel(rules, common.universes(20, 0))
    gro = common.parallel(growth, growth_tasks())
    res = common.parallel(resources, [4, 6] if common.QUICK else [4, 8, 12, 16, 20, 24])
    common.save('rules', dict(
        penalty=summarize_penalty(pen), rules=summarize_rules(rul), growth=summarize_growth(gro),
        resources=res, universes=dict(penalty=pen, rules=rul, growth=gro)))


if __name__ == '__main__':
    main()
