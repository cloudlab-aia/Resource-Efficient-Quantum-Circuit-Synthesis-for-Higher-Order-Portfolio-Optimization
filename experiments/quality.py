"""Quality of the portfolios that the hybrid workflow finds.

For each universe QAOA is trained on the fourth-order cost and, at the reference
depth, on two simpler costs (mean-variance; 10 % of the co-moments). All methods
are judged on the utility of their best feasible portfolio, before and after the
classical improvement step. The rotation angles of the circuits are recorded.

Portfolios of three assets with two bits each are small enough to simulate the
quadratized circuit too (up to 15 qubits), so there both representations are compared.
"""
import common
import numpy as np
from scipy.stats import spearmanr

from hqportfolio import data, decision, model, qaoa
from hqportfolio import representation as rep

DEPTHS = (1, 2) if common.QUICK else (1, 2, 3, 4, 6)
P_REF = DEPTHS[-1] if common.QUICK else 4       # depth of every comparison between methods
SHOTS = 256
ANNEALING = (256, 1024, 4096)                   # cost evaluations
RUNS = 30                                       # annealing repetitions
REPEATS = 300                                   # repetitions of sampling + improvement
# name: (assets, universes, weight of higher moments, horizon in days, depths)
SETS = {'r4': (4, 20, 1.0, 1, DEPTHS), 'r5': (5, 10, 1.0, 1, DEPTHS),
        'r6': (6, 10, 1.0, 1, (P_REF,)),
        'r4_h100': (4, 20, 100.0, 1, (P_REF,)), 'r4_year': (4, 20, 1.0, 252, (P_REF,))}
COSTS = {'full': {}, 'mean_variance': dict(higher_order=False), 'reduced': dict(keep=0.10)}
BASELINES = ['uniform', 'greedy'] + [f'annealing_{b}' for b in ANNEALING]
# annealing temperatures tried, relative to the range of the cost (start, end)
GRID = [(a, b) for a in (0.3, 0.1, 0.03, 0.01)
        for b in (0.03, 0.01, 0.003, 0.001, 0.0001) if b <= a]


def improved_ratio(x, exact, n):
    """Utility ratio after the improvement step, and whether it is the best."""
    if not exact.feasible[x]:
        return 0.0, False
    y = decision.ascent(exact.utility, exact.feasible, n, int(x))
    return float(exact.ratio[y]), y == exact.best


def measure(q, exact, n, rng):
    """Expected quality of 256 samples from the distribution q."""
    F, best = exact.feasible, exact.best
    out = dict(p_best=float(q[best]), p_feasible=float(q[F].sum()),
               found=float(1 - (1 - q[best]) ** SHOTS), one_sample=float(q @ exact.ratio),
               utility=decision.expected_best_of(q, exact.ratio, SHOTS))
    q, runs = q / q.sum(), []
    for _ in range(REPEATS):
        s = rng.choice(len(q), size=SHOTS, p=q)
        x = s[np.argmax(np.where(F[s], exact.utility[s], -np.inf))]
        runs.append(improved_ratio(x, exact, n))
    out['improved'], out['found_improved'] = (float(np.mean(v)) for v in zip(*runs))
    return out


def rotations(inst, gammas, sd):
    """Angles of the cost rotations in the trained circuit, over all layers, by the
    number of bits in the term."""
    J, _ = rep.to_ising(inst.poly)
    angles = {k: 2 * np.outer(np.abs(gammas) / sd, [abs(v) for U, v in J.items() if len(U) == k])
              for k in (1, 2, 3, 4)}
    return dict(median={k: float(np.median(v)) for k, v in angles.items()},
                largest={k: float(v.max()) for k, v in angles.items()})


def run(task):
    name, seed = task
    r, _, hm, horizon, depths = SETS[name]
    names = data.random_universe(r, seed)
    options = dict(hm=hm, horizon=horizon)
    inst = model.make_instance(names, **options)
    exact = decision.enumerate_portfolios(inst)
    n, F, U = inst.n, exact.feasible, exact.utility
    f = model.evaluate(inst.poly, n, exact.bits)
    rng = np.random.default_rng(11 + seed)
    row = dict(seed=seed, names=names, n=n, feasible=int(F.sum()),
               feasible_fraction=float(F.mean()),
               uniform=measure(np.full(1 << n, 0.5 ** n), exact, n, rng))
    for budget in ANNEALING:
        visits = [decision.anneal(f, n, budget, 100 * budget + k) for k in range(RUNS)]
        final = [v[np.argmax(np.where(F[v], U[v], -np.inf))] for v in visits]
        after = [improved_ratio(x, exact, n) for x in final]
        row[f'annealing_{budget}'] = dict(
            utility=float(np.mean([exact.ratio[v].max() for v in visits])),
            found=float(np.mean([x == exact.best for x in final])),
            improved=float(np.mean([a for a, _ in after])),
            found_improved=float(np.mean([b for _, b in after])))
    x = model.encode(decision.greedy(inst), inst.M)
    after = improved_ratio(x, exact, n)
    row['greedy'] = dict(utility=float(exact.ratio[x]), found=float(x == exact.best),
                         improved=after[0], found_improved=float(after[1]))
    penalty = inst.lam * (exact.W.sum(axis=1) - 1) ** 2
    row['inside_F'] = dict(
        range_penalty=float(np.ptp(penalty[F])), range_utility=float(np.ptp(U[F])),
        rank_cost_utility=float(spearmanr(-f[F], U[F]).statistic))
    for tag, extra in COSTS.items():
        trained = model.make_instance(names, **options, **extra)
        cost, _, sd = qaoa.normalize(model.evaluate(trained.poly, n, exact.bits))
        row[tag] = {}
        for p in depths if tag == 'full' else (P_REF,):
            g, b, expected, evaluations = qaoa.train(cost, n, p, seed=seed)
            row[tag][p] = dict(measure(qaoa.probabilities(cost, n, g, b), exact, n, rng),
                               expected_cost=expected, evaluations=evaluations, gammas=g, betas=b)
            if tag == 'full' and p == P_REF:
                row['rotations'] = rotations(inst, g, sd)
    return row


def summarize(rows):
    ci = decision.mean_ci
    s = dict(universes=len(rows), qubits=[min(x['n'] for x in rows), max(x['n'] for x in rows)],
             feasible=[g([x['feasible'] for x in rows]) for g in (min, np.mean, max)],
             feasible_fraction=ci([x['feasible_fraction'] for x in rows]))
    for b in BASELINES + ['inside_F']:
        s[b] = {k: ci([x[b][k] for x in rows]) for k in rows[0][b]}
    for tag in COSTS:
        s[tag] = {p: {k: ci([x[tag][p][k] for x in rows]) for k in rows[0][tag][p]
                      if k not in ('gammas', 'betas')} for p in rows[0][tag]}

    def compare(other, key, p):
        return common.paired_p([x['full'][p][key] for x in rows], [v[key] for v in other])
    s['p_values'] = {p: {key: {b: compare([x[b] for x in rows], key, p) for b in BASELINES}
                         for key in ('utility', 'improved')} for p in rows[0]['full']}
    for t in ('mean_variance', 'reduced'):
        s['p_values'][P_REF]['utility'][t] = compare([x[t][P_REF] for x in rows], 'utility', P_REF)
    a = [x['rotations'] for x in rows]
    s['rotations'] = dict(
        median={k: float(np.median([y['median'][k] for y in a])) for k in (1, 2, 3, 4)},
        largest={k: float(np.max([y['largest'][k] for y in a])) for k in (1, 2, 3, 4)})
    return s


def both(task):
    """Three assets: samples of the plaquette circuit and of the quadratized one."""
    seed, horizon = task
    inst = model.make_instance(data.random_universe(3, seed), bmax=2, horizon=horizon)
    exact, n = decision.enumerate_portfolios(inst), inst.n
    out = dict(seed=seed, horizon=horizon)
    for tag, (poly, bits) in (('plaquettes', (inst.poly, n)),
                              ('quadratized', rep.quadratize(inst.poly, n)), ('uniform', ({}, n))):
        q = np.full(1 << n, 0.5 ** n)
        if poly:
            cost, _, _ = qaoa.normalize(model.evaluate(poly, bits))
            g, b, _, _ = qaoa.train(cost, bits, P_REF, seed=seed)
            q = qaoa.probabilities(cost, bits, g, b).reshape(-1, 1 << n).sum(axis=0)
        out[tag] = dict(qubits=bits, one_sample=float(q @ exact.ratio),
                        p_best=float(q[exact.best]), p_feasible=float(q[exact.feasible].sum()))
    return out


def summarize_both(rows):
    out = {}
    for horizon in sorted({x['horizon'] for x in rows}):
        sub = [x for x in rows if x['horizon'] == horizon]
        out[horizon] = {tag: {k: decision.mean_ci([x[tag][k] for x in sub]) for k in sub[0][tag]}
                        for tag in ('plaquettes', 'quadratized', 'uniform')}
        out[horizon]['p_one_sample'] = common.paired_p(
            *([x[tag]['one_sample'] for x in sub] for tag in ('plaquettes', 'quadratized')))
    return out


def tune_annealing(task):
    """Utility ratio of annealing with 1024 evaluations for every pair of
    temperatures, on a universe that is not used in the comparison."""
    r, seed = task
    inst = model.make_instance(data.random_universe(r, seed))
    exact = decision.enumerate_portfolios(inst)
    f = model.evaluate(inst.poly, inst.n, exact.bits)
    return [float(np.mean([exact.ratio[decision.anneal(f, inst.n, 1024, k, t)].max()
                           for k in range(RUNS)])) for t in GRID]


def tuning():
    sizes = {4: common.universes(20, 5000), 5: common.universes(16, 6000),
             6: common.universes(10, 7000)}
    tasks = [(r, s) for r in (6, 5, 4) for s in sizes[r]]
    rows = common.parallel(tune_annealing, tasks)
    ratio = {r: np.mean([x for (q, _), x in zip(tasks, rows) if q == r], axis=0) for r in sizes}
    mean = np.mean(list(ratio.values()), axis=0)            # every size counts the same
    best = GRID[int(np.argmax(mean))]
    assert common.QUICK or best == decision.TEMPERATURES, f'best temperatures {best}'
    return dict(grid=GRID, ratio=ratio, mean=mean, best=best, used=decision.TEMPERATURES)


def main():
    tuned = tuning()
    # largest instances first: they take longest
    order = sorted(SETS, key=lambda k: -SETS[k][0])
    tasks = [(name, seed) for name in order for seed in common.universes(SETS[name][1], 0)]
    rows = common.parallel(run, tasks)
    out = dict(config=dict(shots=SHOTS, depths=DEPTHS, reference_depth=P_REF,
                           annealing=ANNEALING, sets=SETS), tuning=tuned)
    for name in SETS:
        sub = [row for (key, _), row in zip(tasks, rows) if key == name]
        out[name] = dict(summary=summarize(sub), universes=sub)
    rows = common.parallel(both, [(s, days) for days in (1, 252) for s in common.universes(20, 0)])
    out['representations'] = dict(summary=summarize_both(rows), universes=rows)
    common.save('quality', out)


if __name__ == '__main__':
    main()
