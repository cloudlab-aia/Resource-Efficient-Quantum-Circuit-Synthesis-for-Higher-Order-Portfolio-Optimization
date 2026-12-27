"""When do the higher moments and the number of bits change the best portfolio?

decisions      exact best portfolio with fewer (or no) higher-order co-moments,
               for several horizons and weights of the higher moments, and with
               the mean return alone
bits           value lost by limiting the number of bits per asset
out_of_sample  moments from the first half of the year, returns of the second
"""
import itertools

import common
import numpy as np
from scipy.stats import kurtosis, skew

from hqportfolio import data, decision, model

HORIZONS = (1, 21, 63, 252)             # days
WEIGHTS = (1.0, 10.0, 100.0)            # multiplier of the higher moments
KEEPS = (0.0, 0.10, 0.25, 0.50)         # fraction of co-moments kept
RULES = {'floor': ('floor', None), 'cap1': ('ceil', 1), 'cap2': ('ceil', 2),
         'cap3': ('ceil', 3), 'cap4': ('ceil', 4), 'no_cap': ('ceil', None)}


# --------------------------------------------------------------------------- #
def decisions(task):
    r, seed = task
    names = data.random_universe(r, seed)
    inst = model.make_instance(names)
    exact = decision.enumerate_portfolios(inst)
    W, F = exact.W[exact.feasible], np.ones(int(exact.feasible.sum()), bool)
    _, returns = data.select(names)
    row = dict(r=r, seed=seed, n=inst.n)
    mean_variance = decision.best_feasible(decision.utility(W, inst, higher_order=False), F)
    one_day = {}
    for days in HORIZONS:
        _, _, S, K = model.moments(returns, days)
        reduced = {k: (model.sparsify(S, k), model.sparsify(K, k)) for k in KEEPS if k}
        for h in WEIGHTS:
            U = decision.utility(W, inst, S, K, hm=h)
            ratio, best = decision.approximation_ratio(U, F), decision.best_feasible(U, F)
            one_day.setdefault(h, best)
            d = dict(same_as_one_day=best == one_day[h],
                     ratio_of_one_day=float(ratio[one_day[h]]))
            for k in KEEPS:
                x = mean_variance if k == 0 else decision.best_feasible(
                    decision.utility(W, inst, *reduced[k], hm=h), F)
                d[f'keep{k:g}'] = dict(same=x == best, ratio=float(ratio[x]))
            row[f'{days}d_h{h:g}'] = d
    U = decision.utility(W, inst)
    x = decision.best_feasible(W @ inst.mu, F)
    row['mean_only'] = dict(same=x == decision.best_feasible(U, F),
                            ratio=float(decision.approximation_ratio(U, F)[x]))
    return row


def summarize_decisions(rows):
    out = {}
    for r in sorted({x['r'] for x in rows}):
        sub = [x for x in rows if x['r'] == r]
        out[r] = dict(universes=len(sub), mean_only=dict(
            changed=float(np.mean([not x['mean_only']['same'] for x in sub])),
            ratio=decision.mean_ci([x['mean_only']['ratio'] for x in sub])))
        for key in sub[0]:
            if '_h' not in key:
                continue
            cell = [x[key] for x in sub]
            failed = [c for c in cell if not c['keep0']['same']]
            d = dict(changed_vs_one_day=float(np.mean([not c['same_as_one_day'] for c in cell])),
                     ratio_of_one_day=decision.mean_ci([c['ratio_of_one_day'] for c in cell]))
            for k in KEEPS:
                t = f'keep{k:g}'
                d[t] = dict(changed=float(np.mean([not c[t]['same'] for c in cell])),
                            ratio=decision.mean_ci([c[t]['ratio'] for c in cell]),
                            worst_ratio=float(min(c[t]['ratio'] for c in cell)),
                            recovered=float(np.mean([c[t]['same'] for c in failed]))
                            if failed else None)
            d['mean_variance_failures'] = len(failed)
            out[r][key] = d
    return out


# --------------------------------------------------------------------------- #
def bits(seed):
    """Best portfolio reachable with each bit rule against the best over all
    affordable share numbers. Any part of the budget may stay in cash here."""
    names = data.random_universe(4, seed)
    inst = model.make_instance(names, bmax=None)
    p, C = inst.prices, inst.budget
    top = np.floor(C / p).astype(int)

    def best(limit):
        Z = np.array(list(itertools.product(*[range(m + 1) for m in limit])), float)
        Z = Z[Z @ p <= C]
        return float(decision.utility(Z * p / C, inst).max())

    reference = best(top)
    row = dict(seed=seed)
    for tag, (rule, cap) in RULES.items():
        M = model.bits_per_asset(p, C, rule, cap)
        value = best(np.minimum(top, [(1 << m) - 1 for m in M]))
        row[tag] = dict(qubits=int(sum(M)), loss=(reference - value) / abs(reference))
    return row


# --------------------------------------------------------------------------- #
def out_of_sample(seed):
    names = data.random_universe(5, seed)
    _, _, returns = data.market()
    half = len(returns) // 2
    inst = model.make_instance(names, window=(0, half))
    exact = decision.enumerate_portfolios(inst)
    _, later = data.select(names, window=(half, len(returns)))
    row = dict(seed=seed)
    for h in (0.0,) + WEIGHTS:
        x = decision.best_feasible(decision.utility(exact.W, inst, hm=h), exact.feasible)
        y = later @ exact.W[x]
        row[f'h{h:g}'] = dict(
            portfolio=x, mean=y.mean() * 252, volatility=y.std() * np.sqrt(252),
            skewness=skew(y), excess_kurtosis=kurtosis(y),
            tail_loss=-y[y <= np.quantile(y, 0.05)].mean(),
            sharpe=y.mean() / y.std() * np.sqrt(252))
    return row


def summarize_out_of_sample(rows):
    """Differences to the mean-variance portfolio with Bonferroni-corrected
    p-values (three weights times six measures)."""
    out = {}
    tests = len(WEIGHTS) * (len(rows[0]['h0']) - 1)
    for h in WEIGHTS:
        a, b = [x[f'h{h:g}'] for x in rows], [x['h0'] for x in rows]
        out[f'h{h:g}'] = dict(changed=sum(u['portfolio'] != v['portfolio'] for u, v in zip(a, b)))
        for k in a[0]:
            if k != 'portfolio':
                u, v = [z[k] for z in a], [z[k] for z in b]
                pv = common.paired_p(u, v)
                out[f'h{h:g}'][k] = dict(difference=float(np.mean(np.subtract(u, v))), p=pv,
                                         p_corrected=min(1.0, tests * pv))
    return out


def main():
    grid = [(4, s) for s in common.universes(200, 2000)] + \
           [(5, s) for s in common.universes(100, 3000)]
    rows = common.parallel(decisions, grid)
    enc = common.parallel(bits, common.universes(30, 100))
    oos = common.parallel(out_of_sample, common.universes(60, 500))
    common.save('moments', dict(
        decisions=summarize_decisions(rows),
        bits={t: dict(qubits=float(np.mean([x[t]['qubits'] for x in enc])),
                      loss=float(np.mean([x[t]['loss'] for x in enc])),
                      loss_p90=float(np.percentile([x[t]['loss'] for x in enc], 90)))
              for t in RULES},
        out_of_sample=summarize_out_of_sample(oos),
        universes=dict(decisions=rows, bits=enc, out_of_sample=oos)))


if __name__ == '__main__':
    main()
