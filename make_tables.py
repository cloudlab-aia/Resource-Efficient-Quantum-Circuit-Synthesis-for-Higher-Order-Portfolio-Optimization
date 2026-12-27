"""Print the tables of the paper and the numbers quoted in its text.

    python make_tables.py            (reads results/*.json)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ('uniform', 'annealing_256', 'annealing_1024', 'annealing_4096', 'greedy')


def load(name):
    with open(os.path.join(HERE, 'results', name + '.json')) as fh:
        return json.load(fh)


def title(text):
    print(f'\n=== {text}')


def pm(x, digits=3):
    return f'{x[0]:.{digits}f} +- {x[1]:.{digits}f}'


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}'


def show(x):
    return '{qubits} {cnot} {depth}'.format(**x)


def scaling():
    d = load('scaling')
    title('Table 1: one application of the cost with all products of up to four bits '
          '(n | qubits, CNOT, depth: sequential | parallel | quadratized | CNOT sequential / '
          'quadratized | depth and qubits x depth, parallel / quadratized)')
    for r in d['dense']:
        a, b, q = (r[k] for k in ('one_by_one', 'halves', 'quadratized'))
        print(r['n'], '|', show(a), '|', show(b), '|', show(q), f"| {a['cnot'] / q['cnot']:.2f} | "
              f"{b['depth'] / q['depth']:.2f} {b['qubits'] * b['depth'] / q['qubits'] / q['depth']:.2f}")
    title('every plaquette on its own (n, CNOT)')
    print(' '.join(f"{r['n']}: {r['cnot']}" for r in d['isolated']))
    title('GraySynth (n, CNOT plaquettes, CNOT quadratized)')
    print(' '.join(f"{r['n']}: {r['plaquettes']['cnot']} {r['quadratized']['cnot']}"
                   for r in d['graysynth']))
    title('portfolios, 10% of the co-moments, at most two bits per asset (assets, terms | '
          'sequential | parallel | quadratized | mean-variance model)')
    for r in d['portfolios']:
        print(r['r'], r['one_by_one']['terms'], *['| ' + show(r[k]) for k in (
            'one_by_one', 'halves', 'quadratized', 'mean_variance')])
    title('largest number of bits that fits in a number of qubits (quadratized)')
    for qubits in (50, 100, 150, 1000):
        print(qubits, max(n for n in range(2, 100) if n * (n - 1) // 2 <= qubits))
    title('qubits of the universes of the quality study (assets: plaquettes, quadratized)')
    for r in (4, 5, 6):
        x = [u for u in d['universes'] if u['r'] == r]
        print(r, *[(min(u[k] for u in x), max(u[k] for u in x)) for k in ('plaquettes', 'quadratized')])


def quality():
    d = load('quality')
    title(f"annealing temperatures, chosen on other universes: {d['tuning']['best']}")
    for name in ('r4', 'r5', 'r6', 'r4_h100', 'r4_year'):
        s = d[name]['summary']
        title(f"{name}: {s['universes']} universes, n = {s['qubits']}, feasible portfolios "
              f"{s['feasible'][0]} to {s['feasible'][2]} ({pct(s['feasible_fraction'][0])}% of the strings)")
        print('utility ratio, probability of the best | after improvement: the same')
        for b in METHODS:
            x = s[b]
            print(f"{b:16s} {pm(x['utility'])} {x['found'][0]:.2f} | {pm(x['improved'])} "
                  f"{x['found_improved'][0]:.2f}" + (f" | one sample {x['one_sample'][0]:.3f}"
                                                     if b == 'uniform' else ''))
        for tag in ('full', 'mean_variance', 'reduced'):
            for p, x in s[tag].items():
                print(f"{tag:14s}p={p} {pm(x['utility'])} {x['found'][0]:.2f} | {pm(x['improved'])} "
                      f"{x['found_improved'][0]:.2f} | one sample {x['one_sample'][0]:.3f}, feasible "
                      f"{pct(x['p_feasible'][0])}%, evaluations {x['evaluations'][0]:.0f}")
        for p, pv in s['p_values'].items():
            print(f'P of QAOA p={p}', ' '.join(f'{k}={x:.1e}' for k, x in pv['utility'].items()))
        a = s['rotations']
        print('rotation angles by number of bits (rad): median',
              ' '.join(f'{v:.1e}' for v in a['median'].values()), '| largest',
              ' '.join(f'{v:.1e}' for v in a['largest'].values()))
    title('three assets, two bits each: circuits of both representations (horizon | qubits, one '
          'sample, probability of a feasible string, of the best)')
    for horizon, x in d['representations']['summary'].items():
        for tag in ('plaquettes', 'quadratized', 'uniform'):
            v = x[tag]
            print(f"{horizon:4s} {tag:12s} {v['qubits'][0]:.1f} | {pm(v['one_sample'])} | "
                  f"{pm(v['p_feasible'])} | {pm(v['p_best'])}")
        print(f"     P of one sample, plaquettes against quadratized: {x['p_one_sample']:.2f}")


def rules():
    d = load('rules')
    p = d['penalty']
    title(f"minimum of the penalized cost, {p['universes']} universes (weight: within budget %, best %)")
    for tag in ('equality', 'slack+6'):
        print(tag, ' '.join(f"x{m}: {pct(x['within_budget'], 0)} {pct(x['best'], 0)}"
                            for m, x in p[tag].items()))
    r = d['rules']
    title(f"rules in {r['universes']} universes of four assets; without rules {pm(r['base']['qubits'], 1)} "
          f"qubits, {pm(r['base']['cnot'], 1)} CNOT")
    print('extra qubits, extra CNOT | % of samples that satisfy the rule: with it, without it, random')
    for k in ('budget', 'sector', 'at_most', 'exactly', 'exactly_pairs', 'exactly_quadratized_1.00',
              'exactly_quadratized_0.50', 'exactly_quadratized_0.33'):
        x = r[k]
        print(f"{k:25s}{pm(x['extra_qubits'], 1)}  {pm(x['extra_cnot'], 1)} | " + ' '.join(
            pct(x['satisfied'][c][0]) for c in ('with_rule', 'without_rule', 'random')))
    print(f"at_most holds exactly k in {pct(r['at_most']['exactly'][0])}% of the samples; smallest angle of "
          f"the exact rule {r['exactly']['smallest_angle']:.3f} rad; auxiliary penalties cause "
          f"{pct(r['penalty_variance'][0], 0)}% of the variance of the quadratized cost")
    for key, text in (('satisfied', 'Fig. 5a: samples that hold exactly half of the assets'),
                      ('useful', 'the same, if the portfolio must also be feasible')):
        title(f'{text} (assets: universes, qubits, %)')
        for form, x in d['growth'].items():
            print(f'{form:12s}', ' | '.join(f"{k}: {v['universes']}, {v['qubits']}, {pm([100 * y for y in v[key]], 1)}"
                                            for k, v in x.items()))
    title('Fig. 5b, c: exactly half of the assets (assets, n | mean-variance | sequential | parallel | '
          'quadratized | marks)')
    for x in d['resources']:
        print(x['r'], x['n'], *['| ' + show(x[k]) for k in (
            'mean_variance', 'plaquettes', 'plaquettes_halves', 'quadratized', 'marks')])


def moments():
    d = load('moments')
    title('Table 2: universes whose best portfolio changes without the higher moments, and with 10% of '
          'the co-moments (assets, horizon, h: %, %; utility ratio of the mean-variance choice)')
    for r in ('4', '5'):
        for key, x in d['decisions'][r].items():
            if '_h' in key and not key.endswith('h100'):
                print(r, f"{key:9s} {pct(x['keep0']['changed'])} {pct(x['keep0.1']['changed'])}; "
                      f"{x['keep0']['ratio'][0]:.3f}")
    title('Table 3: bits per asset (qubits, mean loss %, 90th percentile %)')
    for k, x in d['bits'].items():
        print(f"{k:7s} {x['qubits']:.1f}  {pct(x['loss'])}  {pct(x['loss_p90'])}")
    title('out of sample: difference to the mean-variance portfolio (corrected P)')
    for h, x in d['out_of_sample'].items():
        print(h, 'changed', x['changed'], ' '.join(f"{k} {v['difference']:+.4f} ({v['p_corrected']:.2f})"
                                                   for k, v in x.items() if k != 'changed'))


if __name__ == '__main__':
    scaling()
    quality()
    rules()
    moments()
