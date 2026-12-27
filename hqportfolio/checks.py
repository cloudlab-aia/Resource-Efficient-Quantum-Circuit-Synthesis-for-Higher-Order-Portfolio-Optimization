"""Module checks: each one recomputes a result along an independent path and raises
AssertionError when the two paths disagree. Run them with tests/test_checks.py.
"""
import csv
import itertools
import os
import tempfile

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from . import circuit, data, decision, model, qaoa, representation, routes, workflow

NAMES = ['CVX', 'JPM', 'KO', 'MSFT']       # reference instance: 4 assets
SMALL = dict(bmax=2)                        # 8 qubits


def _close(a, b, tol, what):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert err <= tol, f'{what}: deviation {err:.2e} > {tol:.0e}'


def _random_portfolios(inst, count=50):
    return np.random.default_rng(0).integers(1 << inst.n, size=count)


def _raw_prices(names):
    """Price history of the named assets, read directly from the file."""
    with open(data.DATA_FILE, newline='') as fh:
        rows = list(csv.DictReader(fh))
    return np.array([[float(row[name]) for name in names] for row in rows])


def _utility_and_cost(P, z, horizon=1, h=1.0):
    """Utility and cost of a portfolio from the price history: compute the daily
    returns of the holdings and take the moments of that single series. The
    factor h multiplies the weight of the third and fourth moments."""
    C = P[-1].sum()
    w = P[-1] * z / C
    x = (P[1:] / P[:-1] - 1.0) @ w
    d = x - x.mean()
    g = model.GAMMA
    fourth = np.mean(d ** 4) + 3 * (horizon - 1) * np.mean(d ** 2) ** 2
    U = 252.0 * (x.mean() - g / 2 * np.mean(d ** 2) + h * g * (g + 1) / 6 * np.mean(d ** 3)
                 - h * g * (g + 1) * (g + 2) / 24 * fourth)
    R = P[1:] / P[:-1] - 1.0
    lam = 50.0 * 252.0 * (np.abs(R.mean(0)).max() + g * np.abs(np.cov(R.T, bias=True)).max())
    return U, -U + lam * (w.sum() - 1.0) ** 2


# --------------------------------------------------------------------------- #
def check_cost():
    """M1-M2: cost polynomial = cost computed from the price history."""
    for horizon in (1, 252):
        inst = model.make_instance(NAMES, horizon=horizon, **SMALL)
        f = model.evaluate(inst.poly, inst.n)
        idx = _random_portfolios(inst)
        P = _raw_prices(NAMES)
        ref = [_utility_and_cost(P, model.decode(int(i), inst.M), horizon)[1] for i in idx]
        _close(f[idx], ref, 1e-9, 'cost polynomial')


def check_ising():
    """M2: Ising form = polynomial for every bit string."""
    inst = model.make_instance(NAMES, **SMALL)
    J, constant = representation.to_ising(inst.poly)
    _close(representation.ising_values(J, inst.n) + constant,
           model.evaluate(inst.poly, inst.n), 1e-9, 'Ising form')


def check_quadratization():
    """M2: minimizing over the auxiliary bits returns the original cost."""
    inst = model.make_instance(NAMES[:3], **SMALL)
    q, total = representation.quadratize(inst.poly, inst.n)
    assert max(len(S) for S in q) == 2
    best = model.evaluate(q, total).reshape(-1, 1 << inst.n).min(axis=0)
    _close(best, model.evaluate(inst.poly, inst.n), 1e-9, 'quadratized form')


def check_circuit():
    """M3: Qiskit circuit = direct simulation of the intended evolution."""
    inst = model.make_instance(NAMES, **SMALL)
    f = model.evaluate(inst.poly, inst.n)
    J, _ = representation.to_ising(inst.poly)
    scale = f.std()
    gammas, betas = np.array([0.31, 0.72]), np.array([0.53, 0.24])
    psi = np.full(1 << inst.n, 2.0 ** (-inst.n / 2), dtype=complex)
    for g, b in zip(gammas, betas):         # qubit by qubit, no shared code
        psi = psi * np.exp(-1j * g * f / scale)
        for a in range(inst.n):
            flipped = psi[np.arange(1 << inst.n) ^ (1 << a)]
            psi = np.cos(b) * psi - 1j * np.sin(b) * flipped
    qc = circuit.qaoa_circuit(J, inst.n, gammas / scale, betas)
    _close(workflow.output_distribution(qc), np.abs(psi) ** 2, 1e-10, 'circuit distribution')
    _close(qaoa.probabilities(f / scale, inst.n, gammas, betas), np.abs(psi) ** 2, 1e-10,
           'NumPy distribution')


def check_gates():
    """M3: CNOT gates of the cost layer = formulas of the paper."""
    inst = model.make_instance(NAMES, **SMALL)          # 8 bits, all products present
    J, _ = representation.to_ising(inst.poly)
    n, terms = inst.n, sum(len(U) > 1 for U in J)
    found = circuit.resources(J, n, routes.one_by_one(J, n))
    assert found == dict(qubits=n, terms=terms, cnot=routes.dense_length(n) - 2,
                         depth=found['depth']), 'plaquettes'
    J, total = representation.quadratize(inst.poly, n)
    J, _ = representation.to_ising(J)
    pairs = terms + n * (n - 1) - 2 * n
    found = circuit.resources(J, total, routes.by_layers(J, total))
    assert found == dict(qubits=n * (n - 1) // 2, terms=pairs, cnot=2 * pairs,
                         depth=found['depth']), 'quadratized form'


def check_routes():
    """M3: every order of the plaquettes gives the same evolution, exp(-i angle cost)."""
    rng = np.random.default_rng(0)
    for n, share in ((10, 1.0), (10, 0.3), (9, 0.6), (3, 1.0)):
        J = {U: float(rng.normal()) for k in (1, 2, 3, 4)
             for U in itertools.combinations(range(n), k) if rng.random() < share}
        pairs = {U: v for U, v in J.items() if len(U) < 3}
        z = 1 - 2 * model.all_bits(n)
        assets = model.asset_bits([2] * (n // 2) + [1] * (n % 2))
        for route, K, options in (
                (routes.one_by_one, J, [(), (assets,)]), (routes.halves, J, [(), (assets,)]),
                (routes.term_by_term, J, [()]), (routes.by_layers, pairs, [()])):
            for chains in options:
                gates = route(K, n, *chains)
                qc = QuantumCircuit(n)
                qc.h(range(n))
                qc.compose(circuit.cost_layer(K, n, 0.4, gates), inplace=True)
                energy = sum(v * z[:, U].prod(axis=1) for U, v in K.items())
                _close(np.asarray(Statevector(qc)), np.exp(-0.4j * energy) / 2 ** (n / 2), 1e-12,
                       route.__name__)


def check_training():
    """M3: the final circuit reproduces the expected cost seen in training, and
    the derivatives used in training = finite differences."""
    prep = workflow.prepare(NAMES, p=2, seed=0, **SMALL)
    f = model.evaluate(prep.inst.poly, prep.inst.n)
    cost = (f - f.mean()) / f.std()
    _close(prep.distribution @ cost, prep.expected, 1e-9, 'expected cost after training')
    theta, step = np.array([0.31, 0.72, 0.53, 0.24]), 1e-5
    values = [[qaoa.probabilities(cost, prep.inst.n, *np.split(theta + s, 2)) @ cost
               for s in (d, -d)] for d in step * np.eye(4)]
    _close(qaoa.expected_cost(theta, cost, prep.inst.n)[1],
           [(up - down) / (2 * step) for up, down in values], 1e-6, 'derivatives')


def check_readout():
    """M3-M4: a prepared portfolio is read back as the same portfolio."""
    inst = model.make_instance(NAMES, **SMALL)
    for z in ([1, 0, 2, 3], [0, 3, 1, 0]):
        qc = QuantumCircuit(inst.n)
        a = 0
        for zi, m_i in zip(z, inst.M):
            for m in range(m_i):
                if (zi >> m) & 1:
                    qc.x(a)
                a += 1
        index = int(np.argmax(workflow.output_distribution(qc)))
        assert model.decode(index, inst.M).tolist() == z, 'read-out order'
        assert model.encode(z, inst.M) == index


def check_decision():
    """M4: given every string, the step returns the best portfolio of a direct search
    over whole shares within the budget."""
    inst = model.make_instance(NAMES, **SMALL)
    P = _raw_prices(NAMES)
    budget = P[-1].sum()
    best, best_z = -np.inf, None
    for z in itertools.product(*[range(1 << m) for m in inst.M]):
        z = np.array(z)
        if 0.8 * budget <= P[-1] @ z <= budget:
            value = _utility_and_cost(P, z)[0]
            if value > best:
                best, best_z = value, z
    z, _ = decision.decide(inst, np.arange(1 << inst.n))
    assert z is not None and z.tolist() == best_z.tolist(), 'decision step'


def check_tables():
    """M4: tabulated ascent and direct decision step agree."""
    inst = model.make_instance(NAMES, **SMALL)
    exact = decision.enumerate_portfolios(inst)
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = rng.integers(1 << inst.n, size=32)
        z, _ = decision.decide(inst, s)
        s = s[exact.feasible[s]]
        if len(s) == 0:
            assert z is None
            continue
        x = decision.ascent(exact.utility, exact.feasible, inst.n,
                            int(s[np.argmax(exact.utility[s])]))
        assert model.encode(z, inst.M) == x


def check_constraints():
    """M2: the penalty of every added rule = the rule evaluated on the shares."""
    inst = model.make_instance(NAMES, **SMALL)
    n, lam, k = inst.n, 5.0, 2
    shares = np.array([model.decode(i, inst.M) for i in range(1 << n)])
    held = (shares > 0).sum(axis=1)
    invested = shares @ inst.prices / inst.budget

    def penalty(add, *args):
        """Penalty of each portfolio, for the most favorable extra bits."""
        poly = {}
        total = add(poly, n, *args)
        return model.evaluate(poly, total).reshape(-1, 1 << n).min(axis=0)

    _close(penalty(model.add_exactly, inst.M, k, lam), lam * (held - k) ** 2, 1e-9,
           'exactly k assets')
    found = penalty(model.add_at_most, inst.M, k, lam)
    assert np.array_equal(found < 1e-9, held <= k) and found[held > k].min() > 0.9 * lam, \
        'at most k assets'
    step = inst.prices.min() / inst.budget      # slack in units of the cheapest share
    slack = step * np.arange(2 ** np.ceil(np.log2(1 + 1 / step)))
    distance = np.abs(invested[:, None] + slack - 1).min(axis=1)
    _close(penalty(model.add_upper_bound, dict(enumerate(inst.A.sum(axis=0))), 1.0, lam, step),
           lam * distance ** 2, 1e-9, 'upper bound')


def check_best_of():
    """M4: closed formula for the best of S samples against simulation."""
    rng = np.random.default_rng(0)
    q, v = rng.dirichlet(np.ones(64)), rng.normal(size=64)
    simulated = v[rng.choice(64, size=(200000, 10), p=q)].max(axis=1).mean()
    _close(decision.expected_best_of(q, v, 10), simulated, 0.01, 'best-of-S formula')


def check_prices():
    """M1: a price table with a missing, zero or negative value is rejected."""
    def accepted(value):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'prices.csv')
            with open(path, 'w') as fh:
                fh.write(f'date,A,B\n2024-01-02,10,20\n2024-01-03,{value},21\n')
            try:
                return data.read_prices(path)[1][1, 0] == float(value)
            except ValueError:
                return False

    assert [accepted(x) for x in ('0.5', 'nan', '0', '-1')] == [True, False, False, False]


def check_bits():
    """M2: bits per asset = binary digits of the number of affordable shares, and
    weights = value of the shares / budget."""
    def digits(shares, cap):
        return min(max(int(shares).bit_length(), 1), cap or 99)

    prices = np.array([11.0, 26.0, 49.0, 51.0, 100.0, 101.0])
    for cap in (None, 3, 2):
        assert model.bits_per_asset(prices, 100.0, bmax=cap) == \
            [digits(shares, cap) for shares in (9, 3, 2, 1, 1, 0)], 'bits per asset'
    inst = model.make_instance(NAMES)           # default: at most three bits per asset
    last = _raw_prices(NAMES)[-1]
    assert inst.M == [digits(last.sum() // price, 3) for price in last], 'default bits'
    index = _random_portfolios(inst)
    _close(model.all_bits(inst.n)[index] @ inst.A.T,
           [model.decode(int(i), inst.M) * last / last.sum() for i in index], 1e-12, 'weights')


def check_options():
    """M2: cost polynomial = cost from the price history without the higher moments,
    with ten times their weight, and for only two assets (three bits); `sparsify`
    keeps the largest co-moments."""
    for names, h, options in ((NAMES, 0.0, dict(higher_order=False)),
                              (NAMES, 10.0, dict(hm=10.0)), (NAMES[:2], 10.0, dict(hm=10.0))):
        P = _raw_prices(names)
        inst = model.make_instance(names, **options, **SMALL)
        index = _random_portfolios(inst)
        _close(model.evaluate(inst.poly, inst.n)[index],
               [_utility_and_cost(P, model.decode(int(i), inst.M), h=h)[1] for i in index],
               1e-9, 'cost polynomial with options')
    T = np.random.default_rng(0).normal(size=(4, 4, 4))
    T = sum(T.transpose(axes) for axes in itertools.permutations(range(3)))
    kept = model.sparsify(T, 0.25)              # 5 of 20 distinct entries
    limit = np.sort([abs(T[i]) for i in itertools.combinations_with_replacement(range(4), 3)])[-5]
    assert np.array_equal(kept, np.where(abs(T) >= limit - 1e-12, T, 0.0)), 'largest co-moments'


def check_sparse_circuit():
    """M3: circuit of a cost that lacks most terms, among them those of single bits."""
    J = {(0, 1, 3): 0.8, (0, 2): -0.5, (0, 2, 3): 0.3, (1, 2): 1.1, (1, 3, 4): -0.7,
         (2, 3, 4, 5): 0.6}
    z = np.array(list(itertools.product((1, -1), repeat=6)))[:, ::-1]       # bit 0 is the last
    energy = sum(v * z[:, U].prod(axis=1) for U, v in J.items())
    qc = QuantumCircuit(6)
    qc.h(range(6))
    qc.compose(circuit.cost_layer(J, 6, 0.4), inplace=True)
    _close(np.asarray(Statevector(qc)), np.exp(-0.4j * energy) / 8, 1e-12, 'sparse circuit')


def check_evaluations():
    """M3: training sees a cost with mean zero and unit variance, and reports how many
    times it has evaluated that cost."""
    table = np.random.default_rng(0).normal(3.0, 2.0, size=16)
    cost, mean, sd = qaoa.normalize(table)
    _close([cost.mean(), cost.std()], [0.0, 1.0], 1e-12, 'scaled cost')
    _close(cost * sd + mean, table, 1e-12, 'scale')
    calls, original = [], qaoa.expected_cost

    def counted(*args):
        calls.append(args)
        return original(*args)

    qaoa.expected_cost = counted
    try:
        assert qaoa.train(cost, 4, 1, restarts=1)[3] == len(calls), 'evaluations'
    finally:
        qaoa.expected_cost = original


def check_utility():
    """M4: utility and budget filter = values from the price history, for every portfolio."""
    inst = model.make_instance(NAMES, **SMALL)
    exact, P = decision.enumerate_portfolios(inst), _raw_prices(NAMES)
    shares = [model.decode(i, inst.M) for i in range(1 << inst.n)]
    _close(exact.utility, [_utility_and_cost(P, z)[0] for z in shares], 1e-9, 'utility')
    part = np.round(np.array(shares) @ P[-1] / P[-1].sum(), 9)
    assert np.array_equal(exact.feasible, (part >= 0.8) & (part <= 1.0)), 'budget filter'
    limits = decision.is_feasible(np.array([0.799, 0.801, 1.0, 1.001]) * 1000.0, 1000.0)
    assert limits.tolist() == [False, True, True, False], 'limits of the budget filter'


ALL = {f.__name__[6:]: f for f in (
    check_prices, check_bits, check_cost, check_options, check_constraints, check_ising,
    check_quadratization, check_routes, check_sparse_circuit, check_gates, check_circuit,
    check_training, check_evaluations, check_readout, check_utility, check_decision,
    check_tables, check_best_of)}
