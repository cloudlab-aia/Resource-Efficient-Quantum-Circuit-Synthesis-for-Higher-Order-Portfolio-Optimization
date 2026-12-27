"""The complete workflow M1-M4 for one universe of assets.

    python -m hqportfolio.workflow KO MSFT XOM PFE
"""
import sys
from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import Statevector

from . import circuit, decision, model, qaoa, representation


@dataclass
class Prepared:
    """Everything that does not depend on the random measurement outcomes."""
    inst: model.Instance
    J: dict
    gammas: np.ndarray
    betas: np.ndarray
    expected: float             # expected normalized cost reported by the training
    distribution: np.ndarray    # output distribution of the final circuit


def output_distribution(qc):
    """Exact outcome probabilities, indexed so that bit a is qubit a.
    On a device this function is replaced by circuit execution, and the training
    in qaoa.py has to estimate the expected cost from samples."""
    return np.abs(np.asarray(Statevector(qc))) ** 2


def prepare(names, p=4, seed=0, **options):
    """M1-M3: data, model, representation, training and final circuit."""
    inst = model.make_instance(names, **options)
    J, _ = representation.to_ising(inst.poly)
    cost, _, sd = qaoa.normalize(representation.ising_values(J, inst.n))
    gammas, betas, expected, _ = qaoa.train(cost, inst.n, p, seed=seed)
    qc = circuit.qaoa_circuit(J, inst.n, gammas / sd, betas)
    return Prepared(inst, J, gammas, betas, expected, output_distribution(qc))


def run(names, p=4, shots=256, seed=0, **options):
    """Portfolio (shares per asset) proposed by the workflow, None if no
    measured string is feasible."""
    prep = prepare(names, p=p, seed=seed, **options)
    q = prep.distribution / prep.distribution.sum()
    samples = np.random.default_rng(seed).choice(len(q), size=shots, p=q)
    return prep.inst, decision.decide(prep.inst, samples)[0]


if __name__ == '__main__':
    assets = sorted(sys.argv[1:]) or ['KO', 'MSFT', 'PFE', 'XOM']
    inst, z = run(assets)
    exact = decision.enumerate_portfolios(inst)
    print(f'assets {inst.names}, budget {inst.budget:.2f}, {inst.n} qubits')
    print('workflow  :', z, f'ratio {exact.ratio[model.encode(z, inst.M)]:.4f}')
    print('exact best:', model.decode(exact.best, inst.M))
