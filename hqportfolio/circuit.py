"""M3 - circuits (Qiskit): plaquette cost layer, QAOA circuit and compilation."""
from qiskit import QuantumCircuit, transpile

from . import routes

BASIS = ['cx', 'rz', 'rx', 'h']


def cost_layer(J, n, angle, route=None):
    """Circuit for exp(-i angle H) with H the Ising cost {bits: coupling}.

    A term is a plaquette: when the parity of its bits is on a qubit, that qubit is
    rotated with RZ. The route (routes.py) is the list of CNOT gates that takes the
    qubits from one plaquette to the next; by default one qubit walks at a time."""
    if route is None:
        route = routes.one_by_one(J, n)
    qc = QuantumCircuit(n)
    for U, v in J.items():
        if len(U) == 1:
            qc.rz(2.0 * angle * v, U[0])
    for c, t, U in routes.visit(route, n, J):
        qc.cx(c, t)
        if U is not None:
            qc.rz(2.0 * angle * J[U], t)
    return qc


def qaoa_circuit(J, n, gammas, betas):
    """QAOA circuit without measurements."""
    route = routes.one_by_one(J, n)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas):
        qc.compose(cost_layer(J, n, gamma, route), inplace=True)
        qc.rx(2.0 * beta, range(n))
    return qc


def count(qc):
    """CNOT gates and two-qubit depth after compilation at the highest optimization
    level of Qiskit; any qubit can interact with any other."""
    t = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1)
    return dict(cnot=int(t.count_ops().get('cx', 0)),
                depth=int(t.depth(lambda g: g.operation.num_qubits == 2)))


def resources(J, n, route):
    """Resources of one compiled cost layer. All couplings are set to one, because
    the compiler deletes rotations with very small angles."""
    return dict(qubits=n, terms=sum(len(U) > 1 for U in J),
                **count(cost_layer(dict.fromkeys(J, 1.0), n, 0.1, route)))
