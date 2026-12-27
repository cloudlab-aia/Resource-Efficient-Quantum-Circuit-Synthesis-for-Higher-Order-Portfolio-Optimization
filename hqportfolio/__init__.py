"""Hybrid quantum-classical workflow for higher-order portfolio optimization.

Modules, in workflow order (Fig. 1 of the paper):
  data            M1  prices, returns and random asset universes
  model           M2  co-moments, bits per asset, cost polynomial, rules
  representation  M2  Ising form, quadratized form
  routes          M3  order of the plaquettes, about one CNOT gate each
  circuit         M3  plaquette cost layer and compilation (Qiskit)
  qaoa            M3  exact QAOA simulation and training (NumPy)
  decision        M4  feasible set, utility, improvement, baselines, measures

Bit convention everywhere: bit a of basis index i is (i >> a) & 1, and the
spin of bit y is z = 1 - 2y (Qiskit's little-endian convention).
"""
