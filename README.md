# Resource-Efficient Quantum Circuit Synthesis for Higher-Order Portfolio Optimization

Code of the article *Resource-Efficient Quantum Circuit Synthesis for Higher-Order Portfolio Optimization*.

The package selects whole numbers of shares that maximize a fourth-order utility
(mean, variance, skewness and kurtosis) within a budget. Every decision bit is one
qubit and every product of bits is a plaquette, so no auxiliary qubits are needed.
A QAOA circuit proposes portfolios; classical code filters and improves them. All
quantum results are exact, noise-free simulations.

## Run it

With Python 3.14 on Linux or macOS:

    pip install -r requirements.txt
    python tests/test_checks.py                     # tests, a few seconds
    python -m hqportfolio.workflow KO MSFT PFE XOM  # one complete example
    ./run_all.sh --quick                            # every experiment on two universes
    ./run_all.sh                                    # everything in the paper

or in a container, on any system:

    docker build -t hqportfolio .
    docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" hqportfolio

The full run takes a little over half an hour on 12 logical cores and rewrites `results/` and `figures/`. A large part of
it goes into compiling the circuits with 48 bits. `HQP_WORKERS` sets the number of
processes. The stored results were produced with the versions in
`requirements.txt`; other versions may change the last digits of the QAOA results.
The figures use Arial if it is installed, or if `HQP_FONTS` names a folder with its
.ttf files, and DejaVu Sans otherwise.

## Compare both representations

    from hqportfolio import circuit, model, representation, routes

    portfolio = model.make_instance(['KO', 'MSFT', 'PFE', 'XOM'], bmax=2)
    cost, n = portfolio.poly, portfolio.n               # cost is {bits: coefficient}

    J, _ = representation.to_ising(cost)                # plaquettes
    print(circuit.resources(J, n, routes.one_by_one(J, n)))

    pairs, m = representation.quadratize(cost, n)       # usual alternative
    J, _ = representation.to_ising(pairs)
    print(circuit.resources(J, m, routes.by_layers(J, m)))

Any other cost with products of up to four bits can take the place of `cost`.

## Contents

| Path | Purpose |
|---|---|
| `hqportfolio/data.py` | M1: prices, returns, random asset universes |
| `hqportfolio/model.py` | M2: co-moments, bits per asset, cost polynomial, rules |
| `hqportfolio/representation.py` | M2: plaquettes, quadratized form |
| `hqportfolio/routes.py` | M3: order of the plaquettes (Sect. 3.4) |
| `hqportfolio/circuit.py` | M3: cost layer, QAOA circuit, compiled resources (Qiskit) |
| `hqportfolio/qaoa.py` | M3: exact simulation and angle training (NumPy, SciPy) |
| `hqportfolio/decision.py` | M4: budget filter, utility, improvement, baselines, measures |
| `hqportfolio/workflow.py` | M1 to M4 for one universe |
| `hqportfolio/checks.py` | tests: every module against an independent computation |
| `experiments/*.py` | the experiments; each script writes one file in `results/` |
| `make_tables.py` | prints the tables and the numbers quoted in the text, from `results/` |
| `make_figures.py` | draws the figures, from `results/` |
| `data/prices_2024.csv` | daily closing prices of 24 US stocks, 2024 |
| `data/download_prices.py` | downloads the prices again and compares them with the stored file |

| Script | Section | Tables and figures |
|---|---|---|
| `scaling.py` | 5.1 | Table 1, Fig. 3 |
| `quality.py` | 5.2, 5.4 | Fig. 4 |
| `rules.py` | 5.3 | Fig. 5 |
| `moments.py` | 5.4 | Table 2, Table 3 |

In the code, the sequential version of the circuit is `one_by_one` and the parallel
version is `halves`.

## Conventions

Bit `a` of a basis index is qubit `a`, and the spin of bit `y` is `s = 1 - 2y`, as
in Qiskit. A cost is a dictionary from tuples of bits to coefficients. Every
random choice has a fixed seed.

## Data

Prices come from Yahoo Finance. They are adjusted for splits but not for
dividends. They are included only so that the results can be checked; Yahoo's
terms of use apply to them.

## License

[To be chosen by the authors before publication.]
