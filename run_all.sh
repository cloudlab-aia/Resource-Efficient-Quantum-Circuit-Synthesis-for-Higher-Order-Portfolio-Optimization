#!/usr/bin/env bash
# Reproduce every result, table and figure of the paper.
#   ./run_all.sh          full run (a little over half an hour on 12 logical cores)
#   ./run_all.sh --quick  smoke run on two universes (about a minute);
#                         writes results_quick/ and no figures
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
[ "${1:-}" = "--quick" ] && export HQP_QUICK=1
python3 tests/test_checks.py
for name in scaling quality rules moments; do
  echo "== $name"
  python3 "experiments/$name.py"
done
if [ -z "${HQP_QUICK:-}" ]; then
  python3 make_tables.py
  python3 make_figures.py
fi
