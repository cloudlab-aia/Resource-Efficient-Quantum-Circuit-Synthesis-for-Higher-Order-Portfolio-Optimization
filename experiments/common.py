"""Helpers shared by the experiments: parallel execution, result files, tests.

Set HQP_QUICK=1 to run every experiment on two universes only (about a minute
in total, written to results_quick/). Quick results are not those of the paper.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # one thread per worker process

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

QUICK = os.environ.get('HQP_QUICK') == '1'
RESULTS = os.path.join(ROOT, 'results_quick' if QUICK else 'results')
WORKERS = int(os.environ.get('HQP_WORKERS', min(12, os.cpu_count() or 1)))


def universes(count, first):
    """Seeds of `count` random universes (2 in quick mode)."""
    return [first + k for k in range(min(count, 2) if QUICK else count)]


def parallel(func, tasks, pool=Pool):
    """Ordered results of func over the tasks, computed by a pool of processes (or threads)."""
    t0 = time.time()
    with pool(min(WORKERS, len(tasks))) as workers:
        out = workers.map(func, tasks, chunksize=1)
    print(f'{func.__name__}: {len(tasks)} tasks, {time.time() - t0:.0f} s', flush=True)
    return out


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name + '.json'), 'w') as fh:
        json.dump(obj, fh, indent=1, default=_plain)
    print(f'saved {name}.json', flush=True)


def load(name):
    with open(os.path.join(RESULTS, name + '.json')) as fh:
        return json.load(fh)


def paired_p(a, b):
    """Two-sided Wilcoxon signed-rank p-value; 1 when the samples coincide."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 1.0 if np.allclose(a, b) else float(wilcoxon(a, b).pvalue)
