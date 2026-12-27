"""Test suite. Run with `pytest` or directly with `python tests/test_checks.py`."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from hqportfolio import checks  # noqa: E402


def pytest_generate_tests(metafunc):
    metafunc.parametrize('name', list(checks.ALL))


def test_module(name):
    checks.ALL[name]()


if __name__ == '__main__':
    for name, check in checks.ALL.items():
        t0 = time.time()
        check()
        print(f'ok  {name:15s} {time.time() - t0:5.1f} s   {check.__doc__.split(chr(10))[0]}')
    print('all checks passed')
