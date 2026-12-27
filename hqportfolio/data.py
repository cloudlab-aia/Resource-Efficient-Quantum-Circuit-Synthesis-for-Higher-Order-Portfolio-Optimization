"""M1 - data: closing prices, simple returns and random asset universes."""
import csv
import os
from functools import lru_cache

import numpy as np

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', 'data', 'prices_2024.csv')
EXCLUDED = ('LLY',)     # its price (> 700 USD) would dominate every budget

SECTORS = {
    'AXP': 'Financials', 'JPM': 'Financials',
    'BA': 'Industrials', 'CAT': 'Industrials', 'GE': 'Industrials', 'HON': 'Industrials',
    'CSCO': 'Technology', 'IBM': 'Technology', 'MSFT': 'Technology', 'ORCL': 'Technology',
    'CVX': 'Energy', 'XOM': 'Energy',
    'DIS': 'Communication', 'T': 'Communication',
    'HD': 'Consumer disc.', 'MCD': 'Consumer disc.', 'NKE': 'Consumer disc.',
    'KO': 'Consumer staples', 'PEP': 'Consumer staples', 'PG': 'Consumer staples',
    'WMT': 'Consumer staples',
    'LLY': 'Health care', 'MRK': 'Health care', 'PFE': 'Health care',
}


def read_prices(path):
    """(tickers, prices) of a csv file with one row per day and one column per asset."""
    with open(path, newline='') as fh:
        rows = list(csv.reader(fh))
    prices = np.array([[float(x) for x in row[1:]] for row in rows[1:]])
    if np.isnan(prices).any() or (prices <= 0).any():
        raise ValueError('price table has missing or non-positive values')
    return rows[0][1:], prices


@lru_cache(maxsize=1)
def market():
    """(tickers, prices, returns): prices is days x assets, returns one day shorter."""
    tickers, prices = read_prices(DATA_FILE)
    return tickers, prices, prices[1:] / prices[:-1] - 1.0


def random_universe(r, seed):
    """r tickers drawn uniformly without replacement (reproducible, sorted)."""
    tickers, _, _ = market()
    pool = [t for t in tickers if t not in EXCLUDED]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=r, replace=False).tolist())


def select(names, window=None):
    """(last prices, returns) of the named assets.

    window=(a, b) restricts the returns to days a..b-1 and takes the prices of
    day b, i.e. the first day on which those returns are known."""
    tickers, prices, returns = market()
    cols = [tickers.index(x) for x in names]
    if window is None:
        return prices[-1, cols], returns[:, cols]
    a, b = window
    return prices[min(b, len(prices) - 1), cols], returns[a:b, cols]
