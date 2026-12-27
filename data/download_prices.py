"""Rebuild prices_2024.csv from Yahoo Finance.

    python data/download_prices.py            compare with the stored file
    python data/download_prices.py --write    overwrite the stored file

The table holds daily closing prices of 2024, adjusted for splits but not for
dividends. Yahoo adjusts past prices again after every new split, so a later
download may differ from the stored file by a constant factor per stock.
"""
import csv
import datetime
import json
import os
import sys
import time
import urllib.request

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prices_2024.csv')
URL = ('https://query1.finance.yahoo.com/v8/finance/chart/{}'
       '?period1=1704067200&period2=1735689600&interval=1d')      # 2024-01-01 to 2024-12-31


def closing_prices(ticker):
    """{date: closing price} for one ticker."""
    request = urllib.request.Request(URL.format(ticker), headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=30) as reply:
        result = json.load(reply)['chart']['result'][0]
    offset = result['meta']['gmtoffset']
    days = [datetime.datetime.fromtimestamp(t + offset, datetime.timezone.utc).date().isoformat()
            for t in result['timestamp']]
    return dict(zip(days, result['indicators']['quote'][0]['close']))


def main():
    with open(FILE, newline='') as fh:
        stored = list(csv.DictReader(fh))
    tickers = [k for k in stored[0] if k != 'date']
    prices = {}
    for ticker in tickers:
        prices[ticker] = closing_prices(ticker)
        time.sleep(0.5)
    if '--write' in sys.argv:
        with open(FILE, 'w', newline='') as fh:
            writer = csv.writer(fh, lineterminator='\n')
            writer.writerow(['date'] + tickers)
            for row in stored:
                writer.writerow([row['date']] + [repr(prices[t][row['date']]) for t in tickers])
        print('written', FILE)
        return
    for ticker in tickers:
        ratio = [prices[ticker][row['date']] / float(row[ticker]) for row in stored]
        print(f'{ticker:5s} downloaded / stored: {min(ratio):.6f} to {max(ratio):.6f}')


if __name__ == '__main__':
    main()
