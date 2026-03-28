#!/usr/bin/env python3
"""
Commodity-Equity Lag Backtest
==============================
Tests whether large moves in commodity ETFs (USO, UNG) predict
same-direction moves in related equity ETFs (XLE, XOP, EQT, RRC)
over the following 1-5 trading days.

Hypothesis: When crude oil (USO) makes a large single-day move,
energy equities (XLE, XOP) haven't fully repriced yet and continue
to drift in the same direction over the next 1-3 days.

Signal:
  BULL: commodity ETF day return >= +MOVE_THRESHOLD%
  BEAR: commodity ETF day return <= -MOVE_THRESHOLD%

Forward returns measured on equity tickers at 1, 2, 3, 5 day lags.

Usage:
  python3 commodity_lag_backtest.py              # Full backtest
  python3 commodity_lag_backtest.py --threshold 3  # Larger moves only
  python3 commodity_lag_backtest.py --export     # Save CSV
"""

import sys
import argparse
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import yfinance as yf
from scipy import stats

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / cfg.RESULTS_DIR


# ---------------------------------------------------------------------------
# Price loading
# ---------------------------------------------------------------------------

def load_prices(ticker, start, end=None):
    """Load daily adjusted close prices via yfinance."""
    end = end or datetime.today().strftime('%Y-%m-%d')
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if data is None or data.empty:
        return None
    s = data['Close'].squeeze().dropna()
    s.index = pd.to_datetime(s.index)
    return s


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def find_large_moves(prices, threshold):
    """Find days where the commodity ETF moved >= threshold %."""
    daily_ret = prices.pct_change().dropna() * 100
    bull_dates = daily_ret[daily_ret >= threshold].index.tolist()
    bear_dates = daily_ret[daily_ret <= -threshold].index.tolist()
    return bull_dates, bear_dates, daily_ret


# ---------------------------------------------------------------------------
# Forward return calculation
# ---------------------------------------------------------------------------

def compute_lag_returns(signal_dates, signal_direction, equity_prices, lag_periods):
    """
    For each signal date, compute equity return over next N days.
    signal_direction: +1 = bull (commodity up, expect equity up)
                     -1 = bear (commodity down, expect equity down)
    """
    trades = []
    eq_dates = equity_prices.index

    for sig_date in signal_dates:
        # Entry: next trading day after signal
        future = eq_dates[eq_dates > sig_date]
        if len(future) < max(lag_periods) + 1:
            continue

        entry_date = future[0]
        entry_price = equity_prices[entry_date]

        trade = {
            'signal_date': sig_date,
            'entry_date': entry_date,
            'signal': 'BULL' if signal_direction == 1 else 'BEAR',
            'entry_price': entry_price,
        }

        for lag in lag_periods:
            if lag >= len(future):
                trade[f'ret_{lag}d'] = np.nan
                continue
            exit_date = future[lag - 1]
            exit_price = equity_prices[exit_date]
            raw_ret = (exit_price - entry_price) / entry_price
            # Direction: BULL expects equity up (+), BEAR expects equity down (-)
            ret = raw_ret * signal_direction
            trade[f'ret_{lag}d'] = ret

        trades.append(trade)

    return pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# Statistics & reporting
# ---------------------------------------------------------------------------

def compute_stats(rets):
    rets = rets.dropna()
    if len(rets) < 10:
        return dict(n=len(rets), alpha=np.nan, win_rate=np.nan, t_stat=np.nan, p_value=np.nan)
    t, p = stats.ttest_1samp(rets, 0)
    return dict(n=len(rets), alpha=rets.mean(), win_rate=(rets > 0).mean(), t_stat=t, p_value=p)


def sig_stars(p):
    if pd.isna(p): return ''
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.10: return '*'
    return ''


def print_sep(char='=', w=72):
    print(char * w)


def print_lag_table(commodity, equity_ticker, bull_trades, bear_trades, all_trades, lag_periods):
    print()
    print_sep('-')
    print(f'  {commodity} -> {equity_ticker}')
    bull_n = len(bull_trades)
    bear_n = len(bear_trades)
    print(f'  Signals: {len(all_trades)} total  (Bull: {bull_n}  Bear: {bear_n})')

    for label, subset in [('ALL', all_trades), ('BULL only', bull_trades), ('BEAR only', bear_trades)]:
        if subset.empty:
            continue
        print(f'  {label} ({len(subset)} trades)')
        print(f'  {"Lag":<8} {"N":>5} {"Alpha":>9} {"Win%":>8} {"t-stat":>8} {"p-val":>8}  Sig')
        print('  ' + '-' * 55)
        for lag in lag_periods:
            col = f'ret_{lag}d'
            if col not in subset.columns:
                continue
            s = compute_stats(subset[col])
            if pd.isna(s['alpha']):
                print(f'  {lag}d{"":<6} {int(s["n"]):>5} {"--":>9}')
            else:
                stars = sig_stars(s['p_value'])
                print(
                    f'  {lag}d{"":<6} {int(s["n"]):>5} '
                    f'{s["alpha"]:>+8.2%} {s["win_rate"]:>8.1%} '
                    f'{s["t_stat"]:>8.2f} {s["p_value"]:>8.4f}  {stars}'
                )
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='Commodity-Equity Lag Backtest')
    parser.add_argument('--threshold', type=float, default=cfg.MOVE_THRESHOLD,
                        help=f'Single-day move threshold %% (default: {cfg.MOVE_THRESHOLD})')
    parser.add_argument('--export', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()

    print()
    print_sep()
    print('  COMMODITY-EQUITY LAG BACKTEST')
    print(f'  Run date:   {datetime.today().strftime("%Y-%m-%d")}')
    print(f'  Threshold:  commodity single-day move >= +/-{args.threshold:.1f}%')
    print(f'  Hypothesis: equity lags commodity by 1-{max(cfg.LAG_PERIODS)} trading days')
    print(f'  Lag periods: {cfg.LAG_PERIODS} days')
    print_sep()

    start = cfg.BACKTEST_START
    end = cfg.BACKTEST_END or datetime.today().strftime('%Y-%m-%d')
    # Load a bit earlier for warmup
    price_start = (pd.to_datetime(start) - timedelta(days=10)).strftime('%Y-%m-%d')

    all_export = []

    for commodity, commodity_ticker in cfg.COMMODITY_TICKERS.items():
        print(f'\n  Loading {commodity} ({commodity_ticker})...', end=' ', flush=True)
        comm_prices = load_prices(commodity_ticker, price_start, end)
        if comm_prices is None:
            print('FAILED')
            continue
        # Filter to backtest range
        comm_prices = comm_prices[comm_prices.index >= start]
        print(f'{len(comm_prices)} days')

        bull_dates, bear_dates, daily_ret = find_large_moves(comm_prices, args.threshold)
        print(f'  Signals: {len(bull_dates)} bull  {len(bear_dates)} bear  (>= {args.threshold:.1f}% single day)')
        print(f'  Date range: {comm_prices.index.min().date()} to {comm_prices.index.max().date()}')

        print_sep('=')
        print(f'  {commodity.upper()} ({commodity_ticker}) -- EQUITY LAG ANALYSIS')
        print_sep('=')

        equity_tickers = cfg.EQUITY_TICKERS.get(commodity, [])
        for eq_ticker in equity_tickers:
            eq_prices = load_prices(eq_ticker, price_start, end)
            if eq_prices is None:
                print(f'  {eq_ticker}: no price data, skipping')
                continue
            eq_prices = eq_prices[eq_prices.index >= start]

            bull_trades = compute_lag_returns(bull_dates, 1, eq_prices, cfg.LAG_PERIODS)
            bear_trades = compute_lag_returns(bear_dates, -1, eq_prices, cfg.LAG_PERIODS)

            all_trades = pd.concat([bull_trades, bear_trades], ignore_index=True) if not bull_trades.empty or not bear_trades.empty else pd.DataFrame()

            if all_trades.empty:
                continue

            all_trades['commodity'] = commodity
            all_trades['commodity_ticker'] = commodity_ticker
            all_trades['equity_ticker'] = eq_ticker
            all_export.append(all_trades)

            print_lag_table(commodity, eq_ticker, bull_trades, bear_trades, all_trades, cfg.LAG_PERIODS)

    print('  * p<0.10  ** p<0.05  *** p<0.01')

    if args.export and all_export:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(all_export, ignore_index=True)
        ts = datetime.today().strftime('%Y%m%d_%H%M%S')
        out_path = RESULTS_DIR / f'commodity_lag_{ts}.csv'
        combined.to_csv(out_path, index=False)
        print(f'\n  Exported to: {out_path}')


if __name__ == '__main__':
    main()
