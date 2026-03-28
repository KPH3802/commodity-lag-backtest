# Commodity-Equity Lag Backtest -- EXAMPLE
COMMODITY_TICKERS = {'Crude Oil': 'USO', 'Natural Gas': 'UNG'}
EQUITY_TICKERS = {'Crude Oil': ['XLE', 'XOP', 'CVX', 'XOM', 'COP'], 'Natural Gas': ['EQT', 'RRC', 'AR', 'SWN']}
MOVE_THRESHOLD = 2.0
LAG_PERIODS = [1, 2, 3, 5]
BACKTEST_START = '2018-01-01'
BACKTEST_END = None
RESULTS_DIR = 'results'
