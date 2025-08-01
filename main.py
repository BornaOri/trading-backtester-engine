"""
Trading Strategy Backtester - Main Entry Point
=============================================

This is where you configure and run your backtests.
Everything is clearly labeled so you know exactly what to change.
"""

from backtester import create_engine
from backtester.data.data_loader import load_yahoo_data
from backtester.strategies.ma_crossover import MovingAverageCrossover
from backtester.strategies.rsi_strategy import RSIStrategy
from backtester.strategies.bollinger_bands_strategy import BollingerBandsStrategy


# ==============================================================================
# CONFIGURATION SECTION - Modify these settings to customize your backtest
# ==============================================================================

# 1. DATA SETTINGS - What stock and time period to analyze
TICKER = "AAPL"                     # Stock symbol to backtest
START_DATE = "2023-01-01"           # Start date for historical data
END_DATE = "2024-01-01"             # End date for historical data

# 2. STRATEGY SELECTION - Choose which trading strategy to use
# Uncomment the strategy you want to use (only one at a time)

# Option A: Moving Average Crossover Strategy
STRATEGY = MovingAverageCrossover(short_window=20, long_window=50)

# Option B: RSI Strategy (uncomment to use)
# STRATEGY = RSIStrategy(rsi_period=14, oversold=30, overbought=70)

# Option C: Bollinger Bands Strategy (uncomment to use)
# STRATEGY = BollingerBandsStrategy(period=20, num_std=2)

# 3. ENGINE SELECTION - Choose how realistic you want the simulation
ENGINE_TYPE = "basic"               # Options: "basic" or "realistic"

# 4. CAPITAL AND RISK SETTINGS
INITIAL_CAPITAL = 10000             # Starting money in dollars
POSITION_SIZE = 0.5                 # How much of your money to use per trade (0.5 = 50%)

# 5. TRADING COSTS (only applies to realistic engine)
COMMISSION_RATE = 0.001             # Trading fee (0.001 = 0.1%)
SLIPPAGE_RATE = 0.0005             # Price impact (0.0005 = 0.05%)

# ==============================================================================
# EXECUTION SECTION - Don't modify unless you know what you're doing
# ==============================================================================

def main():
    """Run the backtest with the configured settings."""
    
    print("=" * 60)
    print("TRADING STRATEGY BACKTESTER")
    print("=" * 60)
    print(f"Testing {TICKER} from {START_DATE} to {END_DATE}")
    print(f"Strategy: {STRATEGY.__class__.__name__}")
    print(f"Engine Type: {ENGINE_TYPE}")
    print(f"Initial Capital: ${INITIAL_CAPITAL:,}")
    print("=" * 60)
    
    # Load the data
    print("\nLoading data...")
    data = load_yahoo_data(TICKER, START_DATE, END_DATE)
    print(f"Loaded {len(data)} days of price data")
    
    # Create the engine based on selection
    print(f"\nInitializing {ENGINE_TYPE} engine...")
    if ENGINE_TYPE == "basic":
        engine = create_engine(
            "basic",
            initial_capital=INITIAL_CAPITAL,
            position_size=POSITION_SIZE
        )
    else:
        engine = create_engine(
            "realistic",
            initial_capital=INITIAL_CAPITAL,
            commission_rate=COMMISSION_RATE,
            slippage_rate=SLIPPAGE_RATE
        )
    
    # Run the backtest
    print("\nRunning backtest...")
    results = engine.run(STRATEGY, data)
    
    # Display results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    
    initial_value = INITIAL_CAPITAL
    final_value = results['total'].iloc[-1]
    total_return = (final_value / initial_value - 1) * 100
    
    print(f"Initial Capital: ${initial_value:,.2f}")
    print(f"Final Value: ${final_value:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    
    # Calculate some basic metrics
    returns = results['returns'].dropna()
    if len(returns) > 0:
        sharpe_ratio = (returns.mean() / returns.std()) * (252 ** 0.5) if returns.std() > 0 else 0
        max_drawdown = ((results['total'] - results['total'].expanding().max()) / results['total'].expanding().max()).min() * 100
        
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2f}%")
    
    # Show trade summary if using realistic engine
    if ENGINE_TYPE == "realistic" and hasattr(results, 'attrs') and 'summary' in results.attrs:
        summary = results.attrs['summary']
        print(f"\nTrade Summary:")
        print(f"Number of Trades: {summary['number_of_trades']}")
        print(f"Total Commission Paid: ${summary['total_commission']:.2f}")
        print(f"Commission as % of Capital: {summary['commission_percentage']:.2f}%")
    
    print("\n" + "=" * 60)
    print("Backtest complete! Check the generated plots for visual analysis.")
    print("=" * 60)
    
    # Generate plots
    from backtester.visualization.plot import plot_backtest_results
    plot_backtest_results(data, results, STRATEGY.__class__.__name__)
    
    return results


if __name__ == "__main__":
    results = main()
