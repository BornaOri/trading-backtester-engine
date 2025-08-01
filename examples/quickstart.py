"""
Quickstart Example - Your first backtest in under 5 minutes!

This example shows the absolute basics of running a backtest.
Perfect for getting started quickly.
"""

from backtester import create_engine
from backtester.data.data_loader import load_yahoo_data
from backtester.strategies.ma_crossover import MovingAverageCrossover

# Step 1: Get some data (let's use Apple stock from 2023)
print("Loading Apple stock data...")
data = load_yahoo_data('AAPL', '2023-01-01', '2023-12-31')

# Step 2: Pick a strategy (moving average crossover is a classic)
strategy = MovingAverageCrossover(short_window=10, long_window=30)

# Step 3: Create an engine (let's start with the basic one)
engine = create_engine(
    "basic",
    initial_capital=10000,
    position_size=0.5  # Use 50% of our money per trade
)

# Step 4: Run it!
print("\nRunning backtest...")
results = engine.run(strategy, data)

# Step 5: See how we did
final_value = results['total'].iloc[-1]
returns = (final_value / 10000 - 1) * 100

print(f"\nResults:")
print(f"Started with: $10,000")
print(f"Ended with: ${final_value:,.2f}")
print(f"Return: {returns:.1f}%")

# Pro tip: Check if the realistic engine gives different results
print("\n" + "="*50)
print("Now let's try the realistic engine...")

realistic_engine = create_engine("realistic", initial_capital=10000)
realistic_results = realistic_engine.run(strategy, data)

realistic_final = realistic_results['total'].iloc[-1]
realistic_returns = (realistic_final / 10000 - 1) * 100

print(f"\nRealistic Results (with fees and slippage):")
print(f"Ended with: ${realistic_final:,.2f}")
print(f"Return: {realistic_returns:.1f}%")
print(f"\nDifference due to trading costs: ${final_value - realistic_final:,.2f}")
