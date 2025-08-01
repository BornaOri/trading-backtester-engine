"""
SUPER SIMPLE BACKTESTING EXAMPLE
This shows the easiest way to run backtests with different engines.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Just ONE import for everything!
from backtester import create_engine, Backtester
from backtester.data.data_loader import load_yahoo_data
from backtester.strategies.ma_crossover import MovingAverageCrossover

# Load data
data = load_yahoo_data('AAPL', '2024-01-01', '2024-12-31')

# Create strategy
strategy = MovingAverageCrossover(short_window=20, long_window=50)

print("=" * 60)
print("METHOD 1: Using create_engine() - Choose engine with a string!")
print("=" * 60)

# Basic engine - just specify "basic"
engine1 = create_engine("basic", position_size=0.5)
results1 = engine1.run(strategy, data)
print(f"Basic Engine (50% position): ${results1['total'].iloc[-1]:,.2f}")

# Realistic engine - just specify "realistic"
engine2 = create_engine("realistic")
results2 = engine2.run(strategy, data)
print(f"Realistic Engine: ${results2['total'].iloc[-1]:,.2f}")

print("\n" + "=" * 60)
print("METHOD 2: Using Backtester class - Even easier!")
print("=" * 60)

# Create a backtester with basic engine
backtester = Backtester("basic", initial_capital=10000)

# Run with different position sizes
results = backtester.run(strategy, data, position_size=0.3)
print(f"Basic Engine (30% position): ${results['total'].iloc[-1]:,.2f}")

# Compare multiple position sizes automatically!
print("\nComparing different position sizes:")
comparison = backtester.compare_position_sizes(strategy, data)
for size, metrics in comparison.items():
    print(f"  {size}: Return={metrics['total_return']:.1f}%, Drawdown={metrics['max_drawdown']:.1f}%")

print("\n" + "=" * 60)
print("METHOD 3: Switch engines with one parameter change!")
print("=" * 60)

# Just change the engine type string!
for engine_type in ["basic", "realistic"]:
    engine = create_engine(engine_type, position_size=0.7)
    results = engine.run(strategy, data)
    print(f"{engine_type.capitalize()} Engine: ${results['total'].iloc[-1]:,.2f}")
