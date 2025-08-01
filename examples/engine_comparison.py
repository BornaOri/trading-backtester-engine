"""
Example demonstrating how to choose between different backtesting engines.

The trading-backtester provides two engines:
1. BacktestEngine - Simple engine with customizable fixed position sizing
2. RealisticBacktestEngine - Advanced engine with volatility-based position sizing
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
from backtester.data.data_loader import load_yahoo_data
from backtester.strategies.ma_crossover import MovingAverageCrossover
from backtester.metrics.performance import calculate_performance_metrics

# Import both engines
from backtester.engine.backtest_engine import BacktestEngine
from backtester.engine.realistic_backtest_engine import RealisticBacktestEngine


def run_comparison():
    """Compare results from both engines."""
    
    # Load data
    symbol = 'AAPL'
    data = load_yahoo_data(symbol, 
                          datetime.now() - timedelta(days=365), 
                          datetime.now())
    
    # Create strategy
    strategy = MovingAverageCrossover(short_window=20, long_window=50)
    
    print("=" * 70)
    print("BACKTESTING ENGINE COMPARISON")
    print("=" * 70)
    
    # 1. BASIC ENGINE - Simple position sizing
    print("\n1. BASIC ENGINE (Simple Fixed Position Sizing)")
    print("-" * 50)
    
    # Example 1a: Use all capital (default)
    basic_engine_full = BacktestEngine(
        initial_capital=10000,
        position_size=1.0  # Use 100% of capital
    )
    results_basic_full = basic_engine_full.run(strategy, data)
    metrics_basic_full = calculate_performance_metrics(results_basic_full)
    
    print(f"Position Size: 100% of capital")
    print(f"Total Return: {metrics_basic_full['total_return']:.2%}")
    print(f"Max Drawdown: {metrics_basic_full['max_drawdown']:.2%}")
    
    # Example 1b: Use only 50% of capital per trade
    basic_engine_half = BacktestEngine(
        initial_capital=10000,
        position_size=0.5,  # Use only 50% of capital
        commission_rate=0.001,  # Add 0.1% commission
        slippage_rate=0.0005   # Add 0.05% slippage
    )
    results_basic_half = basic_engine_half.run(strategy, data)
    metrics_basic_half = calculate_performance_metrics(results_basic_half)
    
    print(f"\nPosition Size: 50% of capital (with costs)")
    print(f"Total Return: {metrics_basic_half['total_return']:.2%}")
    print(f"Max Drawdown: {metrics_basic_half['max_drawdown']:.2%}")
    
    # 2. REALISTIC ENGINE - Dynamic volatility-based sizing
    print("\n\n2. REALISTIC ENGINE (Dynamic Volatility-Based Sizing)")
    print("-" * 50)
    
    realistic_engine = RealisticBacktestEngine(
        initial_capital=10000,
        commission_rate=0.001,  # 0.1% commission
        slippage_rate=0.0005,   # 0.05% slippage
        max_position_size=0.95  # Max 95% of capital
    )
    results_realistic = realistic_engine.run(strategy, data)
    metrics_realistic = calculate_performance_metrics(results_realistic)
    
    print(f"Position Size: Dynamic (based on volatility)")
    print(f"Total Return: {metrics_realistic['total_return']:.2%}")
    print(f"Max Drawdown: {metrics_realistic['max_drawdown']:.2%}")
    print(f"Number of Trades: {results_realistic.attrs['summary']['number_of_trades']}")
    print(f"Total Commission: ${results_realistic.attrs['summary']['total_commission']:.2f}")
    
    # Summary comparison
    print("\n" + "=" * 70)
    print("WHICH ENGINE SHOULD YOU USE?")
    print("=" * 70)
    print("""
Basic Engine:
- Best for: Beginners, simple strategies, testing position size impact
- Features: Fixed position sizing, optional costs
- Use when: You want full control over position sizing

Realistic Engine:  
- Best for: Advanced users, realistic simulations
- Features: Dynamic position sizing based on volatility, mandatory costs
- Use when: You want to simulate real-world trading conditions
    """)


def example_basic_usage():
    """Show simple usage of basic engine."""
    print("\n" + "=" * 70)
    print("BASIC ENGINE - SIMPLE EXAMPLE")
    print("=" * 70)
    
    # This is the simplest way to run a backtest
    from backtester.engine.backtest_engine import BacktestEngine
    
    # Load your data
    data = load_yahoo_data('MSFT', '2024-01-01', '2024-12-31')
    
    # Choose your strategy
    strategy = MovingAverageCrossover(short_window=10, long_window=30)
    
    # Run backtest with different position sizes
    for position_pct in [0.25, 0.50, 0.75, 1.0]:
        engine = BacktestEngine(
            initial_capital=10000,
            position_size=position_pct
        )
        results = engine.run(strategy, data)
        final_value = results['total'].iloc[-1]
        print(f"Position Size: {position_pct*100}% -> Final Value: ${final_value:,.2f}")


if __name__ == "__main__":
    # Run the comparison
    run_comparison()
    
    # Show basic usage example
    example_basic_usage()
