"""
Simple example demonstrating a moving average crossover backtest.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# ============================================================================
# CONFIGURATION - CHANGE SETTINGS HERE
# ============================================================================

# 1. CHOOSE YOUR STRATEGY
# Available options: "ma_crossover", "bollinger_bands", "rsi", "rsi_mean_reversion"
STRATEGY_TYPE = "bollinger_bands"  # <- CHANGE THIS TO USE DIFFERENT STRATEGIES

# 2. CHOOSE YOUR ENGINE TYPE: "basic" or "realistic"
ENGINE_TYPE = "basic"  # <- CHANGE THIS TO "realistic" FOR ADVANCED MODE

# 3. POSITION SIZING (only used for basic engine)
POSITION_SIZE = 1.0  # 1.0 = 100% of capital, 0.5 = 50% of capital

# 4. TRANSACTION COSTS (optional for basic, always on for realistic)
COMMISSION_RATE = 0.001  # 0.001 = 0.1% per trade
SLIPPAGE_RATE = 0.0005   # 0.0005 = 0.05% market impact

# 5. STRATEGY-SPECIFIC PARAMETERS
# Moving Average Crossover
MA_SHORT_WINDOW = 20
MA_LONG_WINDOW = 50

# Bollinger Bands
BB_WINDOW = 20
BB_NUM_STD = 2.0

# RSI
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# ============================================================================
# IMPORTS (Don't change these)
# ============================================================================

# Import our backtester components
from backtester.data.data_loader import load_yahoo_data, load_csv
from backtester.metrics.performance import calculate_performance_metrics
from backtester.visualization.plots import (
    plot_equity_curve, 
    plot_strategy_performance,
    plot_performance_summary
)

# Import all available strategies
from backtester.strategies.ma_crossover import MovingAverageCrossover, ExponentialMAcrossover
from backtester.strategies.bollinger_bands_strategy import BollingerBandsStrategy
from backtester.strategies.rsi_strategy import RSIStrategy, RSIMeanReversionStrategy

# Import the appropriate engine based on configuration
if ENGINE_TYPE.lower() == "basic":
    from backtester.engine.backtest_engine import BacktestEngine
elif ENGINE_TYPE.lower() == "realistic":
    from backtester.engine.realistic_backtest_engine import RealisticBacktestEngine
else:
    raise ValueError(f"Unknown engine type: {ENGINE_TYPE}. Use 'basic' or 'realistic'")


def main():
    """Run a simple moving average crossover backtest."""
    
    # Configuration
    symbol = 'AAPL'  # Apple stock
    start_date = datetime.now() - timedelta(days=365*2)  # 2 years ago
    end_date = datetime.now()
    initial_capital = 10000
    
    # Short and long moving average periods
    short_window = 20
    long_window = 50
    
    print(f"Running backtest for {symbol}")
    print(f"Period: {start_date.date()} to {end_date.date()}")
    print(f"Initial capital: ${initial_capital:,}")
    
    # Load data
    print("\nLoading data...")
    try:
        # Try to load from Yahoo Finance
        data = load_yahoo_data(symbol, start_date, end_date)
        print(f"Loaded {len(data)} days of data")
    except Exception as e:
        print(f"Error loading data from Yahoo: {e}")
        # Try to load from CSV if available
        csv_path = 'sample_data.csv'
        if os.path.exists(csv_path):
            print(f"Loading from {csv_path}...")
            data = load_csv(csv_path)
        else:
            print("No data available. Please check your internet connection.")
            return
    
    # Initialize strategy based on configuration
    print(f"\nInitializing {STRATEGY_TYPE} strategy...")
    
    if STRATEGY_TYPE.lower() == "ma_crossover":
        strategy = MovingAverageCrossover(
            short_window=MA_SHORT_WINDOW,
            long_window=MA_LONG_WINDOW
        )
        strategy_name = f"MA Crossover ({MA_SHORT_WINDOW}/{MA_LONG_WINDOW})"
        
    elif STRATEGY_TYPE.lower() == "bollinger_bands":
        strategy = BollingerBandsStrategy(
            window=BB_WINDOW,
            num_std_dev=BB_NUM_STD
        )
        strategy_name = f"Bollinger Bands ({BB_WINDOW}, {BB_NUM_STD}σ)"
        
    elif STRATEGY_TYPE.lower() == "rsi":
        strategy = RSIStrategy(
            period=RSI_PERIOD,
            oversold=RSI_OVERSOLD,
            overbought=RSI_OVERBOUGHT
        )
        strategy_name = f"RSI ({RSI_PERIOD})"
        
    elif STRATEGY_TYPE.lower() == "rsi_mean_reversion":
        strategy = RSIMeanReversionStrategy(
            period=RSI_PERIOD,
            entry_threshold=RSI_OVERSOLD,
            exit_threshold=50.0
        )
        strategy_name = f"RSI Mean Reversion ({RSI_PERIOD})"
        
    else:
        raise ValueError(f"Unknown strategy type: {STRATEGY_TYPE}")
    
    print(f"Strategy: {strategy_name}")
    
    # Run backtest
    print(f"Running backtest with {ENGINE_TYPE} engine...")
    
    # Create engine based on configuration
    if ENGINE_TYPE.lower() == "basic":
        engine = BacktestEngine(
            initial_capital=initial_capital,
            position_size=POSITION_SIZE,
            commission_rate=COMMISSION_RATE if COMMISSION_RATE > 0 else 0,
            slippage_rate=SLIPPAGE_RATE if SLIPPAGE_RATE > 0 else 0
        )
        print(f"Position size: {POSITION_SIZE*100:.0f}% of capital")
    else:  # realistic
        engine = RealisticBacktestEngine(
            initial_capital=initial_capital,
            commission_rate=COMMISSION_RATE,
            slippage_rate=SLIPPAGE_RATE
        )
        print("Using dynamic volatility-based position sizing")
    
    results = engine.run(strategy, data)
    
    # Calculate performance metrics
    print("\nCalculating performance metrics...")
    metrics = calculate_performance_metrics(results)
    
    # Print summary
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    print(f"Total Return: {metrics['total_return']:.2%}")
    print(f"Annual Return: {metrics['annual_return']:.2%}")
    print(f"Annual Volatility: {metrics['annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Win Rate: {metrics['win_rate']:.1f}%")
    print(f"Best Day: {metrics['best_day']:.2%}")
    print(f"Worst Day: {metrics['worst_day']:.2%}")
    print("="*50)
    
    # Generate visualizations
    print("\nGenerating plots...")
    
    # Get signals for visualization
    signals = strategy.generate_signals(data)
    
    # Create all figures first
    fig1 = plot_equity_curve(results, title=f"{symbol} - {strategy_name} Equity Curve")
    fig2 = plot_strategy_performance(
        data, 
        signals, 
        results,
        strategy_name=f"{symbol} - {strategy_name}"
    )
    fig3 = plot_performance_summary(metrics)
    
    # Show all plots at once (non-blocking)
    plt.show(block=False)
    
    # Keep plots open
    print("\nPlots are now displayed. Press Enter to close all plots and continue...")
    input()
    plt.close('all')
    
    print("\nBacktest complete!")
    
    # Optional: Save results to CSV
    save_results = input("\nSave results to CSV? (y/n): ")
    if save_results.lower() == 'y':
        results_filename = f"{symbol}_backtest_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results.to_csv(results_filename)
        print(f"Results saved to {results_filename}")


if __name__ == "__main__":
    main()

"""
Simple example demonstrating a moving average crossover backtest.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# ============================================================================
# CONFIGURATION - CHANGE SETTINGS HERE
# ============================================================================

# 1. CHOOSE YOUR STRATEGY
# Available options: "ma_crossover", "bollinger_bands", "rsi", "rsi_mean_reversion"
STRATEGY_TYPE = "bollinger_bands"  # <- CHANGE THIS TO USE DIFFERENT STRATEGIES

# 2. CHOOSE YOUR ENGINE TYPE: "basic" or "realistic"
ENGINE_TYPE = "basic"  # <- CHANGE THIS TO "realistic" FOR ADVANCED MODE

# 3. POSITION SIZING (only used for basic engine)
POSITION_SIZE = 1.0  # 1.0 = 100% of capital, 0.5 = 50% of capital

# 4. TRANSACTION COSTS (optional for basic, always on for realistic)
COMMISSION_RATE = 0.001  # 0.001 = 0.1% per trade
SLIPPAGE_RATE = 0.0005   # 0.0005 = 0.05% market impact

# 5. STRATEGY-SPECIFIC PARAMETERS
# Moving Average Crossover
MA_SHORT_WINDOW = 20
MA_LONG_WINDOW = 50

# Bollinger Bands
BB_WINDOW = 20
BB_NUM_STD = 2.0

# RSI
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# ============================================================================
# IMPORTS (Don't change these)
# ============================================================================

# Import our backtester components
from backtester.data.data_loader import load_yahoo_data, load_csv
from backtester.metrics.performance import calculate_performance_metrics
from backtester.visualization.plots import (
    plot_equity_curve, 
    plot_strategy_performance,
    plot_performance_summary
)

# Import all available strategies
from backtester.strategies.ma_crossover import MovingAverageCrossover, ExponentialMAcrossover
from backtester.strategies.bollinger_bands_strategy import BollingerBandsStrategy
from backtester.strategies.rsi_strategy import RSIStrategy, RSIMeanReversionStrategy

# Import the appropriate engine based on configuration
if ENGINE_TYPE.lower() == "basic":
    from backtester.engine.backtest_engine import BacktestEngine
elif ENGINE_TYPE.lower() == "realistic":
    from backtester.engine.realistic_backtest_engine import RealisticBacktestEngine
else:
    raise ValueError(f"Unknown engine type: {ENGINE_TYPE}. Use 'basic' or 'realistic'")


def main():
    """Run a simple moving average crossover backtest."""
    
    # Configuration
    symbol = 'AAPL'  # Apple stock
    start_date = datetime.now() - timedelta(days=365*2)  # 2 years ago
    end_date = datetime.now()
    initial_capital = 10000
    
    # Short and long moving average periods
    short_window = 20
    long_window = 50
    
    print(f"Running backtest for {symbol}")
    print(f"Period: {start_date.date()} to {end_date.date()}")
    print(f"Initial capital: ${initial_capital:,}")
    
    # Load data
    print("\nLoading data...")
    try:
        # Try to load from Yahoo Finance
        data = load_yahoo_data(symbol, start_date, end_date)
        print(f"Loaded {len(data)} days of data")
    except Exception as e:
        print(f"Error loading data from Yahoo: {e}")
        # Try to load from CSV if available
        csv_path = 'sample_data.csv'
        if os.path.exists(csv_path):
            print(f"Loading from {csv_path}...")
            data = load_csv(csv_path)
        else:
            print("No data available. Please check your internet connection.")
            return
    
    # Initialize strategy based on configuration
    print(f"\nInitializing {STRATEGY_TYPE} strategy...")
    
    if STRATEGY_TYPE.lower() == "ma_crossover":
        strategy = MovingAverageCrossover(
            short_window=MA_SHORT_WINDOW,
            long_window=MA_LONG_WINDOW
        )
        strategy_name = f"MA Crossover ({MA_SHORT_WINDOW}/{MA_LONG_WINDOW})"
        
    elif STRATEGY_TYPE.lower() == "bollinger_bands":
        strategy = BollingerBandsStrategy(
            window=BB_WINDOW,
            num_std_dev=BB_NUM_STD
        )
        strategy_name = f"Bollinger Bands ({BB_WINDOW}, {BB_NUM_STD}σ)"
        
    elif STRATEGY_TYPE.lower() == "rsi":
        strategy = RSIStrategy(
            period=RSI_PERIOD,
            oversold=RSI_OVERSOLD,
            overbought=RSI_OVERBOUGHT
        )
        strategy_name = f"RSI ({RSI_PERIOD})"
        
    elif STRATEGY_TYPE.lower() == "rsi_mean_reversion":
        strategy = RSIMeanReversionStrategy(
            period=RSI_PERIOD,
            entry_threshold=RSI_OVERSOLD,
            exit_threshold=50.0
        )
        strategy_name = f"RSI Mean Reversion ({RSI_PERIOD})"
        
    else:
        raise ValueError(f"Unknown strategy type: {STRATEGY_TYPE}")
    
    print(f"Strategy: {strategy_name}")
    
    # Run backtest
    print(f"Running backtest with {ENGINE_TYPE} engine...")
    
    # Create engine based on configuration
    if ENGINE_TYPE.lower() == "basic":
        engine = BacktestEngine(
            initial_capital=initial_capital,
            position_size=POSITION_SIZE,
            commission_rate=COMMISSION_RATE if COMMISSION_RATE > 0 else 0,
            slippage_rate=SLIPPAGE_RATE if SLIPPAGE_RATE > 0 else 0
        )
        print(f"Position size: {POSITION_SIZE*100:.0f}% of capital")
    else:  # realistic
        engine = RealisticBacktestEngine(
            initial_capital=initial_capital,
            commission_rate=COMMISSION_RATE,
            slippage_rate=SLIPPAGE_RATE
        )
        print("Using dynamic volatility-based position sizing")
    
    results = engine.run(strategy, data)
    
    # Calculate performance metrics
    print("\nCalculating performance metrics...")
    metrics = calculate_performance_metrics(results)
    
    # Print summary
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    print(f"Total Return: {metrics['total_return']:.2%}")
    print(f"Annual Return: {metrics['annual_return']:.2%}")
    print(f"Annual Volatility: {metrics['annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Win Rate: {metrics['win_rate']:.1f}%")
    print(f"Best Day: {metrics['best_day']:.2%}")
    print(f"Worst Day: {metrics['worst_day']:.2%}")
    print("="*50)
    
    # Generate visualizations
    print("\nGenerating plots...")
    
    # Get signals for visualization
    signals = strategy.generate_signals(data)
    
    # Create all figures first
    fig1 = plot_equity_curve(results, title=f"{symbol} - {strategy_name} Equity Curve")
    fig2 = plot_strategy_performance(
        data, 
        signals, 
        results,
        strategy_name=f"{symbol} - {strategy_name}"
    )
    fig3 = plot_performance_summary(metrics)
    
    # Show all plots at once (non-blocking)
    plt.show(block=False)
    
    # Keep plots open
    print("\nPlots are now displayed. Press Enter to close all plots and continue...")
    input()
    plt.close('all')
    
    print("\nBacktest complete!")
    
    # Optional: Save results to CSV
    save_results = input("\nSave results to CSV? (y/n): ")
    if save_results.lower() == 'y':
        results_filename = f"{symbol}_backtest_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results.to_csv(results_filename)
        print(f"Results saved to {results_filename}")


if __name__ == "__main__":
    main()
