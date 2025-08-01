# Trading Strategy Backtester

A professional-grade backtesting framework for evaluating trading strategies on historical market data. Built with clean architecture and extensibility in mind.

## 🎯 Project Overview

This backtester allows quantitative traders and developers to test trading strategies against historical data with realistic market conditions. The framework features two distinct engines:

- **Basic Engine**: Perfect for strategy development and quick testing
- **Realistic Engine**: Includes transaction costs, slippage, and volatility-based position sizing for production-ready simulations

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-github-url>
cd trading-backtester

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Your First Backtest

The easiest way to get started is to run the main script:

```bash
python main.py
```

This will run a Moving Average Crossover strategy on Apple stock for the year 2023.

### 3. Customize Your Backtest

Open `main.py` and modify the clearly marked configuration section:

```python
# 1. Choose your stock and time period
TICKER = "AAPL"                    
START_DATE = "2023-01-01"          
END_DATE = "2024-01-01"            

# 2. Select a trading strategy
STRATEGY = MovingAverageCrossover(short_window=20, long_window=50)

# 3. Pick an engine type
ENGINE_TYPE = "basic"  # or "realistic"

# 4. Set your capital and risk parameters
INITIAL_CAPITAL = 10000
POSITION_SIZE = 0.5  # Use 50% of capital per trade
```

## 📊 Available Strategies

### 1. Moving Average Crossover
Buys when short-term MA crosses above long-term MA, sells on opposite crossover.

### 2. RSI Strategy  
Uses Relative Strength Index to identify overbought/oversold conditions.

### 3. Bollinger Bands
Trades based on price movements relative to statistical bands.

## 🛠️ Project Architecture

```
trading-backtester/
├── main.py                 # Main entry point with configuration
├── backtester/
│   ├── data/              # Data loading and preprocessing
│   ├── strategies/        # Trading strategy implementations
│   ├── engine/            # Backtest execution engines
│   ├── metrics/           # Performance calculations
│   └── visualization/     # Plotting and charts
├── examples/              # Example scripts for different use cases
└── tests/                 # Unit tests
```

## 💡 Key Features

- **Modular Design**: Easy to extend with new strategies or data sources
- **Multiple Engines**: Choose between simple or realistic simulation
- **Performance Metrics**: Sharpe ratio, maximum drawdown, total returns
- **Visual Analysis**: Automatic generation of performance charts
- **Transaction Costs**: Optional commission and slippage modeling
- **Risk Management**: Configurable position sizing

## 📈 Understanding the Results

After running a backtest, you'll see:

- **Final Portfolio Value**: Your ending capital
- **Total Return**: Percentage gain/loss
- **Sharpe Ratio**: Risk-adjusted returns (higher is better)
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Trade Summary**: Number of trades and costs (realistic engine only)

## 🔧 Advanced Usage

### Creating Custom Strategies

```python
from backtester.strategies.base_strategy import BaseStrategy
import pandas as pd

class MyCustomStrategy(BaseStrategy):
    def __init__(self, parameter1=10):
        self.parameter1 = parameter1
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        # Your strategy logic here
        # Return: 1 for buy, -1 for sell, 0 for hold
        signals = pd.Series(index=data.index, data=0)
        # ... implement your logic ...
        return signals
```

### Comparing Engines

See `examples/engine_comparison.py` for a detailed comparison of how the basic and realistic engines differ in their results.

## 📝 Requirements

- Python 3.8+
- pandas
- numpy  
- matplotlib
- yfinance

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## 📄 License

MIT License - feel free to use this project for your own trading research.
