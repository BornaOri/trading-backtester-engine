"""Backtest engine implementation for trade execution and portfolio management."""

import pandas as pd
from typing import Optional, Dict, Any
from ..strategies.base_strategy import BaseStrategy


class BacktestEngine:
    """
    The basic backtesting engine - great for testing out strategies quickly.
    
    This is the simpler of the two engines. You tell it what percentage
    of your money to use per trade, and it sticks to that. No fancy
    volatility adjustments or anything - just straightforward trading.
    """
    
    def __init__(
        self,
        initial_capital: float = 10000.0,
        position_size: float = 1.0,        # Fraction of capital to use per trade
        commission_rate: float = 0.0,      # Optional commission
        slippage_rate: float = 0.0         # Optional slippage
    ):
        """
        Set up the engine with your trading parameters.
        
        Args:
            initial_capital: How much money you're starting with
            position_size: What fraction of your money to risk per trade
                          (0.5 means use half your cash, 1.0 means go all in)
            commission_rate: Broker fees as a percentage (0.001 = 0.1%)
            slippage_rate: Price slippage when orders execute (0.0005 = 0.05%)
        """
        self.initial_capital = initial_capital
        self.position_size = min(1.0, max(0.0, position_size))  # Ensure between 0 and 1
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
    
    def run(self, strategy: BaseStrategy, data: pd.DataFrame) -> pd.DataFrame:
        """
        Run the backtest - this is where the magic happens.
        
        Takes your strategy and historical data, then simulates what would
        have happened if you had actually traded with this strategy.
        
        Returns a DataFrame with all the juicy details about how your
        portfolio performed over time.
        """
        # Generate signals
        signals = strategy.generate_signals(data)
        
        # Execute trades and calculate portfolio value over time
        portfolio = self.execute_trades(data, signals)
        
        # Calculate performance metrics
        return self.calculate_performance(portfolio)
    
    def execute_trades(self, data: pd.DataFrame, signals: pd.Series) -> pd.DataFrame:
        """
        Simulate trades based on generated signals.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
        signals : pd.Series
            Trading signals
            
        Returns:
        --------
        pd.DataFrame
            Portfolio value over time
        """
        portfolio = pd.DataFrame(index=data.index)
        portfolio['cash'] = 0.0
        portfolio['positions'] = 0.0
        portfolio['total'] = 0.0
        
        # Initialize variables
        cash = self.initial_capital
        positions = 0
        
        # Track total commission and trades
        total_commission = 0
        num_trades = 0
        
        # Process each time period
        for i in range(len(data)):
            date = data.index[i]
            signal = signals.iloc[i]
            close_price = data['Close'].iloc[i]
            
            # Time to make trades based on what our strategy says
            if signal == 1 and positions == 0:  # Buy signal (but only if we're not already in)
                # Account for slippage - we never get the exact price we want
                execution_price = close_price * (1 + self.slippage_rate)
                
                # Figure out how many shares we can afford
                available_capital = cash * self.position_size
                shares_to_buy = int(available_capital / execution_price)
                
                if shares_to_buy > 0:
                    # Don't forget the broker wants their cut!
                    trade_value = shares_to_buy * execution_price
                    commission = trade_value * self.commission_rate
                    total_cost = trade_value + commission
                    
                    if total_cost <= cash:  # Make sure we can actually afford this
                        cash -= total_cost
                        positions = shares_to_buy
                        total_commission += commission
                        num_trades += 1
                    
            elif signal == -1 and positions > 0:  # Sell signal (but only if we have something to sell)
                # Slippage works against us when selling too
                execution_price = close_price * (1 - self.slippage_rate)
                
                # Dump everything - this isn't a partial exit strategy
                trade_value = positions * execution_price
                commission = trade_value * self.commission_rate
                cash += trade_value - commission  # Money back in our pocket (minus fees)
                total_commission += commission
                num_trades += 1
                positions = 0  # We're out!
            
            # Update portfolio DataFrame
            portfolio.at[date, 'cash'] = cash
            portfolio.at[date, 'positions'] = positions
            portfolio.at[date, 'total'] = cash + (positions * close_price)
        
        return portfolio

    def calculate_performance(self, portfolio: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate and return performance metrics.
        
        Parameters:
        -----------
        portfolio : pd.DataFrame
            Portfolio value over time
            
        Returns:
        --------
        pd.DataFrame
            Updated portfolio with performance metrics
        """
        performance = pd.DataFrame(index=portfolio.index)
        performance['returns'] = portfolio['total'].pct_change()
        performance['cumulative'] = (1 + performance['returns']).cumprod() - 1
        
        # Append metrics to portfolio DataFrame
        portfolio = portfolio.join(performance, how='left')
        return portfolio
