"""Realistic backtest engine with transaction costs and market impact."""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from ..strategies.base_strategy import BaseStrategy


class RealisticBacktestEngine:
    """
    The "real deal" backtesting engine - for when you want to know how your
    strategy would actually perform in the wild.
    
    This engine doesn't mess around. It includes:
    - Broker fees (because they always get their cut)
    - Slippage (you never get the price you see on screen)
    - Smart position sizing based on market volatility
    - All the painful realities of actual trading
    """
    
    def __init__(
        self, 
        initial_capital: float = 10000.0,
        commission_rate: float = 0.001,  # 0.1% per trade
        slippage_rate: float = 0.0005,   # 0.05% slippage
        max_position_size: float = 0.95   # Max 95% of capital in one position
    ):
        """
        Set up the realistic engine with all the painful details.
        
        Args:
            initial_capital: Your starting cash pile
            commission_rate: What the broker charges (default 0.1%)
            slippage_rate: How much prices move against you (default 0.05%)
            max_position_size: Safety limit - max % of capital in one trade
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.max_position_size = max_position_size
        
    def run(self, strategy: BaseStrategy, data: pd.DataFrame) -> pd.DataFrame:
        """
        Execute the backtest with realistic constraints.
        
        Parameters:
        -----------
        strategy : BaseStrategy
            Trading strategy instance
        data : pd.DataFrame
            Historical price data
            
        Returns:
        --------
        pd.DataFrame
            Detailed backtest results
        """
        # Generate signals
        signals = strategy.generate_signals(data)
        
        # Execute trades with realistic constraints
        portfolio = self.execute_trades_realistic(data, signals)
        
        # Calculate performance metrics
        return self.calculate_performance(portfolio)
    
    def execute_trades_realistic(self, data: pd.DataFrame, signals: pd.Series) -> pd.DataFrame:
        """
        Simulate trades with transaction costs and slippage.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
        signals : pd.Series
            Trading signals
            
        Returns:
        --------
        pd.DataFrame
            Portfolio value over time with detailed tracking
        """
        portfolio = pd.DataFrame(index=data.index)
        portfolio['cash'] = 0.0
        portfolio['positions'] = 0.0
        portfolio['total'] = 0.0
        portfolio['commission_paid'] = 0.0
        portfolio['trades'] = 0
        
        # Initialize variables
        cash = self.initial_capital
        positions = 0
        total_commission = 0
        num_trades = 0
        
        # Track for volatility-based position sizing
        returns = data['Close'].pct_change()
        volatility = returns.rolling(window=20).std()
        
        # Process each time period
        for i in range(len(data)):
            date = data.index[i]
            signal = signals.iloc[i]
            close_price = data['Close'].iloc[i]
            
            # Smart position sizing - when markets get crazy, we trade smaller
            current_vol = volatility.iloc[i] if i >= 20 else 0.02  # Need 20 days for volatility calc
            position_size_multiplier = min(1.0, 0.02 / max(current_vol, 0.001))  # Target 2% daily volatility
            
            # Execute trades based on signals
            if signal == 1 and positions == 0:  # Buy signal (only if not holding)
                # Calculate execution price with slippage
                execution_price = close_price * (1 + self.slippage_rate)
                
                # Calculate maximum shares we can buy
                available_capital = cash * self.max_position_size * position_size_multiplier
                shares_to_buy = int(available_capital / execution_price)
                
                if shares_to_buy > 0:
                    # Calculate total cost including commission
                    trade_value = shares_to_buy * execution_price
                    commission = trade_value * self.commission_rate
                    total_cost = trade_value + commission
                    
                    if total_cost <= cash:
                        cash -= total_cost
                        positions = shares_to_buy
                        total_commission += commission
                        num_trades += 1
                        
            elif signal == -1 and positions > 0:  # Sell signal (only if holding)
                # Calculate execution price with slippage
                execution_price = close_price * (1 - self.slippage_rate)
                
                # Sell all positions
                trade_value = positions * execution_price
                commission = trade_value * self.commission_rate
                cash += trade_value - commission
                total_commission += commission
                num_trades += 1
                positions = 0
            
            # Update portfolio DataFrame
            portfolio.at[date, 'cash'] = cash
            portfolio.at[date, 'positions'] = positions
            portfolio.at[date, 'total'] = cash + (positions * close_price)
            portfolio.at[date, 'commission_paid'] = total_commission
            portfolio.at[date, 'trades'] = num_trades
        
        return portfolio
    
    def calculate_performance(self, portfolio: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate performance metrics including transaction costs.
        
        Parameters:
        -----------
        portfolio : pd.DataFrame
            Portfolio data
            
        Returns:
        --------
        pd.DataFrame
            Updated portfolio with performance metrics
        """
        # Calculate returns
        portfolio['returns'] = portfolio['total'].pct_change()
        portfolio['cumulative'] = (1 + portfolio['returns']).cumprod() - 1
        
        # Calculate transaction cost impact
        portfolio['gross_total'] = portfolio['total'] + portfolio['commission_paid']
        portfolio['cost_impact'] = (portfolio['commission_paid'] / self.initial_capital) * 100
        
        # Add summary statistics
        final_value = portfolio['total'].iloc[-1]
        total_return = (final_value / self.initial_capital) - 1
        total_commission = portfolio['commission_paid'].iloc[-1]
        commission_pct = (total_commission / self.initial_capital) * 100
        
        # Package up the results in a nice summary
        portfolio.attrs['summary'] = {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'total_commission': total_commission,
            'commission_percentage': commission_pct,
            'number_of_trades': portfolio['trades'].iloc[-1],
            'return_after_costs': total_return - (commission_pct / 100)  # What you actually keep
        }
        
        return portfolio
