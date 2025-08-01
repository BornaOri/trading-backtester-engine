"""Moving Average Crossover Strategy Implementation."""

import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy


class MovingAverageCrossover(BaseStrategy):
    """
    The classic moving average crossover - probably the first strategy
    everyone learns.
    
    The idea is simple: when the fast moving average crosses above the
    slow one, it's time to buy. When it crosses below, time to sell.
    Works great in trending markets, not so much in choppy ones.
    """
    
    def __init__(self, short_window: int = 20, long_window: int = 50, name: str = None):
        """
        Initialize the MA crossover strategy.
        
        Parameters:
        -----------
        short_window : int
            Period for short moving average
        long_window : int
            Period for long moving average
        name : str, optional
            Strategy name
        """
        super().__init__(name)
        
        if short_window >= long_window:
            raise ValueError("Short window must be less than long window")
        
        self.short_window = short_window
        self.long_window = long_window
        
        # Store parameters
        self.parameters = {
            'short_window': short_window,
            'long_window': long_window
        }
        
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on MA crossover.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
            
        Returns:
        --------
        pd.Series
            Trading signals (1: buy, -1: sell, 0: hold)
        """
        if not self.validate_data(data):
            raise ValueError("Invalid data format")
        
        # Calculate moving averages
        short_ma = data['Close'].rolling(window=self.short_window, min_periods=1).mean()
        long_ma = data['Close'].rolling(window=self.long_window, min_periods=1).mean()
        
        # Initialize signals with zeros
        signals = pd.Series(0, index=data.index)
        
        # Figure out where we stand - is short MA above or below long MA?
        position = (short_ma > long_ma).astype(int)
        
        # Find the exact moments when they cross
        crossovers = position.diff()
        
        # Golden cross! Short MA crosses above long MA = Buy
        signals[crossovers == 1] = 1
        
        # Death cross! Short MA crosses below long MA = Sell
        signals[crossovers == -1] = -1
        
        # Don't trade during the warm-up period - we need enough data first
        signals.iloc[:self.long_window] = 0
        
        return signals
    
    def get_moving_averages(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate and return the moving averages.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with short and long moving averages
        """
        ma_df = pd.DataFrame(index=data.index)
        ma_df['short_ma'] = data['Close'].rolling(window=self.short_window, min_periods=1).mean()
        ma_df['long_ma'] = data['Close'].rolling(window=self.long_window, min_periods=1).mean()
        
        return ma_df


class ExponentialMAcrossover(BaseStrategy):
    """
    The smarter cousin of the simple MA crossover.
    
    EMAs react faster to price changes because they care more about
    what happened yesterday than what happened last month. Great for
    catching trends early, but can also give more false signals.
    """
    
    def __init__(self, short_window: int = 12, long_window: int = 26, name: str = None):
        """
        Initialize the EMA crossover strategy.
        
        Parameters:
        -----------
        short_window : int
            Period for short EMA
        long_window : int
            Period for long EMA
        name : str, optional
            Strategy name
        """
        super().__init__(name)
        
        if short_window >= long_window:
            raise ValueError("Short window must be less than long window")
        
        self.short_window = short_window
        self.long_window = long_window
        
        # Store parameters
        self.parameters = {
            'short_window': short_window,
            'long_window': long_window
        }
        
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on EMA crossover.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
            
        Returns:
        --------
        pd.Series
            Trading signals (1: buy, -1: sell, 0: hold)
        """
        if not self.validate_data(data):
            raise ValueError("Invalid data format")
        
        # Calculate exponential moving averages
        short_ema = data['Close'].ewm(span=self.short_window, adjust=False).mean()
        long_ema = data['Close'].ewm(span=self.long_window, adjust=False).mean()
        
        # Initialize signals with zeros
        signals = pd.Series(0, index=data.index)
        
        # Calculate crossover points
        position = (short_ema > long_ema).astype(int)
        crossovers = position.diff()
        
        # Generate signals
        signals[crossovers == 1] = 1  # Buy signal
        signals[crossovers == -1] = -1  # Sell signal
        
        # Set initial periods to 0
        signals.iloc[:self.long_window] = 0
        
        return signals
