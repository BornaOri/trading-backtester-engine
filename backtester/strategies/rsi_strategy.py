"""RSI (Relative Strength Index) Strategy Implementation."""

import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy


class RSIStrategy(BaseStrategy):
    """
    RSI-based trading strategy.
    
    Generates buy signals when RSI is oversold (below lower threshold)
    and sell signals when RSI is overbought (above upper threshold).
    """
    
    def __init__(
        self, 
        period: int = 14, 
        oversold: float = 30.0, 
        overbought: float = 70.0,
        name: str = None
    ):
        """
        Initialize the RSI strategy.
        
        Parameters:
        -----------
        period : int
            Period for RSI calculation
        oversold : float
            RSI level below which asset is considered oversold (buy signal)
        overbought : float
            RSI level above which asset is considered overbought (sell signal)
        name : str, optional
            Strategy name
        """
        super().__init__(name)
        
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        
        # Store parameters
        self.parameters = {
            'period': period,
            'oversold': oversold,
            'overbought': overbought
        }
    
    def calculate_rsi(self, prices: pd.Series) -> pd.Series:
        """
        Calculate RSI indicator.
        
        Parameters:
        -----------
        prices : pd.Series
            Price series (typically Close prices)
            
        Returns:
        --------
        pd.Series
            RSI values
        """
        # Calculate price changes
        delta = prices.diff()
        
        # Separate gains and losses
        gains = delta.where(delta > 0, 0)
        losses = -delta.where(delta < 0, 0)
        
        # Calculate average gains and losses
        avg_gains = gains.rolling(window=self.period, min_periods=1).mean()
        avg_losses = losses.rolling(window=self.period, min_periods=1).mean()
        
        # Calculate RS and RSI
        rs = avg_gains / avg_losses
        rsi = 100 - (100 / (1 + rs))
        
        # Handle division by zero
        rsi = rsi.fillna(50)  # Neutral RSI when no losses
        
        return rsi
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on RSI levels.
        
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
        
        # Calculate RSI
        rsi = self.calculate_rsi(data['Close'])
        
        # Initialize signals with zeros
        signals = pd.Series(0, index=data.index)
        
        # Track position state
        in_position = False
        
        # Generate signals based on RSI levels
        for i in range(self.period, len(data)):
            current_rsi = rsi.iloc[i]
            
            # Buy signal: RSI crosses below oversold level
            if not in_position and current_rsi < self.oversold:
                signals.iloc[i] = 1
                in_position = True
            
            # Sell signal: RSI crosses above overbought level
            elif in_position and current_rsi > self.overbought:
                signals.iloc[i] = -1
                in_position = False
        
        return signals
    
    def get_rsi_values(self, data: pd.DataFrame) -> pd.Series:
        """
        Get RSI values for the given data.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
            
        Returns:
        --------
        pd.Series
            RSI values
        """
        return self.calculate_rsi(data['Close'])


class RSIMeanReversionStrategy(BaseStrategy):
    """
    RSI Mean Reversion Strategy.
    
    This strategy assumes that extreme RSI readings will revert to the mean.
    It buys when RSI is extremely low and sells when it returns to normal levels.
    """
    
    def __init__(
        self,
        period: int = 14,
        entry_threshold: float = 20.0,
        exit_threshold: float = 50.0,
        name: str = None
    ):
        """
        Initialize the RSI mean reversion strategy.
        
        Parameters:
        -----------
        period : int
            Period for RSI calculation
        entry_threshold : float
            RSI level below which to enter positions
        exit_threshold : float
            RSI level at which to exit positions
        name : str, optional
            Strategy name
        """
        super().__init__(name)
        
        self.period = period
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        
        # Store parameters
        self.parameters = {
            'period': period,
            'entry_threshold': entry_threshold,
            'exit_threshold': exit_threshold
        }
        
    def calculate_rsi(self, prices: pd.Series) -> pd.Series:
        """Calculate RSI (same as parent class)."""
        delta = prices.diff()
        gains = delta.where(delta > 0, 0)
        losses = -delta.where(delta < 0, 0)
        
        avg_gains = gains.rolling(window=self.period, min_periods=1).mean()
        avg_losses = losses.rolling(window=self.period, min_periods=1).mean()
        
        rs = avg_gains / avg_losses
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.fillna(50)
        
        return rsi
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on RSI mean reversion.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data
            
        Returns:
        --------
        pd.Series
            Trading signals
        """
        if not self.validate_data(data):
            raise ValueError("Invalid data format")
        
        # Calculate RSI
        rsi = self.calculate_rsi(data['Close'])
        
        # Initialize signals
        signals = pd.Series(0, index=data.index)
        
        # Track position state
        in_position = False
        
        # Generate signals
        for i in range(self.period, len(data)):
            current_rsi = rsi.iloc[i]
            
            # Entry signal: RSI below entry threshold
            if not in_position and current_rsi < self.entry_threshold:
                signals.iloc[i] = 1
                in_position = True
            
            # Exit signal: RSI above exit threshold
            elif in_position and current_rsi > self.exit_threshold:
                signals.iloc[i] = -1
                in_position = False
        
        return signals
