"""Base strategy class that all strategies must inherit from."""

from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional, Dict, Any


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""
    
    def __init__(self, name: Optional[str] = None):
        """
        Initialize the strategy.
        
        Parameters:
        -----------
        name : str, optional
            Name of the strategy
        """
        self.name = name or self.__class__.__name__
        self.parameters = {}
        
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate buy/sell signals based on the strategy logic.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data with OHLCV columns
            
        Returns:
        --------
        pd.Series
            Series of signals where:
            - 1 indicates a buy signal
            - -1 indicates a sell signal
            - 0 indicates hold/no action
        """
        pass
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """
        Validate that the data has required columns for the strategy.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Input data
            
        Returns:
        --------
        bool
            True if data is valid
        """
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        return all(col in data.columns for col in required_columns)
    
    def get_parameters(self) -> Dict[str, Any]:
        """
        Get strategy parameters.
        
        Returns:
        --------
        dict
            Strategy parameters
        """
        return self.parameters.copy()
    
    def set_parameters(self, **kwargs) -> None:
        """
        Set strategy parameters.
        
        Parameters:
        -----------
        **kwargs
            Strategy-specific parameters
        """
        self.parameters.update(kwargs)
    
    def __str__(self) -> str:
        """String representation of the strategy."""
        params_str = ', '.join(f"{k}={v}" for k, v in self.parameters.items())
        return f"{self.name}({params_str})"
    
    def __repr__(self) -> str:
        """Detailed representation of the strategy."""
        return self.__str__()
