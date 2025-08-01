"""Bollinger Bands Mean Reversion Strategy Implementation."""

import pandas as pd
from .base_strategy import BaseStrategy


class BollingerBandsStrategy(BaseStrategy):
    """
    Bollinger Bands Mean Reversion Strategy.

    Buy when price is below the lower band, sell when above the upper band.
    """

    def __init__(self, window: int = 20, num_std_dev: float = 2.0, name: str = None):
        """
        Initialize the Bollinger Bands strategy.

        Parameters:
        -----------
        window : int
            Period for moving average
        num_std_dev : float
            Number of standard deviations for bands
        name : str, optional
            Strategy name
        """
        super().__init__(name)

        self.window = window
        self.num_std_dev = num_std_dev

        # Store parameters
        self.parameters = {
            'window': window,
            'num_std_dev': num_std_dev
        }

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on Bollinger Bands.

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

        # Calculate Bollinger Bands
        rolling_mean = data['Close'].rolling(window=self.window).mean()
        rolling_std = data['Close'].rolling(window=self.window).std()
        
        upper_band = rolling_mean + self.num_std_dev * rolling_std
        lower_band = rolling_mean - self.num_std_dev * rolling_std

        # Generate signals
        signals = pd.Series(0, index=data.index)

        # Buy when price is below lower band, and not holding
        signals[data['Close'] < lower_band] = 1

        # Sell when price is above upper band, and holding
        signals[data['Close'] > upper_band] = -1

        return signals

    def get_bollinger_bands(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate and return Bollinger Bands.

        Parameters:
        -----------
        data : pd.DataFrame
            Historical price data

        Returns:
        --------
        pd.DataFrame
            Bollinger Bands (upper and lower)
        """
        bands = pd.DataFrame(index=data.index)
        rolling_mean = data['Close'].rolling(window=self.window).mean()
        rolling_std = data['Close'].rolling(window=self.window).std()

        bands['upper_band'] = rolling_mean + self.num_std_dev * rolling_std
        bands['lower_band'] = rolling_mean - self.num_std_dev * rolling_std
        
        return bands

