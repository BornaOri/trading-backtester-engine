"""Data loading utilities for the backtester."""

import pandas as pd
import yfinance as yf
from typing import Optional, Union
from datetime import datetime


def load_csv(filepath: str, date_column: str = 'Date') -> pd.DataFrame:
    """
    Load price data from a CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    date_column : str
        Name of the date column in the CSV
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with datetime index and price columns
    """
    df = pd.read_csv(filepath, parse_dates=[date_column], index_col=date_column)
    
    # Ensure we have the required columns
    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    missing_columns = set(required_columns) - set(df.columns)
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    return df.sort_index()


def load_yahoo_data(
    symbol: str,
    start_date: Union[str, datetime],
    end_date: Union[str, datetime],
    interval: str = '1d'
) -> pd.DataFrame:
    """
    Download historical data from Yahoo Finance.
    
    Parameters:
    -----------
    symbol : str
        Stock ticker symbol
    start_date : str or datetime
        Start date for data download
    end_date : str or datetime
        End date for data download
    interval : str
        Data interval (1d, 1wk, 1mo, etc.)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with OHLCV data
    """
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date, end=end_date, interval=interval)
    
    # Remove timezone info for simplicity
    df.index = df.index.tz_localize(None)
    
    return df


def load_multiple_symbols(
    symbols: list,
    start_date: Union[str, datetime],
    end_date: Union[str, datetime],
    interval: str = '1d'
) -> dict:
    """
    Load data for multiple symbols.
    
    Parameters:
    -----------
    symbols : list
        List of ticker symbols
    start_date : str or datetime
        Start date for data download
    end_date : str or datetime
        End date for data download
    interval : str
        Data interval
        
    Returns:
    --------
    dict
        Dictionary mapping symbols to DataFrames
    """
    data = {}
    
    for symbol in symbols:
        try:
            data[symbol] = load_yahoo_data(symbol, start_date, end_date, interval)
            print(f"Successfully loaded data for {symbol}")
        except Exception as e:
            print(f"Failed to load data for {symbol}: {e}")
            
    return data


def resample_data(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Resample OHLCV data to a different frequency.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Original OHLCV data
    freq : str
        Target frequency (e.g., '1W' for weekly, '1M' for monthly)
        
    Returns:
    --------
    pd.DataFrame
        Resampled data
    """
    return df.resample(freq).agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()
