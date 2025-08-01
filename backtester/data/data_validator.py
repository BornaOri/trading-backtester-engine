"""Data validation and cleaning utilities."""

import pandas as pd
import numpy as np
from typing import Optional


def validate_ohlcv_data(df: pd.DataFrame) -> tuple[bool, list]:
    """
    Validate OHLCV data for common issues.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with OHLCV data
        
    Returns:
    --------
    tuple
        (is_valid, list_of_issues)
    """
    issues = []
    
    # Check for required columns
    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        issues.append(f"Missing columns: {missing_columns}")
    
    # Check for datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        issues.append("Index is not DatetimeIndex")
    
    # Check for NaN values
    nan_counts = df[required_columns].isna().sum()
    if nan_counts.any():
        issues.append(f"NaN values found: {nan_counts[nan_counts > 0].to_dict()}")
    
    # Check OHLC relationships
    invalid_ohlc = (
        (df['High'] < df['Low']) |
        (df['High'] < df['Open']) |
        (df['High'] < df['Close']) |
        (df['Low'] > df['Open']) |
        (df['Low'] > df['Close'])
    )
    
    if invalid_ohlc.any():
        issues.append(f"Invalid OHLC relationships in {invalid_ohlc.sum()} rows")
    
    # Check for negative prices
    negative_prices = (df[['Open', 'High', 'Low', 'Close']] < 0).any(axis=1)
    if negative_prices.any():
        issues.append(f"Negative prices found in {negative_prices.sum()} rows")
    
    # Check for duplicate dates
    duplicate_dates = df.index.duplicated()
    if duplicate_dates.any():
        issues.append(f"Duplicate dates found: {duplicate_dates.sum()} rows")
    
    return len(issues) == 0, issues


def clean_data(
    df: pd.DataFrame,
    fill_method: str = 'forward',
    remove_outliers: bool = True,
    outlier_std: float = 5.0
) -> pd.DataFrame:
    """
    Clean OHLCV data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Original data
    fill_method : str
        Method to fill NaN values ('forward', 'backward', 'interpolate')
    remove_outliers : bool
        Whether to remove outliers
    outlier_std : float
        Number of standard deviations for outlier detection
        
    Returns:
    --------
    pd.DataFrame
        Cleaned data
    """
    df_clean = df.copy()
    
    # Remove duplicate dates (keep first)
    df_clean = df_clean[~df_clean.index.duplicated(keep='first')]
    
    # Sort by date
    df_clean = df_clean.sort_index()
    
    # Fill NaN values
    if fill_method == 'forward':
        df_clean = df_clean.fillna(method='ffill')
    elif fill_method == 'backward':
        df_clean = df_clean.fillna(method='bfill')
    elif fill_method == 'interpolate':
        df_clean = df_clean.interpolate(method='linear')
    
    # Remove remaining NaN rows
    df_clean = df_clean.dropna()
    
    # Fix OHLC relationships
    df_clean['High'] = df_clean[['Open', 'High', 'Close']].max(axis=1)
    df_clean['Low'] = df_clean[['Open', 'Low', 'Close']].min(axis=1)
    
    # Remove outliers based on returns
    if remove_outliers and len(df_clean) > 0:
        returns = df_clean['Close'].pct_change()
        mean_return = returns.mean()
        std_return = returns.std()
        
        # Mark outliers
        outliers = np.abs(returns - mean_return) > outlier_std * std_return
        
        # Remove outlier rows
        df_clean = df_clean[~outliers]
    
    return df_clean


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Generate data quality report.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to analyze
        
    Returns:
    --------
    dict
        Quality metrics
    """
    report = {
        'total_rows': len(df),
        'date_range': f"{df.index.min()} to {df.index.max()}",
        'missing_values': df.isna().sum().to_dict(),
        'duplicate_dates': df.index.duplicated().sum(),
        'price_stats': {
            'close_mean': df['Close'].mean(),
            'close_std': df['Close'].std(),
            'close_min': df['Close'].min(),
            'close_max': df['Close'].max(),
        },
        'volume_stats': {
            'mean': df['Volume'].mean(),
            'zero_volume_days': (df['Volume'] == 0).sum()
        }
    }
    
    # Calculate returns statistics
    returns = df['Close'].pct_change().dropna()
    report['return_stats'] = {
        'mean_daily_return': returns.mean(),
        'std_daily_return': returns.std(),
        'skewness': returns.skew(),
        'kurtosis': returns.kurtosis()
    }
    
    return report
