"""Performance metrics calculations for backtesting results."""

import pandas as pd
import numpy as np
from typing import Union, Dict, Any


def calculate_sharpe_ratio(
    returns: Union[pd.Series, np.ndarray],
    risk_free_rate: float = 0.02,
    periods_per_year: int = 252
) -> float:
    """
    Calculate annualized Sharpe ratio.
    
    Parameters:
    -----------
    returns : pd.Series or np.ndarray
        Daily returns
    risk_free_rate : float
        Annual risk-free rate
    periods_per_year : int
        Number of trading periods per year (252 for daily)
        
    Returns:
    --------
    float
        Annualized Sharpe ratio
    """
    if len(returns) == 0:
        return 0.0
    
    # Convert to numpy array if pandas Series
    if isinstance(returns, pd.Series):
        returns = returns.values
    
    # Remove NaN values
    returns = returns[~np.isnan(returns)]
    
    if len(returns) == 0:
        return 0.0
    
    # Calculate metrics
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    
    if std_return == 0:
        return 0.0
    
    # Annualize
    annual_return = mean_return * periods_per_year
    annual_std = std_return * np.sqrt(periods_per_year)
    
    # Calculate Sharpe ratio
    sharpe = (annual_return - risk_free_rate) / annual_std
    
    return sharpe


def calculate_max_drawdown(equity_curve: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
    """
    Calculate maximum drawdown and related metrics.
    
    Parameters:
    -----------
    equity_curve : pd.Series or np.ndarray
        Portfolio value over time
        
    Returns:
    --------
    dict
        Dictionary containing:
        - max_drawdown: Maximum drawdown percentage
        - max_drawdown_duration: Longest drawdown period in days
        - peak_idx: Index of the peak before max drawdown
        - trough_idx: Index of the trough of max drawdown
    """
    if isinstance(equity_curve, np.ndarray):
        equity_curve = pd.Series(equity_curve)
    
    # Calculate running maximum
    running_max = equity_curve.expanding().max()
    
    # Calculate drawdown
    drawdown = (equity_curve - running_max) / running_max
    
    # Find maximum drawdown
    max_drawdown = drawdown.min()
    
    # Find the peak and trough
    if max_drawdown < 0:
        trough_idx = drawdown.idxmin()
        peak_idx = equity_curve[:trough_idx].idxmax()
        
        # Calculate drawdown duration
        recovery_idx = None
        peak_value = equity_curve[peak_idx]
        
        # Look for recovery after trough
        for idx in equity_curve[trough_idx:].index:
            if equity_curve[idx] >= peak_value:
                recovery_idx = idx
                break
        
        if recovery_idx:
            duration = len(equity_curve[peak_idx:recovery_idx])
        else:
            duration = len(equity_curve[peak_idx:])
    else:
        max_drawdown = 0
        duration = 0
        peak_idx = None
        trough_idx = None
    
    return {
        'max_drawdown': abs(max_drawdown),
        'max_drawdown_duration': duration,
        'peak_idx': peak_idx,
        'trough_idx': trough_idx
    }


def calculate_win_rate(trades: pd.DataFrame) -> float:
    """
    Calculate the win rate of trades.
    
    Parameters:
    -----------
    trades : pd.DataFrame
        DataFrame with trade information
        
    Returns:
    --------
    float
        Win rate as a percentage
    """
    if len(trades) == 0:
        return 0.0
    
    winning_trades = (trades['return'] > 0).sum()
    total_trades = len(trades)
    
    return (winning_trades / total_trades) * 100


def calculate_sortino_ratio(
    returns: Union[pd.Series, np.ndarray],
    target_return: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """
    Calculate Sortino ratio (similar to Sharpe but only considers downside volatility).
    
    Parameters:
    -----------
    returns : pd.Series or np.ndarray
        Daily returns
    target_return : float
        Target return (MAR - Minimum Acceptable Return)
    periods_per_year : int
        Number of trading periods per year
        
    Returns:
    --------
    float
        Sortino ratio
    """
    if isinstance(returns, pd.Series):
        returns = returns.values
    
    # Remove NaN values
    returns = returns[~np.isnan(returns)]
    
    if len(returns) == 0:
        return 0.0
    
    # Calculate downside returns
    downside_returns = returns[returns < target_return]
    
    if len(downside_returns) == 0:
        return np.inf  # No downside risk
    
    # Calculate metrics
    mean_return = np.mean(returns)
    downside_std = np.std(downside_returns)
    
    if downside_std == 0:
        return np.inf
    
    # Annualize
    annual_return = mean_return * periods_per_year
    annual_downside_std = downside_std * np.sqrt(periods_per_year)
    
    # Calculate Sortino ratio
    sortino = (annual_return - target_return) / annual_downside_std
    
    return sortino


def calculate_calmar_ratio(
    returns: Union[pd.Series, np.ndarray],
    equity_curve: Union[pd.Series, np.ndarray],
    periods_per_year: int = 252
) -> float:
    """
    Calculate Calmar ratio (annual return / max drawdown).
    
    Parameters:
    -----------
    returns : pd.Series or np.ndarray
        Daily returns
    equity_curve : pd.Series or np.ndarray
        Portfolio value over time
    periods_per_year : int
        Number of trading periods per year
        
    Returns:
    --------
    float
        Calmar ratio
    """
    if isinstance(returns, pd.Series):
        returns = returns.values
    
    # Calculate annualized return
    mean_return = np.nanmean(returns)
    annual_return = mean_return * periods_per_year
    
    # Calculate max drawdown
    dd_info = calculate_max_drawdown(equity_curve)
    max_dd = dd_info['max_drawdown']
    
    if max_dd == 0:
        return np.inf
    
    return annual_return / max_dd


def calculate_performance_metrics(
    portfolio: pd.DataFrame,
    risk_free_rate: float = 0.02,
    periods_per_year: int = 252
) -> Dict[str, Any]:
    """
    Calculate comprehensive performance metrics for a backtest.
    
    Parameters:
    -----------
    portfolio : pd.DataFrame
        Portfolio data with 'total' column for equity curve
        and 'returns' column for returns
    risk_free_rate : float
        Annual risk-free rate
    periods_per_year : int
        Number of trading periods per year
        
    Returns:
    --------
    dict
        Dictionary of performance metrics
    """
    equity_curve = portfolio['total']
    returns = portfolio['returns'].dropna()
    
    # Basic metrics
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
    annual_return = (1 + total_return) ** (periods_per_year / len(portfolio)) - 1
    
    # Risk metrics
    sharpe = calculate_sharpe_ratio(returns, risk_free_rate, periods_per_year)
    sortino = calculate_sortino_ratio(returns, 0.0, periods_per_year)
    calmar = calculate_calmar_ratio(returns, equity_curve, periods_per_year)
    
    # Drawdown metrics
    dd_info = calculate_max_drawdown(equity_curve)
    
    # Volatility
    annual_volatility = returns.std() * np.sqrt(periods_per_year)
    
    metrics = {
        'total_return': total_return,
        'annual_return': annual_return,
        'annual_volatility': annual_volatility,
        'sharpe_ratio': sharpe,
        'sortino_ratio': sortino,
        'calmar_ratio': calmar,
        'max_drawdown': dd_info['max_drawdown'],
        'max_drawdown_duration': dd_info['max_drawdown_duration'],
        'winning_days': (returns > 0).sum(),
        'losing_days': (returns < 0).sum(),
        'win_rate': (returns > 0).sum() / len(returns) * 100 if len(returns) > 0 else 0,
        'best_day': returns.max(),
        'worst_day': returns.min(),
        'avg_winning_day': returns[returns > 0].mean() if (returns > 0).any() else 0,
        'avg_losing_day': returns[returns < 0].mean() if (returns < 0).any() else 0,
    }
    
    return metrics
