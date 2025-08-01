"""Visualization functions for backtesting results."""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Tuple
import seaborn as sns


def plot_equity_curve(
    portfolio: pd.DataFrame,
    title: str = "Portfolio Equity Curve",
    figsize: Tuple[int, int] = (12, 6),
    show_drawdown: bool = True
) -> plt.Figure:
    """
    Plot portfolio equity curve over time.
    
    Parameters:
    -----------
    portfolio : pd.DataFrame
        Portfolio data with 'total' column
    title : str
        Plot title
    figsize : tuple
        Figure size (width, height)
    show_drawdown : bool
        Whether to show drawdown subplot
        
    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    if show_drawdown:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
                                       gridspec_kw={'height_ratios': [3, 1]})
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=figsize)
    
    # Plot equity curve
    ax1.plot(portfolio.index, portfolio['total'], label='Portfolio Value', linewidth=2)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Format y-axis to show currency
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    if show_drawdown:
        # Calculate and plot drawdown
        running_max = portfolio['total'].expanding().max()
        drawdown = (portfolio['total'] - running_max) / running_max * 100
        
        ax2.fill_between(portfolio.index, drawdown, 0, 
                        where=(drawdown < 0), color='red', alpha=0.3)
        ax2.plot(portfolio.index, drawdown, color='red', linewidth=1)
        ax2.set_ylabel('Drawdown (%)', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(top=0)
    
    plt.tight_layout()
    return fig


def plot_returns_distribution(
    returns: pd.Series,
    title: str = "Returns Distribution",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot distribution of returns.
    
    Parameters:
    -----------
    returns : pd.Series
        Daily returns
    title : str
        Plot title
    figsize : tuple
        Figure size
        
    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram
    ax1.hist(returns.dropna(), bins=50, alpha=0.75, color='blue', edgecolor='black')
    ax1.axvline(returns.mean(), color='red', linestyle='dashed', linewidth=2, 
                label=f'Mean: {returns.mean():.4f}')
    ax1.axvline(returns.median(), color='green', linestyle='dashed', linewidth=2,
                label=f'Median: {returns.median():.4f}')
    ax1.set_xlabel('Daily Returns', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Returns Histogram', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(returns.dropna(), dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_strategy_performance(
    data: pd.DataFrame,
    signals: pd.Series,
    portfolio: pd.DataFrame,
    strategy_name: str = "Strategy",
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """
    Comprehensive strategy performance visualization.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Price data
    signals : pd.Series
        Trading signals
    portfolio : pd.DataFrame
        Portfolio performance data
    strategy_name : str
        Name of the strategy
    figsize : tuple
        Figure size
        
    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize, 
                            gridspec_kw={'height_ratios': [2, 1, 1]})
    
    # Price chart with trade markers
    ax1 = axes[0]
    ax1.plot(data.index, data['Close'], label='Close Price', linewidth=1, color='black')
    
    # Add buy/sell markers
    buy_signals = signals[signals == 1]
    sell_signals = signals[signals == -1]
    
    if len(buy_signals) > 0:
        ax1.scatter(buy_signals.index, data.loc[buy_signals.index, 'Close'],
                   marker='^', color='green', s=100, label='Buy Signal', zorder=5)
    
    if len(sell_signals) > 0:
        ax1.scatter(sell_signals.index, data.loc[sell_signals.index, 'Close'],
                   marker='v', color='red', s=100, label='Sell Signal', zorder=5)
    
    ax1.set_title(f'{strategy_name} - Price and Trade Signals', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Portfolio value
    ax2 = axes[1]
    ax2.plot(portfolio.index, portfolio['total'], label='Portfolio Value', 
             linewidth=2, color='blue')
    ax2.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Returns
    ax3 = axes[2]
    returns = portfolio['returns'].dropna()
    positive_returns = returns[returns > 0]
    negative_returns = returns[returns < 0]
    
    ax3.bar(positive_returns.index, positive_returns, color='green', alpha=0.7, width=1)
    ax3.bar(negative_returns.index, negative_returns, color='red', alpha=0.7, width=1)
    ax3.set_ylabel('Daily Returns', fontsize=12)
    ax3.set_xlabel('Date', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_performance_summary(
    metrics: Dict[str, Any],
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """
    Create a summary dashboard of performance metrics.
    
    Parameters:
    -----------
    metrics : dict
        Performance metrics dictionary
    figsize : tuple
        Figure size
        
    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Key metrics text
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis('off')
    
    key_metrics_text = f"""
    Total Return: {metrics['total_return']:.2%}    Annual Return: {metrics['annual_return']:.2%}    
    Sharpe Ratio: {metrics['sharpe_ratio']:.2f}    Max Drawdown: {metrics['max_drawdown']:.2%}
    Win Rate: {metrics['win_rate']:.1f}%    Best Day: {metrics['best_day']:.2%}    Worst Day: {metrics['worst_day']:.2%}
    """
    
    ax1.text(0.5, 0.5, key_metrics_text, transform=ax1.transAxes,
             fontsize=12, ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.5))
    
    # Risk-Return scatter
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(metrics['annual_volatility'], metrics['annual_return'], 
                s=100, c='blue', alpha=0.6)
    ax2.set_xlabel('Annual Volatility', fontsize=10)
    ax2.set_ylabel('Annual Return', fontsize=10)
    ax2.set_title('Risk-Return Profile', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Win/Loss distribution
    ax3 = fig.add_subplot(gs[1, 1])
    wins_losses = [metrics['winning_days'], metrics['losing_days']]
    colors = ['green', 'red']
    ax3.pie(wins_losses, labels=['Wins', 'Losses'], colors=colors, 
            autopct='%1.1f%%', startangle=90)
    ax3.set_title('Win/Loss Distribution', fontsize=12)
    
    # Performance metrics bar chart
    ax4 = fig.add_subplot(gs[1, 2])
    metric_names = ['Sharpe', 'Sortino', 'Calmar']
    metric_values = [metrics['sharpe_ratio'], 
                    metrics.get('sortino_ratio', 0), 
                    metrics.get('calmar_ratio', 0)]
    
    bars = ax4.bar(metric_names, metric_values, color=['blue', 'green', 'orange'])
    ax4.set_ylabel('Ratio Value', fontsize=10)
    ax4.set_title('Risk-Adjusted Returns', fontsize=12)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}', ha='center', va='bottom')
    
    # Returns distribution mini-chart
    ax5 = fig.add_subplot(gs[2, :])
    ax5.set_title('Additional Metrics', fontsize=12)
    ax5.axis('off')
    
    additional_text = f"""
    Annual Volatility: {metrics['annual_volatility']:.2%}    
    Max Drawdown Duration: {metrics['max_drawdown_duration']} days
    Average Winning Day: {metrics['avg_winning_day']:.2%}    
    Average Losing Day: {metrics['avg_losing_day']:.2%}
    """
    
    ax5.text(0.5, 0.5, additional_text, transform=ax5.transAxes,
             fontsize=10, ha='center', va='center')
    
    fig.suptitle('Performance Summary Dashboard', fontsize=16, fontweight='bold')
    
    return fig
