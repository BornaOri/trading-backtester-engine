"""
Unified interface for easy backtesting with engine selection.

This module provides a simple way to run backtests without worrying about
which engine to import. Just use create_engine() and specify the type.
"""

from typing import Union, Literal
from .engine.backtest_engine import BacktestEngine
from .engine.realistic_backtest_engine import RealisticBacktestEngine


def create_engine(
    engine_type: Literal["basic", "realistic"] = "basic",
    initial_capital: float = 10000.0,
    position_size: float = 1.0,
    commission_rate: float = None,
    slippage_rate: float = None,
    **kwargs
) -> Union[BacktestEngine, RealisticBacktestEngine]:
    """
    Create a backtest engine with the specified type and parameters.
    
    Parameters:
    -----------
    engine_type : str
        Type of engine to create: "basic" or "realistic"
    initial_capital : float
        Starting capital for backtest
    position_size : float
        For basic engine: fraction of capital to use (0.5 = 50%)
        For realistic engine: this parameter is ignored
    commission_rate : float, optional
        Commission as percentage (0.001 = 0.1%)
        Default: 0 for basic, 0.001 for realistic
    slippage_rate : float, optional
        Slippage as percentage (0.0005 = 0.05%)
        Default: 0 for basic, 0.0005 for realistic
    **kwargs
        Additional engine-specific parameters
        
    Returns:
    --------
    BacktestEngine or RealisticBacktestEngine
        Configured backtest engine
        
    Examples:
    ---------
    # Basic engine with 50% position sizing
    engine = create_engine("basic", position_size=0.5)
    
    # Realistic engine with default settings
    engine = create_engine("realistic")
    
    # Basic engine with transaction costs
    engine = create_engine("basic", position_size=0.7, commission_rate=0.001)
    """
    
    if engine_type.lower() == "basic":
        # Set defaults for basic engine
        if commission_rate is None:
            commission_rate = 0.0
        if slippage_rate is None:
            slippage_rate = 0.0
            
        return BacktestEngine(
            initial_capital=initial_capital,
            position_size=position_size,
            commission_rate=commission_rate,
            slippage_rate=slippage_rate
        )
        
    elif engine_type.lower() == "realistic":
        # Set defaults for realistic engine
        if commission_rate is None:
            commission_rate = 0.001
        if slippage_rate is None:
            slippage_rate = 0.0005
            
        # Extract realistic engine specific parameters
        max_position_size = kwargs.get('max_position_size', 0.95)
        
        return RealisticBacktestEngine(
            initial_capital=initial_capital,
            commission_rate=commission_rate,
            slippage_rate=slippage_rate,
            max_position_size=max_position_size
        )
        
    else:
        raise ValueError(f"Unknown engine type: {engine_type}. Use 'basic' or 'realistic'")


class Backtester:
    """
    High-level backtesting interface that simplifies the entire process.
    
    This class provides an even simpler API for running backtests.
    """
    
    def __init__(
        self,
        engine_type: Literal["basic", "realistic"] = "basic",
        initial_capital: float = 10000.0,
        **engine_params
    ):
        """
        Initialize the backtester with specified engine type.
        
        Parameters:
        -----------
        engine_type : str
            Type of engine: "basic" or "realistic"
        initial_capital : float
            Starting capital
        **engine_params
            Additional parameters passed to the engine
        """
        self.engine_type = engine_type
        self.initial_capital = initial_capital
        self.engine_params = engine_params
        self.engine = None
        self.last_results = None
        
    def run(self, strategy, data, position_size=None):
        """
        Run a backtest with the given strategy and data.
        
        Parameters:
        -----------
        strategy : BaseStrategy
            Trading strategy to test
        data : pd.DataFrame
            Historical price data
        position_size : float, optional
            Override position size for this run (basic engine only)
            
        Returns:
        --------
        pd.DataFrame
            Backtest results
        """
        # Create engine with appropriate parameters
        params = self.engine_params.copy()
        if position_size is not None and self.engine_type == "basic":
            params['position_size'] = position_size
            
        self.engine = create_engine(
            self.engine_type,
            self.initial_capital,
            **params
        )
        
        # Run backtest
        self.last_results = self.engine.run(strategy, data)
        return self.last_results
    
    def compare_position_sizes(self, strategy, data, position_sizes=[0.25, 0.5, 0.75, 1.0]):
        """
        Compare results across different position sizes (basic engine only).
        
        Parameters:
        -----------
        strategy : BaseStrategy
            Trading strategy
        data : pd.DataFrame
            Historical data
        position_sizes : list
            List of position sizes to test
            
        Returns:
        --------
        dict
            Results for each position size
        """
        if self.engine_type != "basic":
            raise ValueError("Position size comparison only works with basic engine")
            
        results = {}
        for size in position_sizes:
            engine = create_engine(
                "basic",
                self.initial_capital,
                position_size=size,
                **self.engine_params
            )
            result = engine.run(strategy, data)
            results[f"{int(size*100)}%"] = {
                'final_value': result['total'].iloc[-1],
                'total_return': (result['total'].iloc[-1] / self.initial_capital - 1) * 100,
                'max_drawdown': ((result['total'] - result['total'].expanding().max()) / result['total'].expanding().max()).min() * 100
            }
            
        return results
