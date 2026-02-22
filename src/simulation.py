"""
Strategy simulation engine for BaySCS blog PoC.

Simulates JIT and Bulk purchasing strategies under demand uncertainty.
"""

import numpy as np
from typing import Dict, Tuple, List


class StrategySimulator:
    """Base class for purchasing strategy simulators."""
    
    def __init__(
        self,
        unit_cost: float = 25.0,
        holding_cost_pct: float = 0.02,
        stockout_cost: float = 50.0,
        financing_rate: float = 0.08,
    ):
        """
        Initialize strategy simulator.
        
        Parameters
        ----------
        unit_cost : float
            Cost per unit ($)
        holding_cost_pct : float
            Monthly holding cost as % of inventory value
        stockout_cost : float
            Cost per unit of stockout
        financing_rate : float
            Annual financing rate (cost of capital)
        """
        self.unit_cost = unit_cost
        self.holding_cost_pct = holding_cost_pct
        self.stockout_cost = stockout_cost
        self.financing_rate = financing_rate / 365.0  # Convert to daily
    
    def _forecast_demand(
        self,
        demand_history: np.ndarray,
        method: str = "exponential",
        alpha: float = 0.3,
    ) -> float:
        """
        Forecast demand using simple methods.
        
        Parameters
        ----------
        demand_history : np.ndarray
            Recent demand history
        method : str
            Forecasting method: 'naive', 'mean', 'exponential'
        alpha : float
            Smoothing parameter for exponential
            
        Returns
        -------
        float
            Forecasted demand
        """
        if method == "naive":
            return demand_history[-1]
        elif method == "mean":
            return demand_history.mean()
        elif method == "exponential":
            # Exponential smoothing
            forecast = demand_history[0]
            for demand in demand_history[1:]:
                forecast = alpha * demand + (1 - alpha) * forecast
            return forecast
        else:
            raise ValueError(f"Unknown forecast method: {method}")
    
    def simulate_path(
        self,
        demand_path: np.ndarray,
        lead_times: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Simulate one path of inventory dynamics and costs.
        
        Parameters
        ----------
        demand_path : np.ndarray
            Daily demand sequence (n_days,)
        lead_times : np.ndarray
            Daily lead times (n_days,)
            
        Returns
        -------
        dict
            Keys: 'demand', 'inventory', 'order_qty', 'received', 'stockout', 
                  'cost_procurement', 'cost_holding', 'cost_stockout', 
                  'cost_financing', 'cost_total'
        """
        raise NotImplementedError("Subclass must implement simulate_path()")


class JITStrategy(StrategySimulator):
    """Just-in-time purchasing strategy."""
    
    def __init__(
        self,
        forecast_method: str = "exponential",
        safety_stock_std: float = 2.0,
        forecast_window: int = 14,
        **kwargs
    ):
        """
        Initialize JIT strategy.
        
        Parameters
        ----------
        forecast_method : str
            How to forecast demand
        safety_stock_std : float
            Number of std devs for safety stock
        forecast_window : int
            Number of days to look ahead for safety stock
        **kwargs : dict
            Passed to StrategySimulator
        """
        super().__init__(**kwargs)
        self.forecast_method = forecast_method
        self.safety_stock_std = safety_stock_std
        self.forecast_window = forecast_window
    
    def simulate_path(
        self,
        demand_path: np.ndarray,
        lead_times: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Simulate JIT inventory dynamics."""
        n_days = len(demand_path)
        
        # Initialize state
        inventory = np.zeros(n_days)
        orders = np.zeros(n_days)
        received = np.zeros(n_days)
        stockout = np.zeros(n_days)
        
        # For tracking purposes
        demand_std_rolling = np.std(demand_path[:min(self.forecast_window, n_days)])
        
        for t in range(n_days):
            # Receive orders placed (lead_time) days ago
            if t > 0:
                lead_time_int = int(np.round(lead_times[t]))
                if t >= lead_time_int:
                    received[t] = orders[t - lead_time_int]
                    inventory[t] += received[t]
            
            # Forecast demand for next lead_time + 1 day
            if t > 0:
                forecast_horizon = min(self.forecast_window, n_days - t)
                future_demand_mean = demand_path[t:t + forecast_horizon].mean()
                future_demand_std = demand_path[t:t + forecast_horizon].std()
            else:
                future_demand_mean = demand_path[t]
                future_demand_std = demand_std_rolling
            
            # Safety stock = safety_stock_std * std * sqrt(lead_time)
            lead_time_int = int(np.round(lead_times[t]))
            safety_stock = self.safety_stock_std * future_demand_std * np.sqrt(lead_time_int)
            
            # Order to cover: future demand + safety stock
            order_qty = future_demand_mean * lead_time_int + safety_stock
            orders[t] = max(0, order_qty)
            
            # Fulfill demand from inventory
            fulfilled = min(inventory[t], demand_path[t])
            inventory[t] -= fulfilled
            
            # Stockout
            stockout[t] = max(0, demand_path[t] - fulfilled)
            
            if t < n_days - 1:
                inventory[t + 1] = inventory[t]
        
        # Calculate costs
        cost_procurement = np.sum(orders) * self.unit_cost
        cost_holding = np.sum(inventory[:-1]) * self.unit_cost * self.holding_cost_pct / 30
        cost_stockout = np.sum(stockout) * self.stockout_cost
        cost_financing = np.mean(inventory) * self.unit_cost * self.financing_rate
        cost_total = cost_procurement + cost_holding + cost_stockout + cost_financing
        
        return {
            'demand': demand_path,
            'inventory': inventory,
            'order_qty': orders,
            'received': received,
            'stockout': stockout,
            'cost_procurement': cost_procurement,
            'cost_holding': cost_holding,
            'cost_stockout': cost_stockout,
            'cost_financing': cost_financing,
            'cost_total': cost_total,
        }


class BulkStrategy(StrategySimulator):
    """Bulk purchasing strategy (periodic ordering)."""
    
    def __init__(
        self,
        order_frequency_days: int = 90,
        order_quantity: float = 5000.0,
        **kwargs
    ):
        """
        Initialize Bulk strategy.
        
        Parameters
        ----------
        order_frequency_days : int
            Days between orders
        order_quantity : float
            Fixed quantity per order
        **kwargs : dict
            Passed to StrategySimulator
        """
        super().__init__(**kwargs)
        self.order_frequency_days = order_frequency_days
        self.order_quantity = order_quantity
    
    def simulate_path(
        self,
        demand_path: np.ndarray,
        lead_times: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Simulate Bulk inventory dynamics."""
        n_days = len(demand_path)
        
        # Initialize state
        inventory = np.zeros(n_days)
        orders = np.zeros(n_days)
        received = np.zeros(n_days)
        stockout = np.zeros(n_days)
        days_since_order = self.order_frequency_days  # Order on day 0
        
        for t in range(n_days):
            # Receive orders
            if t > 0:
                lead_time_int = int(np.round(lead_times[t]))
                if t >= lead_time_int:
                    received[t] = orders[max(0, t - lead_time_int)]
                    inventory[t] += received[t]
            
            # Place order if it's time
            if days_since_order >= self.order_frequency_days:
                orders[t] = self.order_quantity
                days_since_order = 0
            
            # Fulfill demand
            fulfilled = min(inventory[t], demand_path[t])
            inventory[t] -= fulfilled
            stockout[t] = max(0, demand_path[t] - fulfilled)
            
            days_since_order += 1
            
            if t < n_days - 1:
                inventory[t + 1] = inventory[t]
        
        # Calculate costs
        cost_procurement = np.sum(orders) * self.unit_cost
        cost_holding = np.sum(inventory[:-1]) * self.unit_cost * self.holding_cost_pct / 30
        cost_stockout = np.sum(stockout) * self.stockout_cost
        cost_financing = np.mean(inventory) * self.unit_cost * self.financing_rate
        cost_total = cost_procurement + cost_holding + cost_stockout + cost_financing
        
        return {
            'demand': demand_path,
            'inventory': inventory,
            'order_qty': orders,
            'received': received,
            'stockout': stockout,
            'cost_procurement': cost_procurement,
            'cost_holding': cost_holding,
            'cost_stockout': cost_stockout,
            'cost_financing': cost_financing,
            'cost_total': cost_total,
        }


def run_simulations(
    strategy: StrategySimulator,
    demand_samples: np.ndarray,
    lead_time_samples: np.ndarray,
    n_simulations: int = 5000,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Run multiple simulations of a strategy.
    
    Parameters
    ----------
    strategy : StrategySimulator
        Strategy instance to simulate
    demand_samples : np.ndarray
        Shape: (n_simulations, n_days)
    lead_time_samples : np.ndarray
        Shape: (n_simulations, n_days)
    n_simulations : int
        Number of paths to simulate
        
    Returns
    -------
    costs : np.ndarray
        Total costs from each simulation (n_simulations,)
    paths : list
        Detailed path data for each simulation
    """
    costs = np.zeros(n_simulations)
    paths = []
    
    for i in range(n_simulations):
        path_result = strategy.simulate_path(
            demand_samples[i],
            lead_time_samples[i]
        )
        costs[i] = path_result['cost_total']
        paths.append(path_result)
    
    return costs, paths


def compute_strategy_stats(costs: np.ndarray) -> Dict:
    """
    Compute summary statistics for strategy costs.
    
    Parameters
    ----------
    costs : np.ndarray
        Array of total costs from simulations
        
    Returns
    -------
    dict
        Summary statistics
    """
    return {
        'mean': costs.mean(),
        'std': costs.std(),
        'median': np.median(costs),
        'q5': np.percentile(costs, 5),
        'q25': np.percentile(costs, 25),
        'q75': np.percentile(costs, 75),
        'q95': np.percentile(costs, 95),
        'min': costs.min(),
        'max': costs.max(),
    }
