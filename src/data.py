"""
Data generation utilities for BaySCS blog PoC.

Generates synthetic demand time series with realistic trend, seasonality, and noise.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_synthetic_demand(
    days: int = 365,
    base_demand: float = 1500.0,
    trend_rate: float = 0.001,
    seasonal_amplitude: float = 0.15,
    noise_std: float = 200.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic daily demand with realistic structure.
    
    Parameters
    ----------
    days : int
        Number of days to simulate
    base_demand : float
        Average daily demand (units)
    trend_rate : float
        Daily trend rate (e.g., 0.001 = +0.1% per day)
    seasonal_amplitude : float
        Seasonal variation amplitude (e.g., 0.15 = ±15%)
    noise_std : float
        Standard deviation of random noise
    seed : int
        Random seed for reproducibility
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, demand, lead_time
    """
    np.random.seed(seed)
    
    # Time index
    start_date = datetime(2025, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Trend: exponential growth
    trend = base_demand * np.exp(trend_rate * np.arange(days))
    
    # Seasonality: 12-month cycle (365 days ≈ 1 year)
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    seasonality = seasonal_amplitude * np.sin(2 * np.pi * day_of_year / 365.25)
    
    # Noise: random variation
    noise = np.random.normal(0, noise_std, days)
    
    # Combine components
    demand = trend * (1 + seasonality) + noise
    demand = np.maximum(demand, 100)  # Ensure positive
    
    # Lead times: 7-14 days with lognormal variability
    lead_times = np.random.lognormal(
        mean=np.log(10),
        sigma=0.2,
        size=days
    )
    lead_times = np.clip(lead_times, 7, 14)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'demand': demand,
        'lead_time': lead_times
    })
    
    return df


def add_cost_parameters(
    df: pd.DataFrame,
    unit_cost: float = 25.0,
    holding_cost_pct: float = 0.02,
    stockout_cost: float = 50.0,
    financing_rate: float = 0.08,
) -> pd.DataFrame:
    """
    Add cost parameters to demand DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with demand data
    unit_cost : float
        Cost per unit ($)
    holding_cost_pct : float
        Holding cost as % of inventory value per month
    stockout_cost : float
        Cost per unit of stockout (goodwill loss, expediting)
    financing_rate : float
        Annual financing rate (cost of capital)
        
    Returns
    -------
    pd.DataFrame
        DataFrame with added cost columns
    """
    df = df.copy()
    df['unit_cost'] = unit_cost
    df['holding_cost_pct'] = holding_cost_pct
    df['stockout_cost'] = stockout_cost
    df['financing_rate'] = financing_rate
    
    return df


def create_scenario(
    base_df: pd.DataFrame,
    unit_cost_multiplier: float = 1.0,
    lead_time_multiplier: float = 1.0,
    demand_std_multiplier: float = 1.0,
) -> pd.DataFrame:
    """
    Create a what-if scenario by modifying parameters.
    
    Parameters
    ----------
    base_df : pd.DataFrame
        Base DataFrame
    unit_cost_multiplier : float
        Multiply unit cost by this (e.g., 0.9 for 10% reduction)
    lead_time_multiplier : float
        Multiply lead times by this
    demand_std_multiplier : float
        Multiply demand noise std by this
        
    Returns
    -------
    pd.DataFrame
        Modified DataFrame
    """
    df = base_df.copy()
    
    # Apply multipliers
    if unit_cost_multiplier != 1.0:
        df['unit_cost'] *= unit_cost_multiplier
    
    if lead_time_multiplier != 1.0:
        df['lead_time'] *= lead_time_multiplier
    
    if demand_std_multiplier != 1.0:
        # Add extra noise
        extra_noise = np.random.normal(0, df['demand'].std() * demand_std_multiplier, len(df))
        df['demand'] += extra_noise
        df['demand'] = np.maximum(df['demand'], 100)
    
    return df


def summary_statistics(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for demand data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Demand DataFrame
        
    Returns
    -------
    dict
        Summary statistics
    """
    return {
        'days': len(df),
        'demand_mean': df['demand'].mean(),
        'demand_std': df['demand'].std(),
        'demand_min': df['demand'].min(),
        'demand_max': df['demand'].max(),
        'demand_q25': df['demand'].quantile(0.25),
        'demand_q75': df['demand'].quantile(0.75),
        'lead_time_mean': df['lead_time'].mean(),
        'lead_time_std': df['lead_time'].std(),
        'lead_time_min': df['lead_time'].min(),
        'lead_time_max': df['lead_time'].max(),
    }
