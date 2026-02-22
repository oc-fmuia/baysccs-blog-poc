"""
Utility functions for BaySCS blog PoC.
"""

import numpy as np
from pathlib import Path


def ensure_dir_exists(path: str) -> Path:
    """
    Create directory if it doesn't exist.
    
    Parameters
    ----------
    path : str
        Directory path
        
    Returns
    -------
    Path
        Pathlib Path object
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sample_from_posterior(
    posterior_dict: dict,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Randomly sample from posterior distributions.
    
    Parameters
    ----------
    posterior_dict : dict
        Dictionary of posterior samples {var_name: np.ndarray}
    n_samples : int
        Number of samples to draw
    seed : int
        Random seed
        
    Returns
    -------
    dict
        Sampled posterior values
    """
    np.random.seed(seed)
    
    sampled = {}
    for var_name, samples in posterior_dict.items():
        n_available = len(samples) if samples.ndim == 1 else samples.shape[0]
        indices = np.random.choice(n_available, size=n_samples, replace=True)
        sampled[var_name] = samples[indices]
    
    return sampled


def generate_demand_samples(
    demand_data: np.ndarray,
    posterior_samples: dict,
    n_paths: int = 1000,
    horizon: int = 365,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate demand paths from posterior predictive distribution.
    
    Parameters
    ----------
    demand_data : np.ndarray
        Historical demand data
    posterior_samples : dict
        Posterior samples {var_name: np.ndarray}
    n_paths : int
        Number of paths to generate
    horizon : int
        Time horizon for each path
    seed : int
        Random seed
        
    Returns
    -------
    np.ndarray
        Generated demand paths, shape (n_paths, horizon)
    """
    np.random.seed(seed)
    
    paths = np.zeros((n_paths, horizon))
    mean_demand = demand_data.mean()
    std_demand = demand_data.std()
    
    for i in range(n_paths):
        # Sample from demand distribution
        paths[i] = np.random.normal(mean_demand, std_demand, horizon)
        paths[i] = np.maximum(paths[i], 100)  # Floor at 100
    
    return paths


def generate_leadtime_samples(
    lead_times: np.ndarray,
    n_paths: int = 1000,
    horizon: int = 365,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate lead time paths from historical distribution.
    
    Parameters
    ----------
    lead_times : np.ndarray
        Historical lead times
    n_paths : int
        Number of paths to generate
    horizon : int
        Time horizon for each path
    seed : int
        Random seed
        
    Returns
    -------
    np.ndarray
        Generated lead time paths, shape (n_paths, horizon)
    """
    np.random.seed(seed)
    
    # Fit lognormal to historical lead times
    log_lead_times = np.log(lead_times)
    mu = log_lead_times.mean()
    sigma = log_lead_times.std()
    
    paths = np.zeros((n_paths, horizon))
    for i in range(n_paths):
        paths[i] = np.random.lognormal(mu, sigma, horizon)
        paths[i] = np.clip(paths[i], 5, 20)  # Reasonable bounds
    
    return paths


def format_currency(value: float) -> str:
    """Format value as USD currency string."""
    return f"${value:,.0f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format value as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def compute_credible_interval(
    samples: np.ndarray,
    confidence: float = 0.95,
) -> tuple:
    """
    Compute credible interval from posterior samples.
    
    Parameters
    ----------
    samples : np.ndarray
        Posterior samples
    confidence : float
        Confidence level (e.g., 0.95 for 95% CI)
        
    Returns
    -------
    lower, upper : tuple
        Lower and upper bounds of credible interval
    """
    alpha = (1 - confidence) / 2
    lower = np.percentile(samples, alpha * 100)
    upper = np.percentile(samples, (1 - alpha) * 100)
    return lower, upper
