"""
PyMC model definitions for BaySCS blog PoC.

Implements structural time series model for demand forecasting.
"""

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from typing import Tuple


def build_structural_ts_model(
    demand_data: np.ndarray,
    seasonality_period: int = 365,
) -> pm.Model:
    """
    Build structural time series model for demand.
    
    Model structure:
    D_t = T_t + S_t + ε_t
    
    where:
      T_t = trend component (exponential smoothing)
      S_t = seasonal component
      ε_t = observation noise
    
    Parameters
    ----------
    demand_data : np.ndarray
        Historical daily demand (1D array)
    seasonality_period : int
        Number of days in seasonal cycle (default: 365 for annual)
        
    Returns
    -------
    pm.Model
        PyMC model ready for sampling
    """
    n_obs = len(demand_data)
    mean_demand = demand_data.mean()
    std_demand = demand_data.std()
    
    with pm.Model() as model:
        # --- Priors ---
        
        # Trend smoothing: favor slower trends (concentrated near 0.5-0.8)
        alpha = pm.Beta("alpha", alpha=8, beta=2)
        
        # Seasonal component variance
        sigma_seasonal = pm.HalfNormal("sigma_seasonal", sigma=std_demand * 0.5)
        
        # Observation noise
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=std_demand)
        
        # Initial trend level
        trend_init = pm.Normal("trend_init", mu=mean_demand, sigma=std_demand * 0.2)
        
        # --- Seasonal pattern (repeating annually) ---
        seasonal_pattern = pm.Normal(
            "seasonal_pattern",
            mu=0,
            sigma=sigma_seasonal,
            shape=seasonality_period
        )
        
        # --- Trend evolution (exponential smoothing) ---
        # T_t = alpha * T_{t-1} + (1 - alpha) * (D_{t-1} - S_{t-1})
        trend = np.zeros(n_obs)
        trend[0] = trend_init
        
        for t in range(1, n_obs):
            seasonal_idx = (t - 1) % seasonality_period
            seasonal_prev = seasonal_pattern[seasonal_idx]
            
            # Exponential smoothing: new trend is weighted avg of prev trend
            # and deseasonalized demand
            trend[t] = (
                alpha * trend[t - 1] + 
                (1 - alpha) * (demand_data[t - 1] - seasonal_prev)
            )
        
        # Convert to shared variable for efficiency (optional)
        trend = pm.Deterministic("trend", trend)
        
        # --- Seasonal component (repeating pattern) ---
        seasonal = pm.Deterministic(
            "seasonal",
            seasonal_pattern[np.arange(n_obs) % seasonality_period]
        )
        
        # --- Observation model ---
        mu = trend + seasonal
        likelihood = pm.Normal(
            "demand_obs",
            mu=mu,
            sigma=sigma_obs,
            observed=demand_data
        )
    
    return model


def infer_demand_posterior(
    model: pm.Model,
    draws: int = 2000,
    tune: int = 1000,
    cores: int = 4,
    random_seed: int = 42,
    return_inferencedata: bool = True,
):
    """
    Fit the model using MCMC and return posterior samples.
    
    Parameters
    ----------
    model : pm.Model
        PyMC model to fit
    draws : int
        Number of posterior samples per chain
    tune : int
        Number of tuning steps per chain
    cores : int
        Number of parallel cores to use
    random_seed : int
        Random seed for reproducibility
    return_inferencedata : bool
        If True, return InferenceData; if False, return trace
        
    Returns
    -------
    arviz.InferenceData or pm.Trace
        Posterior samples and diagnostics
    """
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            cores=cores,
            chains=4,
            random_seed=random_seed,
            return_inferencedata=return_inferencedata,
            progressbar=True,
            target_accept=0.95,
        )
    
    return idata


def get_posterior_predictive(
    model: pm.Model,
    idata,
    n_samples: int = 1000,
) -> np.ndarray:
    """
    Generate posterior predictive samples.
    
    Parameters
    ----------
    model : pm.Model
        The fitted model
    idata : arviz.InferenceData
        Posterior inference data
    n_samples : int
        Number of predictive samples to draw
        
    Returns
    -------
    np.ndarray
        Posterior predictive samples, shape (n_samples, n_obs)
    """
    with model:
        ppc = pm.sample_posterior_predictive(
            idata,
            return_inferencedata=False,
            random_seed=42,
        )
    
    return ppc['demand_obs']


def extract_posterior_samples(
    idata,
    var_names: list = None,
) -> dict:
    """
    Extract posterior samples as numpy arrays.
    
    Parameters
    ----------
    idata : arviz.InferenceData
        Posterior inference data
    var_names : list
        Variables to extract (default: all)
        
    Returns
    -------
    dict
        Dictionary of {var_name: np.ndarray} with shape (n_posterior_samples, ...)
    """
    if var_names is None:
        var_names = list(idata.posterior.data_vars.keys())
    
    samples = {}
    for var_name in var_names:
        # Flatten chains: shape (chains, draws, ...) -> (chains * draws, ...)
        posterior_var = idata.posterior[var_name].values
        if posterior_var.ndim > 2:
            # Keep multidimensional structure
            samples[var_name] = posterior_var.reshape(-1, *posterior_var.shape[2:])
        else:
            samples[var_name] = posterior_var.flatten()
    
    return samples
