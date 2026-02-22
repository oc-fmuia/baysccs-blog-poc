"""
Visualization utilities for BaySCS blog PoC.

Create publication-ready plots for demand, posteriors, and strategy comparisons.
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Tuple


def plot_demand_data(
    df,
    figsize: Tuple = (14, 4),
    title: str = "Synthetic Demand Time Series",
) -> plt.Figure:
    """
    Plot raw demand time series.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'date' and 'demand' columns
    figsize : tuple
        Figure size
    title : str
        Plot title
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(df['date'], df['demand'], linewidth=1.5, color='steelblue', alpha=0.8)
    ax.fill_between(df['date'], df['demand'], alpha=0.3, color='steelblue')
    
    ax.set_xlabel('Date', fontsize=11)
    ax.set_ylabel('Daily Demand (units)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_posterior_samples(
    posterior_dict: Dict,
    var_names: list = None,
    figsize: Tuple = (14, 8),
) -> plt.Figure:
    """
    Plot posterior sample distributions.
    
    Parameters
    ----------
    posterior_dict : dict
        Dictionary of posterior samples {var_name: np.ndarray}
    var_names : list
        Variables to plot
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    if var_names is None:
        var_names = [k for k in posterior_dict.keys() if k not in ['trend', 'seasonal']]
    
    n_vars = len(var_names)
    fig, axes = plt.subplots(n_vars, 2, figsize=figsize)
    
    if n_vars == 1:
        axes = axes.reshape(1, -1)
    
    for i, var_name in enumerate(var_names):
        samples = posterior_dict[var_name]
        
        # Histogram
        axes[i, 0].hist(samples, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[i, 0].axvline(samples.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {samples.mean():.3f}')
        axes[i, 0].set_ylabel('Frequency', fontsize=10)
        axes[i, 0].set_title(f'{var_name} - Posterior Distribution', fontsize=11)
        axes[i, 0].legend()
        axes[i, 0].grid(True, alpha=0.3)
        
        # Trace plot (first 100 samples to show variability)
        axes[i, 1].plot(samples[:min(100, len(samples))], linewidth=1, alpha=0.7, color='steelblue')
        axes[i, 1].set_xlabel('Sample', fontsize=10)
        axes[i, 1].set_ylabel('Value', fontsize=10)
        axes[i, 1].set_title(f'{var_name} - Trace', fontsize=11)
        axes[i, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_cost_comparison(
    cost_jit: np.ndarray,
    cost_bulk: np.ndarray,
    figsize: Tuple = (12, 5),
) -> Tuple[plt.Figure, Dict]:
    """
    Plot cost distribution comparison between JIT and Bulk strategies.
    
    Parameters
    ----------
    cost_jit : np.ndarray
        JIT strategy costs from simulations
    cost_bulk : np.ndarray
        Bulk strategy costs from simulations
    figsize : tuple
        Figure size
        
    Returns
    -------
    fig : plt.Figure
        Matplotlib figure
    stats : dict
        Summary statistics for both strategies
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Violin plot
    parts = ax1.violinplot(
        [cost_jit, cost_bulk],
        positions=[1, 2],
        widths=0.7,
        showmeans=True,
        showmedians=True
    )
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(['JIT', 'Bulk'])
    ax1.set_ylabel('Annual Cost ($)', fontsize=11)
    ax1.set_title('Cost Distribution Comparison', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Cumulative distribution
    sorted_jit = np.sort(cost_jit)
    sorted_bulk = np.sort(cost_bulk)
    cdf_jit = np.arange(1, len(sorted_jit) + 1) / len(sorted_jit)
    cdf_bulk = np.arange(1, len(sorted_bulk) + 1) / len(sorted_bulk)
    
    ax2.plot(sorted_jit, cdf_jit, label='JIT', linewidth=2, alpha=0.8)
    ax2.plot(sorted_bulk, cdf_bulk, label='Bulk', linewidth=2, alpha=0.8)
    ax2.set_xlabel('Annual Cost ($)', fontsize=11)
    ax2.set_ylabel('Cumulative Probability', fontsize=11)
    ax2.set_title('Cumulative Cost Distribution', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Compute stats
    stats = {
        'JIT': {
            'mean': cost_jit.mean(),
            'std': cost_jit.std(),
            'q95': np.percentile(cost_jit, 95),
            'q5': np.percentile(cost_jit, 5),
        },
        'Bulk': {
            'mean': cost_bulk.mean(),
            'std': cost_bulk.std(),
            'q95': np.percentile(cost_bulk, 95),
            'q5': np.percentile(cost_bulk, 5),
        }
    }
    
    return fig, stats


def plot_sensitivity_heatmap(
    cost_reductions: np.ndarray,
    jit_costs: np.ndarray,
    bulk_costs: np.ndarray,
    figsize: Tuple = (10, 6),
) -> plt.Figure:
    """
    Plot heatmap of strategy performance across cost reduction scenarios.
    
    Parameters
    ----------
    cost_reductions : np.ndarray
        Cost reduction percentages (0-20%)
    jit_costs : np.ndarray
        Mean JIT costs for each reduction level
    bulk_costs : np.ndarray
        Mean Bulk costs for each reduction level
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Cost differential: how much bulk saves vs JIT
    savings = jit_costs - bulk_costs
    
    ax.bar(cost_reductions, savings, width=1.0, alpha=0.7, color='forestgreen', edgecolor='darkgreen', linewidth=1.5)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1)
    
    ax.set_xlabel('Unit Cost Reduction (%)', fontsize=11)
    ax.set_ylabel('Bulk Savings vs JIT ($)', fontsize=11)
    ax.set_title('What-If: Cost Negotiation Impact', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Annotate key points
    for i in [0, len(cost_reductions)//2, -1]:
        ax.text(cost_reductions[i], savings[i] + 100, f'${savings[i]:.0f}', 
                ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_sequential_learning(
    months: list,
    recommendations: list,
    confidence_widths: list,
    figsize: Tuple = (12, 5),
) -> plt.Figure:
    """
    Plot decision recommendation and confidence over time.
    
    Parameters
    ----------
    months : list
        Month labels (e.g., [3, 6, 9, 12])
    recommendations : list
        Strategy recommendations per month
    confidence_widths : list
        Width of credible intervals (measure of confidence)
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    
    # Top: Recommendation (JIT=1, Bulk=2)
    rec_values = [1 if r == 'JIT' else 2 for r in recommendations]
    colors = ['steelblue' if r == 'JIT' else 'forestgreen' for r in recommendations]
    
    ax1.bar(months, rec_values, width=1.5, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_yticks([1, 2])
    ax1.set_yticklabels(['JIT', 'Bulk'])
    ax1.set_ylabel('Recommendation', fontsize=11)
    ax1.set_title('Sequential Learning: Strategy Recommendation Over Time', fontsize=13, fontweight='bold')
    ax1.set_ylim(0.5, 2.5)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Bottom: Confidence (inverse of credible interval width)
    confidence = 1 / np.array(confidence_widths)  # Higher confidence = narrower interval
    ax2.plot(months, confidence, marker='o', linewidth=2.5, markersize=8, color='darkred', alpha=0.8)
    ax2.fill_between(months, confidence, alpha=0.3, color='red')
    ax2.set_xlabel('Months of Data', fontsize=11)
    ax2.set_ylabel('Confidence (1/Width)', fontsize=11)
    ax2.set_title('Decision Confidence Growth', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_inventory_paths(
    path_jit: Dict,
    path_bulk: Dict,
    n_paths: int = 5,
    figsize: Tuple = (14, 5),
) -> plt.Figure:
    """
    Plot sample inventory paths for both strategies.
    
    Parameters
    ----------
    path_jit : dict
        Inventory path data for JIT
    path_bulk : dict
        Inventory path data for Bulk
    n_paths : int
        Number of example paths to plot
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    days = np.arange(len(path_jit['inventory']))
    
    # JIT
    ax1.plot(days, path_jit['inventory'], linewidth=1.5, alpha=0.8, color='steelblue', label='Inventory')
    ax1.fill_between(days, path_jit['inventory'], alpha=0.2, color='steelblue')
    ax1.plot(days, path_jit['demand'], linewidth=1, alpha=0.5, color='red', linestyle='--', label='Demand')
    ax1.set_xlabel('Day', fontsize=11)
    ax1.set_ylabel('Units', fontsize=11)
    ax1.set_title('JIT Strategy: Inventory Path', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Bulk
    ax2.plot(days, path_bulk['inventory'], linewidth=1.5, alpha=0.8, color='forestgreen', label='Inventory')
    ax2.fill_between(days, path_bulk['inventory'], alpha=0.2, color='forestgreen')
    ax2.plot(days, path_bulk['demand'], linewidth=1, alpha=0.5, color='red', linestyle='--', label='Demand')
    ax2.set_xlabel('Day', fontsize=11)
    ax2.set_ylabel('Units', fontsize=11)
    ax2.set_title('Bulk Strategy: Inventory Path', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
