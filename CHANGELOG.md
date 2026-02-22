# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-02-22

### Added

- Initial release: Blog PoC for Bayesian purchasing decisions under uncertainty
- Synthetic demand data generation with realistic trend, seasonality, noise
- PyMC structural time series model for Bayesian demand inference
- JIT and Bulk purchasing strategy simulators with cost accumulation
- What-if scenario analysis (cost negotiation sensitivity)
- Publication-ready visualizations:
  - Demand time series with trend and seasonality
  - Posterior probability distributions
  - Cost distribution comparisons
  - Sensitivity heatmaps
  - Sequential learning confidence growth
  - Inventory path visualization
- Comprehensive documentation:
  - README with quick start and project structure
  - Blog post draft (~2,300 words)
  - Docstrings for all modules and functions
  - Data schema documentation
  - Contributing guidelines

### Core Modules

- **`src/data.py`** — Synthetic data generation and scenario creation
- **`src/models.py`** — PyMC structural time series model and inference
- **`src/simulation.py`** — Strategy simulators (JIT, Bulk) and Monte Carlo engine
- **`src/visualization.py`** — Publication-quality plotting utilities
- **`src/utils.py`** — Helper functions and formatting utilities

### Key Features

1. **Demand Modeling**
   - Structural time series (trend + seasonality + noise)
   - Bayesian parameter inference via MCMC
   - Posterior credible intervals

2. **Strategy Simulation**
   - 5,000+ Monte Carlo paths per strategy
   - Cost accumulation: procurement + holding + stockout + financing
   - Supports JIT (safety stock) and Bulk (periodic) ordering

3. **What-If Analysis**
   - Cost reduction scenarios (0–20%)
   - Robustness testing across demand/lead-time variations
   - Decision stability over data accumulation

4. **Visualization**
   - 6+ publication-ready figures
   - Both static (matplotlib) and interactive (plotly) options
   - Customizable styling and sizing

## Future Releases

### [0.2.0] - Planned

- Multi-SKU hierarchical Bayesian modeling
- Cost parameter inference from transaction data
- Advanced strategies (Hedged, custom policies)
- Real data case studies
- Interactive Streamlit dashboard
- REST API deployment

### [1.0.0] - Full Product

- Production system (BaySCS)
- Multi-tenant SaaS or consultation-bundled model
- ERP/inventory system integrations
- Real-time recommendation engine
- Advanced analytics and reporting

---

## How to Use This File

- **Readers:** Check what's new in each release
- **Contributors:** Propose changes by referencing relevant sections
- **Maintainers:** Update when merging significant changes

For detailed commit history, see: `git log`
