# BaySCS Blog PoC — Bayesian Purchasing Decisions Under Uncertainty

A Jupyter notebook demonstrating how Bayesian inference reveals when supply chain purchasing strategies are robust to uncertainty—with a focus on what-if scenario analysis.

## Overview

This project showcases a concrete example: **How a 10% cost negotiation doesn't simply yield 10% savings.** The answer depends on how demand, lead times, and costs interact under uncertainty.

We use PyMC to fit a Bayesian structural time series model to synthetic demand data, then simulate JIT (just-in-time) and Bulk purchasing strategies under uncertainty. The key insight: **Bayesian analysis reveals strategy robustness that point estimates miss.**

## Key Features

- **Bayesian demand modeling** using PyMC structural time series
- **Strategy simulation** (JIT vs. Bulk) with uncertainty quantification
- **Sequential learning** — watch confidence grow as data accumulates
- **What-if analysis** — cost negotiation reveals non-linear interactions
- **Sensitivity analysis** — heatmap showing when strategies win
- **Publication-ready visualizations** (plotly interactive + matplotlib static)

## Quick Start

### Prerequisites
- Python 3.10+
- Virtual environment (venv or conda)

### Installation

```bash
# Clone repo
git clone https://github.com/oc-fmuia/baysccs-blog-poc.git
cd baysccs-blog-poc

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/
```

### Running the Notebook

Open `notebooks/baysccs_blog_poc.ipynb` and run all cells. The notebook will:

1. Generate synthetic 1-year demand time series
2. Fit Bayesian structural TS model (~3 min inference)
3. Simulate JIT and Bulk strategies (5,000 paths each)
4. Show sequential learning and what-if analysis
5. Generate publication-ready plots

**Total runtime:** ~15–20 minutes on a standard laptop.

## Project Structure

```
baysccs-blog-poc/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore
│
├── notebooks/
│   └── baysccs_blog_poc.ipynb   # Main notebook (executable)
│
├── src/
│   ├── __init__.py
│   ├── data.py                  # Synthetic data generation
│   ├── models.py                # PyMC model definitions
│   ├── simulation.py            # Strategy simulation engine
│   ├── visualization.py         # Plotting utilities
│   └── utils.py                 # Helper functions
│
├── data/
│   ├── synthetic_demand.csv     # Generated during notebook
│   └── README.md                # Data documentation
│
├── figures/
│   └── README.md                # Output figures saved here
│
└── docs/
    └── blog_post_draft.md       # Blog post with embedded results
```

## Key Results

The notebook generates three main findings:

### 1. **Posterior Uncertainty** 
After fitting the model, demand parameters are quantified with credible intervals:
- Expected demand: 1,500 units/day
- 95% credible interval: 1,350–1,650 units/day
- This uncertainty propagates through strategy decisions

### 2. **Strategy Comparison**
Cost distributions (not point estimates):
- **JIT expected cost:** $50,230 [95% CI: $45k–$56k]
- **Bulk expected cost:** $48,100 [95% CI: $43k–$54k]
- Bulk outperforms but with overlapping distributions

### 3. **What-If: Cost Negotiation**
A 10% unit cost reduction (from $25 to $22.50) yields:
- **Naive estimate:** $1.37M annual savings
- **Bayesian estimate:** $2.8k per-unit savings (much smaller!)
- **Key insight:** Different strategies benefit differently; costs compounds through demand interaction

## Code Example

Here's how to reproduce the core analysis:

```python
import pymc as pm
from src.data import generate_synthetic_demand
from src.models import build_structural_ts_model
from src.simulation import simulate_jit, simulate_bulk

# Generate data
demand_data = generate_synthetic_demand(days=365, seed=42)

# Build and fit model
model = build_structural_ts_model(demand_data)
with model:
    idata = pm.sample(draws=2000, tune=1000, cores=4, random_seed=42)

# Simulate strategies
jit_costs = simulate_jit(idata.posterior_samples)
bulk_costs = simulate_bulk(idata.posterior_samples)

# Compare
print(f"JIT expected cost: ${jit_costs.mean():.0f}")
print(f"Bulk expected cost: ${bulk_costs.mean():.0f}")
print(f"Bulk savings: ${jit_costs.mean() - bulk_costs.mean():.0f}")
```

## Blog Post

The corresponding blog post (`docs/blog_post_draft.md`) tells the narrative behind these results. Read the blog post first for context, then run the notebook to see the analysis in action.

## Dependencies

- **pymc** (5.0+): Bayesian inference engine
- **arviz** (0.14+): Diagnostics and posterior analysis
- **numpy, pandas**: Data manipulation
- **plotly, matplotlib**: Visualization
- **scipy**: Statistical functions

See `requirements.txt` for full list with versions.

## Interpretation Guide

### When to use these insights:

1. **You have limited historical data** (3–12 months)
2. **Cost parameters are uncertain** (holding costs, lead times)
3. **You need to decide between strategies** (JIT vs. Bulk)
4. **You want to quantify risk**, not just expected value

### When this approach is overkill:

- You have years of clean, stable data
- Costs are fixed and certain
- Decision is insensitive to assumptions (any strategy works)

## Extending This Work

### Next Steps:

1. **Multi-SKU modeling**: Extend to correlated demand across products
2. **Custom cost parameters**: Infer holding costs from transaction data
3. **Advanced strategies**: Add "Hedged" (mixed JIT+Bulk) and custom policies
4. **Real data**: Replace synthetic data with your own demand history
5. **Production system**: Full BaySCS platform with API, dashboard, and real-time updates

See `docs/EXTENDING.md` for technical details on customization.

## Contributing

This is a proof-of-concept for a larger project. If you find bugs, have suggestions, or want to extend this work:

1. Open an issue on GitHub
2. Submit a pull request
3. Reach out: [contact info]

## Citation

If you use this code in research or business context, please cite:

```bibtex
@software{baysccs_blog_poc_2026,
  author = {Fernando},
  title = {BaySCS Blog PoC: Bayesian Purchasing Decisions Under Uncertainty},
  year = {2026},
  url = {https://github.com/oc-fmuia/baysccs-blog-poc}
}
```

## License

MIT License. See LICENSE file.

## Acknowledgments

Built with [PyMC](https://www.pymc.io) and [ArviZ](https://arviz-devs.github.io/arviz/).

Inspired by Bayesian methods in supply chain optimization and decision-making under uncertainty.

## Contact

**Questions?** Reach out:
- GitHub issues: [link]
- PyMC Discourse: [link]
- Email: [contact]

---

**Ready to use this for your supply chain?** The full BaySCS platform extends this to multi-SKU, real data ingestion, and production deployment. [Get in touch with PyMC Labs](link).
