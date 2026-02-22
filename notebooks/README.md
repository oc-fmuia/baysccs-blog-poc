# Notebooks

## Main Analysis

**`baysccs_blog_poc.ipynb`** - The core notebook demonstrating Bayesian purchasing decisions under uncertainty.

### Sections:

1. **Setup** - Imports and configuration
2. **Data Generation** - Synthetic 1-year demand with trend, seasonality, noise
3. **Bayesian Inference** - PyMC structural time series model fitting
4. **Strategy Simulation** - JIT vs. Bulk purchasing under uncertainty
5. **What-If Analysis** - Cost negotiation scenario (10% unit cost reduction)
6. **Decision Robustness** - Testing across different scenarios
7. **Summary** - Key insights and takeaways

### Key Results:

- **Baseline:** Bulk saves ~$2.1k/year vs. JIT
- **What-If:** 10% cost reduction yields ~$2.8k Bulk advantage (not $1.37M naively expected)
- **Insight:** Costs compound through supply chain; different strategies interact with uncertainty differently

### Runtime:

~20 minutes on a standard laptop (3-5 min for MCMC inference, rest for simulations and plots)

### To Run:

```bash
jupyter notebook baysccs_blog_poc.ipynb
```

Then execute all cells or run interactively.
