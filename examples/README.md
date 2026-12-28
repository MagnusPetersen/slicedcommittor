# Wolfe-Quapp examples

All three examples draw equilibrium samples from the same analytic
two-dimensional potential. The first two share one fit configuration.
A separate grid calculation provides a reference solution.

From the repository root, run

```bash
python -m pip install ".[examples]"
cd examples
python 01_wolfe_quapp_2d.py
```

1. [Fit the committor](01_wolfe_quapp_2d.py). Inspect the trial function
   and the final fitted map on the same grid. Compare their contours
   and transition-region errors against the reference.
2. [Estimate rates](02_rates_wolfe_quapp.py). Use the same fit and a
   known mobility, measure diffusion in simulated dynamics and compare
   profile estimators.
3. [Inspect model selection](03_model_selection_wolfe_quapp.py). Use
   the diagnostic interface to rank trial bases by held-out energy and
   bootstrap the weights. This example illustrates the optional diagnostic.
   The paper's molecular preset uses the held-out frame changes described
   in [the settings guide](../docs/settings.md).

The plotting scripts write PNG and PDF files in the working directory.
