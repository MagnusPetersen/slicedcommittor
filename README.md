# sliced-committor

[![Tests](https://github.com/MagnusPetersen/slicedcommittor/actions/workflows/test.yml/badge.svg)](https://github.com/MagnusPetersen/slicedcommittor/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Estimate the probability of reaching state B before state A. Supply equilibrium
samples, mark the two states, and fit a function you can evaluate and
differentiate at new points.

## Try it

From a checkout, run `python -m pip install .` with Python 3.10 or later.
This example uses a two-dimensional distribution with two basins.

```python
import jax
import numpy as np
from sliced_committor import fit

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(42)
samples = rng.normal(size=(4000, 2))
samples[:, 0] += rng.choice([-1.0, 1.0], size=len(samples))
q = fit(samples, in_A=samples[:, 0] < -1.5, in_B=samples[:, 0] > 1.5)

point = np.array([0.0, 0.0])
print(q(point))
print(jax.grad(q)(point))
```

## What the fit computes

1. Project the samples onto many directions and solve a one-dimensional
   reaction-diffusion problem on each projection.
2. Combine the profiles into a trial function, `q.trial`. The weights minimise
   a regularised Dirichlet energy while fixing the two basin means.
3. Fit a piecewise linear map to the trial values and gradients. The map
   sets the spacing of the levels. Each call to `q(points)` uses that same map.

The fit assumes reversible diffusion. By default the diffusion tensor is
proportional to the identity. Supply `feature_metric` when its shape matters.
The overall time scale cancels from the fit. Inferring an absolute reaction
rate requires additional information about the dynamics.

## Using the method

- [Quickstart](docs/quickstart.md) covers weights, multiple runs, the
  `molecular_settings()` preset, and when to clip predictions.
- [Examples](examples/README.md) compare the trial and final committors
  with a two-dimensional reference solution.
- [Theory](docs/theory.md) and [settings](docs/settings.md) explain the
  assumptions, filter and diagnostics.
- [Rates](docs/rates.md) and [umbrella sampling](docs/umbrella.md) cover
  the specialised estimators in `sliced_committor.rates` and
  `sliced_committor.umbrella`.
- [API reference](docs/api/index.md) lists the lower-level functions.
  Existing calls to `fit_committor` still return the clipped trial function.

## Paper and software

Magnus Petersen, Simon Lichtinger and Roberto Covino,
[Committors and Reaction Rates from Trial Functions That Violate the Boundary Conditions](https://doi.org/10.48550/arXiv.2608.02536).
The [reproduction package](https://doi.org/10.5281/zenodo.21703983) is maintained
separately. See [reproducibility](docs/reproducibility.md) for the numerical
checks and [CITATION.cff](CITATION.cff) for citation metadata.
