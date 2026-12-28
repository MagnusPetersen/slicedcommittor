# Quickstart

## Install

From the repository root, install the library in a Python 3.10 or newer
environment. The core dependencies are JAX, NumPy and SciPy.

```bash
python -m pip install .
```

Use `python -m pip install ".[umbrella]"` for trajectory I/O and MBAR, or
`python -m pip install ".[examples]"` for the plotting examples.

## Fit and evaluate

Each row of `samples` is a configuration. The two boolean masks must be
disjoint and each must include at least one sample. A frame outside both
states has two false labels. Enable float64 before fitting because the
weight solve can be ill-conditioned.

```python
import jax
import numpy as np
from sliced_committor import fit

jax.config.update("jax_enable_x64", True)
model = fit(samples, in_A=in_A, in_B=in_B)
values = model(points)
gradient = jax.grad(model)(points[0])
```

The result stores one-dimensional profiles, their weights and a fitted
map. Evaluating a point by itself gives the same prediction as evaluating
it in a batch. Neither call needs the training data.

## Trial and final committor

```python
trial = model.trial(points)
values = np.interp(trial, model.edges, model.heights)
flux = model.variational_flux
```

The interpolation above illustrates what `model(points)` does in JAX.
The map uses 25 equal-count bins by default. Change `level_bins` in
`fit` to adjust this resolution. Its knots depend on the training data.

The fit enforces basin *means*. Individual predictions can fall outside
the unit interval. For display or scoring, clip the final values and set
known basin labels explicitly. Use the original smooth pieces to compute
gradients.

```python
display = np.clip(model(samples), 0.0, 1.0)
display[in_A], display[in_B] = 0.0, 1.0
```

The variational flux is expressed in the metric of the fit. A physical
rate also needs a time scale and the starting population. See [rates](rates.md).

## Molecular systems

Pass a symmetric positive semidefinite `feature_metric` if the diffusion
in feature space is anisotropic. For biased ensembles supply nonnegative
frame weights that sum to one. The weights enter the slice histograms,
the energy and the level map. The basin means are unweighted.

For multiple trajectories or umbrella windows, use a unique run label
for each independent stretch. Preserve frame order inside each run. The
filter then splits each run into contiguous blocks.

```python skip
from sliced_committor import fit, molecular_settings

model = fit(
    features,
    in_A=in_A,
    in_B=in_B,
    settings=molecular_settings(),
    sample_weights=weights,
    run_ids=runs,
    feature_metric=metric,
)
```

The common molecular preset uses 2,048 directions and seed 0.
`molecular_settings(n_directions=1024)` changes only the number of slices.
The preset deliberately omits the uniform component, so the sampler warns
about coverage. It does not construct molecular features, assign basins
or choose the diffusion tensor. The [settings guide](settings.md) gives
the full list.

## Existing analyses

`fit_committor` retains its original behaviour. It clips the trial values
and supports optional basin masks. Use this lower-level route to inspect
the slice basis, try a different ridge, or bootstrap the weights.

```python
from sliced_committor import fit_committor

clipped, details = fit_committor(samples, in_A=in_A, in_B=in_B, return_details=True)
print(details.result.summary())
print(details.weights.dirichlet_energy)
```

The diagnostic route stores all projections. The high-level `fit`
processes directions and frames in blocks. It retains a square Gram
matrix during fitting, so doubling the number of directions quadruples
the storage needed for that matrix.
