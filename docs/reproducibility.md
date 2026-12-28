# Reproducibility

## Comparing two runs

Keep the seed, frame order, run labels and numerical environment fixed.
The seed controls the direction draw and any subsampling used to estimate
quantiles. The filter splits each run into consecutive blocks within each
basin and the transition region. Shuffling frames changes those blocks.

Results can vary in the last digits when the CPU, JAX build, BLAS thread
count or batch size changes. A projected sample exactly on a bin centre
can move to either adjacent slope under rounding. This affects the Gram
matrix, especially with repeated frames and quantile bins. If the solve
is ill-conditioned, small changes to the matrix can move the coefficients
more than the predictions.

On the reference fixtures with JAX 0.5.3, 0.6.2 and 0.10.2, CPU builds
gave differences around `1e-5` in the half-set committor and up to `1e-2`
relative in individual weights. On a small fixture with repeated frames
the scalar ridge gave differences around `1e-3` in the committor.
These measurements describe the fixtures. When comparing fits on new
data, check the predictions and energies directly.

Two implementation details help keep the solve reproducible.

- Uniform frame weights are `ones(N) / N`. The solver uses supplied
  weights directly, so normalise them before calling it.
- The half-set solver applies the inverse in the filter's eigenbasis.
  Rebuilding the filtered matrix and factorising it can lose precision
  when its eigenvalues span many orders of magnitude. The scalar ridge
  uses SciPy's Cholesky solve with a least-squares fallback.

## Reference tests

The [reference fixtures](https://github.com/MagnusPetersen/slicedcommittor/tree/main/sliced_committor/tests/golden)
cover the slice basis, weights, half-set matrices and held-out energy on
two examples. The scripts alongside the fixtures record how they were
generated. The test suite checks the predictions, weights and scalar
summaries against measured differences between environments. CI runs
these checks with both the oldest supported JAX and the current version.

The strict check requires the original CPU, JAX 0.5.3 and the original
BLAS thread settings. It checks half-set weights bit for bit and scalar
ridge weights to `1e-13`.

```bash
SLICED_COMMITTOR_GOLDEN_TIER=strict python -m pytest -q \
  sliced_committor/tests/test_golden.py sliced_committor/tests/test_halfset.py
```

## The paper

The [reproduction package](https://doi.org/10.5281/zenodo.21703983) carries
its own library, data and scripts. Its default import path deliberately
prefers that copy. To check a separately installed wheel, set
`SCPAPER_USE_INSTALLED_LIB=1` before importing `scpaper` and inspect
`scpaper.lib_version()`.

Version 1.1 exposes the complete fit. The release checks compare it with
the paper's molecular committors at 1,024, 2,048 and 4,096 directions
with seed 0. AIB9 and chignolin use the public inputs. Villin requires a
separate trajectory licence. The chignolin rate calculation also needs
the projected gradients at individual frames and a measured diffusion
scale.

## Temperature

Temperature affects the equilibrium samples. Once the samples, weights
and diffusion tensor are fixed, the [fit](theory.md) needs no separate
inverse temperature. To express `result.free_energies` in physical units,
multiply the dimensionless values by the thermal energy.
