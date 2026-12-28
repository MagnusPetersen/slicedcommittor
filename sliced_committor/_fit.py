"""Fit a sliced trial function, then optimise the spacing of its levels."""

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .core._ebmc import _require_x64
from .core._stream import _FRAME_BATCH, fit_trial
from .core.directions import DirectionSamplingConfig
from .rates.quantities import _values_and_grad_sq
from .rates.readoff import variational_flux


@dataclass(frozen=True)
class FitSettings:
    """Slice parameters for :func:`fit`, with uniform directions by default.

    See :func:`compute_sliced_committor` for the one-dimensional solver
    parameters. The half-set spectral filter determines the regularisation.
    """

    n_directions: int = 256
    n_bins: int = 200
    seed: int = 42
    binning_method: str = "quantile"
    direction_sampling: DirectionSamplingConfig | None = None
    n_min: int = 10
    density_floor: float = 1e-6
    rd_kappa: float = 1e12


def molecular_settings(*, n_directions: int = 2048, seed: int = 0) -> FitSettings:
    """Return the common slice settings for AIB9, villin and chignolin.

    Override the number of directions for a convergence check, or the seed
    for an independent draw. Supply the feature metric and any frame weights
    to :func:`fit`. This preset deliberately has no uniform component.
    """
    return FitSettings(
        n_directions=n_directions,
        seed=seed,
        n_bins=10,
        binning_method="equal_width",
        direction_sampling=DirectionSamplingConfig(
            mode="lda", mu=0.4, alpha=0.0, lda_shrinkage=0.1
        ),
    )


@dataclass(frozen=True, eq=False)
class Committor:
    """Fitted differentiable function ``f(trial(x))`` for a point or batch.

    Attributes:
        trial: Unclipped weighted sum of the one-dimensional profiles.
        edges: Trial values at the knots of the fitted map.
        heights: Values of the map at those knots.
        variational_flux: Minimum quotient in the supplied metric. Physical
            rate constants also require a time scale and starting populations.
    """

    trial: Callable
    edges: jnp.ndarray
    heights: jnp.ndarray
    variational_flux: float

    def __call__(self, points):
        """Evaluate the fitted map without clipping or imposing basin labels."""
        return jnp.interp(self.trial(points), self.edges, self.heights)


def fit(
    samples,
    *,
    in_A,
    in_B,
    settings: FitSettings = FitSettings(),
    sample_weights=None,
    run_ids=None,
    feature_metric=None,
    level_bins: int = 25,
) -> Committor:
    """Fit the sliced committor and its optimal piecewise linear level map.

    Enable JAX float64 before fitting. The energy uses the ensemble weights.
    The two basin means are unweighted and fixed to zero and one.

    Args:
        samples: Equilibrium feature vectors, shape ``(N, dim)``.
        in_A, in_B: Disjoint boolean masks of length N, one per basin.
        settings: Slice parameters, e.g. :func:`molecular_settings`.
        sample_weights: Nonnegative frame weights summing to one, or None
            for an unbiased ensemble.
        run_ids: Optional run labels. The half-set filter splits contiguous
            blocks within each run and basin.
        feature_metric: Symmetric positive semidefinite diffusion tensor
            of shape ``(dim, dim)``, or None for the identity.
        level_bins: Number of equal-count bins for the final map.

    Returns:
        A :class:`Committor` that stores the fitted profiles and map. Training
        samples are discarded. Values may extend beyond the unit interval.
    """
    _require_x64()
    if settings.n_directions < 1 or settings.n_bins < 2 or level_bins < 1:
        raise ValueError("Need positive n_directions and level_bins and at least two slice bins.")
    if sample_weights is not None and np.any(np.asarray(sample_weights) < 0):
        raise ValueError("sample_weights must be nonnegative")
    samples = jnp.asarray(samples, dtype=jnp.float64)
    trial, metric = fit_trial(
        samples,
        in_A=in_A,
        in_B=in_B,
        settings=settings,
        sample_weights=sample_weights,
        run_ids=run_ids,
        feature_metric=feature_metric,
    )
    values, g2 = _values_and_grad_sq(trial, samples, metric, batch_size=_FRAME_BATCH)
    # Roundoff on flat slices would let the map rise at almost zero cost.
    floor = 1e-12 * np.average(g2, weights=sample_weights)
    flux = variational_flux(
        values,
        np.where(g2 > floor, g2, 0.0),
        in_A=in_A,
        in_B=in_B,
        sample_weights=sample_weights,
        n_bins=level_bins,
    )
    return Committor(trial, jnp.asarray(flux["edges"]), jnp.asarray(flux["heights"]), flux["nu"])
