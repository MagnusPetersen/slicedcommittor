"""Fit the half-set trial function without retaining an M by N projection matrix."""

import jax
import jax.numpy as jnp
import numpy as np

from . import _halfset as hs
from ._ebmc import RepresentationError, _gate, _sample_weights, _solve
from ._moments import basin_moments, slice_values
from .committor import _trial
from .gram import _compute_derivative_matrix, _slope_gram, cos_matrix_from_metric
from .solver import _Basis1D, _basis_1d, _slice_blocks

# Slice construction needs all frames along a few directions. The Gram and
# gradients need all directions at a few frames. Neither needs both at once.
_DIRECTION_BATCH = 64
_FRAME_BATCH = 4096


@jax.jit
def _add_block(gram, basis, points, weights):
    slopes = _compute_derivative_matrix(
        basis.slice_coords, basis.committors_1d, basis.directions @ points.T
    )
    return gram + _slope_gram(slopes, weights)


def _half_gram(basis, samples, weights, cosine, indices):
    mass = weights[indices].sum()
    if mass <= 0:
        raise ValueError("Both half-sets need positive weight. Check run_ids and sample_weights.")
    gram = jnp.zeros_like(cosine)
    for start in range(0, len(indices), _FRAME_BATCH):
        ix = indices[start : start + _FRAME_BATCH]
        gram = _add_block(gram, basis, samples[ix], weights[ix])
    return np.asarray(gram) * cosine / mass


def _profiles(blocks):
    """Keep the per-direction profiles and moments, discard the projections."""
    parts, means_a, means_b = [], [], []
    for block in blocks:
        moments = basin_moments(block, slice_values(block))
        parts.append(_basis_1d(block))
        means_a.append(moments.a)
        means_b.append(moments.b)
    basis = _Basis1D(*(jnp.concatenate(fields) for fields in zip(*parts)))
    if not bool(basis.valid_mask.any()):
        raise RepresentationError("No direction produced a finite slice committor.")

    # Every block carries the same validated frame weights and metric.
    return (
        basis,
        np.concatenate(means_a),
        np.concatenate(means_b),
        np.asarray(_sample_weights(block)),
        block.feature_metric,
    )


def fit_trial(samples, *, in_A, in_B, sample_weights, run_ids, feature_metric, settings):
    """Use the same profile, moment, spectral filter and solve as the diagnostic API."""
    blocks = _slice_blocks(
        samples,
        in_A=in_A,
        in_B=in_B,
        sample_weights=sample_weights,
        direction_batch_size=_DIRECTION_BATCH,
        feature_metric=feature_metric,
        **vars(settings),
    )
    basis, a, b, weights, metric = _profiles(blocks)
    cosine = np.asarray(cos_matrix_from_metric(basis.directions, metric))
    strata = hs.basin_strata(in_A, in_B, run_ids)
    halves = hs.make_folds(len(samples), hs.N_FOLDS, strata=strata) % 2
    g1, g2 = (
        _half_gram(basis, samples, weights, cosine, np.flatnonzero(halves == h)) for h in (0, 1)
    )
    regular, eig = hs.regularized_gram(g1, g2, basis.valid_mask)
    out = _solve(regular, a, b, basis.valid_mask, eig=eig)
    _gate(out, raise_on_degenerate=True)
    return _trial(basis, out["w"], out["c"], clip=False, batch_size=_FRAME_BATCH), metric
