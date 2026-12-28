"""Fit differentiable committors from equilibrium samples and two basin labels.

Enable JAX float64 and use :func:`fit` for the complete committor. The
lower-level :func:`fit_committor` returns the clipped trial function.
"""

from ._fit import Committor, FitSettings, fit, molecular_settings
from .core._ebmc import Bootstrap, RepresentationError, Weights, bootstrap_weights, solve_weights
from .core.committor import (
    CommittorFit,
    build_committor,
    committor_gradient,
    fit_committor,
    rescale_transition,
)
from .core.directions import (
    DirectionSamplingConfig,
    compute_lda_axis,
    directions_uniform,
    sample_power_spherical_mixture,
)
from .core.metric import AngleSign, sincos_pullback_metric
from .core.solver import SlicedCommittorResult, compute_sliced_committor
from .rates import (
    PlateauWindow,
    PooledDiffusion,
    Profile,
    basin_populations,
    committor_diffusion_from_cv,
    committor_diffusion_from_cv_reparam,
    committor_grad_sq,
    committor_rate,
    density,
    diffusion_profile,
    find_plateau,
    flux_flatness,
    hummer_diffusion,
    lag_scan,
    linear_response_grad_sq,
    pooled_acf_diffusion,
    rate_from_profiles,
    value_at,
    variational_flux,
)

__all__ = [
    "fit",
    "molecular_settings",
    "FitSettings",
    "Committor",
    # the committor
    "fit_committor",
    "build_committor",
    "committor_gradient",
    "rescale_transition",
    "CommittorFit",
    "compute_sliced_committor",
    "SlicedCommittorResult",
    # the weights
    "solve_weights",
    "Weights",
    "bootstrap_weights",
    "Bootstrap",
    "RepresentationError",
    # directions
    "DirectionSamplingConfig",
    "directions_uniform",
    "compute_lda_axis",
    "sample_power_spherical_mixture",
    # the feature-space metric
    "sincos_pullback_metric",
    "AngleSign",
    # rates: the {D_q, pi} pair and its reductions
    "density",
    "committor_grad_sq",
    "basin_populations",
    "diffusion_profile",
    "lag_scan",
    "hummer_diffusion",
    "pooled_acf_diffusion",
    "PooledDiffusion",
    "committor_diffusion_from_cv",
    "committor_diffusion_from_cv_reparam",
    "linear_response_grad_sq",
    "committor_rate",
    "rate_from_profiles",
    "variational_flux",
    "Profile",
    "value_at",
    "flux_flatness",
    "find_plateau",
    "PlateauWindow",
]

__version__ = "1.1.0"
