"""The final callable agrees with the full, diagnostic calculation."""

import jax
import numpy as np
import pytest

import sliced_committor as sc
from sliced_committor.core import _stream

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def ensemble():
    x = np.random.default_rng(140).normal(size=(801, 4))
    y = x[:, 0] + 0.1 * x[:, 1]
    return x, y < -0.95, y > 0.95


def test_molecular_preset():
    settings = sc.molecular_settings()
    assert (settings.n_directions, settings.seed) == (2048, 0)
    assert (settings.n_bins, settings.binning_method) == (10, "equal_width")
    assert settings.direction_sampling == sc.DirectionSamplingConfig(
        mode="lda", mu=0.4, alpha=0.0, lda_shrinkage=0.1
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_fit_matches_full_basis(ensemble, weighted, monkeypatch):
    x, a, b = ensemble
    w = metric = runs = None
    if weighted:
        w = np.exp(0.7 * x[:, 2] + 0.25 * x[:, 0])
        w /= w.sum()
        metric = np.diag([1.0, 0.5, 1.2, 1.5])
        runs = np.arange(len(x)) // 173
    options = dict(in_A=a, in_B=b, sample_weights=w, run_ids=runs, feature_metric=metric)
    settings = sc.molecular_settings(n_directions=32)
    # Both the direction and frame dimensions have incomplete last blocks.
    monkeypatch.setattr(_stream, "_DIRECTION_BATCH", 13)
    monkeypatch.setattr(_stream, "_FRAME_BATCH", 127)
    with pytest.warns(UserWarning, match="alpha"):
        model = sc.fit(x, settings=settings, **options)
        clipped, details = sc.fit_committor(x, return_details=True, **vars(settings), **options)

    trial = sc.build_committor(details.result, details.weights, clip=False)
    u = np.asarray(trial(x))
    grad = np.asarray(sc.committor_gradient(trial, x))
    g2 = np.sum(grad * (grad @ metric if weighted else grad), axis=1)
    g2[g2 <= 1e-12 * np.average(g2, weights=w)] = 0
    flux = sc.variational_flux(u, g2, in_A=a, in_B=b, sample_weights=w, n_bins=25)
    np.testing.assert_allclose(clipped(x), np.clip(u, 0, 1), atol=1e-12)
    np.testing.assert_allclose(model.trial(x), u, atol=1e-9)
    np.testing.assert_allclose(model(x), flux["q_tilde"], atol=1e-9)
    assert model.variational_flux == pytest.approx(flux["nu"], rel=1e-9)
    assert abs(model(x)[a].mean()) < 1e-10
    assert abs(model(x)[b].mean() - 1) < 1e-10


def test_map_is_frozen_and_differentiable(ensemble):
    x, a, b = ensemble
    model = sc.fit(
        x, in_A=a, in_B=b, settings=sc.FitSettings(n_directions=32, n_bins=20), level_bins=12
    )
    test = np.random.default_rng(3).normal(size=(7, x.shape[1]))
    expected = np.interp(model.trial(test), model.edges, model.heights)
    assert len(model.edges) == 13
    np.testing.assert_allclose(jax.jit(model)(test), expected, atol=1e-10)
    np.testing.assert_allclose(jax.vmap(model)(test), expected, atol=1e-10)
    assert model(test[0]).shape == ()
    point = test[0]
    dx = np.eye(x.shape[1]) * 1e-6
    numerical = (model(point + dx) - model(point - dx)) / 2e-6
    np.testing.assert_allclose(jax.grad(model)(point), numerical, atol=1e-7)


def test_plateau_has_constant_height():
    u = np.linspace(0, 1, 120)
    g2 = np.where((u > 1 / 3) & (u < 2 / 3), 0.0, 1.0)
    flux = sc.variational_flux(u, g2, in_A=u < 0.1, in_B=u > 0.9, n_bins=3)
    assert flux["heights"][1] == flux["heights"][2]
    q = np.interp(u, flux["edges"], flux["heights"])
    np.testing.assert_allclose(q, flux["q_tilde"], atol=1e-14)


def test_fit_rejects_bad_inputs(ensemble):
    x, a, b = ensemble
    with pytest.raises(ValueError, match="nonnegative"):
        sc.fit(x, in_A=a, in_B=b, sample_weights=-np.ones(len(x)))
    with pytest.raises(ValueError, match="level_bins"):
        sc.fit(x, in_A=a, in_B=b, level_bins=0)
