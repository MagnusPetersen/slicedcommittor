"""Fit the Wolfe-Quapp committor and compare both stages with a PDE solution.

The model is fitted once. The middle panel shows the trial function, and
the last panel shows the same fit after optimising its level spacing.
"""

from __future__ import annotations

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.interpolate import RegularGridInterpolator
from scipy.special import expit

jax.config.update("jax_enable_x64", True)  # the weight solve needs float64

from _wolfe_quapp import (
    BETA,
    CENTRE_A,
    CENTRE_B,
    DOMAIN,
    DOUBLE_COL,
    HIGHLIGHT,
    N_SAMPLE_GRID,
    N_SAMPLES,
    PDE_N_GRID,
    PDE_TOL,
    STATE_RADIUS,
    apply_paper_style,
    boltzmann_samples,
    example_settings,
    jacobi_committor_2d,
    potential,
)

import sliced_committor as sc

apply_paper_style()

# log-spaced iso-committor levels for the overlay
CONTOUR_LEVELS = list(expit(np.linspace(np.log(0.01 / 0.99), np.log(0.99 / 0.01), 13)))


def main():
    # ------------------------------------------------------------------------
    # 1. (N, dim) samples and two boolean basin masks
    # ------------------------------------------------------------------------
    print("[1] Generating samples...")
    samples = boltzmann_samples()
    in_A = np.linalg.norm(samples - CENTRE_A, axis=1) < STATE_RADIUS
    in_B = np.linalg.norm(samples - CENTRE_B, axis=1) < STATE_RADIUS
    print(f"    samples.shape = {samples.shape}, |A| = {in_A.sum():,}, |B| = {in_B.sum():,}")
    model = sc.fit(samples, in_A=in_A, in_B=in_B, settings=example_settings())
    print(f"[2] Variational flux = {model.variational_flux:.6f}")
    print(f"    q(0, 0) = {float(model(np.zeros(2))):.4f}")

    # Clip only for scoring and display. Both panels use the same grid.
    xs = np.linspace(*DOMAIN, N_SAMPLE_GRID)
    EX, EY = np.meshgrid(xs, xs, indexing="xy")
    pts = np.stack([EX.ravel(), EY.ravel()], axis=1)
    grid_A = np.linalg.norm(pts - CENTRE_A, axis=1) < STATE_RADIUS
    grid_B = np.linalg.norm(pts - CENTRE_B, axis=1) < STATE_RADIUS
    q_grid = {}
    for name, predict in (("trial", model.trial), ("final", model)):
        values = np.clip(predict(pts), 0.0, 1.0)
        values[grid_A], values[grid_B] = 0.0, 1.0
        q_grid[name] = values.reshape(EX.shape)

    print(f"[3] PDE baseline ({PDE_N_GRID}x{PDE_N_GRID}, tol={PDE_TOL:.0e})...")
    q_pde_raw, X_pde, Y_pde, pde_iters, pde_delta = jacobi_committor_2d()
    print(f"    converged in {pde_iters:,} iterations; final max|dq| = {pde_delta:.2e}")
    interp = RegularGridInterpolator(
        (Y_pde[:, 0], X_pde[0, :]),
        q_pde_raw,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    q_pde = interp(np.stack([EY.ravel(), EX.ravel()], axis=1)).reshape(EX.shape)
    rho = np.exp(-BETA * potential(EX, EY))
    mask = (rho > 1e-3 * rho.max()) & np.isfinite(q_pde)
    score = mask & ~(grid_A | grid_B).reshape(mask.shape)
    rmse = {
        name: float(np.sqrt(np.nanmean((qg - q_pde)[score] ** 2))) for name, qg in q_grid.items()
    }
    print(
        "    RMSE on the density-masked transition region: "
        + ", ".join(f"{k} = {v:.4f}" for k, v in rmse.items())
    )

    # ------------------------------------------------------------------------
    # 4. the figure
    # ------------------------------------------------------------------------
    print("\n[4] Plotting...")
    F = BETA * potential(EX, EY)
    F -= F[mask].min()
    F_vmax = np.percentile(F[mask], 92)
    F_plot = np.where(mask, F, np.nan)
    q_pde_m = np.where(mask, q_pde, np.nan)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(DOUBLE_COL, 2.40), gridspec_kw=dict(wspace=0.32)
    )

    def backdrop(ax, alpha):
        ax.imshow(
            F_plot,
            origin="lower",
            extent=[*DOMAIN, *DOMAIN],
            cmap="Greys",
            vmin=0,
            vmax=F_vmax,
            aspect="auto",
            alpha=alpha,
        )
        ax.contour(
            EX,
            EY,
            mask.astype(float),
            levels=[0.5],
            colors="grey",
            linewidths=0.5,
            linestyles=":",
            zorder=2,
        )

    def basins(ax):
        for centre, lab in zip((CENTRE_A, CENTRE_B), ("A", "B")):
            ax.add_patch(
                Circle(centre, STATE_RADIUS, fill=False, edgecolor="black", linewidth=1.0, zorder=5)
            )
            ax.text(*centre, lab, ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

    def frame(ax):
        ax.set_xlim(DOMAIN)
        ax.set_ylim(DOMAIN)
        ax.set_aspect("equal")
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.set_xlabel(r"$x_1$", labelpad=1)

    backdrop(ax_a, alpha=0.85)
    show = np.random.default_rng(0).choice(N_SAMPLES, size=4000, replace=False)
    ax_a.scatter(samples[show, 0], samples[show, 1], s=1, c="0.25", alpha=0.45, zorder=3, lw=0)
    basins(ax_a)
    frame(ax_a)
    ax_a.set_ylabel(r"$x_2$", labelpad=2)
    ax_a.set_title("(a) Equilibrium samples", pad=4)

    def overlay(ax, name, title):
        backdrop(ax, alpha=0.55)
        ax.contour(EX, EY, q_pde_m, levels=CONTOUR_LEVELS, colors="black", linewidths=0.9, zorder=3)
        ax.contour(
            EX,
            EY,
            np.where(mask, q_grid[name], np.nan),
            levels=CONTOUR_LEVELS,
            colors=HIGHLIGHT,
            linewidths=0.9,
            linestyles="--",
            zorder=4,
        )
        basins(ax)
        ax.legend(
            handles=[
                Line2D([0], [0], color="black", lw=0.9, label="PDE reference"),
                Line2D([0], [0], color=HIGHLIGHT, lw=0.9, ls="--", label="Sliced estimate"),
            ],
            loc="upper right",
            fontsize=6,
            framealpha=0.85,
            handlelength=1.8,
        )
        ax.text(
            0.03,
            0.03,
            f"RMSE = {rmse[name]:.3f}",
            transform=ax.transAxes,
            fontsize=7,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="none"),
        )
        frame(ax)
        ax.set_title(title, pad=4)

    overlay(ax_b, "trial", "(b) Trial function")
    overlay(ax_c, "final", "(c) Fitted committor")
    ax_b.tick_params(labelleft=False)
    ax_c.tick_params(labelleft=False)

    out = "01_wolfe_quapp_2d.png"
    fig.savefig(out)
    fig.savefig(out.replace(".png", ".pdf"))
    print(f"saved plot to {out} (+ .pdf)")


if __name__ == "__main__":
    main()
