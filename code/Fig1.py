
"""Generate Figure 1: reciprocal lattice and chiral forcing.

Requires NumPy, Matplotlib, and a LaTeX installation containing ``amsmath``.
Run from any directory with

    python code/Fig1.py

The vector file ``Fig1.pdf`` is written beside this source file.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.transforms import Bbox
import numpy as np





OMEGA_TAU = (10.0 - np.sqrt(2.0)) / 7.0*2


SCIPOST_TEXT_WIDTH_PT = 426.79135
SCIPOST_FIGURE_FRACTION = 1.00
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_FIGURE_FRACTION * SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN, 4.15)
TOP_CROP_IN = 0.22
OUTPUT_BASENAME = "Fig1"
OUTPUT_DPI = 400
REALIZATION_SEED = 17

plt.style.use(Path(__file__).with_name("aps_publication.mplstyle"))


A_COLOR = "#E4473D"
B_COLOR = "#3478C8"
FORCE_COLOR = "#7B3FC6"
COL = {
    "gray": "#777777",
    "dark": "#202020",
}

OUTPUT_DIR = Path(__file__).resolve().parent

SQRT3 = np.sqrt(3.0)
DELTA_VEC = np.array([
    [0.0, -1.0],
    [SQRT3 / 2.0, 0.5],
    [-SQRT3 / 2.0, 0.5],
])

plt.rcParams.update({
    
    
    "text.usetex": True,
    "text.latex.preamble": (
        r"\usepackage[T1]{fontenc}"
        r"\usepackage[bitstream-charter]{mathdesign}"
        r"\usepackage{amsmath}"
    ),
    
    "font.family": "serif",
    "font.size": 11.0,
    "axes.labelsize": 11.0,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "lines.linewidth": 1.25,
    "legend.fontsize": 10.5,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def panel(ax, label: str, x: float = -0.105, y: float = 1.055) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes, fontsize=16.0,
        fontweight="bold", va="top", ha="left", clip_on=False,
    )


def spring(
    ax,
    p0,
    p1,
    *,
    color: str = "#555555",
    lw: float = 0.72,
    coils: int = 7,
    amplitude: float = 0.045,
) -> None:
    """Draw a compact coil between two lattice sites."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    direction = p1 - p0
    length = np.linalg.norm(direction)
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]])
    t = np.linspace(0.0, 1.0, 90)
    envelope = np.sin(np.pi * np.clip((t - 0.10) / 0.80, 0.0, 1.0)) ** 2
    offset = amplitude * envelope * np.sin(2.0 * np.pi * coils * (t - 0.10) / 0.80)
    points = p0[None, :] + t[:, None] * direction[None, :] + offset[:, None] * normal[None, :]
    ax.plot(points[:, 0], points[:, 1], color=color, lw=lw, zorder=1)


def chiral_ou_realization(
    omega_tau: float,
    *,
    seed: int = REALIZATION_SEED,
    dt_over_tau: float = 0.01,
    burn_steps: int = 3000,
    sample_steps: int = 500,
) -> np.ndarray:
    """Return one stationary Euler--Maruyama realization of (f_x, f_y).

    Time is measured in units of tau and D_a is set to one. The burn-in is
    discarded, so the returned path is a sample of the stationary process
    represented by the equation printed in panel b.
    """
    rng = np.random.default_rng(seed)
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    force = np.zeros(2)
    path = np.empty((sample_steps, 2))
    noise_scale = np.sqrt(2.0 * dt_over_tau)
    for step in range(burn_steps + sample_steps):
        drift = -force*0.1 + omega_tau * (rotation @ force)
        force += drift * dt_over_tau + noise_scale * rng.normal(size=2)
        if step >= burn_steps:
            path[step - burn_steps] = force
    return path


def mechanics_panel(ax) -> None:
    """Panel a: reciprocal lattice and mechanical equation."""
    ax.set_aspect("equal")
    ax.set_xlim(-2.82, 2.82)
    ax.set_ylim(-3.12, 2.28)
    ax.axis("off")
    panel(ax, "a)", x=-0.035, y=1.08)

    a1 = DELTA_VEC[1] - DELTA_VEC[0]
    a2 = DELTA_VEC[2] - DELTA_VEC[0]
    sites_a: dict[tuple[float, ...], np.ndarray] = {}
    sites_b: dict[tuple[float, ...], np.ndarray] = {}
    cells = []
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            a = n1 * a1 + n2 * a2
            b = a + DELTA_VEC[0]
            if -2.62 < a[0] < 2.62 and -2.05 < a[1] < 2.18:
                sites_a[tuple(np.round(a, 8))] = a
                cells.append(a)
            if -2.62 < b[0] < 2.62 and -2.05 < b[1] < 2.18:
                sites_b[tuple(np.round(b, 8))] = b

    for a in cells:
        for delta in DELTA_VEC:
            b = a + delta
            if -2.70 < b[0] < 2.70 and -2.18 < b[1] < 2.28:
                spring(ax, a, b)

    for point in sites_a.values():
        ax.add_patch(Circle(
            point, 0.095, facecolor=A_COLOR, edgecolor=COL["dark"],
            lw=0.42, zorder=3,
        ))
    for point in sites_b.values():
        ax.add_patch(Circle(
            point, 0.095, facecolor=B_COLOR, edgecolor=COL["dark"],
            lw=0.42, zorder=3,
        ))

    
    
    callout = dict(
        color="#0E0D0D", fontsize=9.8, ha="center", va="center",
        arrowprops=dict(
            arrowstyle="->", color="#0E0D0D", lw=0.75,
            shrinkA=2.0, shrinkB=1.5,
        ),
    )
    ax.annotate(
        "Stiffness" r" $\kappa$",
        xy=(-1.2, 1.7), xytext=(-0.62, 2.46), **callout,
    )
    origin = np.array([0.0, -1.5])
    primitive_cell = np.array([origin, origin + a1, origin + a1 + a2, origin + a2])
    ax.add_patch(Polygon(
        primitive_cell, closed=True, facecolor="#B9B8B82D",
        edgecolor=COL["gray"], lw=0.75, ls=(0, (3, 2)), zorder=4,
    ))
    ax.text(
        0.0, 0.35, "Primitive\ncell", fontsize=10.0,
        color="#1E1C1C", ha="center", va="center",
    )

    ax.add_patch(FancyArrowPatch(
        (1.95, 0.10), (1.50, 0.1), connectionstyle="arc3,rad=0.72",
        arrowstyle="-|>", mutation_scale=7.5, lw=0.95, color=FORCE_COLOR,
    ))
    ax.text(1.82, 0.54, r"$\boldsymbol{f}_i(t)$", color=FORCE_COLOR,
            fontsize=11.0, ha="center")

    handles = [
        Line2D([], [], marker="o", ls="", ms=5.0, markerfacecolor=A_COLOR,
               markeredgecolor=COL["dark"], markeredgewidth=0.35,
               label=r"A: $\mu_A=\mu+\delta$"),
        Line2D([], [], marker="o", ls="", ms=5.0, markerfacecolor=B_COLOR,
               markeredgecolor=COL["dark"], markeredgewidth=0.35,
               label=r"B: $\mu_B=\mu-\delta$"),
    ]
    mechanics_legend = ax.legend(
        handles=handles, ncol=2, loc="lower center", frameon=False,
        bbox_to_anchor=(0.5, 0.055), columnspacing=1.0,
        handletextpad=0.25, fontsize=10.5,
        title="Isotropic onsite pinning", title_fontsize=9.8,
    )

    box = FancyBboxPatch(
        (-2.52, -3.00-0.53), 5.04, 0.48,
        boxstyle="round,pad=.025,rounding_size=.07",
        facecolor="#F7F7F7", edgecolor=COL["dark"], lw=0.60,
        clip_on=False, zorder=-2
    )
    ax.add_patch(box)
    ax.text(
        0.0, -2.76-0.53,
        r"$\gamma\dot{\boldsymbol{u}}_i=-\sum_j\boldsymbol K_{ij}\boldsymbol{u}_j+\boldsymbol{f}_i"
        r"\qquad \boldsymbol{K}_{ij}=\boldsymbol{K}_{ji}$",
        ha="center", va="center", fontsize=11.0,
    )
    ax.text(
        0.0, -2.76-0.53-0.638,
        "Reciprocal lattice dynamics with isotropic pinning\n"+
        "and chiral active stochastic driving",
        ha="center", va="center", fontsize=10.0,
    )

def realization_panel(ax) -> None:
    """Panel b: one stationary phase-space trajectory and its SDE."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    panel(ax, "b)", x=-0.075, y=0.8)

    trajectory = chiral_ou_realization(OMEGA_TAU)
    extent = 1.08 * np.quantile(np.abs(trajectory), 0.995)
    phase = ax.inset_axes([0.01, 0.08, 0.44, 0.82])
    phase.set_aspect("equal")
    phase.set_xlim(-extent, extent)
    phase.set_ylim(-extent, extent)
    phase.axis("off")
    
    
    axis_end = 0.94 * extent
    for start, end in [((-axis_end, 0.0), (axis_end, 0.0)),
                       ((0.0, -axis_end), (0.0, axis_end))]:
        phase.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=9.0,
            lw=0.65, color=COL["dark"], zorder=1,
        ))

    segments = np.stack([trajectory[:-1], trajectory[1:]], axis=1)
    base_rgba = np.asarray(to_rgba(FORCE_COLOR))
    colors = np.repeat(base_rgba[None, :], len(segments), axis=0)
    colors[:, 3] = np.linspace(0.10, 0.90, len(segments))
    phase.add_collection(LineCollection(segments, colors=colors,
                                        linewidths=0.72, zorder=2))
    phase.scatter(*trajectory[0], s=5, facecolors="white",
                  edgecolors=FORCE_COLOR, linewidths=0.5, zorder=3)
    phase.scatter(*trajectory[-1], s=7, color=FORCE_COLOR, zorder=4)
    phase.add_patch(FancyArrowPatch(
        trajectory[-12], trajectory[-1], arrowstyle="-|>",
        mutation_scale=7.0, lw=0.8, color=FORCE_COLOR, zorder=4,
    ))
    phase.text(0.87 * extent, -0.12 * extent, r"$f_{i,x}$",
               fontsize=11.0, ha="right", va="top")
    phase.text(0.09 * extent, 0.87 * extent, r"$f_{i,y}$",
               fontsize=11.0, ha="left", va="bottom")
    
    ax.text(0.74, 0.5, "Chiral Ornstein-\nUhlenbeck process", fontsize=10.5, ha="center", va="center")

    ax.text(
        0.0, 0.15,
        r"$\dot{\boldsymbol{f}}_i=-\boldsymbol{f}_i/\tau+\Omega \boldsymbol{\varepsilon}\boldsymbol{f}_i+\sqrt{2D_a/\tau}\,\boldsymbol{\xi}_i$",
        fontsize=11.0, va="top", ha="left", linespacing=1.25,
    )

def correlation_panel(ax) -> None:
    """Panel c: analytic xx and xy correlations and their curves."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    panel(ax, "c)", x=-0.075, y=1.12)

    ax.text(
        -0.08, 0.97,
        r"$\langle f_{i,x}(t)f_{i,x}(t+\Delta t)\rangle=D_a e^{-|\Delta t|/\tau}\cos(\Omega\Delta t)$",
        fontsize=10.5, va="top", linespacing=1.12,
    )
    ax.text(
        -0.08, 0.83,
        r"$\langle f_{i,x}(t)f_{i,y}(t+\Delta t)\rangle=D_a e^{-|\Delta t|/\tau}\sin(\Omega\Delta t)$",
        fontsize=10.5, va="top", linespacing=1.12,
    )

    
    plot = ax.inset_axes([0.11, 0.14, 0.87, 0.485])
    lag = np.linspace(-4.5, 4.5, 900)
    envelope = np.exp(-np.abs(lag))
    xx = envelope * np.cos(OMEGA_TAU * lag)
    xy = envelope * np.sin(OMEGA_TAU * lag)
    plot.plot(lag, xx, color=B_COLOR, lw=1.2, label=r"${xx}$")
    plot.plot(lag, xy, color=A_COLOR, lw=1.2, label=r"${xy}$")
    plot.plot(lag, envelope, color=COL["gray"], lw=0.65, ls="--")
    plot.plot(lag, -envelope, color=COL["gray"], lw=0.65, ls="--")
    plot.axhline(0, color=COL["dark"], lw=0.5)
    plot.axvline(0, color="#BBBBBB", lw=0.5)
    plot.set_ylabel(r"$\dfrac{\langle \boldsymbol{f}_i(0) \boldsymbol{f}_i^{\mathsf T}(\Delta t)\rangle}{D_a}$", labelpad=-6.5)
    plot.set(
        xlabel=r"Lag $\Delta t/\tau$",
        xlim=(-4.5, 4.5), ylim=(-1.05, 1.05),
        xticks=[-4, -2, 0, 2, 4], yticks=[-1, 0, 1],
    )
    
    plot.set_xlim(-4, 4)
    plot.set_ylim(-1.0, 1.0)
    plot.spines["top"].set_visible(False)
    plot.spines["right"].set_visible(False)
    plot.legend(
        frameon=False, ncol=1, loc="lower left",
        fontsize=9.0, handlelength=1.45, handletextpad=0.35,
        columnspacing=0.9,
    )
    plot.annotate(
        r"$\sim e^{-|\Delta t|/\tau}$",
        xy=(1.45, np.exp(-1.45)), xytext=(1.8, 0.67),
        color=COL["gray"], fontsize=11.5, ha="center", va="center",
    )



def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(
        2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0],
        wspace=0.16, hspace=0.18,
        left=0.025, right=0.985, bottom=0.045, top=0.985,
    )
    mechanics_panel(figure.add_subplot(grid[:, 0]))
    realization_panel(figure.add_subplot(grid[0, 1]))
    correlation_panel(figure.add_subplot(grid[1, 1]))

    pdf_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf"
    
    
    output_bbox = Bbox.from_bounds(
        0.0, 0.0, FIGURE_WIDTH_IN, FIGURE_SIZE[1] - TOP_CROP_IN,
    )
    figure.savefig(pdf_path, facecolor="white", bbox_inches=output_bbox)

    plt.close(figure)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
