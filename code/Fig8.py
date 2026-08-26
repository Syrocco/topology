
"""Generate Figure 8: a closed activity interface for the middle-gap invariant C2.

The stiffness matrix is spatially uniform and fully periodic.  Only the local
circularly polarized force covariance is patterned: chi=-0.30 in a disk and chi=-0.70 in the
surrounding sea.  The island and sea have C2=0 and C2=-1, respectively.  The
figure displays their shared middle gap and extracts its loop eigenpairs through
the verified sparse generalized eigenproblem.

The terminal progress display reports the current numerical stage, elapsed
time, ETA, matrix and grid sizes, gap bounds, and the in-gap count obtained at
each sampled radius.  Pass ``--no-progress`` to suppress it in batch jobs.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, ConnectionPatch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import fluctuation_resonator as fr  
import generate_figures as model  
from figure_colors import CHERN_NEGATIVE, CHERN_ZERO  


OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig8"
OUTPUT_DPI = 450
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN*1.13, 4.3*1.13)

mmm = 0.5
SYSTEM_SIZE = int(46/mmm)
ISLAND_RADIUS_FRACTION = 12.5 / 48.0
VIEW_PADDING_FRACTION = 2.0 / 12.5
BULK_GRID_SIZE = 96  




SCALING_SYSTEM_SIZE = int(46/mmm)
SCALING_RADII = np.arange(3.0, 20.0/mmm, 1.0)

plt.style.use(Path(__file__).with_name("aps_publication.mplstyle"))
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": (
        r"\usepackage[T1]{fontenc}"
        r"\usepackage[bitstream-charter]{mathdesign}"
        r"\usepackage{amsmath}"
        r"\usepackage{bm}"
    ),
    "font.family": "serif",
    "font.size": 12.0,
    "axes.labelsize": 12.0,
    "axes.titlesize": 12.0,
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 11.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.05,
    "savefig.dpi": OUTPUT_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.0,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})



SEA_COLOR = CHERN_NEGATIVE
ISLAND_COLOR = CHERN_ZERO
CONTROL_COLOR = CHERN_NEGATIVE
GAP_COLOR = "#F7E9EF"
DARK = "#202020"
GRID = "#DEDCE2"
A_COLOR = "#E4473D"
B_COLOR = "#3478C8"


class ProgressDisplay:
    """Compact stage and radius progress for the expensive Fig. 8 solve."""

    def __init__(self, enabled: bool = True, width: int = 30) -> None:
        self.enabled = enabled
        self.width = width
        self.started = time.perf_counter()
        self.is_tty = sys.stderr.isatty()
        self.previous_length = 0

    @staticmethod
    def duration(seconds: float) -> str:
        seconds = max(0, int(round(seconds)))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def update(self, fraction: float, stage: str, detail: str = "") -> None:
        if not self.enabled:
            return
        fraction = float(np.clip(fraction, 0.0, 1.0))
        elapsed = time.perf_counter() - self.started
        filled = min(self.width, int(round(self.width * fraction)))
        bar = "#" * filled + "-" * (self.width - filled)
        eta = "--:--"
        if fraction >= 0.03 and fraction < 1.0:
            eta = self.duration(elapsed * (1.0 - fraction) / fraction)
        timing = f"elapsed {self.duration(elapsed)} | ETA {eta}"
        line = f"[{bar}] {100.0 * fraction:5.1f}% | {timing} | {stage}"
        if detail:
            line += f" | {detail}"
        if self.is_tty:
            padding = " " * max(0, self.previous_length - len(line))
            sys.stderr.write("\r" + line + padding)
            if fraction >= 1.0:
                sys.stderr.write("\n")
            sys.stderr.flush()
            self.previous_length = len(line)
        else:
            print(line, file=sys.stderr, flush=True)


def blend(left: str, right: str, fraction_right: float = 0.62) -> tuple[float, ...]:
    """RGB blend used for quantities belonging to the closed interface."""
    left_rgb = np.asarray(to_rgb(left))
    right_rgb = np.asarray(to_rgb(right))
    return tuple((1.0 - fraction_right) * left_rgb + fraction_right * right_rgb)


def panel_label(axis, label: str, x: float = -0.17, y: float = 1.15) -> None:
    axis.text(
        x, y, label + ")", transform=axis.transAxes,
        fontsize=16.0, fontweight="bold", va="top", ha="left", clip_on=False,
    )


def gap_chern_triplet(chi: float, size: int = 31) -> tuple[int, int, int]:
    """Numerically evaluate all three cumulative gap Chern numbers."""
    return tuple(
        int(np.rint(model.chern_fukui(chi, N=size, nocc=rank)))
        for rank in (1, 2, 3)
    )


def chern_tex(value: int) -> str:
    return f"+{value:d}" if value > 0 else f"{value:d}"


def homogeneous_band_ranges(spectrum: np.ndarray) -> np.ndarray:
    """Return the min/max of each band in a homogeneous Bloch spectrum."""
    return np.column_stack((
        spectrum.min(axis=(0, 1)), spectrum.max(axis=(0, 1)),
    ))


def shared_gap(
    ranges: tuple[np.ndarray, ...], gap_index: int,
) -> tuple[float, float] | None:
    """Intersection of the same rank gap for several homogeneous bulks."""
    lower = max(values[gap_index, 1] for values in ranges)
    upper = min(values[gap_index + 1, 0] for values in ranges)
    if lower >= upper:
        return None
    return float(lower), float(upper)


def draw_interface_inset(
    parent_axis,
    n: int,
    radius: float,
    sea_color: str,
    island_color: str,
) -> None:
    """Large, detached lattice-resolved zoom of the activity interface."""
    angle = np.deg2rad(-34.0)
    zoom_center = radius * np.array([np.cos(angle), np.sin(angle)])
    half_width, half_height = 3.25, 2.35
    limits_x = zoom_center[0] + np.array([-half_width, half_width])
    limits_y = zoom_center[1] + np.array([-half_height, half_height])

    inset = parent_axis.inset_axes([0.2, -0.45, 0.74, 0.52], zorder=8)
    inset.add_patch(Rectangle(
        (limits_x[0], limits_y[0]),
        2.0 * half_width, 2.0 * half_height,
        facecolor=sea_color, edgecolor="none", zorder=0,
    ))
    inset.add_patch(Circle(
        (0.0, 0.0), radius,
        facecolor=island_color, edgecolor="none", zorder=0,
    ))

    cell_x, cell_y = fr.real_space_coordinates(n)
    a_positions = np.column_stack((cell_x.ravel(), cell_y.ravel()))
    bond_length = 1.0 / np.sqrt(3.0)
    delta = np.array([
        [-bond_length, 0.0],
        [0.5 * bond_length, 0.5],
        [0.5 * bond_length, -0.5],
    ])
    for a_site in a_positions:
        if not (
            limits_x[0] - 0.7 <= a_site[0] <= limits_x[1] + 0.7
            and limits_y[0] - 0.7 <= a_site[1] <= limits_y[1] + 0.7
        ):
            continue
        for displacement in delta:
            b_site = a_site + displacement
            inset.plot(
                [a_site[0], b_site[0]], [a_site[1], b_site[1]],
                color="white", alpha=0.74, lw=0.62, zorder=1,
            )

    b_positions = a_positions + delta[0]
    for positions, color in (
        (a_positions, A_COLOR), (b_positions, B_COLOR),
    ):
        visible = (
            (positions[:, 0] >= limits_x[0] - 0.15)
            & (positions[:, 0] <= limits_x[1] + 0.15)
            & (positions[:, 1] >= limits_y[0] - 0.15)
            & (positions[:, 1] <= limits_y[1] + 0.15)
        )
        inset.scatter(
            positions[visible, 0], positions[visible, 1], s=11.5,
            facecolor=color, edgecolor=DARK, linewidth=0.28, zorder=3,
        )

    inset.add_patch(Circle(
        (0.0, 0.0), radius, fill=False, edgecolor="white",
        lw=0.85, alpha=0.90, zorder=4,
    ))
    inset.set_xlim(*limits_x)
    inset.set_ylim(*limits_y)
    inset.set_aspect("equal", adjustable="box")
    inset.set_xticks([])
    inset.set_yticks([])

    for spine in inset.spines.values():
        spine.set_color("white")

    source = Rectangle(
        (limits_x[0], limits_y[0]),
        2.0 * half_width, 2.0 * half_height,
        fill=False, edgecolor="white", lw=0.65, alpha=0.88, zorder=7,
    )
    parent_axis.add_patch(source)
    for source_point, inset_point in (
        ((limits_x[0], limits_y[1]), (0.0, 1.0)),
        ((limits_x[1], limits_y[1]), (1.0, 1.0)),
    ):
        
        
        for color, width in (("white", 2.2), ("white", 0.70)):
            connector = ConnectionPatch(
                xyA=source_point, coordsA="data", axesA=parent_axis,
                xyB=inset_point, coordsB="axes fraction", axesB=inset,
                color=color, alpha=0.92,
                clip_on=False, zorder=7,
            )
            parent_axis.figure.add_artist(connector)


def draw_domain_map(
    axis, chi_map: np.ndarray, radius: float,
    chi_sea: float, chi_island: float,
    sea_triplet: tuple[int, int, int], island_triplet: tuple[int, int, int],
    sea_color: str, island_color: str,
) -> None:
    """Draw the activity domain as a tightly cropped real-space schematic."""
    n = chi_map.shape[0]
    display_radius = radius * (1.0 + VIEW_PADDING_FRACTION)
    axis.add_patch(Rectangle(
        (-display_radius, -display_radius),
        2.0 * display_radius, 2.0 * display_radius,
        facecolor=sea_color, edgecolor="none", zorder=0,
    ))
    axis.add_patch(Circle(
        (0.0, 0.0), radius,
        facecolor=island_color, edgecolor="white",
        lw=1.0, zorder=2,
    ))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-display_radius, display_radius)
    axis.set_ylim(-display_radius, display_radius)
    axis.set_axis_off()
    axis.text(
        -0.67 * display_radius + 1, 0.68 * display_radius + 2,
        rf"$\mathcal{{C}}_2={sea_triplet[1]:d}$",
        ha="center", va="center", color="white", fontsize=13.0,
        bbox=dict(facecolor=DARK, edgecolor="none", alpha=0.5, pad=1.0),
        zorder=4,
    )
    axis.text(
        0.0, 0.0,
        rf"$\mathcal{{C}}_2={island_triplet[1]:d}$",
        ha="center", va="center", color="white", fontsize=13.0,
        zorder=4,
    )
    axis.text(
        0.68 * display_radius, 0.83 * display_radius, "Sea",
        ha="center", va="center", color="white", fontsize=12.5,
        fontweight="bold", zorder=4,
    )
    axis.text(
        0.0, 0.68 * radius, "Island",
        ha="center", va="center", color="white", fontsize=12.5,
        fontweight="bold", zorder=4,
    )
    draw_interface_inset(axis, n, radius, sea_color, island_color)
    panel_label(axis, "a", x=-0.09, y=1.15)


def draw_gap_alignment(
    axis,
    sea_ranges: np.ndarray,
    island_ranges: np.ndarray,
    middle_gap: tuple[float, float],
    sea_color: str,
    island_color: str,
) -> None:
    """Show the two homogeneous bands bordering their common middle gap."""
    axis.axhspan(*middle_gap, color=GAP_COLOR, alpha=0.6, zorder=0)
    for x_position, ranges, color in (
        (0.0, sea_ranges, sea_color),
        (1.0, island_ranges, island_color),
    ):
        for band in (1, 2):
            lower, upper = ranges[band]
            axis.fill_between(
                [x_position - 0.25, x_position + 0.25], lower, upper,
                color=color, alpha=0.78, linewidth=0.0, zorder=2,
            )
            geometric_center = np.sqrt(lower * upper)
            axis.text(
                x_position, geometric_center, rf"$s_{band + 1}$",
                color="white", ha="center", va="center", fontsize=9.5,
                zorder=3,
            )


    axis.set_yscale("log")
    axis.set_xlim(-0.45, 1.45)
    axis.set_ylim(
        0.85 * min(sea_ranges[1, 0], island_ranges[1, 0]),
        1.18 * max(sea_ranges[2, 1], island_ranges[2, 1]),
    )
    axis.set_xticks([0.0, 1.0], ["Sea", "Island"])
    axis.set_ylabel(r"Eigenvalues $\kappa^2s/q_0$")
    panel_label(axis, "b", x=-0.22, y=1.15)


def draw_spectral_controls(
    axis,
    gap: tuple[float, float],
    window: tuple[float, float],
    uniform_sea: np.ndarray,
    island_spectrum: np.ndarray,
    uniform_island: np.ndarray,
    sea_color: str,
    island_color: str,
    interface_color,
) -> None:
    arrays = [
        uniform_sea[(uniform_sea > window[0]) & (uniform_sea < window[1])],
        island_spectrum,
        uniform_island[
            (uniform_island > window[0]) & (uniform_island < window[1])
        ],
    ]
    rng = np.random.default_rng(7)
    for x_position, values, color in zip(
        range(3), arrays, (sea_color, interface_color, island_color),
    ):
        jitter = rng.uniform(-0.085, 0.085, size=len(values))
        if x_position == 1:
            in_gap = (values > gap[0]) & (values < gap[1])
            sizes = np.where(in_gap, 10.0, 8.0)
            edgecolors = np.where(in_gap, "black", "none")
            linewidths = np.where(in_gap, 0.38, 0.0)
            jitter[in_gap] = np.zeros_like(jitter[in_gap])
        else:
            sizes = 8.0
            edgecolors = "none"
            linewidths = 0.0
        axis.scatter(
            x_position + jitter, values, s=sizes, color=color, alpha=0.72,
            edgecolors=edgecolors, linewidths=linewidths, rasterized=False,
            zorder=3,
        )

    in_gap_values = island_spectrum[
        (island_spectrum > gap[0]) & (island_spectrum < gap[1])
    ]
    axis.axhspan(*gap, color=GAP_COLOR, alpha=0.95, zorder=0)
    axis.hlines(
        gap, -0.32, 2.32, colors=DARK, linestyles=(0, (3.0, 2.0)),
        linewidth=0.7, zorder=2,
    )
    axis.text(
        2.2, gap[1] - 0.5 * (gap[1] - gap[0]),
        rf"$N={len(in_gap_values)}$",
        ha="right", va="center", color=interface_color, fontsize=12.5,
    )
    axis.set_xlim(-0.32, 2.32)
    axis.set_ylim(window)
    axis.set_xticks(
        [0, 1, 2],
        ["Sea", "Sea +\nIsland", "Island"],
    )
    axis.set_ylabel(r"Eigenvalues $\kappa^2s/q_0$")
    axis.tick_params(axis="y", pad=1.0)
    panel_label(axis, "c", x=-0.20, y=1.15)


def draw_projector(
    axis,
    normalized_weight: np.ndarray,
    local_gap_power: np.ndarray,
    radius: float,
) -> None:
    """Split the real-space map between participation and spectral power."""
    projector_cmap = LinearSegmentedColormap.from_list(
        "loop_projector",
        ["#07050B", "#261044", "#6B2D82", "#DA5A62", "#FFD27A"],
    )
    projector_cmap = "hot"
    power_cmap = "viridis"
    n = normalized_weight.shape[0]
    index_to_cartesian = Affine2D.from_values(
        0.5 * np.sqrt(3.0), 0.5,
        0.5 * np.sqrt(3.0), -0.5,
        0.0, 0.0,
    )
    participation_image = axis.imshow(
        normalized_weight.T, cmap=projector_cmap,
        vmin=0.0, vmax=1.0, origin="lower",
        extent=(-0.5 * n, 0.5 * n, -0.5 * n, 0.5 * n),
        transform=index_to_cartesian + axis.transData,
        zorder=0,
        interpolation="nearest",
    )
    power_maximum = float(np.max(local_gap_power))
    if not np.isfinite(power_maximum) or power_maximum <= 0.0:
        raise ValueError("local gap power must have a positive finite maximum")
    power_exponent = int(np.floor(np.log10(power_maximum)))
    power_scale = 10.0**power_exponent
    scaled_power = local_gap_power / power_scale
    scaled_maximum = float(np.max(scaled_power))
    power_image = axis.imshow(
        scaled_power.T, cmap=power_cmap,
        vmin=0.0, vmax=scaled_maximum, origin="lower",
        extent=(-0.5 * n, 0.5 * n, -0.5 * n, 0.5 * n),
        transform=index_to_cartesian + axis.transData,
        zorder=0,
        interpolation="nearest",
    )

    axis.set_aspect("equal", adjustable="box")
    display_radius = radius * (1.0 + VIEW_PADDING_FRACTION)
    axis.set_xlim(-display_radius, display_radius)
    axis.set_ylim(-display_radius, display_radius)
    participation_image.set_clip_path(Rectangle(
        (-display_radius, -display_radius),
        display_radius, 2.0 * display_radius,
        transform=axis.transData,
    ))
    power_image.set_clip_path(Rectangle(
        (0.0, -display_radius),
        display_radius, 2.0 * display_radius,
        transform=axis.transData,
    ))
    axis.axvline(0.0, color="white", lw=0.70, alpha=0.92, zorder=3)
    axis.set_axis_off()

    participation_color_axis = axis.inset_axes([0.01, -0.125, 0.43, 0.045])
    participation_colorbar = axis.figure.colorbar(
        participation_image, cax=participation_color_axis,
        orientation="horizontal", ticks=[0.0, 0.5, 1.0],
    )
    participation_colorbar.ax.tick_params(
        labelsize=9.0, colors=DARK, length=2.0, pad=1.0,
    )
    participation_colorbar.outline.set_edgecolor(DARK)
    participation_colorbar.set_label(
        r"$\widetilde p_i$", fontsize=9.5, labelpad=-1.0,
    )

    power_color_axis = axis.inset_axes([0.56, -0.125, 0.43, 0.045])
    power_colorbar = axis.figure.colorbar(
        power_image, cax=power_color_axis, orientation="horizontal",
        ticks=[0.0, 0.5 * scaled_maximum, scaled_maximum],
    )
    power_colorbar.ax.tick_params(
        labelsize=9.0, colors=DARK, length=2.0, pad=1.0,
    )
    power_colorbar.ax.set_xticklabels([
        "$0$", f"${0.5 * scaled_maximum:.1f}$", f"${scaled_maximum:.1f}$",
    ])
    power_colorbar.outline.set_edgecolor(DARK)
    power_colorbar.set_label(
        rf"$\kappa^2w_i^{{\rm gap}}/q_0\;[10^{{{power_exponent:d}}}]$",
        fontsize=9.5, labelpad=-1.0,
    )
    panel_label(axis, "d", x=-0.14, y=1.15)


def draw_circumference_test(
    axis,
    radii: np.ndarray,
    counts: np.ndarray,
    control_counts: np.ndarray,
    interface_color,
    control_color: str,
) -> tuple[float, float]:
    slope, intercept = np.polyfit(radii, counts, 1)
    axis.plot(
        radii, counts, "o-", color=interface_color, markersize=4.6,
        markeredgecolor="black", markeredgewidth=0.35, linewidth=1.0,
        label=r"$|\Delta\mathcal{C}_2|=1$",
    )
    axis.plot(
        radii, control_counts, "s-", color=control_color, markersize=3.9,
        markeredgecolor="black", markeredgewidth=0.3, linewidth=0.9,
        label=r"$|\Delta\mathcal{C}_2|=0$",
    )
    fit_x = np.linspace(radii.min(), radii.max(), 200)
    axis.plot(
        fit_x, slope * fit_x + intercept, color=DARK, lw=0.8,
        ls=(0, (3.0, 2.0)),
    )
    axis.legend(loc="upper left", frameon=False, labelspacing=0.3, 
                bbox_to_anchor=(0.0, 1.1), handletextpad=0.3, handlelength=1.2)
    axis.set_xlim(radii.min() - 0.7, radii.max() + 0.7)
    axis.set_ylim(-0.45, counts.max() + 1.0)
    axis.set_xlabel(r"Island radius $R/a$")
    axis.set_ylabel("Number of states\nin the gap $N$")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    panel_label(axis, "f", x=-0.14, y=1.15)
    return float(slope), float(intercept)


def draw_finite_circumference_quantization(
    axis,
    radii: np.ndarray,
    ladders: list[list[float]],
    gap: tuple[float, float],
    interface_color,
) -> None:
    """Display the discrete loop ladder as the island radius is increased."""
    axis.axhspan(*gap, color=GAP_COLOR, alpha=0.95, zorder=0)
    axis.hlines(
        gap, radii.min() - 0.7, radii.max() + 0.7,
        colors=DARK, linestyles=(0, (3.0, 2.0)), linewidth=0.7, zorder=1,
    )
    for radius, values in zip(radii, ladders):
        values = np.asarray(values, dtype=float)
        axis.plot(
            np.full(values.size, radius), values, "o",
            ms=4.0, mfc="white", mec=interface_color, mew=0.95,
            alpha=0.94, zorder=3,
        )
    axis.set_xlim(radii.min() - 0.7, radii.max() + 0.7)
    padding = 0.035 * (gap[1] - gap[0])
    axis.set_ylim(gap[0] - padding, gap[1] + padding)
    axis.set_xlabel(r"Island radius $R/a$")
    axis.set_ylabel(r"Eigenvalues $\kappa^2s/q_0$")
    tick_values = [gap[0], 0.5 * (gap[0] + gap[1]), gap[1]]
    axis.set_yticks(tick_values, [f"{value:.3f}" for value in tick_values])


    panel_label(axis, "e", x=-0.16, y=1.15)


def main(
    jobs: int | None = None,
    *,
    n: int = SYSTEM_SIZE,
    radius: float | None = None,
    scaling_n: int = SCALING_SYSTEM_SIZE,
    chi_sea: float = -0.70,
    chi_island: float = -0.30,
    chi_control: float = -0.55,
    sea_color: str = SEA_COLOR,
    island_color: str = ISLAND_COLOR,
    control_color: str = CONTROL_COLOR,
    show_progress: bool = True,
) -> None:
    if jobs is None:
        jobs = min(4, os.cpu_count() or 1)
    if jobs < 1:
        raise ValueError("jobs must be at least one")
    if radius is None:
        radius = ISLAND_RADIUS_FRACTION * n
    if n < 16 or not 0.0 < radius < 0.40 * n:
        raise ValueError("choose n>=16 and 0<radius<0.40*n")
    if scaling_n < 16:
        raise ValueError("scaling_n must be at least 16")
    if not abs(chi_island) < model.CHI_C < abs(chi_control) < abs(chi_sea):
        raise ValueError(
            "expected |chi_island| < chi_K < |chi_control| < |chi_sea|",
        )

    progress = ProgressDisplay(show_progress)
    progress.update(
        0.0, "Configuration",
        f"main {n}x{n}, R/a={radius:.2f}; sweep {scaling_n}x{scaling_n}; "
        f"{jobs} workers",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    interface_color = blend(island_color, sea_color)
    progress.update(
        0.02, "Chern-number audit",
        f"chi sea/island/control = {chi_sea:+.2f}/{chi_island:+.2f}/{chi_control:+.2f}",
    )
    sea_triplet = gap_chern_triplet(chi_sea)
    island_triplet = gap_chern_triplet(chi_island)
    control_triplet = gap_chern_triplet(chi_control)
    progress.update(
        0.10, "Chern-number audit complete",
        f"C2 sea/island/control = {sea_triplet[1]:+d}/{island_triplet[1]:+d}/"
        f"{control_triplet[1]:+d}",
    )
    progress.update(
        0.11, "Homogeneous bulk spectra",
        f"three {BULK_GRID_SIZE}x{BULK_GRID_SIZE} Brillouin-zone grids",
    )
    sea_ranges = homogeneous_band_ranges(
        fr.bulk_spectrum_grid(BULK_GRID_SIZE, chi_sea),
    )
    island_ranges = homogeneous_band_ranges(
        fr.bulk_spectrum_grid(BULK_GRID_SIZE, chi_island),
    )
    control_ranges = homogeneous_band_ranges(
        fr.bulk_spectrum_grid(BULK_GRID_SIZE, chi_control),
    )
    gap = shared_gap((sea_ranges, island_ranges), 1)
    gap_control = shared_gap((sea_ranges, control_ranges), 1)
    if gap is None or gap_control is None:
        raise RuntimeError("the selected bulks must share their middle gap")
    margin = 0.035
    window = (gap[0] - margin, gap[1] + margin)
    progress.update(
        0.22, "Shared gaps identified",
        f"topological [{gap[0]:.4f}, {gap[1]:.4f}], "
        f"control [{gap_control[0]:.4f}, {gap_control[1]:.4f}]",
    )

    matrix_size = 4 * n * n
    progress.update(
        0.23, "Composite-island eigensolve",
        f"{matrix_size}x{matrix_size} sparse problem; search window "
        f"[{window[0]:.4f}, {window[1]:.4f}]",
    )
    stiffness = fr.sparse_Ktorus(n)
    metric = fr.correlation_metric(stiffness)
    chi_map = fr.disk_map(
        n, radius, inside=chi_island, outside=chi_sea, geometry="real",
    )
    nearby, vectors = fr.correlation_window(
        stiffness, metric, chi_map, *window,
        initial_k=128, eigenvectors=True,
    )
    in_gap_ids = np.flatnonzero((nearby > gap[0]) & (nearby < gap[1]))
    if len(in_gap_ids) == 0:
        raise RuntimeError("the chosen island has no strict in-gap modes")
    weight, _ = fr.cell_projector(vectors, in_gap_ids, n)
    normalized_weight = weight / weight.max()
    in_gap_modes = vectors[:, in_gap_ids].reshape(n, n, 4, -1)
    local_gap_power = np.einsum(
        "xycm,m->xy",
        np.abs(in_gap_modes)**2,
        nearby[in_gap_ids],
        optimize=True,
    ).real
    progress.update(
        0.36, "Composite-island eigensolve complete",
        f"{len(nearby)} eigenpairs in window; {len(in_gap_ids)} strictly in gap",
    )

    progress.update(
        0.37, "Uniform finite-size controls",
        f"sea and island spectra on {n}x{n} torus",
    )
    uniform_sea = fr.finite_uniform_spectrum(n, chi_sea)
    uniform_island = fr.finite_uniform_spectrum(n, chi_island)
    if np.any((uniform_sea > gap[0]) & (uniform_sea < gap[1])):
        raise RuntimeError("uniform sea unexpectedly enters the common middle gap")
    if np.any((uniform_island > gap[0]) & (uniform_island < gap[1])):
        raise RuntimeError("uniform island unexpectedly enters the common middle gap")
    progress.update(
        0.40, "Uniform controls complete",
        "no homogeneous eigenvalues inside the shared middle gap",
    )

    radii = np.asarray(SCALING_RADII, dtype=float)
    if radii.ndim != 1 or radii.size < 2 or np.any(np.diff(radii) <= 0.0):
        raise ValueError("SCALING_RADII must be a strictly increasing 1D array")
    if radii[0] <= 0.0:
        raise ValueError("SCALING_RADII must contain only positive radii")
    if radii[-1] >= 0.5 * scaling_n:
        raise ValueError(
            "the largest SCALING_RADII value must be below scaling_n/2 "
            "so the circular interface does not meet its periodic image",
        )

    def sweep_progress(start: float, stop: float, label: str):
        def callback(completed, total, summary) -> None:
            fraction = start + (stop - start) * completed / max(total, 1)
            if summary:
                mode_summary = ",".join(
                    f"{radius_value:g}:{mode_count:d}"
                    for radius_value, mode_count in summary
                )
                detail = f"{completed}/{total} radii | R/a:N = {mode_summary}"
            else:
                detail = (
                    f"0/{total} radii | R/a={radii[0]:g}--{radii[-1]:g}; "
                    f"{min(jobs, total)} workers"
                )
            progress.update(fraction, label, detail)
        return callback

    lengths, counts, ladders = fr.circumference_sweep(
        scaling_n, radii, *gap, jobs,
        inside=chi_island, outside=chi_sea, geometry="real",
        progress_callback=sweep_progress(0.40, 0.64, "Topological radius sweep"),
    )
    control_lengths, control_counts, _ = fr.circumference_sweep(
        scaling_n, radii, *gap_control, jobs,
        inside=chi_control, outside=chi_sea, geometry="real",
        progress_callback=sweep_progress(0.64, 0.88, "Control radius sweep"),
    )
    if not np.array_equal(lengths, control_lengths):
        raise RuntimeError("matched domains have inconsistent boundary lengths")

    progress.update(
        0.90, "Composing six panels",
        f"radius samples={len(radii)}; topological counts="
        + ",".join(str(int(value)) for value in counts),
    )
    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(
        2, 3, width_ratios=[1.28, 0.92, 1.08],
        height_ratios=[1.0, 0.92],
        left=0.095, right=0.985, bottom=0.105, top=0.965,
        wspace=0.52, hspace=0.55,
    )
    domain_axis = figure.add_subplot(grid[0, 0])
    alignment_axis = figure.add_subplot(grid[0, 1])
    spectrum_axis = figure.add_subplot(grid[0, 2])
    projector_axis = figure.add_subplot(grid[1, 0])
    quantization_axis = figure.add_subplot(grid[1, 1])
    count_axis = figure.add_subplot(grid[1, 2])

    draw_domain_map(
        domain_axis, chi_map, radius, chi_sea, chi_island,
        sea_triplet, island_triplet, sea_color, island_color,
    )
    draw_gap_alignment(
        alignment_axis, sea_ranges, island_ranges, gap,
        sea_color, island_color,
    )
    draw_spectral_controls(
        spectrum_axis, gap, window, uniform_sea, nearby, uniform_island,
        sea_color, island_color, interface_color,
    )
    draw_projector(
        projector_axis, normalized_weight, local_gap_power, radius,
    )
    draw_finite_circumference_quantization(
        quantization_axis, radii, ladders, gap, interface_color,
    )
    slope, intercept = draw_circumference_test(
        count_axis, radii, counts, control_counts,
        interface_color, control_color,
    )

    output_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf"
    progress.update(
        0.96, "Saving vector figure",
        f"{output_path.name}; {OUTPUT_DPI} dpi for rasterized artists",
    )
    figure.savefig(
        output_path,
        dpi=OUTPUT_DPI, facecolor="white",
    )
    plt.close(figure)

    inside = np.isclose(chi_map, chi_island)
    boundary = (
        (inside ^ ndi.binary_erosion(inside))
        | (ndi.binary_dilation(inside) ^ inside)
    )
    collar = ndi.binary_dilation(boundary, iterations=2)
    collar_fraction = float(weight[collar].sum() / weight.sum())
    progress.update(
        1.0, "Figure complete",
        f"{output_path}; fit N={slope:.3f} R/a {intercept:+.3f}",
    )
    print(f"C2_sea = {chern_tex(sea_triplet[1])}")
    print(f"C2_island = {chern_tex(island_triplet[1])}")
    print(f"C2_control = {chern_tex(control_triplet[1])}")
    print(f"shared middle gap = ({gap[0]:.10f}, {gap[1]:.10f})")
    print(f"loop modes = {len(in_gap_ids)}")
    print(f"two-cell collar fraction = {collar_fraction:.8f}")
    print(f"count fit = {slope:.8f} R/a {intercept:+.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-j", "--jobs", type=int, default=6,
        help="parallel workers for independent circumference sweeps",
    )
    parser.add_argument(
        "--n", type=int, default=SYSTEM_SIZE,
        help="finite-system size; the island radius scales with n by default",
    )
    parser.add_argument(
        "--radius", type=float, default=None,
        help="Island radius; omit to use (12.5/48)*n",
    )
    parser.add_argument(
        "--scaling-n", type=int, default=SCALING_SYSTEM_SIZE,
        help="torus size for the circumference sweep in panels e and f",
    )
    parser.add_argument("--chi-sea", type=float, default=-0.70)
    parser.add_argument("--chi-island", type=float, default=-0.30)
    parser.add_argument("--chi-control", type=float, default=-0.55)
    parser.add_argument("--sea-color", default=SEA_COLOR)
    parser.add_argument("--island-color", default=ISLAND_COLOR)
    parser.add_argument("--control-color", default=CONTROL_COLOR)
    parser.add_argument(
        "--no-progress", action="store_true",
        help="disable the terminal progress display",
    )
    arguments = parser.parse_args()
    main(
        arguments.jobs, n=arguments.n, radius=arguments.radius,
        scaling_n=arguments.scaling_n,
        chi_sea=arguments.chi_sea, chi_island=arguments.chi_island,
        chi_control=arguments.chi_control, sea_color=arguments.sea_color,
        island_color=arguments.island_color,
        control_color=arguments.control_color,
        show_progress=not arguments.no_progress,
    )
