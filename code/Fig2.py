
"""Generate four correlation-band panels and their reciprocal-space path.

Run from any directory with

    python code/Fig2.py

The script writes the vector file ``Fig2.pdf`` beside this source file.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np





OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig2"
OUTPUT_DPI = 400
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN, 2.65)





plt.style.use(Path(__file__).with_name("aps_publication.mplstyle"))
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
    "legend.fontsize": 10.5,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.3,
    "savefig.dpi": OUTPUT_DPI,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "blue": "#3478C8",
    "red": "#E4473D",
    "orange": "#DF8B2D",
    "green": "#3A9D5D",
    "gray": "#1C1B1B",
    "cyan": "#36A6A1",
}
BAND_COLORS = [
    COLORS["blue"], COLORS["cyan"], COLORS["orange"], COLORS["red"],
]





SQRT3 = np.sqrt(3.0)
DELTA_VECTORS = np.array([
    [0.0, -1.0],
    [SQRT3 / 2.0, 0.5],
    [-SQRT3 / 2.0, 0.5],
])
PROJECTORS = [np.outer(vector, vector) for vector in DELTA_VECTORS]
IDENTITY_2 = np.eye(2)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)

KAPPA = 1.0
MU = 0.5
DELTA = 0.5
GAMMA = 0.2
OBSERVATION_FREQUENCY = 0.5

DAMPING_FREQUENCY = GAMMA * OBSERVATION_FREQUENCY
LAMBDA_A = 1.5 * KAPPA + MU + DELTA
LAMBDA_B = 1.5 * KAPPA + MU - DELTA
D_A = LAMBDA_A**2 + DAMPING_FREQUENCY**2
D_B = LAMBDA_B**2 + DAMPING_FREQUENCY**2
CHI_C = (D_A - D_B) / (D_A + D_B)


def coupling_matrix(u: float, v: float) -> np.ndarray:
    """Nearest-neighbor honeycomb coupling in the periodic gauge."""
    return (
        PROJECTORS[0]
        + PROJECTORS[1] * np.exp(2.0j * np.pi * u)
        + PROJECTORS[2] * np.exp(2.0j * np.pi * v)
    )


def stiffness_matrix(u: float, v: float) -> np.ndarray:
    coupling = coupling_matrix(u, v)
    return np.block([
        [LAMBDA_A * IDENTITY_2, -KAPPA * coupling],
        [-KAPPA * coupling.conj().T, LAMBDA_B * IDENTITY_2],
    ]).astype(complex)


def force_spectrum(chi: float, q0: float = 1.0) -> np.ndarray:
    local_block = q0 * (IDENTITY_2 + chi * SIGMA_Y)
    zeros = np.zeros((2, 2))
    return np.block([
        [local_block, zeros],
        [zeros, local_block],
    ]).astype(complex)


def correlation_spectrum(u: float, v: float, chi: float) -> np.ndarray:
    stiffness = stiffness_matrix(u, v)
    response = np.linalg.inv(
        stiffness - 1.0j * DAMPING_FREQUENCY * np.eye(4),
    )
    noise = force_spectrum(chi)
    return response @ noise @ response.conj().T


def high_symmetry_path(n_segment: int = 85):
    """Sample each path leg uniformly and give every leg equal plot width."""
    gamma = np.array([0.0, 0.0])
    k_point = np.array([1.0 / 3.0, 2.0 / 3.0])
    m_point = np.array([0.5, 0.5])
    vertices = [gamma, k_point, m_point, gamma]

    wavevectors: list[np.ndarray] = []
    path_coordinates: list[float] = []
    ticks = np.arange(len(vertices), dtype=float)
    for segment_index, (start, stop) in enumerate(zip(vertices[:-1], vertices[1:])):
        segment = np.linspace(start, stop, n_segment, endpoint=False)
        segment_coordinates = np.linspace(
            ticks[segment_index], ticks[segment_index + 1],
            n_segment, endpoint=False,
        )
        wavevectors.extend(segment)
        path_coordinates.extend(segment_coordinates)

    wavevectors.append(vertices[-1])
    path_coordinates.append(ticks[-1])
    return np.asarray(wavevectors), np.asarray(path_coordinates), ticks





def panel_label(
    axis, label: str, x: float = -0.14, y: float = 1.15,
) -> None:
    axis.text(
        x, y, label + ")", transform=axis.transAxes,
        fontsize=13.0, fontweight="bold", va="top", ha="left",
        clip_on=False,
    )


def format_path_axis(axis, ticks) -> None:
    for tick in ticks:
        axis.axvline(tick, color="#DEDEDE", lw=0.55, zorder=0)
    axis.set_xticks(ticks)
    axis.set_xticklabels([r"$\Gamma$", r"$K$", r"$M$", r"$\Gamma$"])
    axis.set_xlim(ticks[0], ticks[-1])


def draw_spring(axis, start, stop) -> None:
    """Draw a compact spring matching the mechanical motif in Figure 1."""
    start = np.asarray(start, dtype=float)
    stop = np.asarray(stop, dtype=float)
    direction = stop - start
    tangent = direction / np.linalg.norm(direction)
    normal = np.array([-tangent[1], tangent[0]])
    parameter = np.linspace(0.0, 1.0, 80)
    envelope = np.sin(np.pi * parameter) ** 2
    offset = 0.04 * envelope * np.sin(12.0 * np.pi * parameter)
    points = (
        start[None, :]
        + parameter[:, None] * direction[None, :]
        + offset[:, None] * normal[None, :]
    )
    axis.plot(points[:, 0], points[:, 1], color="#666666", lw=0.75, zorder=1)


def reciprocal_space_panel(axis) -> None:
    """Panel e: two-sublattice honeycomb and Gamma--K--M path."""
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")
    panel_label(axis, "e", x=-0.03, y=1.12)

    
    lattice_axis = axis.inset_axes([0.16, 0.17, 0.18, 0.76])
    lattice_axis.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
    lattice_axis.set_aspect("equal")
    lattice_axis.axis("off")
    angles = np.deg2rad(np.arange(30.0, 390.0, 60.0))
    sites = 0.78 * np.column_stack([np.cos(angles), np.sin(angles)])
    for start, stop in zip(sites, np.roll(sites, -1, axis=0)):
        draw_spring(lattice_axis, start, stop)
    for index, point in enumerate(sites):
        color = COLORS["red"] if index % 2 == 0 else COLORS["blue"]
        lattice_axis.add_patch(Circle(
            point, 0.095, facecolor=color, edgecolor="#202020",
            lw=0.45, zorder=3,
        ))
    lattice_axis.text(
        sites[0, 0] + 0.10, sites[0, 1] + 0.08, r"$A$",
        color=COLORS["red"], fontsize=9.0, ha="left", va="bottom",
    )
    lattice_axis.text(
        sites[1, 0] - 0.10, sites[1, 1] + 0.08, r"$B$",
        color=COLORS["blue"], fontsize=9.0, ha="right", va="bottom",
    )
    axis.text(
        0.25, 0.04, "Honeycomb lattice", transform=axis.transAxes,
        color=COLORS["gray"], fontsize=10, ha="center", va="bottom",
    )

    axis.add_patch(FancyArrowPatch(
        (0.40, 0.55), (0.58, 0.55), transform=axis.transAxes,
        arrowstyle="-|>", mutation_scale=9.0, lw=0.8,
        color="#202020",
    ))
    axis.text(
            0.49, 0.68, "Reciprocal space", transform=axis.transAxes,
            color="#202020", fontsize=10, ha="center", va="bottom",
    )

    zone_axis = axis.inset_axes([0.64, 0.17, 0.18, 0.76])
    zone_axis.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
    zone_axis.set_aspect("equal")
    zone_axis.axis("off")
    zone_angles = np.deg2rad(np.arange(0.0, 360.0, 60.0))
    zone_vertices = 0.82 * np.column_stack([
        np.cos(zone_angles), np.sin(zone_angles),
    ])
    zone_axis.add_patch(Polygon(
        zone_vertices, closed=True, facecolor="#F7F7F7",
        edgecolor="#202020", lw=0.85,
    ))

    gamma_point = np.array([0.0, 0.0])
    k_point = zone_vertices[1]
    k_prime_point = zone_vertices[2]
    m_point = 0.5 * (zone_vertices[1] + zone_vertices[2])
    path = np.vstack([gamma_point, k_point, m_point, gamma_point])
    zone_axis.plot(
        path[:, 0], path[:, 1], color=COLORS["red"], lw=1.25,
        marker="o", ms=3.0, markeredgewidth=0.0, zorder=4,
    )
    zone_axis.text(
        gamma_point[0] - 0.10, gamma_point[1] - 0.10, r"$\Gamma$",
        fontsize=9.0, ha="right", va="top",
    )
    zone_axis.text(
        k_point[0] + 0.07, k_point[1] + 0.04, r"$K$",
        fontsize=9.0, ha="left", va="bottom",
    )
    zone_axis.plot(
        [k_prime_point[0]], [k_prime_point[1]], marker="o", ms=3.2,
        markerfacecolor="white", markeredgecolor=COLORS["gray"],
        markeredgewidth=0.8, zorder=4,
    )
    zone_axis.text(
        k_prime_point[0] - 0.07, k_prime_point[1] + 0.04, r"$K'$",
        color=COLORS["gray"], fontsize=9.0, ha="right", va="bottom",
    )
    zone_axis.text(
        m_point[0], m_point[1] + 0.11, r"$M$",
        fontsize=9.0, ha="center", va="bottom",
    )
    axis.text(
        0.73, 0.04, "Brillouin zone", transform=axis.transAxes,
        color=COLORS["gray"], fontsize=10, ha="center", va="bottom",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(
        2, 4, height_ratios=[1.0, 0.7], hspace=0.32, wspace=0.1,
    )

    wavevectors, distance, ticks = high_symmetry_path()

    
    cases = [
        (0.00, r"$\chi=0$"),
        (0.30, r"$\chi=0.3$"),
        (CHI_C, rf"$\chi=\chi_K\simeq{CHI_C:.2f}$"),
        (0.70, r"$\chi=0.7$"),
    ]
    for column, (chi, title) in enumerate(cases):
        axis = figure.add_subplot(grid[0, column])
        panel_label(axis, chr(ord("a") + column))
        correlation_bands = np.asarray([
            np.linalg.eigvalsh(correlation_spectrum(*point, chi))
            for point in wavevectors
        ])
        for band, color in enumerate(BAND_COLORS):
            relevant = band in (1, 2)
            axis.plot(
                distance, correlation_bands[:, band], color=color,
                lw=1.70 if relevant else 1.05,
                alpha=1.0 if relevant else 0.82,
                zorder=3 if relevant else 2,
            )

        if np.isclose(chi, CHI_C):
            crossing_index = int(np.argmin(np.abs(distance - ticks[1])))
            crossing_y = 0.5 * (
                correlation_bands[crossing_index, 1]
                + correlation_bands[crossing_index, 2]
            )
            axis.plot(
                ticks[1], crossing_y, marker="o", ms=4.7,
                mfc="white", mec=COLORS["gray"], mew=0.9, zorder=6,
            )
        format_path_axis(axis, ticks)
        axis.set_ylim(0.02, 9.5)
        axis.set_yscale("log")
        if column == 0:
            axis.set_ylabel(r"Eigenvalues $\kappa^2s_n/q_0$")
        else:
            axis.tick_params(labelleft=False)
        axis.set_title(title, pad=5.5)

        if chi < CHI_C - 1.0e-10:
            axis.text(
                0.12, 0.93, r"$\mathcal{C}_2=0$", transform=axis.transAxes,
                va="top", color=COLORS["gray"], fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="gray", alpha=0.75)
            )
        elif chi > 0.60:
            axis.text(
                0.12, 0.93, r"$\mathcal{C}_2=+1$", transform=axis.transAxes,
                va="top", color=COLORS["gray"], fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="gray", alpha=0.75)
            )

    reciprocal_space_panel(figure.add_subplot(grid[1, :]))

    pdf_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf"
    figure.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
