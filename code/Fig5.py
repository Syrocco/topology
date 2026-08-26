
"""Generate Figure 5: spectral-polarization reversal in the unpinned honeycomb lattice.

The left panel is the full phase diagram for mu_A=mu_B=0.  At right,
correlation bands are shown for small negative rotation, zero rotation, and
small positive rotation at fixed gamma*omega/kappa=2.  Berry-flux maps are
shown only for the two gapped states, because the lower subspace is undefined
at zero rotation.

Choose the Berry-flux normalization with ``--flux-norm symlog`` (default) or
``--flux-norm linear``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    SymLogNorm,
)
from matplotlib.patches import Polygon
import numpy as np

from figure_colors import (
    CHERN_NEGATIVE,
    CHERN_POSITIVE,
    CHERN_ZERO,
    CHERN_ZERO_BACKGROUND,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig5"
OUTPUT_DPI = 450
DEFAULT_FLUX_NORM = "symlog"
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN*0.9, 2.6)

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
    "font.size": 10.0,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.15,
    "savefig.dpi": OUTPUT_DPI,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "chern_positive": CHERN_POSITIVE,
    "chern_negative": CHERN_NEGATIVE,
    "trivial": CHERN_ZERO_BACKGROUND,
    "negative_rotation": CHERN_NEGATIVE,
    "critical": CHERN_ZERO,
    "positive_rotation": CHERN_POSITIVE,
    "boundary": "#030303",
}
BAND_COLORS = ["#3478C8", "#36A6A1", "#DF8B2D", "#E4473D"]

FLUX_CMAP = LinearSegmentedColormap.from_list(
    "signed_berry_flux",
    (CHERN_NEGATIVE, "#F8F7F5", CHERN_POSITIVE),
)





SQRT3 = np.sqrt(3.0)
DELTA_VECTORS = np.array([
    [0.0, -1.0],
    [SQRT3 / 2.0, 0.5],
    [-SQRT3 / 2.0, 0.5],
])
PROJECTORS = np.asarray([np.outer(vector, vector) for vector in DELTA_VECTORS])
IDENTITY_2 = np.eye(2)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)

KAPPA = 1.0
MU_A = 0.0
MU_B = 0.0
GAMMA = 0.2
TAU = 2.0
OBSERVATION_FREQUENCY = 10.0
REDUCED_FREQUENCY = GAMMA * OBSERVATION_FREQUENCY / KAPPA
REDUCED_TAU = KAPPA * TAU / GAMMA
REDUCED_ROTATIONS = np.array([-0.05, 0.0, 0.05])
OMEGA_TAU_VALUES = REDUCED_ROTATIONS * REDUCED_TAU
FLUX_GRID_SIZE = 81

LAMBDA_A = 1.5 * KAPPA + MU_A
LAMBDA_B = 1.5 * KAPPA + MU_B
RECIPROCAL_B1 = np.array([2.0 * np.pi / SQRT3, 2.0 * np.pi / 3.0])
RECIPROCAL_B2 = np.array([-2.0 * np.pi / SQRT3, 2.0 * np.pi / 3.0])
BZ_CORNER_RADIUS = 4.0 * np.pi / (3.0 * SQRT3)
HEXAGON_ANGLES = np.deg2rad(np.arange(0.0, 360.0, 60.0))
HEXAGON_VERTICES = np.column_stack([
    np.cos(HEXAGON_ANGLES), np.sin(HEXAGON_ANGLES),
])


def polarization_from_reduced_rotation(reduced_rotation: float) -> float:
    x = REDUCED_FREQUENCY * REDUCED_TAU
    y = reduced_rotation * REDUCED_TAU
    return float(2.0 * x * y / (1.0 + x**2 + y**2))


CHI_VALUES = np.array([
    polarization_from_reduced_rotation(rotation)
    for rotation in REDUCED_ROTATIONS
])


def gamma_threshold(reduced_frequency: np.ndarray | float):
    """Outer transition for lambda_1=0 and lambda_2=3*kappa."""
    reduced_frequency = np.asarray(reduced_frequency, dtype=float)
    lambda_1 = 0.0
    lambda_2 = 3.0
    return (
        (lambda_2**2 - lambda_1**2)
        / (lambda_2**2 + lambda_1**2 + 2.0 * reduced_frequency**2)
    )





def periodic_coupling(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (
        PROJECTORS[0]
        + PROJECTORS[1] * np.exp(2.0j * np.pi * u)[..., None, None]
        + PROJECTORS[2] * np.exp(2.0j * np.pi * v)[..., None, None]
    )


def stiffness_from_coupling(coupling: np.ndarray) -> np.ndarray:
    leading_shape = coupling.shape[:-2]
    stiffness = np.zeros((*leading_shape, 4, 4), dtype=complex)
    stiffness[..., :2, :2] = LAMBDA_A * IDENTITY_2
    stiffness[..., 2:, 2:] = LAMBDA_B * IDENTITY_2
    stiffness[..., :2, 2:] = -KAPPA * coupling
    stiffness[..., 2:, :2] = -KAPPA * np.swapaxes(coupling.conj(), -1, -2)
    return stiffness


def force_spectrum(chi: float) -> np.ndarray:
    local = IDENTITY_2 + chi * SIGMA_Y
    force = np.zeros((4, 4), dtype=complex)
    force[:2, :2] = local
    force[2:, 2:] = local
    return force


def correlation_spectrum(u: float, v: float, chi: float) -> np.ndarray:
    coupling = periodic_coupling(np.asarray(u), np.asarray(v))
    stiffness = stiffness_from_coupling(coupling)
    response = np.linalg.inv(
        stiffness - 1.0j * GAMMA * OBSERVATION_FREQUENCY * np.eye(4),
    )
    return response @ force_spectrum(chi) @ response.conj().T


def periodic_grid_response(size: int) -> np.ndarray:
    coordinate = np.arange(size, dtype=float) / size
    u, v = np.meshgrid(coordinate, coordinate, indexing="ij")
    stiffness = stiffness_from_coupling(periodic_coupling(u, v))
    return np.linalg.inv(
        stiffness - 1.0j * GAMMA * OBSERVATION_FREQUENCY * np.eye(4),
    )


def embedded_grid_response(size: int) -> np.ndarray:
    coordinate = np.arange(size + 1, dtype=float) / size
    u, v = np.meshgrid(coordinate, coordinate, indexing="ij")
    k_x = u * RECIPROCAL_B1[0] + v * RECIPROCAL_B2[0]
    k_y = u * RECIPROCAL_B1[1] + v * RECIPROCAL_B2[1]
    phases = np.exp(1.0j * (
        k_x[..., None] * DELTA_VECTORS[:, 0]
        + k_y[..., None] * DELTA_VECTORS[:, 1]
    ))
    coupling = np.einsum("...j,jab->...ab", phases, PROJECTORS)
    stiffness = stiffness_from_coupling(coupling)
    return np.linalg.inv(
        stiffness - 1.0j * GAMMA * OBSERVATION_FREQUENCY * np.eye(4),
    )


def normalized_determinant(overlap: np.ndarray) -> np.ndarray:
    determinant = np.linalg.det(overlap)
    return determinant / np.maximum(np.abs(determinant), 1.0e-300)


def periodic_chern(response: np.ndarray, chi: float) -> float:
    spectrum = response @ force_spectrum(chi) @ np.swapaxes(response.conj(), -1, -2)
    _, eigenvectors = np.linalg.eigh(spectrum)
    frame = eigenvectors[..., :, :2]
    frame_dagger = np.swapaxes(frame.conj(), -1, -2)
    link_u = normalized_determinant(frame_dagger @ np.roll(frame, -1, axis=0))
    link_v = normalized_determinant(frame_dagger @ np.roll(frame, -1, axis=1))
    loop = (
        link_u
        * np.roll(link_v, -1, axis=0)
        / (np.roll(link_u, -1, axis=1) * link_v)
    )
    return float(-np.angle(loop).sum() / (2.0 * np.pi))


def embedded_flux(response: np.ndarray, chi: float) -> np.ndarray:
    spectrum = response @ force_spectrum(chi) @ np.swapaxes(response.conj(), -1, -2)
    _, eigenvectors = np.linalg.eigh(spectrum)
    frame = eigenvectors[..., :, :2]
    frame_dagger = np.swapaxes(frame.conj(), -1, -2)
    link_u = normalized_determinant(frame_dagger[:-1] @ frame[1:])
    link_v = normalized_determinant(frame_dagger[:, :-1] @ frame[:, 1:])
    loop = (
        link_u[:, :-1]
        * link_v[1:]
        / (link_u[:, 1:] * link_v[:-1])
    )
    return -np.angle(loop)


def high_symmetry_path(n_segment: int = 80):
    gamma = np.array([0.0, 0.0])
    k_point = np.array([1.0 / 3.0, 2.0 / 3.0])
    m_point = np.array([0.5, 0.5])
    k_prime_point = np.array([2.0 / 3.0, 1.0 / 3.0])
    vertices = [gamma, k_point, m_point, k_prime_point, gamma]
    wavevectors: list[np.ndarray] = []
    distance: list[float] = []
    ticks = [0.0]
    total = 0.0
    for start, stop in zip(vertices[:-1], vertices[1:]):
        segment = np.linspace(start, stop, n_segment, endpoint=False)
        
        
        step = 1.0 / n_segment
        for point in segment:
            wavevectors.append(point)
            distance.append(total)
            total += step
        ticks.append(total)
    wavevectors.append(vertices[-1])
    distance.append(total)
    return np.asarray(wavevectors), np.asarray(distance), ticks





def panel_label(axis, label: str, x: float = -0.12, y: float = 1.12) -> None:
    axis.text(
        x, y, label + ")", transform=axis.transAxes,
        fontsize=12.0, fontweight="bold", va="top", ha="left",
        clip_on=False,
    )


def draw_phase_diagram(axis) -> None:
    reduced_frequency = np.logspace(np.log10(0.02), np.log10(20.0), 900)
    omega_tau = np.linspace(-10.0, 10.0, 801)
    frequency_mesh, rotation_mesh = np.meshgrid(reduced_frequency, omega_tau)
    x = frequency_mesh * REDUCED_TAU
    spectral_polarization = 2.0 * x * rotation_mesh / (1.0 + x**2 + rotation_mesh**2)
    chi_gamma = gamma_threshold(frequency_mesh)
    topological = (np.abs(spectral_polarization) > 0.0) & (np.abs(spectral_polarization) < chi_gamma)
    chern = np.zeros_like(spectral_polarization)
    chern[topological & (spectral_polarization > 0.0)] = 1.0
    chern[topological & (spectral_polarization < 0.0)] = -1.0

    phase_cmap = ListedColormap([
        COLORS["chern_negative"], COLORS["trivial"], COLORS["chern_positive"],
    ])
    axis.pcolormesh(
        frequency_mesh, rotation_mesh, chern,
        cmap=phase_cmap, vmin=-1.0, vmax=1.0,
        shading="auto", rasterized=True,
    )
    axis.axhline(0.0, color=COLORS["boundary"], lw=1.0)
    axis.contour(
        frequency_mesh, rotation_mesh, np.abs(spectral_polarization) - chi_gamma,
        levels=[0.0], colors=COLORS["boundary"], linewidths=1.0,
        linestyles="dashed",
    )
    axis.axvline(
        REDUCED_FREQUENCY, color=COLORS["boundary"],
        lw=0.8, ls=(0, (3.0, 2.0)), zorder=4,
    )

    state_colors = [
        COLORS["negative_rotation"], COLORS["critical"], COLORS["positive_rotation"],
    ]
    state_labels = [r"b,e", r"c", r"d,f"]
    offsets = [(-7.0, -2.0), (7.0, 0.0), (-7.0, 2.0)]
    for rotation, color, label, offset in zip(
        OMEGA_TAU_VALUES, state_colors, state_labels, offsets,
    ):
        axis.scatter(
            REDUCED_FREQUENCY, rotation, s=22.0,
            color=color, edgecolor="black", linewidth=0.45, zorder=6,
        )
        axis.annotate(
            label, (REDUCED_FREQUENCY, rotation),
            xytext=offset, textcoords="offset points",
            color=color, fontsize=8.5, fontweight="bold", va="center",
            ha="right" if offset[0] < 0.0 else "left", zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    axis.text(0.1, 2.2, r"$\mathcal{C}_2 = +1$", color="white",
              ha="center", va="center", fontweight="bold")
    axis.text(0.1, -2.2, r"$\mathcal{C}_2 = -1$", color="white",
              ha="center", va="center", fontweight="bold")
    axis.text(6, 7.5, r"$\mathcal{C}_2 = 0$", ha="center")
    axis.text(6, -7.5, r"$\mathcal{C}_2 = 0$", ha="center")
    axis.set_xscale("log")
    axis.set_xlim(reduced_frequency[0], reduced_frequency[-1])
    axis.set_ylim(omega_tau[0], omega_tau[-1])
    axis.set_xlabel(r"Frequency $\gamma\omega/\kappa$")
    axis.set_ylabel(r"Rotation rate $\Omega\tau$")
    panel_label(axis, "a", x=-0.325, y=1.0600985)
   


def format_path_axis(axis, ticks) -> None:
    for tick in ticks:
        axis.axvline(tick, color="#DEDEDE", lw=0.5, zorder=0)
    axis.set_xticks(ticks)
    axis.set_xticklabels([
        r"$\Gamma$", r"$K$", r"$M$", r"$K'$", r"$\Gamma$",
    ])
    axis.set_xlim(ticks[0], ticks[-1])


def draw_band_panel(axis, chi: float, reduced_rotation: float, column: int) -> None:
    wavevectors, distance, ticks = high_symmetry_path()
    bands = np.asarray([
        np.linalg.eigvalsh(correlation_spectrum(*point, chi))
        for point in wavevectors
    ])
    for band, color in enumerate(BAND_COLORS):
        relevant = band in (1, 2)
        axis.plot(
            distance, bands[:, band], color=color,
            lw=1.70 if relevant else 1.05,
            alpha=1.0 if relevant else 0.82,
            zorder=3 if relevant else 2,
        )

    if np.isclose(chi, 0.0):
        for vertex_index in (1, 3):
            crossing_index = int(
                np.argmin(np.abs(distance - ticks[vertex_index]))
            )
            crossing_y = 0.5 * (
                bands[crossing_index, 1] + bands[crossing_index, 2]
            )
            axis.plot(
                ticks[vertex_index], crossing_y, marker="o", ms=4.7,
                mfc="white", mec="#202020", mew=0.9, zorder=6,
            )
    format_path_axis(axis, ticks)
    if column == 0:
        axis.set_ylabel(r"Eigenvalues $\kappa^2s_n/q_0$")
    else:
        axis.tick_params(labelleft=False)
    rotation_label = "0" if np.isclose(reduced_rotation, 0.0) else f"{reduced_rotation:+.2f}"
    axis.set_title(rf"$\Omega\tau={rotation_label}$", pad=3.0)
    panel_label(axis, chr(ord("b") + column), x=-0.18, y=1.17)


def reciprocal_cartesian(u: np.ndarray, v: np.ndarray):
    x = (u * RECIPROCAL_B1[0] + v * RECIPROCAL_B2[0]) / BZ_CORNER_RADIUS
    y = (u * RECIPROCAL_B1[1] + v * RECIPROCAL_B2[1]) / BZ_CORNER_RADIUS
    return x, y


def inside_hexagonal_bz(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    tolerance = 1.0e-12
    return (
        (np.abs(y) <= SQRT3 / 2.0 + tolerance)
        & (SQRT3 * np.abs(x) + np.abs(y) <= SQRT3 + tolerance)
    )


def hexagonal_flux_image(axis, flux: np.ndarray, norm: Normalize):
    size = flux.shape[0]
    edges = np.arange(size + 1, dtype=float) / size
    centers = (np.arange(size, dtype=float) + 0.5) / size
    image = None
    for shift_u in (-1, 0, 1):
        for shift_v in (-1, 0, 1):
            edge_u, edge_v = np.meshgrid(
                edges + shift_u, edges + shift_v, indexing="ij",
            )
            center_u, center_v = np.meshgrid(
                centers + shift_u, centers + shift_v, indexing="ij",
            )
            edge_x, edge_y = reciprocal_cartesian(edge_u, edge_v)
            center_x, center_y = reciprocal_cartesian(center_u, center_v)
            visible_flux = np.ma.array(
                flux, mask=~inside_hexagonal_bz(center_x, center_y),
            )
            if visible_flux.count() == 0:
                continue
            image = axis.pcolormesh(
                edge_x, edge_y, visible_flux,
                cmap=FLUX_CMAP, norm=norm, shading="flat", rasterized=True,
            )
    axis.add_patch(Polygon(
        HEXAGON_VERTICES, closed=True, fill=False,
        edgecolor="#202020", linewidth=0.8, joinstyle="miter", zorder=5,
    ))
    axis.set_xlim(-1.06, 1.06)
    axis.set_ylim(-0.93, 0.93)
    axis.set_aspect("equal")
    axis.axis("off")
    return image


def draw_flux_panel(
    axis, flux: np.ndarray, norm: Normalize,
    reduced_rotation: float, chern: float, state_index: int,
    panel_letter: str,
):
    image = hexagonal_flux_image(axis, flux, norm)
    corner_labels = [r"$K$", r"$K'$", r"$K$", r"$K'$", r"$K$", r"$K'$"]
    for vertex, label in zip(HEXAGON_VERTICES, corner_labels):
        position = 0.70 * vertex
        axis.text(
            position[0], position[1], label,
            fontsize=7.5, ha="center", va="center", color="#202020", zorder=6,
        )
    axis.text(0.0, 0.0, r"$\Gamma$", fontsize=7.5, ha="center", va="center", zorder=6)

    color = [
        COLORS["negative_rotation"], COLORS["critical"], COLORS["positive_rotation"],
    ][state_index]
    rotation_label = "0" if np.isclose(reduced_rotation, 0.0) else f"{reduced_rotation:+.2f}"
    axis.set_title(rf"$\Omega\tau={rotation_label}$", color=color, pad=2.5)
    lower_label = rf"$\mathcal{{C}}_2={chern:+.0f}$"
    axis.text(
        0.5, -0.08, lower_label, transform=axis.transAxes,
        color=color, fontsize=9.0, ha="center", va="top", clip_on=False,
    )
    panel_label(axis, panel_letter, x=-0.14, y=1.18)
    return image


def make_flux_norm(flux_limit: float, mode: str) -> Normalize:
    """Return a symmetric linear or symmetric-logarithmic flux norm."""
    if mode == "linear":
        return Normalize(vmin=-flux_limit, vmax=flux_limit)
    if mode == "symlog":
        return SymLogNorm(
            linthresh=max(flux_limit / 500.0, 1.0e-6), linscale=0.7,
            vmin=-flux_limit, vmax=flux_limit, base=10.0,
        )
    raise ValueError(f"Unknown Berry-flux normalization: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flux-norm",
        choices=("symlog", "linear"),
        default=DEFAULT_FLUX_NORM,
        help="Berry-flux color normalization (default: %(default)s).",
    )
    return parser.parse_args()


def main(flux_norm_mode: str = DEFAULT_FLUX_NORM) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    periodic_response = periodic_grid_response(FLUX_GRID_SIZE)
    embedded_response = embedded_grid_response(FLUX_GRID_SIZE)

    chern_numbers: list[float | None] = [
        periodic_chern(periodic_response, CHI_VALUES[0]),
        None,
        periodic_chern(periodic_response, CHI_VALUES[2]),
    ]
    side_fluxes = [
        embedded_flux(embedded_response, CHI_VALUES[0]),
        embedded_flux(embedded_response, CHI_VALUES[2]),
    ]
    flux_limit = max(float(np.max(np.abs(flux))) for flux in side_fluxes)
    flux_norm = make_flux_norm(flux_limit, flux_norm_mode)
    figure = plt.figure(figsize=FIGURE_SIZE, layout="constrained")
    grid = figure.add_gridspec(
        2, 5, width_ratios=[1.65, 1.0, 1.0, 1.0, 0.065],
        height_ratios=[1.0, 0.92],
    )
    draw_phase_diagram(figure.add_subplot(grid[:, 0]))

    for column, (chi, rotation) in enumerate(zip(CHI_VALUES, REDUCED_ROTATIONS)):
        draw_band_panel(
            figure.add_subplot(grid[0, column + 1]), chi, rotation, column,
        )

    image = None
    flux_panels = [
        (0, 1, "e", side_fluxes[0], chern_numbers[0]),
        (2, 3, "f", side_fluxes[1], chern_numbers[2]),
    ]
    for state_index, grid_column, panel_letter, flux, chern in flux_panels:
        assert chern is not None
        image = draw_flux_panel(
            figure.add_subplot(grid[1, grid_column]),
            flux, flux_norm, REDUCED_ROTATIONS[state_index], chern,
            state_index, panel_letter,
        )

    colorbar_container = figure.add_subplot(grid[1, 2])
    colorbar_container.axis("off")
    color_axis = colorbar_container.inset_axes([0.01, 0.5, 0.98, 0.1])
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal")
    if flux_norm_mode == "linear":
        colorbar.set_ticks([-flux_limit, 0.0, flux_limit])
    else:
        colorbar.set_ticks([-0.01, -0.005, 0.0, 0.005, 0.01])
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.ax.tick_params(labelsize=8.0, pad=1.2, labelleft=True, labelright=False)
    color_axis.set_title(r"Berry flux $\Phi$", fontsize=9.0)

    figure.savefig(
        OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf",
        dpi=OUTPUT_DPI, facecolor="white",
    )
    plt.close(figure)

    print(f"reduced tau = {REDUCED_TAU:.6g}")
    print(f"reduced frequency = {REDUCED_FREQUENCY:.6g}")
    print(f"flux norm = {flux_norm_mode}")
    print(f"chi_Gamma = {float(gamma_threshold(REDUCED_FREQUENCY)):.8f}")
    for rotation, omega_tau, chi, chern in zip(
        REDUCED_ROTATIONS, OMEGA_TAU_VALUES, CHI_VALUES, chern_numbers,
    ):
        label = "undefined" if chern is None else f"{chern:.8f}"
        print(
            f"barOmega={rotation:+.4f}, Omega*tau={omega_tau:+.4f}, "
            f"chi={chi:+.8f}, C2={label}",
        )


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.flux_norm)
