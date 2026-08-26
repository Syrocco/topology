
"""Generate the frequency phase diagram and five Berry-flux snapshots.

Run from any directory with

    python code/Fig3.py

The script writes the vector file ``Fig3.pdf`` beside this source file.
The upper panel reproduces the physical ``(omega, Omega*tau)`` phase diagram.
The five lower panels follow increasing spectral polarization at fixed
``omega=10`` and straddle the gap closings at K and Gamma.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

from figure_colors import (
    CHERN_NEGATIVE,
    CHERN_POSITIVE,
    CHERN_ZERO_BACKGROUND,
)





ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig3"
OUTPUT_DPI = 450
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN*0.9, 3.5*0.9)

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
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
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
    "positive": CHERN_POSITIVE,
    "trivial": CHERN_ZERO_BACKGROUND,
    "negative": CHERN_NEGATIVE,
    "inside_marker": CHERN_POSITIVE,
    "boundary": "#030303",
    "grid": "#D7D4CE",
}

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
MU = 0.5
DELTA = 0.5
GAMMA = 0.2
TAU = 2.0
OBSERVATION_FREQUENCY = 10.0
FLUX_GRID_SIZE = 81
DISTANCE_FROM_TRANSITION = 0.03

LAMBDA_A = 1.5 * KAPPA + MU + DELTA
LAMBDA_B = 1.5 * KAPPA + MU - DELTA
RECIPROCAL_B1 = np.array([2.0 * np.pi / SQRT3, 2.0 * np.pi / 3.0])
RECIPROCAL_B2 = np.array([-2.0 * np.pi / SQRT3, 2.0 * np.pi / 3.0])
BZ_CORNER_RADIUS = 4.0 * np.pi / (3.0 * SQRT3)
HEXAGON_ANGLES = np.deg2rad(np.arange(0.0, 360.0, 60.0))
HEXAGON_VERTICES = np.column_stack([
    np.cos(HEXAGON_ANGLES), np.sin(HEXAGON_ANGLES),
])
FLUX_LINEAR_THRESHOLD = 2.0e-4


def transition_polarizations(omega: np.ndarray | float):
    """Return the valley and Gamma polarization thresholds at frequency omega."""
    omega = np.asarray(omega, dtype=float)
    damping_squared = (GAMMA * omega) ** 2
    d_a = LAMBDA_A**2 + damping_squared
    d_b = LAMBDA_B**2 + damping_squared
    chi_k = (d_a - d_b) / (d_a + d_b)

    mean_lambda = 0.5 * (LAMBDA_A + LAMBDA_B)
    split_lambda = np.sqrt(
        (0.5 * (LAMBDA_A - LAMBDA_B)) ** 2 + (1.5 * KAPPA) ** 2,
    )
    lambda_1 = mean_lambda - split_lambda
    lambda_2 = mean_lambda + split_lambda
    l_1 = lambda_1**2 + damping_squared
    l_2 = lambda_2**2 + damping_squared
    chi_gamma = (l_2 - l_1) / (l_2 + l_1)
    return chi_k, chi_gamma


CHI_K, CHI_GAMMA = (
    float(value) for value in transition_polarizations(OBSERVATION_FREQUENCY)
)
CHI_VALUES = np.array([
    0.0,
    CHI_K - DISTANCE_FROM_TRANSITION,
    CHI_K + DISTANCE_FROM_TRANSITION,
    CHI_GAMMA - DISTANCE_FROM_TRANSITION,
    CHI_GAMMA + DISTANCE_FROM_TRANSITION,
])
CHERN_PHASE = np.array([False, False, True, True, False])


def omega_tau_from_chi(chi: float, omega_tau: float) -> float:
    """Use the low-Omega branch of chi=2*x*y/(1+x^2+y^2)."""
    if np.isclose(chi, 0.0):
        return 0.0
    discriminant = omega_tau**2 - chi**2 * (1.0 + omega_tau**2)
    if discriminant < 0.0:
        raise ValueError(f"chi={chi} is inaccessible at omega*tau={omega_tau}")
    return (omega_tau - np.sqrt(discriminant)) / chi


OMEGA_TAU_VALUES = np.array([
    omega_tau_from_chi(chi, OBSERVATION_FREQUENCY * TAU)
    for chi in CHI_VALUES
])





def reciprocal_grid_response(size: int, omega: float) -> np.ndarray:
    """Precompute G(k,omega) in the cell-periodic gauge used for Chern sums."""
    coordinate = np.arange(size, dtype=float) / size
    u, v = np.meshgrid(coordinate, coordinate, indexing="ij")
    phase_u = np.exp(2.0j * np.pi * u)[..., None, None]
    phase_v = np.exp(2.0j * np.pi * v)[..., None, None]
    coupling = PROJECTORS[0] + PROJECTORS[1] * phase_u + PROJECTORS[2] * phase_v

    stiffness = np.zeros((size, size, 4, 4), dtype=complex)
    stiffness[..., :2, :2] = LAMBDA_A * IDENTITY_2
    stiffness[..., 2:, 2:] = LAMBDA_B * IDENTITY_2
    stiffness[..., :2, 2:] = -KAPPA * coupling
    stiffness[..., 2:, :2] = -KAPPA * np.swapaxes(coupling.conj(), -1, -2)
    return np.linalg.inv(stiffness - 1.0j * GAMMA * omega * np.eye(4))


def embedded_grid_response(size: int, omega: float) -> np.ndarray:
    """Precompute G on cell edges in the physical site-embedded Bloch gauge.

    The off-diagonal block is sum_j P_j exp(i k.delta_j), which treats the
    three bonds symmetrically and makes the C3 covariance of the local Berry
    curvature manifest.  End points are retained rather than periodically
    identified because this Bloch gauge is reciprocal-lattice quasiperiodic.
    """
    coordinate = np.arange(size + 1, dtype=float) / size
    u, v = np.meshgrid(coordinate, coordinate, indexing="ij")
    k_x = u * RECIPROCAL_B1[0] + v * RECIPROCAL_B2[0]
    k_y = u * RECIPROCAL_B1[1] + v * RECIPROCAL_B2[1]
    bond_phases = np.exp(1.0j * (
        k_x[..., None] * DELTA_VECTORS[:, 0]
        + k_y[..., None] * DELTA_VECTORS[:, 1]
    ))
    coupling = np.einsum("...j,jab->...ab", bond_phases, PROJECTORS)

    stiffness = np.zeros((size + 1, size + 1, 4, 4), dtype=complex)
    stiffness[..., :2, :2] = LAMBDA_A * IDENTITY_2
    stiffness[..., 2:, 2:] = LAMBDA_B * IDENTITY_2
    stiffness[..., :2, 2:] = -KAPPA * coupling
    stiffness[..., 2:, :2] = -KAPPA * np.swapaxes(coupling.conj(), -1, -2)
    return np.linalg.inv(stiffness - 1.0j * GAMMA * omega * np.eye(4))


def force_spectrum(chi: float) -> np.ndarray:
    local = IDENTITY_2 + chi * SIGMA_Y
    spectrum = np.zeros((4, 4), dtype=complex)
    spectrum[:2, :2] = local
    spectrum[2:, 2:] = local
    return spectrum


def normalized_determinant(overlap: np.ndarray) -> np.ndarray:
    determinant = np.linalg.det(overlap)
    return determinant / np.maximum(np.abs(determinant), 1.0e-300)


def plaquette_flux(response: np.ndarray, chi: float):
    """Periodic Fukui flux and exactly quantized lower-subspace Chern sum."""
    spectrum = response @ force_spectrum(chi) @ np.swapaxes(response.conj(), -1, -2)
    _, eigenvectors = np.linalg.eigh(spectrum)
    frame = eigenvectors[..., :, :2]
    frame_dagger = np.swapaxes(frame.conj(), -1, -2)

    frame_u = np.roll(frame, -1, axis=0)
    frame_v = np.roll(frame, -1, axis=1)
    link_u = normalized_determinant(frame_dagger @ frame_u)
    link_v = normalized_determinant(frame_dagger @ frame_v)
    loop = (
        link_u
        * np.roll(link_v, -1, axis=0)
        / (np.roll(link_u, -1, axis=1) * link_v)
    )
    flux = -np.angle(loop)
    chern = float(np.sum(flux) / (2.0 * np.pi))
    if np.isclose(chern, 0.0, atol=1.0e-10):
        chern = 0.0
    return chern, flux


def embedded_plaquette_flux(response: np.ndarray, chi: float) -> np.ndarray:
    """Local Fukui flux without wrapping the embedded-gauge cell boundaries."""
    spectrum = response @ force_spectrum(chi) @ np.swapaxes(response.conj(), -1, -2)
    _, eigenvectors = np.linalg.eigh(spectrum)
    frame = eigenvectors[..., :, :2]
    frame_dagger = np.swapaxes(frame.conj(), -1, -2)

    link_u = normalized_determinant(frame_dagger[:-1, :, :, :] @ frame[1:, :, :, :])
    link_v = normalized_determinant(frame_dagger[:, :-1, :, :] @ frame[:, 1:, :, :])
    loop = (
        link_u[:, :-1]
        * link_v[1:, :]
        / (link_u[:, 1:] * link_v[:-1, :])
    )
    return -np.angle(loop)





def panel_label(axis, label: str, x: float = -0.07, y: float = 1.10) -> None:
    axis.text(
        x, y, label + ")", transform=axis.transAxes,
        fontsize=12.0, fontweight="bold", va="top", ha="left",
        clip_on=False,
    )


def draw_phase_diagram(axis) -> None:
    omega = np.logspace(-1.0, 2.0, 1000)
    reduced_frequency = GAMMA * omega / KAPPA
    omega_tau_rotation = np.linspace(-10.0, 10.0, 801)
    omega_mesh, rotation_mesh = np.meshgrid(omega, omega_tau_rotation)
    reduced_frequency_mesh = GAMMA * omega_mesh / KAPPA
    spectral_polarization = (
        2.0 * (omega_mesh * TAU) * rotation_mesh
        / (1.0 + (omega_mesh * TAU) ** 2 + rotation_mesh**2)
    )
    chi_k, chi_gamma = transition_polarizations(omega_mesh)
    topological = (
        (np.abs(spectral_polarization) > chi_k)
        & (np.abs(spectral_polarization) < chi_gamma)
    )
    chern = np.zeros_like(spectral_polarization)
    chern[topological & (spectral_polarization > 0.0)] = 1.0
    chern[topological & (spectral_polarization < 0.0)] = -1.0

    phase_cmap = ListedColormap([
        COLORS["negative"], COLORS["trivial"], COLORS["positive"],
    ])
    axis.pcolormesh(
        reduced_frequency_mesh, rotation_mesh, chern,
        cmap=phase_cmap, vmin=-1.0, vmax=1.0,
        shading="auto", rasterized=True,
    )
    axis.contour(
        reduced_frequency_mesh, rotation_mesh, np.abs(spectral_polarization) - chi_k,
        levels=[0.0], colors=COLORS["boundary"], linewidths=1.0,
        linestyles="solid",
    )
    axis.contour(
        reduced_frequency_mesh, rotation_mesh, np.abs(spectral_polarization) - chi_gamma,
        levels=[0.0], colors=COLORS["boundary"], linewidths=1.0,
        linestyles="dashed",
    )
    boundary_handles = [
        Line2D(
                    [0.0], [0.0], color=COLORS["boundary"], lw=1.0, ls="dashed",
                    label=r"Gap closing at $\Gamma$",
                ),
        Line2D(
            [0.0], [0.0], color=COLORS["boundary"], lw=1.0, ls="solid",
            label=r"Gap closing at $K$ or $K'$",
        )
        
    ]
    axis.legend(
        handles=boundary_handles,
        loc="lower left", fontsize=9.0, frameon=False,
        handlelength=1.5, handleheight=0.7, labelspacing=0.2,
        borderpad=0.2, borderaxespad=0.2,
        
    )

    reduced_observation_frequency = GAMMA * OBSERVATION_FREQUENCY / KAPPA
    axis.axvline(
        reduced_observation_frequency, color=COLORS["boundary"],
        lw=0.85, ls=(0, (3.0, 2.0)), zorder=4,
    )
    label_offsets = [(5.0, 0.0), (-7.0, -1.0), (7.0, 1.0), (7.0, -1.0), (-7.0, 1.0)]
    for number, (rotation, in_phase, label_offset) in enumerate(
        zip(OMEGA_TAU_VALUES, CHERN_PHASE, label_offsets), start=1,
    ):
        color = COLORS["inside_marker"] if in_phase else "black"
        axis.scatter(
            reduced_observation_frequency, rotation,
            s=24.0, color=color, edgecolor="black", linewidth=0.45,
            zorder=6,
        )
        text = ["b)", "c)", "d)", "e)", "f)"][number - 1]
        axis.annotate(
            text, (reduced_observation_frequency, rotation),
            xytext=label_offset, textcoords="offset points",
            color=color, fontsize=10.0, fontweight="bold",
            va="center", ha="right" if label_offset[0] < 0.0 else "left", zorder=7,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)
        
        
        )

    axis.text(
        GAMMA * 0.92 / KAPPA, 2.8, r"$\mathcal{C}_2 = +1$",
        color="#FFFFFF", fontweight="bold", ha="center", va="center", fontsize=12.0,
        
    )
    axis.text(
        GAMMA * 0.92 / KAPPA, -2.80, r"$\mathcal{C}_2 = -1$",
        color="#FFFFFF", fontweight="bold", ha="center", va="center", fontsize=12.0,
        
    )
    axis.text(
        GAMMA * 0.12 / KAPPA, 0, r"$\mathcal{C}_2 = 0$", fontsize=12.0, 
        color="#050505", ha="left", va="center",
    )

    axis.set_xscale("log")
    axis.set_xlim(reduced_frequency[0], reduced_frequency[-1])
    axis.set_ylim(omega_tau_rotation[0], omega_tau_rotation[-1])
    axis.set_xlabel(r"Frequency $\gamma\omega/\kappa$")
    axis.set_ylabel(r"Rotation rate $\Omega\tau$")
    panel_label(axis, "a", x=0.006, y=0.985)
    

def reciprocal_cartesian(u: np.ndarray, v: np.ndarray):
    """Convert reduced reciprocal coordinates to units of the BZ radius."""
    x = (u * RECIPROCAL_B1[0] + v * RECIPROCAL_B2[0]) / BZ_CORNER_RADIUS
    y = (u * RECIPROCAL_B1[1] + v * RECIPROCAL_B2[1]) / BZ_CORNER_RADIUS
    return x, y


def inside_hexagonal_bz(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mask for the first Wigner--Seitz cell of the reciprocal lattice."""
    tolerance = 1.0e-12
    return (
        (np.abs(y) <= SQRT3 / 2.0 + tolerance)
        & (SQRT3 * np.abs(x) + np.abs(y) <= SQRT3 + tolerance)
    )


def hexagonal_flux_image(axis, flux: np.ndarray):
    """Periodically tile the reciprocal primitive cell, then clip to the BZ."""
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
                cmap=FLUX_CMAP, norm=GLOBAL_FLUX_NORM,
                shading="flat", rasterized=True,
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


def draw_flux_panel(axis, flux: np.ndarray, chern: float, index: int) -> None:
    image = hexagonal_flux_image(axis, flux)

    
    corner_labels = [r"$K$", r"$K'$", r"$K$", r"$K'$", r"$K$", r"$K'$"]
    for vertex, label in zip(HEXAGON_VERTICES, corner_labels):
        label_position = 0.7 * vertex
        axis.text(
            label_position[0], label_position[1], label,
            fontsize=9, ha="center", va="center", color="#202020", zorder=6,
        )
    axis.text(0.0, 0.0, r"$\Gamma$", fontsize=9.0, ha="center", va="center", zorder=6)

    chi = CHI_VALUES[index]
    color = COLORS["positive"] if CHERN_PHASE[index] else "black"
    axis.set_title(
        rf"$\chi={chi:.2f}$",
        color=color, fontsize=10, pad=2.5,
    )
    axis.text(
        0.5, -0.055, rf"$\mathcal{{C}}_2={chern:.0f}$", transform=axis.transAxes,
        color=color, fontsize=10, ha="center", va="top", clip_on=False,
    )
    panel_label(axis, chr(ord("b") + index), x=-0.07, y=1.22)
    return image


def make_figure() -> tuple[plt.Figure, list[float]]:
    global GLOBAL_FLUX_LIMIT, GLOBAL_FLUX_NORM

    periodic_response = reciprocal_grid_response(
        FLUX_GRID_SIZE, OBSERVATION_FREQUENCY,
    )
    embedded_response = embedded_grid_response(
        FLUX_GRID_SIZE, OBSERVATION_FREQUENCY,
    )
    chern_numbers = [
        plaquette_flux(periodic_response, chi)[0] for chi in CHI_VALUES
    ]
    fluxes = [
        embedded_plaquette_flux(embedded_response, chi) for chi in CHI_VALUES
    ]
    GLOBAL_FLUX_LIMIT = max(float(np.max(np.abs(flux))) for flux in fluxes)
    GLOBAL_FLUX_NORM = SymLogNorm(
        linthresh=FLUX_LINEAR_THRESHOLD, linscale=0.7,
        vmin=-GLOBAL_FLUX_LIMIT, vmax=GLOBAL_FLUX_LIMIT, base=10.0,
    )

    figure = plt.figure(figsize=FIGURE_SIZE, layout = "constrained")
    outer = figure.add_gridspec(
        2, 1, height_ratios=[1.12, 1.0],
    )
    phase_axis = figure.add_subplot(outer[0])
    draw_phase_diagram(phase_axis)

    lower = outer[1].subgridspec(
        1, 8,
        width_ratios=[0.18, 1.0, 1.0, 1.0, 1.0, 1.0, 0.05, 0.32],
        wspace=0.13,
    )
    image = None
    for index, (chern, flux) in enumerate(zip(chern_numbers, fluxes)):
        flux_axis = figure.add_subplot(lower[index + 1])
        image = draw_flux_panel(flux_axis, flux, chern, index)

    colorbar_container = figure.add_subplot(lower[6])
    colorbar_container.axis("off")
    color_axis = colorbar_container.inset_axes([0.0, 0.18, 1, 0.64])
    colorbar = figure.colorbar(image, cax=color_axis)
    colorbar.set_ticks([-0.1, -0.01, 0.0, 0.01, 0.1])
    colorbar.ax.tick_params(labelsize=9.2, pad=1.5)
    color_axis.set_ylabel(r"Berry flux $\Phi(\boldsymbol{k})$", labelpad=1.5, fontsize=9.2)
    return figure, chern_numbers


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GLOBAL_FLUX_LIMIT = 1.0
    GLOBAL_FLUX_NORM = SymLogNorm(
        linthresh=FLUX_LINEAR_THRESHOLD, vmin=-1.0, vmax=1.0,
    )
    fig, numerical_chern_numbers = make_figure()
    fig.savefig(
        OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf",
        dpi=OUTPUT_DPI, facecolor="white",
    )
    plt.close(fig)

    print(f"omega = {OBSERVATION_FREQUENCY:g}")
    print(f"chi_K = {CHI_K:.8f}")
    print(f"chi_Gamma = {CHI_GAMMA:.8f}")
    for index, (chi, rotation, chern) in enumerate(
        zip(CHI_VALUES, OMEGA_TAU_VALUES, numerical_chern_numbers), start=1,
    ):
        print(
            f"{index}: chi={chi:.8f}, Omega*tau={rotation:.8f}, "
            f"C2={chern:.8f}",
        )
