
"""Generate Figure 7: frequency evolution of an activity-wall spectrum.

The mechanics is uniform throughout an open honeycomb ribbon. Only the
rotation rate of the active force changes at the central wall. Panel
(a) shows that geometry and panels (b--d) show the complete four-band ribbon
spectrum at three reduced frequencies of the same steady state: the microscopic
noise strength D_a, rotation rates, and persistence time are fixed.  Spectra
are divided by the frequency-dependent force scale q_0(omega), which changes
only their overall magnitude.  The two activity domains retain a fixed
blue/red identity in every spectrum, physical-boundary states are black, and
protected wall modes are purple.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from figure_colors import (
    CHERN_INTERFACE,
    CHERN_NEGATIVE,
    CHERN_POSITIVE,
    CHERN_ZERO,
)





OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig7"
OUTPUT_DPI = 450
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN, 2.70)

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
    "font.size": 11.0,
    "axes.labelsize": 11.0,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.5,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.05,
    "savefig.dpi": OUTPUT_DPI,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})







LOWER_COLOR = CHERN_NEGATIVE
UPPER_COLOR = CHERN_POSITIVE
WALL_COLOR = CHERN_INTERFACE
DARK = CHERN_ZERO
GRID = "#DDDCE0"
A_COLOR = "#E4473D"
B_COLOR = "#3478C8"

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




ACTIVE_DIFFUSIVITY = 1.0
MU_A = MU + DELTA
MU_B = MU - DELTA
LAMBDA_A = 1.5 * KAPPA + MU_A
LAMBDA_B = 1.5 * KAPPA + MU_B

REDUCED_FREQUENCIES = (1.0, 1.8, 3.0)
KAPPA_TAU_OVER_GAMMA = 10.0
N_K_TRANSVERSE = 101
N_K_BULK_PLOT = 300
N_K_TRANSVERSE_PLOT = 401
CHERN_GRID_SIZE = 31
INTERFACE_HALF_WIDTH = 4
OUTER_EDGE_ROWS = 4
INTERFACE_THRESHOLD = 0.30
PHYSICAL_EDGE_THRESHOLD = 0.30
TRAVERSAL_TOLERANCE = 0.10
MIN_CURVE_POINTS = 2
MIN_GAP_ISOLATION = 0.035


EDGE_LINE_WIDTH = 3
EDGE_WHITE_CORE_WIDTH = EDGE_LINE_WIDTH - 1.52
WALL_LINE_WIDTH = 3
WALL_WHITE_CORE_WIDTH = WALL_LINE_WIDTH - 1.52


def panel_label(axis, label: str, x: float = -0.13, y: float = 1.10) -> None:
    axis.text(
        x, y, label + ")", transform=axis.transAxes,
        fontsize=15.0, fontweight="bold", va="top", ha="left", clip_on=False,
    )


def normalized_force_block(chi: float) -> np.ndarray:
    """Return q(omega)/q_0(omega) for one site."""
    return IDENTITY_2 + chi * SIGMA_Y


def normalized_ribbon_force_spectrum(row_chi: np.ndarray) -> np.ndarray:
    """Return the ribbon force spectrum divided by q_0(omega)."""
    dimension = 4 * len(row_chi)
    force = np.zeros((dimension, dimension), dtype=complex)
    for row, chi in enumerate(row_chi):
        block = normalized_force_block(float(chi))
        start = 4 * row
        force[start:start + 2, start:start + 2] = block
        force[start + 2:start + 4, start + 2:start + 4] = block
    return force


def ribbon_stiffness(reduced_k: float, n_rows: int) -> np.ndarray:
    """Edge-compensated ribbon, periodic along a_1 and open along a_2."""
    dimension = 4 * n_rows
    stiffness = np.zeros((dimension, dimension), dtype=complex)
    phase = np.exp(2.0j * np.pi * reduced_k)
    intra_coupling = PROJECTORS[0] + phase * PROJECTORS[1]

    for row in range(n_rows):
        a_slice = slice(4 * row, 4 * row + 2)
        b_slice = slice(4 * row + 2, 4 * row + 4)
        stiffness[a_slice, a_slice] += LAMBDA_A * IDENTITY_2
        stiffness[b_slice, b_slice] += LAMBDA_B * IDENTITY_2
        stiffness[a_slice, b_slice] += -KAPPA * intra_coupling
        stiffness[b_slice, a_slice] += -KAPPA * intra_coupling.conj().T

    for row in range(n_rows - 1):
        a_slice = slice(4 * row, 4 * row + 2)
        b_next = slice(4 * (row + 1) + 2, 4 * (row + 1) + 4)
        stiffness[a_slice, b_next] += -KAPPA * PROJECTORS[2]
        stiffness[b_next, a_slice] += -KAPPA * PROJECTORS[2]
    return stiffness


def ribbon_eigensystem(
    k_values: np.ndarray,
    row_chi: np.ndarray,
    reduced_frequency: float,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Diagonalize the covariance and return localization weights."""
    n_rows = len(row_chi)
    
    
    force = normalized_ribbon_force_spectrum(row_chi)
    dimension = 4 * n_rows
    identity = np.eye(dimension)

    eigenvalues = np.empty((len(k_values), dimension))
    interface_weight = np.empty_like(eigenvalues)
    lower_interface_weight = np.empty_like(eigenvalues)
    upper_interface_weight = np.empty_like(eigenvalues)
    lower_domain_weight = np.empty_like(eigenvalues)
    bottom_edge_weight = np.empty_like(eigenvalues)
    top_edge_weight = np.empty_like(eigenvalues)

    middle = n_rows // 2
    lower_interface_slice = slice(
        4 * (middle - INTERFACE_HALF_WIDTH), 4 * middle,
    )
    upper_interface_slice = slice(
        4 * middle, 4 * (middle + INTERFACE_HALF_WIDTH),
    )

    for k_index, reduced_k in enumerate(k_values):
        stiffness = ribbon_stiffness(float(reduced_k), n_rows)
        response = np.linalg.inv(
            stiffness - 1.0j * KAPPA * reduced_frequency * identity,
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            spectrum = response @ force @ response.conj().T
        if not np.all(np.isfinite(spectrum)):
            raise FloatingPointError(
                f"non-finite covariance at k={reduced_k:.8f}",
            )
        eigenvalues[k_index], eigenvectors = np.linalg.eigh(spectrum)
        component_weight = np.abs(eigenvectors) ** 2
        lower_interface_weight[k_index] = component_weight[
            lower_interface_slice, :
        ].sum(axis=0)
        upper_interface_weight[k_index] = component_weight[
            upper_interface_slice, :
        ].sum(axis=0)
        interface_weight[k_index] = (
            lower_interface_weight[k_index] + upper_interface_weight[k_index]
        )
        lower_domain_weight[k_index] = component_weight[
            :4 * middle, :
        ].sum(axis=0)
        bottom_edge_weight[k_index] = component_weight[
            :4 * OUTER_EDGE_ROWS, :
        ].sum(axis=0)
        top_edge_weight[k_index] = component_weight[
            4 * (n_rows - OUTER_EDGE_ROWS):, :
        ].sum(axis=0)

    return (
        eigenvalues,
        interface_weight,
        lower_interface_weight,
        upper_interface_weight,
        lower_domain_weight,
        bottom_edge_weight,
        top_edge_weight,
    )


def bulk_stiffness(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    coupling = (
        PROJECTORS[0]
        + PROJECTORS[1] * np.exp(2.0j * np.pi * u)[..., None, None]
        + PROJECTORS[2] * np.exp(2.0j * np.pi * v)[..., None, None]
    )
    shape = coupling.shape[:-2]
    stiffness = np.zeros((*shape, 4, 4), dtype=complex)
    stiffness[..., :2, :2] = LAMBDA_A * IDENTITY_2
    stiffness[..., 2:, 2:] = LAMBDA_B * IDENTITY_2
    stiffness[..., :2, 2:] = -KAPPA * coupling
    stiffness[..., 2:, :2] = -KAPPA * np.swapaxes(coupling.conj(), -1, -2)
    return stiffness


def projected_bulk_bands(
    k_values: np.ndarray,
    chi: float,
    reduced_frequency: float,
    n_transverse: int = N_K_TRANSVERSE,
) -> tuple[np.ndarray, np.ndarray]:
    transverse = np.linspace(0.0, 1.0, n_transverse, endpoint=False)
    u, v = np.meshgrid(k_values, transverse, indexing="ij")
    stiffness = bulk_stiffness(u, v)
    response = np.linalg.inv(
        stiffness - 1.0j * KAPPA * reduced_frequency * np.eye(4),
    )
    force = np.zeros((4, 4), dtype=complex)
    force[:2, :2] = normalized_force_block(chi)
    force[2:, 2:] = normalized_force_block(chi)
    spectrum = response @ force @ np.swapaxes(response.conj(), -1, -2)
    bands = np.linalg.eigvalsh(spectrum)
    return bands.min(axis=1), bands.max(axis=1)


def exposed_bulk_boundary(
    values: np.ndarray,
    interval_sets: tuple[tuple[np.ndarray, np.ndarray], ...],
    skipped_interval: tuple[int, int],
) -> np.ndarray:
    """Hide a band edge wherever it lies inside another bulk continuum."""
    hidden = np.zeros(values.shape, dtype=bool)
    scale = max(float(np.nanmax(np.abs(values))), 1.0)
    tolerance = 2.0e-7 * scale
    for set_index, (minimum, maximum) in enumerate(interval_sets):
        for band in range(minimum.shape[1]):
            if (set_index, band) == skipped_interval:
                continue
            hidden |= (
                (values > minimum[:, band] + tolerance)
                & (values < maximum[:, band] - tolerance)
            )
    return np.where(hidden, np.nan, values)


def normalized_determinant(overlap: np.ndarray) -> np.ndarray:
    determinant = np.linalg.det(overlap)
    return determinant / np.maximum(np.abs(determinant), 1.0e-300)


def chern_triplet(reduced_frequency: float, chi: float) -> np.ndarray:
    """Compute (C_1,C_2,C_3) with the non-Abelian Fukui construction."""
    coordinate = np.arange(CHERN_GRID_SIZE, dtype=float) / CHERN_GRID_SIZE
    u, v = np.meshgrid(coordinate, coordinate, indexing="ij")
    response = np.linalg.inv(
        bulk_stiffness(u, v)
        - 1.0j * KAPPA * reduced_frequency * np.eye(4)
    )
    force = np.zeros((4, 4), dtype=complex)
    force[:2, :2] = normalized_force_block(chi)
    force[2:, 2:] = normalized_force_block(chi)
    spectrum = response @ force @ np.swapaxes(response.conj(), -1, -2)
    _, eigenvectors = np.linalg.eigh(spectrum)

    answer: list[float] = []
    for rank in (1, 2, 3):
        frame = eigenvectors[..., :, :rank]
        dagger = np.swapaxes(frame.conj(), -1, -2)
        link_u = normalized_determinant(dagger @ np.roll(frame, -1, axis=0))
        link_v = normalized_determinant(dagger @ np.roll(frame, -1, axis=1))
        loop = (
            link_u
            * np.roll(link_v, -1, axis=0)
            / (np.roll(link_u, -1, axis=1) * link_v)
        )
        answer.append(float(-np.angle(loop).sum() / (2.0 * np.pi)))
    return np.rint(answer).astype(int)


def common_bulk_bounds(
    lower_minimum: np.ndarray,
    lower_maximum: np.ndarray,
    upper_minimum: np.ndarray,
    upper_maximum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.minimum(lower_minimum, upper_minimum),
        np.maximum(lower_maximum, upper_maximum),
    )


def projected_bulk_mask(
    eigenvalues: np.ndarray,
    lower_minimum: np.ndarray,
    lower_maximum: np.ndarray,
    upper_minimum: np.ndarray,
    upper_maximum: np.ndarray,
) -> np.ndarray:
    inside = np.zeros_like(eigenvalues, dtype=bool)
    for band in range(4):
        inside |= (
            (eigenvalues >= lower_minimum[:, band, None])
            & (eigenvalues <= lower_maximum[:, band, None])
        )
        inside |= (
            (eigenvalues >= upper_minimum[:, band, None])
            & (eigenvalues <= upper_maximum[:, band, None])
        )
    return inside





def spectral_polarization(reduced_frequency: float, omega_tau: float) -> float:
    omega_tau_observation = KAPPA_TAU_OVER_GAMMA * reduced_frequency
    return (
        2.0 * omega_tau_observation * omega_tau
        / (1.0 + omega_tau_observation**2 + omega_tau**2)
    )


def force_spectral_scale(
    reduced_frequency: float,
    omega_tau: float,
    persistence_time: float = 1.0,
) -> float:
    """Return q_0(omega) for the fixed D_a, with tau setting the time unit."""
    omega_tau_observation = KAPPA_TAU_OVER_GAMMA * reduced_frequency
    return ACTIVE_DIFFUSIVITY * persistence_time * (
        1.0 / (1.0 + (omega_tau_observation - omega_tau) ** 2)
        + 1.0 / (1.0 + (omega_tau_observation + omega_tau) ** 2)
    )


def draw_domain_wall(axis, omega_tau_lower: float, omega_tau_upper: float) -> None:
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")
    panel_label(axis, "a", x=-0.08, y=1.205)

    
    
    x0, width = -0.04, 1.00
    y0, height = -0.05, 0.95
    lattice_axis = axis.inset_axes([x0, y0, width, height])
    lattice_axis.set_xticks([])
    lattice_axis.set_yticks([])
    lattice_axis.tick_params(length=0.0)
    for spine in lattice_axis.spines.values():
        spine.set_color(DARK)
        spine.set_linewidth(0.75)

    primitive_1 = np.array([SQRT3, 0.0])
    primitive_2 = np.array([SQRT3 / 2.0, 1.5])
    basis_b = np.array([0.0, 1.0])
    raw_sites: list[tuple[str, np.ndarray]] = []
    for row in range(-3, 14):
        for column in range(-10, 14):
            a_site = column * primitive_1 + row * primitive_2
            raw_sites.append(("A", a_site))
            raw_sites.append(("B", a_site + basis_b))

    period_x = 4.0 * SQRT3
    x_limits = (-0.25 * SQRT3, 3.75 * SQRT3)
    
    
    
    
    
    y_limits = (-0.45, 11.95)
    middle_y = 5.75
    raw_width = x_limits[1] - x_limits[0]
    lattice_axis.add_patch(Rectangle(
        (x_limits[0], y_limits[0]), raw_width, middle_y - y_limits[0],
        facecolor=LOWER_COLOR, edgecolor="none", zorder=0,
    ))
    lattice_axis.add_patch(Rectangle(
        (x_limits[0], middle_y), raw_width, y_limits[1] - middle_y,
        facecolor=UPPER_COLOR, edgecolor="none", zorder=0,
    ))

    visible_sites = [
        (name, position) for name, position in raw_sites
        if x_limits[0] <= position[0] <= x_limits[1]
        and y_limits[0] <= position[1] <= y_limits[1]
    ]
    a_positions = [position for name, position in visible_sites if name == "A"]
    b_positions = [position for name, position in visible_sites if name == "B"]
    for a_position in a_positions:
        for b_position in b_positions:
            if np.isclose(np.linalg.norm(a_position - b_position), 1.0, atol=1e-8):
                lattice_axis.plot(
                    [a_position[0], b_position[0]],
                    [a_position[1], b_position[1]],
                    color="white", alpha=0.74, lw=0.42, zorder=1,
                )

    
    for a_position in a_positions:
        for b_position in b_positions:
            for shift in (-period_x, period_x):
                shifted_b = b_position + np.array([shift, 0.0])
                if not np.isclose(
                    np.linalg.norm(a_position - shifted_b), 1.0, atol=1e-8,
                ):
                    continue
                boundary_x = x_limits[0] if shift < 0.0 else x_limits[1]
                fraction = (boundary_x - a_position[0]) / (
                    shifted_b[0] - a_position[0]
                )
                crossing = a_position + fraction * (shifted_b - a_position)
                translated_crossing = crossing - np.array([shift, 0.0])
                for start, stop in (
                    (a_position, crossing), (b_position, translated_crossing),
                ):
                    lattice_axis.plot(
                        [start[0], stop[0]], [start[1], stop[1]],
                        color="white", alpha=0.74, lw=0.42, zorder=1,
                    )

    for name, color in (("A", A_COLOR), ("B", B_COLOR)):
        positions = np.asarray([
            position for sublattice, position in visible_sites
            if sublattice == name
        ])
        lattice_axis.scatter(
            positions[:, 0], positions[:, 1], s=6.5, color=color,
            edgecolor=DARK, linewidth=0.18, zorder=2,
        )
    color = "#0000006F"
    lattice_axis.text(
        np.mean(x_limits), y_limits[0] + 0.25 * (y_limits[1] - y_limits[0]),
        rf"$\Omega\tau={omega_tau_lower:+g}$", color="white", ha="center", va="center",
        fontsize=9.4, bbox=dict(
            facecolor=LOWER_COLOR, edgecolor=color, boxstyle="round,pad=0.25",
        ), zorder=3, 
    )
    lattice_axis.text(
        np.mean(x_limits), y_limits[0] + 0.75 * (y_limits[1] - y_limits[0]),
        rf"$\Omega\tau={omega_tau_upper:+g}$", color="white", ha="center", va="center",
        fontsize=9.4, bbox=dict(
            facecolor=UPPER_COLOR, edgecolor=color, boxstyle="round,pad=0.25",
        ), zorder=3,
    )

    edge_height = 2.1
    for y_edge, label in (
        (y_limits[1], "Top\nboundary"),
        (y_limits[0] - edge_height, "Bottom\nboundary"),
    ):
        lattice_axis.add_patch(Rectangle(
            (x_limits[0], y_edge), raw_width, edge_height,
            facecolor="black", edgecolor="black", lw=0.75,
            clip_on=False, zorder=5,
        ))
        lattice_axis.text(
            np.mean(x_limits), y_edge + 0.5 * edge_height, label,
            color="white", ha="center", va="center", fontsize=9.4,
            clip_on=False, zorder=6,
        )
    lattice_axis.set_xlim(*x_limits)
    lattice_axis.set_ylim(*y_limits)
    lattice_axis.set_aspect("equal", adjustable="box", anchor="C")

def strongest_wall_curves(
    eigenvalues: np.ndarray,
    interface_weight: np.ndarray,
    edge_weight: np.ndarray,
    common_minimum: np.ndarray,
    common_maximum: np.ndarray,
    gap_index: int,
    multiplicity: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Select the required number of interface-localized levels in one gap."""
    values = np.full((len(eigenvalues), multiplicity), np.nan)
    indices = np.full((len(eigenvalues), multiplicity), -1, dtype=int)
    for k_index in range(len(eigenvalues)):
        lower = common_maximum[k_index, gap_index]
        upper = common_minimum[k_index, gap_index + 1]
        if upper <= lower:
            continue
        candidates = np.flatnonzero(
            (eigenvalues[k_index] > lower)
            & (eigenvalues[k_index] < upper)
            & (interface_weight[k_index] > INTERFACE_THRESHOLD)
            & (interface_weight[k_index] > 1.25 * edge_weight[k_index])
        )
        if len(candidates):
            strongest = candidates[
                np.argsort(interface_weight[k_index, candidates])[-multiplicity:]
            ]
            strongest = strongest[np.argsort(eigenvalues[k_index, strongest])]
            count = len(strongest)
            values[k_index, :count] = eigenvalues[k_index, strongest]
            indices[k_index, :count] = strongest
    return [(values[:, index], indices[:, index]) for index in range(multiplicity)]


def strongest_edge_curve(
    eigenvalues: np.ndarray,
    edge_mask: np.ndarray,
    edge_weight: np.ndarray,
    bulk_minimum: np.ndarray,
    bulk_maximum: np.ndarray,
    gap_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace the most strongly localized physical-edge state in one gap."""
    values = np.full(len(eigenvalues), np.nan)
    indices = np.full(len(eigenvalues), -1, dtype=int)
    for k_index in range(len(eigenvalues)):
        lower = bulk_maximum[k_index, gap_index]
        upper = bulk_minimum[k_index, gap_index + 1]
        if upper <= lower:
            continue
        candidates = np.flatnonzero(
            edge_mask[k_index]
            & (eigenvalues[k_index] > lower)
            & (eigenvalues[k_index] < upper)
        )
        if len(candidates):
            state = int(candidates[np.argmax(edge_weight[k_index, candidates])])
            values[k_index] = eigenvalues[k_index, state]
            indices[k_index] = state
    return values, indices


def circular_components(valid: np.ndarray) -> list[np.ndarray]:
    """Connected components on the periodic one-dimensional momentum grid."""
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return []
    components = list(
        np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1),
    )
    if (
        len(components) > 1
        and components[0][0] == 0
        and components[-1][-1] == len(valid) - 1
    ):
        wrapped = np.concatenate((components[-1], components[0]))
        components = [wrapped, *components[1:-1]]
    return components


def classify_gap_curve(
    values: np.ndarray,
    bulk_minimum: np.ndarray,
    bulk_maximum: np.ndarray,
    gap_index: int,
    topology_required: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate protected spectral flow from ordinary localized segments.

    A protected branch can enter a projected continuum and re-emerge later.
    Its exposed pieces are therefore assessed collectively: when the relevant
    invariant is nonzero and their union connects the two adjacent bulk bands,
    every piece attached to either band belongs to the protected flow.
    Floating localized components remain ordinary.
    """
    protected = np.zeros(len(values), dtype=bool)
    unprotected = np.zeros(len(values), dtype=bool)
    records: list[tuple[np.ndarray, np.ndarray, float]] = []
    for component in circular_components(np.isfinite(values)):
        if len(component) < MIN_CURVE_POINTS:
            continue
        gap_width = (
            bulk_minimum[component, gap_index + 1]
            - bulk_maximum[component, gap_index]
        )
        eta = (
            values[component] - bulk_maximum[component, gap_index]
        ) / gap_width
        gap_isolation = float(np.max(np.minimum(eta, 1.0 - eta)))
        records.append((component, eta, gap_isolation))

    collective_traversal = bool(records) and topology_required and (
        min(float(np.min(eta)) for _, eta, _ in records)
        <= TRAVERSAL_TOLERANCE
        and max(float(np.max(eta)) for _, eta, _ in records)
        >= 1.0 - TRAVERSAL_TOLERANCE
    )
    for component, eta, gap_isolation in records:
        attached_to_bulk = (
            float(np.min(eta)) <= TRAVERSAL_TOLERANCE
            or float(np.max(eta)) >= 1.0 - TRAVERSAL_TOLERANCE
        )
        if collective_traversal and attached_to_bulk:
            protected[component] = True
        elif gap_isolation >= MIN_GAP_ISOLATION:
            unprotected[component] = True
    return protected, unprotected


def draw_spectral_flow(
    axis,
    panel: str,
    reduced_frequency: float,
    k_values: np.ndarray,
    eigenvalues: np.ndarray,
    interface_weight: np.ndarray,
    lower_interface_weight: np.ndarray,
    upper_interface_weight: np.ndarray,
    lower_domain_weight: np.ndarray,
    bottom_edge_weight: np.ndarray,
    top_edge_weight: np.ndarray,
    lower_bands: tuple[np.ndarray, np.ndarray],
    upper_bands: tuple[np.ndarray, np.ndarray],
    bulk_plot_k_values: np.ndarray,
    lower_plot_bands: tuple[np.ndarray, np.ndarray],
    upper_plot_bands: tuple[np.ndarray, np.ndarray],
    lower_chern: np.ndarray,
    upper_chern: np.ndarray,
) -> None:
    x_values = 2.0 * np.pi * k_values
    lower_minimum, lower_maximum = lower_bands
    upper_minimum, upper_maximum = upper_bands
    common_minimum, common_maximum = common_bulk_bounds(
        lower_minimum, lower_maximum, upper_minimum, upper_maximum,
    )
    lower_plot_minimum, lower_plot_maximum = lower_plot_bands
    upper_plot_minimum, upper_plot_maximum = upper_plot_bands
    bulk_plot_x = 2.0 * np.pi * bulk_plot_k_values
    interval_sets = (lower_plot_bands, upper_plot_bands)

    
    
    
    for band in range(4):
        axis.fill_between(
            bulk_plot_x,
            lower_plot_minimum[:, band], lower_plot_maximum[:, band],
            color=LOWER_COLOR, alpha=0.24, lw=0.0, zorder=0,
        )
        axis.fill_between(
            bulk_plot_x,
            upper_plot_minimum[:, band], upper_plot_maximum[:, band],
            color=UPPER_COLOR, alpha=0.20, lw=0.0, zorder=0,
        )
        axis.plot(
            bulk_plot_x,
            exposed_bulk_boundary(
                lower_plot_minimum[:, band], interval_sets, (0, band),
            ),
            color=WALL_COLOR,
            lw=0.48, alpha=0.82, zorder=1,
        )
        axis.plot(
            bulk_plot_x,
            exposed_bulk_boundary(
                lower_plot_maximum[:, band], interval_sets, (0, band),
            ),
            color=WALL_COLOR,
            lw=0.48, alpha=0.82, zorder=1,
        )
        axis.plot(
            bulk_plot_x,
            exposed_bulk_boundary(
                upper_plot_minimum[:, band], interval_sets, (1, band),
            ),
            color=WALL_COLOR,
            lw=0.48, alpha=0.78, zorder=1,
        )
        axis.plot(
            bulk_plot_x,
            exposed_bulk_boundary(
                upper_plot_maximum[:, band], interval_sets, (1, band),
            ),
            color=WALL_COLOR,
            lw=0.48, alpha=0.78, zorder=1,
        )

    inside_projected_bulk = projected_bulk_mask(
        eigenvalues,
        lower_minimum,
        lower_maximum,
        upper_minimum,
        upper_maximum,
    )
    edge_weight = bottom_edge_weight + top_edge_weight
    physical_bottom_edge = (
        (bottom_edge_weight > PHYSICAL_EDGE_THRESHOLD)
        & (bottom_edge_weight > top_edge_weight)
        & (bottom_edge_weight > 1.25 * interface_weight)
    )
    physical_top_edge = (
        (top_edge_weight > PHYSICAL_EDGE_THRESHOLD)
        & (top_edge_weight > bottom_edge_weight)
        & (top_edge_weight > 1.25 * interface_weight)
    )

    
    
    
    for edge_mask, localized_weight, side_bands, side_chern in (
        (
            physical_bottom_edge, bottom_edge_weight,
            lower_bands, lower_chern,
        ),
        (
            physical_top_edge, top_edge_weight,
            upper_bands, upper_chern,
        ),
    ):
        side_minimum, side_maximum = side_bands
        for gap_index in range(3):
            values, indices = strongest_edge_curve(
                eigenvalues, edge_mask, localized_weight,
                side_minimum, side_maximum, gap_index,
            )
            if side_chern[gap_index] != 0:
                protected = np.isfinite(values)
                unprotected = np.zeros(len(values), dtype=bool)
            else:
                protected, unprotected = classify_gap_curve(
                    values, side_minimum, side_maximum, gap_index,
                    topology_required=False,
                )

            
            
            
            outside_both_bulks = np.zeros(len(k_values), dtype=bool)
            valid = indices >= 0
            valid_k = np.flatnonzero(valid)
            outside_both_bulks[valid_k] = ~inside_projected_bulk[
                valid_k, indices[valid_k]
            ]
            protected &= outside_both_bulks
            unprotected &= outside_both_bulks

            axis.plot(
                x_values, np.where(protected, values, np.nan),
                color=DARK, lw=EDGE_LINE_WIDTH,
                solid_capstyle="round", zorder=5,
            )
            ordinary_values = np.where(unprotected, values, np.nan)
            axis.plot(
                x_values, ordinary_values, color=DARK,
                lw=EDGE_LINE_WIDTH,
                solid_capstyle="round", zorder=5,
            )
            axis.plot(
                x_values, ordinary_values, color="white",
                lw=EDGE_WHITE_CORE_WIDTH,
                solid_capstyle="round", zorder=6,
            )

    
    
    delta_chern = np.abs(lower_chern - upper_chern)
    for gap_index in range(3):
        multiplicity = max(1, int(delta_chern[gap_index]))
        curves = strongest_wall_curves(
            eigenvalues, interface_weight, edge_weight,
            common_minimum, common_maximum, gap_index, multiplicity,
        )
        for values, indices in curves:
            valid = indices >= 0
            if not np.any(valid):
                continue
            if delta_chern[gap_index] != 0:
                protected = np.isfinite(values)
                unprotected = np.zeros(len(values), dtype=bool)
            else:
                protected, unprotected = classify_gap_curve(
                    values, common_minimum, common_maximum, gap_index,
                    topology_required=False,
                )
            protected_values = np.where(protected, values, np.nan)
            axis.plot(
                x_values, protected_values, color=WALL_COLOR,
                lw=WALL_LINE_WIDTH, solid_capstyle="round", zorder=6,
            )
            ordinary_values = np.where(unprotected, values, np.nan)
            axis.plot(
                x_values, ordinary_values, color=DARK,
                lw=WALL_LINE_WIDTH,
                solid_capstyle="round", zorder=6,
            )
            axis.plot(
                x_values, ordinary_values, color="white",
                lw=WALL_WHITE_CORE_WIDTH,
                solid_capstyle="round", zorder=7,
            )

    axis.set_xlim(-np.pi, np.pi)
    visible_lower = min(float(lower_minimum[:, 0].min()),
                        float(upper_minimum[:, 0].min()))
    visible_upper = max(float(lower_maximum[:, 3].max()),
                        float(upper_maximum[:, 3].max()))
    axis.set_yscale("log")
    log_ratio = visible_upper / visible_lower
    log_padding = log_ratio ** 0.035
    axis.set_ylim(
        visible_lower / log_padding,
        visible_upper * log_padding,
    )
    log_ticks = np.geomspace(visible_lower, visible_upper, 3)
    axis.yaxis.set_major_locator(FixedLocator(log_ticks))
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: rf"${value:.2g}$"),
    )
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xticks([-np.pi, 0.0, np.pi])
    axis.set_xticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
    axis.set_xlabel(r"$k_\parallel$")
    bottom_triplet = ",".join(str(int(value)) for value in lower_chern)
    top_triplet = ",".join(str(int(value)) for value in upper_chern)
    axis.set_title(
        rf"$\gamma\omega/\kappa={reduced_frequency:g}$"
        + "\n"
        + rf"$\boldsymbol{{\mathcal C}}_{{\rm bottom}}=({bottom_triplet})$"
        + "\n"
        + rf"$\boldsymbol{{\mathcal C}}_{{\rm top}}=({top_triplet})$",
        pad=3.0, linespacing=0.96, fontsize=10.4,
    )
    axis.grid(axis="x", color=GRID, lw=0.45)
    panel_label(axis, panel, x=-0.27, y=1.205)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omega-tau-lower", type=float, default=-100.0)
    parser.add_argument("--omega-tau-upper", type=float, default=+100.0)
    parser.add_argument("--rows", type=int, default=36)
    parser.add_argument("--nk", type=int, default=1081)
    parser.add_argument("--bulk-nk", type=int, default=N_K_BULK_PLOT)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.rows < 24 or args.rows % 2:
        raise ValueError("--rows must be an even integer of at least 24")
    if np.sign(args.omega_tau_lower) == np.sign(args.omega_tau_upper):
        raise ValueError("The two chiralities must have opposite signs")

    k_values = np.linspace(-0.5, 0.5, args.nk)
    bulk_plot_k_values = np.linspace(-0.5, 0.5, args.bulk_nk)
    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(
        1, 4, left=0.025, right=0.992, bottom=0.190, top=0.840,
        width_ratios=[0.88, 1.0, 1.0, 1.0], wspace=0.50,
    )
    axes = [figure.add_subplot(grid[0, column]) for column in range(4)]
    draw_domain_wall(axes[0], args.omega_tau_lower, args.omega_tau_upper)

    diagnostics: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for panel, reduced_frequency, axis in zip(
        ("b", "c", "d"), REDUCED_FREQUENCIES, axes[1:], strict=True,
    ):
        chi_lower = spectral_polarization(
            reduced_frequency, args.omega_tau_lower,
        )
        chi_upper = spectral_polarization(
            reduced_frequency, args.omega_tau_upper,
        )
        q0_lower = force_spectral_scale(
            reduced_frequency, args.omega_tau_lower,
        )
        q0_upper = force_spectral_scale(
            reduced_frequency, args.omega_tau_upper,
        )
        if not np.isclose(q0_lower, q0_upper, rtol=1.0e-13, atol=0.0):
            raise ValueError(
                "The two domains have different q_0(omega); a single "
                "q_0 normalization is only valid for equal |Omega|.",
            )
        row_chi = np.empty(args.rows)
        row_chi[:args.rows // 2] = chi_lower
        row_chi[args.rows // 2:] = chi_upper
        (
            eigenvalues,
            interface_weight,
            lower_interface_weight,
            upper_interface_weight,
            lower_domain_weight,
            bottom_edge_weight,
            top_edge_weight,
        ) = ribbon_eigensystem(k_values, row_chi, reduced_frequency)
        lower_bands = projected_bulk_bands(
            k_values, chi_lower, reduced_frequency,
        )
        upper_bands = projected_bulk_bands(
            k_values, chi_upper, reduced_frequency,
        )
        lower_plot_bands = projected_bulk_bands(
            bulk_plot_k_values, chi_lower, reduced_frequency,
            n_transverse=N_K_TRANSVERSE_PLOT,
        )
        upper_plot_bands = projected_bulk_bands(
            bulk_plot_k_values, chi_upper, reduced_frequency,
            n_transverse=N_K_TRANSVERSE_PLOT,
        )
        lower_chern = chern_triplet(reduced_frequency, chi_lower)
        upper_chern = chern_triplet(reduced_frequency, chi_upper)
        draw_spectral_flow(
            axis, panel, reduced_frequency, k_values, eigenvalues,
            interface_weight, lower_interface_weight, upper_interface_weight,
            lower_domain_weight, bottom_edge_weight, top_edge_weight,
            lower_bands, upper_bands,
            bulk_plot_k_values, lower_plot_bands, upper_plot_bands,
            lower_chern, upper_chern,
        )
        diagnostics.append(
            (reduced_frequency, q0_lower, lower_chern, upper_chern),
        )

    axes[1].set_ylabel(
        r"Eigenvalues $\kappa^2s/q_0(\omega)$", labelpad=-4.,
    )
    for axis in axes[1:]:
        pos = axis.get_position()
        axis.set_position([pos.x0, pos.y0-0.02, pos.width, pos.height])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf",
        dpi=OUTPUT_DPI, facecolor="white",
    )
    plt.close(figure)

    for reduced_frequency, q0, lower_chern, upper_chern in diagnostics:
        print(
            f"gamma*omega/kappa={reduced_frequency:g}: "
            f"q0/(D_a*tau)={q0 / ACTIVE_DIFFUSIVITY:.8g}, "
            f"lower C={tuple(lower_chern)}, upper C={tuple(upper_chern)}",
        )


if __name__ == "__main__":
    main()
