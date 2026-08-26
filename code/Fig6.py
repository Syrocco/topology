
"""Generate Figure 6: bulk--boundary correspondence of correlation bands.

The honeycomb lattice is periodic along reciprocal coordinate ``u`` and open
along the ``v`` direction.  Correlation spectra are compared before, inside,
and after the Chern phase at fixed observation frequency.  Two in-gap states
from the topological spectrum are selected automatically.  The transverse
decay of one bottom-edge mode is displayed, with
``p(d) ~ exp(-2 d / xi)`` used to extract the localization length.  Its
delocalization on approaching both the inner K-point and outer Gamma-point
transitions is then shown as a function of distance to the corresponding
critical spectral polarization.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np





ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig6"
OUTPUT_DPI = 450
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_WIDTH_IN = SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH
FIGURE_SIZE = (FIGURE_WIDTH_IN, 4.25)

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
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.5,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.1,
    "savefig.dpi": OUTPUT_DPI,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "top": "#D94E12",
    "bottom": "#3661CD",
    "bulk": "#9A9A9A",
    "bulk_fill": "#D7D7D7",
    "dark": "#202020",
    "grid": "#DDDDDD",
    "topological": "#7651A8",
    "A": "#E4473D",
    "B": "#3478C8",
}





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
MU_A = MU + DELTA
MU_B = MU - DELTA
GAMMA = 0.2
TAU = 2.0
OBSERVATION_FREQUENCY = 10.0
REDUCED_FREQUENCY = GAMMA * OBSERVATION_FREQUENCY / KAPPA
REDUCED_TAU = KAPPA * TAU / GAMMA

CHI_VALUES = np.array([0.10, 0.30, 0.75])
CHERN_TRIPLETS = np.array([
    [1, 0, 1],
    [1, 1, 1],
    [0, 0, 0],
])
N_ROWS = 32
EDGE_ROWS = 3
N_K_PARALLEL = 121
N_K_TRANSVERSE = 101
N_K_BULK_PLOT = 501
N_K_TRANSVERSE_PLOT = 401
EDGE_WEIGHT_THRESHOLD = 0.50
PROFILE_SELECTIONS = (
    (0.20, "s", "#6F95E8", 38.0),
    (0.50, "^", "#3568C9", 44.0),
    (0.80, "*", "#173C8F", 84.0),
)

LAMBDA_A = 1.5 * KAPPA + MU_A
LAMBDA_B = 1.5 * KAPPA + MU_B


def transition_polarizations() -> tuple[float, float]:
    damping_squared = (GAMMA * OBSERVATION_FREQUENCY) ** 2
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
    return float(chi_k), float(chi_gamma)


CHI_K, CHI_GAMMA = transition_polarizations()


def force_block(chi: float) -> np.ndarray:
    return IDENTITY_2 + chi * SIGMA_Y


def ribbon_force_spectrum(chi: float) -> np.ndarray:
    spectrum = np.zeros((4 * N_ROWS, 4 * N_ROWS), dtype=complex)
    block = force_block(chi)
    for row in range(N_ROWS):
        start = 4 * row
        spectrum[start:start + 2, start:start + 2] = block
        spectrum[start + 2:start + 4, start + 2:start + 4] = block
    return spectrum


def ribbon_stiffness(reduced_k: float) -> np.ndarray:
    """Edge-compensated ribbon, periodic along the first primitive vector.

    The off-diagonal bond crossing either open edge is removed, while the
    bulk diagonal elastic block is retained.  This avoids termination-induced
    floppy modes and isolates the topologically required spectral flow.
    """
    dimension = 4 * N_ROWS
    stiffness = np.zeros((dimension, dimension), dtype=complex)
    phase = np.exp(2.0j * np.pi * reduced_k)
    intra_coupling = PROJECTORS[0] + phase * PROJECTORS[1]

    for row in range(N_ROWS):
        a = slice(4 * row, 4 * row + 2)
        b = slice(4 * row + 2, 4 * row + 4)
        stiffness[a, a] += LAMBDA_A * IDENTITY_2
        stiffness[b, b] += LAMBDA_B * IDENTITY_2
        stiffness[a, b] += -KAPPA * intra_coupling
        stiffness[b, a] += -KAPPA * intra_coupling.conj().T

    
    
    for row in range(N_ROWS - 1):
        a = slice(4 * row, 4 * row + 2)
        b_next = slice(4 * (row + 1) + 2, 4 * (row + 1) + 4)
        stiffness[a, b_next] += -KAPPA * PROJECTORS[2]
        stiffness[b_next, a] += -KAPPA * PROJECTORS[2]
    return stiffness


def ribbon_responses(k_values: np.ndarray) -> np.ndarray:
    stiffnesses = np.asarray([ribbon_stiffness(k) for k in k_values])
    identity = np.eye(stiffnesses.shape[-1])
    return np.linalg.inv(
        stiffnesses - 1.0j * GAMMA * OBSERVATION_FREQUENCY * identity,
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


def bulk_projected_bands(
    k_values: np.ndarray, chi: float,
    n_transverse: int = N_K_TRANSVERSE,
) -> tuple[np.ndarray, np.ndarray]:
    transverse = np.linspace(0.0, 1.0, n_transverse, endpoint=False)
    u, v = np.meshgrid(k_values, transverse, indexing="ij")
    stiffness = bulk_stiffness(u, v)
    response = np.linalg.inv(
        stiffness - 1.0j * GAMMA * OBSERVATION_FREQUENCY * np.eye(4),
    )
    force = np.zeros((4, 4), dtype=complex)
    force[:2, :2] = force_block(chi)
    force[2:, 2:] = force_block(chi)
    spectrum = response @ force @ np.swapaxes(response.conj(), -1, -2)
    bands = np.linalg.eigvalsh(spectrum)
    return bands.min(axis=1), bands.max(axis=1)


def exposed_bulk_boundary(
    values: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    skipped_band: int,
) -> np.ndarray:
    """Hide an interval edge wherever another projected band covers it."""
    hidden = np.zeros(values.shape, dtype=bool)
    scale = max(float(np.nanmax(np.abs(values))), 1.0)
    tolerance = 2.0e-7 * scale
    for band in range(minimum.shape[1]):
        if band == skipped_band:
            continue
        hidden |= (
            (values > minimum[:, band] + tolerance)
            & (values < maximum[:, band] - tolerance)
        )
    return np.where(hidden, np.nan, values)


def ribbon_eigensystem(
    response: np.ndarray, chi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    force = ribbon_force_spectrum(chi)
    spectrum = np.einsum(
        "kij,jl,kml->kim", response, force, response.conj(), optimize="greedy",
    )
    eigenvalues, eigenvectors = np.linalg.eigh(spectrum)
    component_weight = np.abs(eigenvectors) ** 2
    bottom_indices = np.arange(0, 4 * EDGE_ROWS)
    top_indices = np.arange(4 * (N_ROWS - EDGE_ROWS), 4 * N_ROWS)
    bottom_weight = component_weight[:, bottom_indices, :].sum(axis=1)
    top_weight = component_weight[:, top_indices, :].sum(axis=1)
    return eigenvalues, eigenvectors, bottom_weight, top_weight


def best_in_gap_pair(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    bottom_weight: np.ndarray,
    top_weight: np.ndarray,
    bulk_minimum: np.ndarray,
    bulk_maximum: np.ndarray,
) -> dict[str, tuple[int, int, np.ndarray]]:
    lower_edge = bulk_maximum[:, 1]
    upper_edge = bulk_minimum[:, 2]
    best: tuple[float, int, int, int] | None = None

    for k_index in range(2, len(eigenvalues) - 2):
        gap = upper_edge[k_index] - lower_edge[k_index]
        if gap <= 0.0:
            continue
        in_gap = np.flatnonzero(
            (eigenvalues[k_index] > lower_edge[k_index] + 0.03 * gap)
            & (eigenvalues[k_index] < upper_edge[k_index] - 0.03 * gap)
        )
        top_candidates = in_gap[top_weight[k_index, in_gap] > 0.35]
        bottom_candidates = in_gap[bottom_weight[k_index, in_gap] > 0.35]
        if len(top_candidates) == 0 or len(bottom_candidates) == 0:
            continue

        def candidate_score(index: int, weight: np.ndarray) -> float:
            value = eigenvalues[k_index, index]
            isolation = min(value - lower_edge[k_index], upper_edge[k_index] - value) / gap
            return float(weight[k_index, index] + 0.8 * isolation)

        top_index = max(top_candidates, key=lambda i: candidate_score(i, top_weight))
        bottom_index = max(
            bottom_candidates, key=lambda i: candidate_score(i, bottom_weight),
        )
        if top_index == bottom_index:
            continue
        score = min(
            candidate_score(top_index, top_weight),
            candidate_score(bottom_index, bottom_weight),
        )
        if best is None or score > best[0]:
            best = (score, k_index, int(top_index), int(bottom_index))

    if best is None:
        raise RuntimeError("Could not identify a pair of in-gap edge modes")
    _, k_index, top_index, bottom_index = best
    return {
        "top": (k_index, top_index, eigenvectors[k_index, :, top_index]),
        "bottom": (k_index, bottom_index, eigenvectors[k_index, :, bottom_index]),
    }


def row_probability(vector: np.ndarray) -> np.ndarray:
    return (np.abs(vector.reshape(N_ROWS, 4)) ** 2).sum(axis=1)


def exponential_localization_length(
    probability: np.ndarray, edge: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    if edge == "top":
        profile = probability[::-1]
    else:
        profile = probability.copy()
    distance = np.arange(N_ROWS, dtype=float)
    maximum = float(profile.max())
    fit_mask = (
        (distance <= min(13, N_ROWS // 2 - 1))
        & (profile > maximum * 2.0e-5)
    )
    fit_distance = distance[fit_mask]
    fit_probability = profile[fit_mask]
    slope, intercept = np.polyfit(fit_distance, np.log(fit_probability), 1)
    if slope >= 0.0:
        raise RuntimeError(f"Non-decaying {edge}-edge profile")
    localization_length = -2.0 / slope
    fitted = np.exp(intercept + slope * distance)
    return float(localization_length), profile, fitted


def select_bottom_gap_modes(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    bottom_weight: np.ndarray,
    top_weight: np.ndarray,
    bulk_minimum: np.ndarray,
    bulk_maximum: np.ndarray,
) -> list[dict]:
    """Select three separated modes along the isolated middle-gap branch."""
    valid_modes: list[tuple[int, int]] = []
    for k_index in range(2, len(eigenvalues) - 2):
        gap = bulk_minimum[k_index, 2] - bulk_maximum[k_index, 1]
        if gap <= 0.0:
            continue
        candidates = np.flatnonzero(
            (eigenvalues[k_index] > bulk_maximum[k_index, 1] + 0.03 * gap)
            & (eigenvalues[k_index] < bulk_minimum[k_index, 2] - 0.03 * gap)
            & (
                bottom_weight[k_index] + top_weight[k_index]
                > EDGE_WEIGHT_THRESHOLD
            )
            & (bottom_weight[k_index] >= top_weight[k_index])
        )
        if len(candidates):
            state_index = int(
                candidates[np.argmax(bottom_weight[k_index, candidates])]
            )
            valid_modes.append((k_index, state_index))

    if len(valid_modes) < len(PROFILE_SELECTIONS):
        raise RuntimeError("Could not select three bottom-edge middle-gap modes")

    selected: list[dict] = []
    for quantile, marker, color, size in PROFILE_SELECTIONS:
        position = int(round(quantile * (len(valid_modes) - 1)))
        k_index, state_index = valid_modes[position]
        vector = eigenvectors[k_index, :, state_index]
        probability = row_probability(vector)
        xi, _, fitted = exponential_localization_length(probability, "bottom")
        selected.append({
            "k_index": k_index,
            "state_index": state_index,
            "probability": probability,
            "xi": xi,
            "fitted": fitted,
            "marker": marker,
            "color": color,
            "size": size,
        })
    return selected





def panel_label(axis, label: str, x: float = -0.22, y: float = 1.12) -> None:
    axis.text(
        x, y, label + ")", transform=axis.transAxes,
        fontsize=15.0, fontweight="bold", va="top", ha="left", clip_on=False,
    )


def draw_ribbon_schematic(axis) -> None:
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")
    panel_label(axis, "a", x=-0.08, y=0.92)

    x0, width = 0.025, 0.95
    y0, height = 0.05, 0.7
    lattice_axis = axis.inset_axes([x0, y0, width, height])
    lattice_axis.set_facecolor("#F2F2F2")
    lattice_axis.set_xticks([])
    lattice_axis.set_yticks([])
    lattice_axis.tick_params(length=0.0)
    for spine in lattice_axis.spines.values():
        spine.set_color(COLORS["dark"])
        spine.set_linewidth(0.8)

    
    
    primitive_1 = np.array([SQRT3, 0.0])
    primitive_2 = np.array([SQRT3 / 2.0, 1.5])
    basis_b = np.array([0.0, 1.0])
    raw_sites: list[tuple[str, np.ndarray]] = []
    for row in range(-3, 19):
        for column in range(-10, 13):
            a_site = column * primitive_1 + row * primitive_2
            raw_sites.append(("A", a_site))
            raw_sites.append(("B", a_site + basis_b))

    
    
    
    
    
    period_x = 4.0 * SQRT3
    raw_x_limits = (-0.25 * SQRT3, 3.75 * SQRT3)
    raw_y_limits = (-0.2, 20.6)
    visible_sites = [
        (sublattice, position) for sublattice, position in raw_sites
        if raw_x_limits[0] <= position[0] <= raw_x_limits[1]
        and raw_y_limits[0] <= position[1] <= raw_y_limits[1]
    ]

    a_sites = [position for sublattice, position in visible_sites if sublattice == "A"]
    b_sites = [position for sublattice, position in visible_sites if sublattice == "B"]
    for a_site in a_sites:
        for b_site in b_sites:
            if np.isclose(np.linalg.norm(a_site - b_site), 1.0, atol=1.0e-8):
                lattice_axis.plot(
                    [a_site[0], b_site[0]], [a_site[1], b_site[1]],
                    color="#777777", lw=0.34, zorder=1,
                )

    
    
    
    for a_site in a_sites:
        for b_site in b_sites:
            for shift in (-period_x, period_x):
                shifted_b = b_site + np.array([shift, 0.0])
                if not np.isclose(
                    np.linalg.norm(a_site - shifted_b), 1.0, atol=1.0e-8,
                ):
                    continue
                boundary_x = raw_x_limits[0] if shift < 0.0 else raw_x_limits[1]
                fraction = (boundary_x - a_site[0]) / (
                    shifted_b[0] - a_site[0]
                )
                crossing = a_site + fraction * (shifted_b - a_site)
                translated_crossing = crossing - np.array([shift, 0.0])
                for start, stop in (
                    (a_site, crossing), (b_site, translated_crossing),
                ):
                    lattice_axis.plot(
                        [start[0], stop[0]], [start[1], stop[1]],
                        color="#777777", lw=0.34, zorder=1,
                    )
    for sublattice, color in (("A", COLORS["A"]), ("B", COLORS["B"])):
        positions = np.asarray([
            position for name, position in visible_sites if name == sublattice
        ])
        lattice_axis.scatter(
            positions[:, 0], positions[:, 1], s=4.4, color=color,
            edgecolor=COLORS["dark"], linewidth=0.16, zorder=2,
        )

    lattice_axis.set_xlim(*raw_x_limits)
    lattice_axis.set_ylim(*raw_y_limits)
    lattice_axis.set_aspect("equal", adjustable="box", anchor="C")

    
    
    
    edge_height = 3.
    raw_width = raw_x_limits[1] - raw_x_limits[0]
    lattice_axis.add_patch(Rectangle(
        (raw_x_limits[0], raw_y_limits[1]), raw_width, edge_height,
        facecolor=COLORS["top"], edgecolor="black", lw=0.8,
        clip_on=False, zorder=5,
    ))
    lattice_axis.add_patch(Rectangle(
        (raw_x_limits[0], raw_y_limits[0] - edge_height),
        raw_width, edge_height,
        facecolor=COLORS["bottom"], edgecolor="black", lw=0.8,
        clip_on=False, zorder=5,
    ))
    lattice_axis.text(
        np.mean(raw_x_limits), raw_y_limits[1] + 0.5 * edge_height,
        "Top\n Boundary", color="white", ha="center", va="center",
        fontsize=10.5, clip_on=False, zorder=6,
    )
    lattice_axis.text(
        np.mean(raw_x_limits), raw_y_limits[0] - 0.5 * edge_height,
        "Bottom\n Boundary", color="white", ha="center", va="center",
        fontsize=10.5, clip_on=False, zorder=6,
    )


    periodic_arrow = FancyArrowPatch(
        (x0 + 0.03, y0 + height + 0.055),
        (x0 + width - 0.03, y0 + height + 0.055),
        arrowstyle="<|-|>", mutation_scale=8.0,
        color=COLORS["dark"], lw=0.75,
    )
    axis.add_patch(periodic_arrow)
    axis.text(x0 + width / 2, y0 + height + 0.065, r"Periodic: $k_\parallel$",
              ha="center", va="bottom", fontsize=11.0)


def draw_spectrum(
    axis,
    k_values: np.ndarray,
    eigenvalues: np.ndarray,
    bottom_weight: np.ndarray,
    top_weight: np.ndarray,
    bulk_minimum: np.ndarray,
    bulk_maximum: np.ndarray,
    bulk_plot_k_values: np.ndarray,
    bulk_plot_minimum: np.ndarray,
    bulk_plot_maximum: np.ndarray,
    chern_triplet: np.ndarray,
    panel: str,
    markers: list[dict] | None = None,
) -> None:
    for band in range(4):
        axis.fill_between(
            bulk_plot_k_values,
            bulk_plot_minimum[:, band], bulk_plot_maximum[:, band],
            facecolor=COLORS["bulk_fill"], edgecolor="none", alpha=0.78,
            zorder=0,
        )
        axis.plot(
            bulk_plot_k_values,
            exposed_bulk_boundary(
                bulk_plot_minimum[:, band], bulk_plot_minimum,
                bulk_plot_maximum, band,
            ),
            color=COLORS["bulk"], lw=0.48, alpha=0.90, zorder=1,
        )
        axis.plot(
            bulk_plot_k_values,
            exposed_bulk_boundary(
                bulk_plot_maximum[:, band], bulk_plot_minimum,
                bulk_plot_maximum, band,
            ),
            color=COLORS["bulk"], lw=0.48, alpha=0.90, zorder=1,
        )

    total_edge_weight = top_weight + bottom_weight
    top_edge = (
        (total_edge_weight > EDGE_WEIGHT_THRESHOLD)
        & (top_weight > bottom_weight)
    )
    bottom_edge = (
        (total_edge_weight > EDGE_WEIGHT_THRESHOLD)
        & (bottom_weight >= top_weight)
    )
    def strongest_edge_curve(
        edge_mask: np.ndarray, edge_weight: np.ndarray, gap: int,
    ) -> np.ndarray:
        """Trace the most strongly localized isolated branch in one gap."""
        in_gap = (
            (eigenvalues > bulk_maximum[:, gap, None])
            & (eigenvalues < bulk_minimum[:, gap + 1, None])
        )
        values = np.full(len(k_values), np.nan)
        for k_index in range(len(k_values)):
            candidates = np.flatnonzero(edge_mask[k_index] & in_gap[k_index])
            if len(candidates):
                state = int(
                    candidates[np.argmax(edge_weight[k_index, candidates])]
                )
                values[k_index] = eigenvalues[k_index, state]
        return values

    
    
    
    
    for edge_mask, edge_weight, color in (
        (top_edge, top_weight, COLORS["top"]),
        (bottom_edge, bottom_weight, COLORS["bottom"]),
    ):
        for gap in range(3):
            S = 3
            
            values = strongest_edge_curve(edge_mask, edge_weight, gap)
            if chern_triplet[gap] != 0:
                axis.plot(
                    k_values, values, color=color, lw=S,
                    solid_capstyle="round", zorder=3,
                )
            else:
                axis.plot(
                    k_values, values, color=color, lw=S,
                    solid_capstyle="round", zorder=3,
                )
                axis.plot(
                    k_values, values, color="white", lw=S - 1.52,
                    solid_capstyle="round", zorder=4,
                )

    if markers is not None:
        for data in markers:
            k_index = data["k_index"]
            state_index = data["state_index"]
            axis.scatter(
                [k_values[k_index]], [eigenvalues[k_index, state_index]],
                marker=data["marker"], s=data["size"], color=data["color"],
                edgecolor="black", linewidth=0.35, zorder=5,
            )

    
    axis.set_xlim(k_values[0], k_values[-1])
    
    axis.set_xticks([-0.5, 0.0, 0.5])
    axis.set_xticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
    axis.set_xlabel(r"$k_\parallel$")
    title_color = (
        COLORS["dark"] if np.any(chern_triplet) else COLORS["dark"]
    )
    triplet = ",".join(f"{int(value):d}" for value in chern_triplet)
    axis.set_title(
        rf"$\boldsymbol{{\mathcal C}}=({triplet})$",
        color=title_color, pad=2.0,
    )
    axis.grid(axis="x", color=COLORS["grid"], lw=0.45)
    panel_label(axis, panel)


def draw_bottom_localization(
    axis, selected_modes: list[dict], k_values: np.ndarray,
) -> None:
    for data in selected_modes:
        distance = np.arange(N_ROWS, dtype=float)
        visible = data["probability"] >= 1.0e-10
        reduced_momentum = 2.0 * k_values[data["k_index"]]
        axis.semilogy(
            distance[visible], data["probability"][visible],
            marker=data["marker"], ms=5, color=data["color"],
            markeredgecolor="black", markeredgewidth=0.25,
            linestyle="", lw=0.65, markevery=1,
        )
        axis.semilogy(
            distance, data["fitted"], color=data["color"], lw=0.75,
            ls=(0, (3.0, 2.0)),
        )

    axis.set_xlabel(r"Distance from boundary $d$")
    axis.set_ylabel(r"Participation $p(d,k_\parallel=k^*)$")
    axis.set_xlim(0.0, 15.5)
    axis.set_ylim(1.0e-9, 1.5)
    axis.set_yticks([1e-8, 1e-4, 1e0])
    axis.spines["right"].set_visible(False)
    axis.spines["top"].set_visible(False)
    axis.text(0.7, 0.65, r"$\sim e^{-2d/\xi}$", ha="center", va="center",
              fontsize=11.0, color=COLORS["dark"], transform=axis.transAxes)
    axis.legend(
        loc="upper right", frameon=False, fontsize=9.0,
        handlelength=1.0, handletextpad=0.35, labelspacing=0.15,
    )
    panel_label(axis, "e", x=-0.14, y=1.25)


def gamma_localization_sweep(
    distances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bottom-edge localization on approaching the Gamma transition.

    The relevant projected momentum is fixed at ``k_parallel=0`` throughout,
    so every point follows the same physical branch rather than a separately
    optimized state or momentum.
    """
    response = ribbon_responses(np.array([0.0]))
    valid_distances: list[float] = []
    localization_lengths: list[float] = []
    for distance in distances:
        chi = CHI_GAMMA - float(distance)
        eigenvalues, eigenvectors, bottom_weight, _ = ribbon_eigensystem(
            response, chi,
        )
        bulk_minimum, bulk_maximum = bulk_projected_bands(
            np.array([0.0]), chi,
        )
        lower_edge = bulk_maximum[0, 1]
        upper_edge = bulk_minimum[0, 2]
        in_gap = np.flatnonzero(
            (eigenvalues[0] > lower_edge) & (eigenvalues[0] < upper_edge)
        )
        if len(in_gap) == 0:
            continue
        state_index = int(in_gap[np.argmax(bottom_weight[0, in_gap])])
        if bottom_weight[0, state_index] < 0.25:
            continue
        probability = row_probability(eigenvectors[0, :, state_index])
        xi, _, _ = exponential_localization_length(probability, "bottom")
        
        
        if np.isfinite(xi) and xi < 0.60 * N_ROWS:
            valid_distances.append(float(distance))
            localization_lengths.append(xi)
    return np.asarray(valid_distances), np.asarray(localization_lengths)


def k_localization_sweep(
    distances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bottom-edge localization on approaching the K transition.

    At exactly the projected K point, the edge branch meets the projected
    bulk continuum and is not an isolated ribbon eigenmode.  We therefore
    approach K along ``k/(2*pi) = 1/3 - 2 delta_K``.  This fixed ray remains
    inside the edge branch and tends continuously to the critical point.
    """
    valid_distances: list[float] = []
    localization_lengths: list[float] = []
    for distance in distances:
        chi = CHI_K + float(distance)
        reduced_k = 1.0 / 3.0 - 2.0 * float(distance)
        k_array = np.array([reduced_k])
        response = ribbon_responses(k_array)
        eigenvalues, eigenvectors, bottom_weight, _ = ribbon_eigensystem(
            response, chi,
        )
        bulk_minimum, bulk_maximum = bulk_projected_bands(k_array, chi)
        lower_edge = bulk_maximum[0, 1]
        upper_edge = bulk_minimum[0, 2]
        in_gap = np.flatnonzero(
            (eigenvalues[0] > lower_edge) & (eigenvalues[0] < upper_edge)
        )
        if len(in_gap) == 0:
            continue
        state_index = int(in_gap[np.argmax(bottom_weight[0, in_gap])])
        if bottom_weight[0, state_index] < 0.25:
            continue
        probability = row_probability(eigenvectors[0, :, state_index])
        xi, _, _ = exponential_localization_length(probability, "bottom")
        if np.isfinite(xi) and xi < 0.60 * N_ROWS:
            valid_distances.append(float(distance))
            localization_lengths.append(xi)
    return np.asarray(valid_distances), np.asarray(localization_lengths)


def draw_transition_localization(
    axis,
    gamma_distances: np.ndarray,
    gamma_localization_lengths: np.ndarray,
    k_distances: np.ndarray,
    k_localization_lengths: np.ndarray,
) -> None:
    axis.loglog(
        gamma_distances, gamma_localization_lengths, "o", ms=4.0,
        color=COLORS["bottom"], markeredgecolor="black", markeredgewidth=0.35,
        label=r"$\Gamma:\ \Delta\chi_\Gamma$",
    )
    axis.loglog(
        k_distances, k_localization_lengths, "D", ms=3.8,
        color=COLORS["topological"], markeredgecolor="black",
        markeredgewidth=0.35,
        label=r"$K:\ \Delta\chi_K$",
    )
    for index, (distances, localization_lengths, color) in enumerate((
        (gamma_distances, gamma_localization_lengths, COLORS["bottom"]),
        (k_distances, k_localization_lengths, COLORS["topological"]),
    )):
        reference_mask = distances <= 0.10
        prefactor = np.median(
            localization_lengths[reference_mask] * distances[reference_mask]
        )
        reference_distance = np.geomspace(
            distances.min(), distances.max(), 200,
        )
        axis.loglog(
            reference_distance, prefactor / reference_distance,
            color=color, lw=0.9, ls="-",
        )
    axis.text(0.3, 0.34, r"$(\Delta\chi)^{-1}\sim$", ha="center", va="center",
              fontsize=11.0, color=COLORS["dark"], transform=axis.transAxes)
    axis.spines["right"].set_visible(False)
    axis.spines["top"].set_visible(False)
    axis.set_xlabel(r"Distance to transition $\Delta\chi$")
    axis.set_ylabel(r"Localiza. length $\xi$")
    axis.legend(
        loc="upper right", bbox_to_anchor=(1.02, 1.19), ncol=1,
        frameon=False, fontsize=10.5, handletextpad=0.35,
        handlelength=1.0, columnspacing=0.75,
    )
    panel_label(axis, "f", x=-0.14, y=1.25)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    k_values = np.linspace(-0.5, 0.5, N_K_PARALLEL)
    bulk_plot_k_values = np.linspace(-0.5, 0.5, N_K_BULK_PLOT)
    response = ribbon_responses(k_values)

    results = []
    for chi in CHI_VALUES:
        eigenvalues, eigenvectors, bottom_weight, top_weight = ribbon_eigensystem(
            response, chi,
        )
        bulk_minimum, bulk_maximum = bulk_projected_bands(k_values, chi)
        bulk_plot_minimum, bulk_plot_maximum = bulk_projected_bands(
            bulk_plot_k_values, chi, n_transverse=N_K_TRANSVERSE_PLOT,
        )
        results.append({
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors,
            "bottom_weight": bottom_weight,
            "top_weight": top_weight,
            "bulk_minimum": bulk_minimum,
            "bulk_maximum": bulk_maximum,
            "bulk_plot_minimum": bulk_plot_minimum,
            "bulk_plot_maximum": bulk_plot_maximum,
        })

    topological = results[1]
    selected_modes = select_bottom_gap_modes(
        topological["eigenvalues"],
        topological["eigenvectors"],
        topological["bottom_weight"],
        topological["top_weight"],
        topological["bulk_minimum"],
        topological["bulk_maximum"],
    )

    figure = plt.figure(figsize=FIGURE_SIZE, layout="constrained")
    outer = figure.add_gridspec(
        2, 4, width_ratios=[0.78, 1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.05],
    )
    schematic_axis = figure.add_subplot(outer[:, 0])
    draw_ribbon_schematic(schematic_axis)

    spectrum_axes = [figure.add_subplot(outer[0, index + 1]) for index in range(3)]
    for index, (axis, chi, chern_triplet, result) in enumerate(
        zip(spectrum_axes, CHI_VALUES, CHERN_TRIPLETS, results), start=1,
    ):
        draw_spectrum(
            axis, k_values,
            result["eigenvalues"], result["bottom_weight"], result["top_weight"],
            result["bulk_minimum"], result["bulk_maximum"],
            bulk_plot_k_values,
            result["bulk_plot_minimum"], result["bulk_plot_maximum"],
            chern_triplet, chr(ord("a") + index),
            markers=selected_modes if index == 2 else None,
        )
        if index == 1:
            axis.set_ylabel(r"Eigenvalues $\kappa^2s/q_0$")
        axis.tick_params(axis="y", which="both", labelsize=11.0)
        if index == 3:
            axis.set_ylim(0, None)

    profile_grid = outer[1, 1:].subgridspec(
        1, 2, width_ratios=[1.35, 1.65], wspace=0.22,
    )
    draw_bottom_localization(
        figure.add_subplot(profile_grid[0, 0]),
        selected_modes, k_values,
    )
    gamma_distances, gamma_xi = gamma_localization_sweep(
        np.geomspace(0.012, 0.25, 18),
    )
    k_distances, k_xi = k_localization_sweep(
        np.geomspace(0.005, 0.08, 16),
    )
    draw_transition_localization(
        figure.add_subplot(profile_grid[0, 1]),
        gamma_distances, gamma_xi, k_distances, k_xi,
    )

    legend_handles = [
        Line2D([0], [0], color=COLORS["bulk_fill"], lw=6.0,
               label="Projected bulk"),
        Line2D([0], [0], color=COLORS["top"], lw=1.5, label="Top state"),
        Line2D([0], [0], color=COLORS["bottom"], lw=1.5,
               label="Bottom state"),
    ]
    schematic_axis.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.68, 1.070049),
        frameon=False, fontsize=10.5, handlelength=1.1,
        labelspacing=0.12, borderpad=0.15,
    )

    figure.savefig(
        OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf",
        dpi=OUTPUT_DPI, facecolor="white",
    )
    plt.close(figure)

    print(f"chi_K = {CHI_K:.8f}")
    print(f"chi_Gamma = {CHI_GAMMA:.8f}")
    for data in selected_modes:
        print(
            f"marker={data['marker']}: "
            f"k_parallel={2.0 * np.pi * k_values[data['k_index']]:+.8f}, "
            f"s/q0={topological['eigenvalues'][data['k_index'], data['state_index']]:.8f}, "
            f"xi={data['xi']:.8f} rows",
        )


if __name__ == "__main__":
    main()
