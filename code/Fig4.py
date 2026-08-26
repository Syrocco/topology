
"""Compare the topology of all three correlation gaps.

Run from any directory with

    python code/Fig4.py

The script writes the vector file ``Fig4.pdf`` beside this source file.
The upper row gives the three cumulative (gap) Chern numbers in the physical
``(gamma*omega/kappa, Omega*tau)`` plane.  The lower row shows the band
touching that changes each invariant at ``gamma*omega/kappa = 2``.  Model
parameters are shared with ``Fig3.py``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import minimize_scalar

import Fig3 as model
from figure_colors import CHERN_NEGATIVE, CHERN_POSITIVE, CHERN_ZERO_BACKGROUND





ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_BASENAME = "Fig4"
OUTPUT_DPI = 450
SCIPOST_TEXT_WIDTH_PT = 426.79135
TEX_POINTS_PER_INCH = 72.27
FIGURE_SIZE = (SCIPOST_TEXT_WIDTH_PT / TEX_POINTS_PER_INCH, 3.5)

CHERN_GRID_SIZE = 48       
PATH_POINTS_PER_SEGMENT = 110
PHASE_FREQUENCY_POINTS = 700
PHASE_DRIVING_POINTS = 601
PHASE_BOUNDARY_POINTS = 240
PHASE_REDUCED_FREQUENCY_LIMITS = (2.0e-2, 20.0)
PHASE_DRIVING_LIMITS = (-13.0, 13.0)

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
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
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

INVARIANT_COLORS = ("#177E75", "#7354B6", "#D06B32")
GUIDE_COLOR = "#66635F"
TEXT_COLOR = "#1B1B1B"
BAND_COLORS = (CHERN_NEGATIVE, "#36A6A1", "#DF8B2D", CHERN_POSITIVE)
CHERN_COLORS = (CHERN_NEGATIVE, CHERN_ZERO_BACKGROUND, CHERN_POSITIVE)





def correlation_spectrum(
    u: np.ndarray,
    v: np.ndarray,
    chi: float,
    omega: float = model.OBSERVATION_FREQUENCY,
) -> np.ndarray:
    """Correlation matrix in the periodic Bloch gauge."""
    phase_u = np.exp(2.0j * np.pi * u)[..., None, None]
    phase_v = np.exp(2.0j * np.pi * v)[..., None, None]
    coupling = (
        model.PROJECTORS[0]
        + model.PROJECTORS[1] * phase_u
        + model.PROJECTORS[2] * phase_v
    )
    leading_shape = np.broadcast_shapes(np.shape(u), np.shape(v))
    stiffness = np.zeros((*leading_shape, 4, 4), dtype=complex)
    stiffness[..., :2, :2] = model.LAMBDA_A * model.IDENTITY_2
    stiffness[..., 2:, 2:] = model.LAMBDA_B * model.IDENTITY_2
    stiffness[..., :2, 2:] = -model.KAPPA * coupling
    stiffness[..., 2:, :2] = -model.KAPPA * np.swapaxes(
        coupling.conj(), -1, -2,
    )
    response = np.linalg.inv(
        stiffness
        - 1.0j * model.GAMMA * omega * np.eye(4),
    )
    return (
        response
        @ model.force_spectrum(chi)
        @ np.swapaxes(response.conj(), -1, -2)
    )


def normalized_determinant(overlap: np.ndarray) -> np.ndarray:
    determinant = np.linalg.det(overlap)
    return determinant / np.maximum(np.abs(determinant), 1.0e-300)


def cumulative_chern_numbers(response: np.ndarray, chi: float) -> np.ndarray:
    """Return (C_1,C_2,C_3) using the non-Abelian Fukui construction."""
    spectrum = (
        response
        @ model.force_spectrum(chi)
        @ np.swapaxes(response.conj(), -1, -2)
    )
    _, eigenvectors = np.linalg.eigh(spectrum)
    answer = []
    for rank in (1, 2, 3):
        frame = eigenvectors[..., :, :rank]
        dagger = np.swapaxes(frame.conj(), -1, -2)
        link_u = normalized_determinant(
            dagger @ np.roll(frame, -1, axis=0),
        )
        link_v = normalized_determinant(
            dagger @ np.roll(frame, -1, axis=1),
        )
        loop = (
            link_u
            * np.roll(link_v, -1, axis=0)
            / (np.roll(link_u, -1, axis=1) * link_v)
        )
        answer.append(float(-np.angle(loop).sum() / (2.0 * np.pi)))
    return np.asarray(answer)


def point_gap(
    chi: float,
    rank: int,
    point: tuple[float, float],
    omega: float = model.OBSERVATION_FREQUENCY,
) -> float:
    eigenvalues = np.linalg.eigvalsh(
        correlation_spectrum(
            np.asarray(point[0]), np.asarray(point[1]), chi, omega,
        ),
    )
    scale = max(float(eigenvalues[-1]), 1.0e-300)
    return float((eigenvalues[rank] - eigenvalues[rank - 1]) / scale)


K_POINT = (1.0 / 3.0, 2.0 / 3.0)
K_PRIME_POINT = (2.0 / 3.0, 1.0 / 3.0)


def locate_outer_transition(rank: int, bounds: tuple[float, float]) -> float:
    result = minimize_scalar(
        lambda chi: point_gap(chi, rank, K_PRIME_POINT),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1.0e-13},
    )
    if not result.success or result.fun > 2.0e-8:
        raise RuntimeError(
            f"Could not resolve closing of gap {rank}: min gap={result.fun:g}",
        )
    return float(result.x)


CHI_12 = locate_outer_transition(1, (0.43, 0.59))
CHI_34 = locate_outer_transition(3, (0.31, 0.47))
CHI_K = float(model.CHI_K)
CHI_GAMMA = float(model.CHI_GAMMA)



GAP_CLOSINGS = (
    (-CHI_12, 0.0, CHI_12),
    (-CHI_GAMMA, -CHI_K, CHI_K, CHI_GAMMA),
    (-CHI_34, 0.0, CHI_34),
)
SELECTED_CLOSINGS = (CHI_12, CHI_K, CHI_34)
SELECTED_POINTS = (K_PRIME_POINT, K_POINT, K_PRIME_POINT)
SELECTED_POINT_LABELS = (r"K'", r"K", r"K'")


def outer_transition_at_frequency(rank: int, omega: float) -> float:
    """Locate the finite-polarization K/K' closing of outer gap 1 or 3.

    The endpoint chi=1 is singular and is deliberately excluded.  If the
    finite-gap closing lies beyond the physical interval |chi|<1, return one;
    this correctly leaves the entire accessible interval in the same phase.
    """
    scan = np.unique(np.concatenate([
        np.geomspace(1.0e-6, 0.12, 72),
        np.linspace(0.12, 0.995, 112),
    ]))
    gaps = np.asarray([
        point_gap(chi, rank, K_PRIME_POINT, omega) for chi in scan
    ])
    local_minima = np.nonzero(
        (gaps[1:-1] < gaps[:-2]) & (gaps[1:-1] < gaps[2:]),
    )[0] + 1
    candidates: list[tuple[float, float]] = []
    for index in local_minima:
        result = minimize_scalar(
            lambda chi: point_gap(chi, rank, K_PRIME_POINT, omega),
            bounds=(float(scan[index - 1]), float(scan[index + 1])),
            method="bounded",
            options={"xatol": 3.0e-11},
        )
        candidates.append((float(result.fun), float(result.x)))
    resolved = [item for item in candidates if item[0] < 2.0e-7]
    return min(resolved, default=(np.inf, 1.0), key=lambda item: item[1])[1]


def make_phase_data() -> dict[str, np.ndarray]:
    """Prepare the common physical phase-diagram mesh and gap boundaries."""
    reduced_frequency = np.logspace(
        np.log10(PHASE_REDUCED_FREQUENCY_LIMITS[0]),
        np.log10(PHASE_REDUCED_FREQUENCY_LIMITS[1]),
        PHASE_FREQUENCY_POINTS,
    )
    driving = np.linspace(
        PHASE_DRIVING_LIMITS[0], PHASE_DRIVING_LIMITS[1],
        PHASE_DRIVING_POINTS,
    )
    physical_omega = reduced_frequency * model.KAPPA / model.GAMMA
    omega_tau = physical_omega * model.TAU
    spectral_polarization = (
        2.0 * omega_tau[None, :] * driving[:, None]
        / (1.0 + omega_tau[None, :] ** 2 + driving[:, None] ** 2)
    )
    chi_k, chi_gamma = model.transition_polarizations(physical_omega)

    sparse_reduced_frequency = np.logspace(
        np.log10(PHASE_REDUCED_FREQUENCY_LIMITS[0]),
        np.log10(PHASE_REDUCED_FREQUENCY_LIMITS[1]),
        PHASE_BOUNDARY_POINTS,
    )
    sparse_omega = sparse_reduced_frequency * model.KAPPA / model.GAMMA
    sparse_chi_12 = np.asarray([
        outer_transition_at_frequency(1, omega) for omega in sparse_omega
    ])
    sparse_chi_34 = np.asarray([
        outer_transition_at_frequency(3, omega) for omega in sparse_omega
    ])
    logarithmic_coordinate = np.log(reduced_frequency)
    sparse_coordinate = np.log(sparse_reduced_frequency)
    chi_12 = np.interp(
        logarithmic_coordinate, sparse_coordinate, sparse_chi_12,
    )
    chi_34 = np.interp(
        logarithmic_coordinate, sparse_coordinate, sparse_chi_34,
    )
    return {
        "reduced_frequency": reduced_frequency,
        "driving": driving,
        "spectral_polarization": spectral_polarization,
        "chi_12": chi_12,
        "chi_k": np.asarray(chi_k),
        "chi_gamma": np.asarray(chi_gamma),
        "chi_34": chi_34,
    }





def high_symmetry_path():
    vertices = np.asarray([
        (0.0, 0.0),
        K_POINT,
        (0.5, 0.5),
        K_PRIME_POINT,
        (0.0, 0.0),
    ])
    labels = (r"$\Gamma$", r"$K$", r"$M$", r"$K'$", r"$\Gamma$")
    cartesian = (
        vertices[:, :1] * model.RECIPROCAL_B1
        + vertices[:, 1:] * model.RECIPROCAL_B2
    )

    points: list[np.ndarray] = []
    distances: list[float] = []
    ticks = [0.0]
    distance = 0.0
    for index, (start, stop) in enumerate(zip(vertices[:-1], vertices[1:])):
        segment = np.linspace(
            start, stop, PATH_POINTS_PER_SEGMENT, endpoint=False,
        )
        length = float(np.linalg.norm(cartesian[index + 1] - cartesian[index]))
        increments = np.arange(PATH_POINTS_PER_SEGMENT) * (
            length / PATH_POINTS_PER_SEGMENT
        )
        points.extend(segment)
        distances.extend(distance + increments)
        distance += length
        ticks.append(distance)
    points.append(vertices[-1])
    distances.append(distance)
    return np.asarray(points), np.asarray(distances), np.asarray(ticks), labels


PATH, PATH_DISTANCE, PATH_TICKS, PATH_LABELS = high_symmetry_path()


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.2, 1.10, label + ")", transform=axis.transAxes,
        fontsize=15.0, fontweight="bold", ha="left", va="top",
        clip_on=False,
    )


def draw_phase_diagram(
    axis: plt.Axes,
    rank: int,
    data: dict[str, np.ndarray],
) -> None:
    """Draw one gap-Chern phase diagram in the physical control plane."""
    reduced_frequency = data["reduced_frequency"]
    driving = data["driving"]
    spectral_polarization = data["spectral_polarization"]
    absolute_polarization = np.abs(spectral_polarization)

    if rank == 1:
        threshold = data["chi_12"]
        topological = (
            (absolute_polarization > 1.0e-13)
            & (absolute_polarization < threshold[None, :])
        )
        boundary_fields = ((absolute_polarization - threshold[None, :], "solid"),)
    elif rank == 2:
        topological = (
            (absolute_polarization > data["chi_k"][None, :])
            & (absolute_polarization < data["chi_gamma"][None, :])
        )
        boundary_fields = (
            (absolute_polarization - data["chi_k"][None, :], "solid"),
            (absolute_polarization - data["chi_gamma"][None, :], "dashed"),
        )
    else:
        threshold = data["chi_34"]
        topological = (
            (absolute_polarization > 1.0e-13)
            & (absolute_polarization < threshold[None, :])
        )
        boundary_fields = ((absolute_polarization - threshold[None, :], "solid"),)

    chern = np.zeros_like(spectral_polarization)
    chern[topological & (spectral_polarization > 0.0)] = 1.0
    chern[topological & (spectral_polarization < 0.0)] = -1.0
    phase_cmap = ListedColormap(CHERN_COLORS)
    axis.pcolormesh(
        reduced_frequency, driving, chern,
        cmap=phase_cmap, vmin=-1.0, vmax=1.0,
        shading="auto", rasterized=True,
    )

    for field, line_style in boundary_fields:
        axis.contour(
            reduced_frequency, driving, field, levels=[0.0],
            colors=TEXT_COLOR, linewidths=0.85, linestyles=line_style,
        )
    if rank in (1, 3):
        
        
        axis.axhline(0.0, color=TEXT_COLOR, lw=0.85, ls="dashed")

    reduced_observation_frequency = (
        model.GAMMA * model.OBSERVATION_FREQUENCY / model.KAPPA
    )
    
    omega_tau = model.OBSERVATION_FREQUENCY * model.TAU
    selected_driving = model.omega_tau_from_chi(
        SELECTED_CLOSINGS[rank - 1], omega_tau,
    )
    axis.scatter(
        reduced_observation_frequency, selected_driving,
        s=22.0, facecolor="white",
        edgecolor="black", linewidth=0.55, zorder=6,
    )
    axis.annotate(
        chr(ord("d") + rank - 1) + ")",
        (reduced_observation_frequency, selected_driving),
        xytext=(4.0, 2.0), textcoords="offset points",
        fontsize=10.5, fontweight="bold", color=TEXT_COLOR,
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    )


    axis.set_xscale("log")
    axis.set_xlim(*PHASE_REDUCED_FREQUENCY_LIMITS)
    axis.set_ylim(*PHASE_DRIVING_LIMITS)
    axis.set_xlabel(r"Frequency $\gamma\omega/\kappa$")
    title = rf"$\mathcal{{C}}_{rank}$"
    axis.set_title(title, pad=4.0)
    if rank in (1, 3):
        axis.text(0.2, 0.8,r"$\mathcal{C}_{%d}=+1$" % rank, transform=axis.transAxes,
                  fontsize=10.0, color="white", ha="center", va="center")
        axis.text(0.2, 0.2,r"$\mathcal{C}_{%d}=-1$" % rank, transform=axis.transAxes,
                  fontsize=10.0, color="white", ha="center", va="center")
        axis.text(0.8, 0.1,r"$\mathcal{C}_{%d}=0$" % rank, transform=axis.transAxes,
                  fontsize=10.0, color="black", ha="center", va="center")


def band_values(chi: float) -> np.ndarray:
    spectrum = correlation_spectrum(PATH[:, 0], PATH[:, 1], chi)
    return np.linalg.eigvalsh(spectrum)


def draw_closing_bands(
    axis: plt.Axes,
    rank: int,
    y_limits: tuple[float, float],
) -> None:
    chi = SELECTED_CLOSINGS[rank - 1]
    bands = band_values(chi)
    lower_index = rank - 1
    upper_index = rank

    for band_index in range(4):
        relevant = band_index in (lower_index, upper_index)
        axis.plot(
            PATH_DISTANCE, bands[:, band_index], color=BAND_COLORS[band_index],
            lw=1.70 if relevant else 1.05,
            alpha=1.0 if relevant else 0.82, zorder=3 if relevant else 2,
        )

    for tick in PATH_TICKS[1:-1]:
        axis.axvline(tick, color="#D5D3CF", lw=0.55, zorder=0)

    selected_vertex = 3 if SELECTED_POINT_LABELS[rank - 1] == r"K'" else 1
    crossing_x = PATH_TICKS[selected_vertex]
    selected_u, selected_v = SELECTED_POINTS[rank - 1]
    point_bands = np.linalg.eigvalsh(
        correlation_spectrum(
            np.asarray(selected_u), np.asarray(selected_v), chi,
        ),
    )
    crossing_y = 0.5 * (
        point_bands[lower_index] + point_bands[upper_index]
    )
    axis.plot(
        crossing_x, crossing_y, marker="o", ms=4.7,
        mfc="white", mec=TEXT_COLOR, mew=0.9, zorder=6,
    )

    axis.set_yscale("log")
    axis.set_ylim(*y_limits)
    axis.set_xlim(PATH_DISTANCE[0], PATH_DISTANCE[-1])
    axis.set_xticks(PATH_TICKS, PATH_LABELS)
    axis.tick_params(axis="x", pad=2.0)



def make_figure() -> tuple[plt.Figure, np.ndarray]:
    phase_data = make_phase_data()
    all_closing_bands = [band_values(chi) for chi in SELECTED_CLOSINGS]
    global_band_minimum = min(float(bands.min()) for bands in all_closing_bands)
    global_band_maximum = max(float(bands.max()) for bands in all_closing_bands)
    band_y_limits = (0.86 * global_band_minimum, 1.16 * global_band_maximum)
    figure, axes = plt.subplots(
        2, 3, figsize=FIGURE_SIZE, layout="constrained",
        gridspec_kw={"height_ratios": (1.03, 0.97), "hspace": 0.08},
    )
    for column, rank in enumerate((1, 2, 3)):
        draw_phase_diagram(axes[0, column], rank, phase_data)
        draw_closing_bands(axes[1, column], rank, band_y_limits)
        panel_label(axes[0, column], chr(ord("a") + column))
        panel_label(axes[1, column], chr(ord("d") + column))
        if column == 0:
            axes[0, column].set_ylabel(r"Rotation rate $\Omega\tau$")
            axes[1, column].set_ylabel(r"Eigenvalues $\kappa^2s_n/q_0$")
        else:
            axes[0, column].set_yticklabels([])
            axes[1, column].set_yticklabels([])
    return figure, axes


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure, _ = make_figure()
    figure.savefig(
        OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf",
        dpi=OUTPUT_DPI, facecolor="white",
    )
    plt.close(figure)

    response = model.reciprocal_grid_response(
        CHERN_GRID_SIZE, model.OBSERVATION_FREQUENCY,
    )
    print(f"gamma*omega/kappa = {model.GAMMA * model.OBSERVATION_FREQUENCY / model.KAPPA:g}")
    print(f"chi_12(K') = {CHI_12:.10f}")
    print(f"chi_K       = {CHI_K:.10f}")
    print(f"chi_34(K') = {CHI_34:.10f}")
    print(f"chi_Gamma   = {CHI_GAMMA:.10f}")
    for chi in (0.10, 0.30, 0.45, 0.55, 0.70):
        chern = np.rint(cumulative_chern_numbers(response, chi)).astype(int)
        print(f"chi={chi:.2f}: (C1,C2,C3)={tuple(chern)}")
