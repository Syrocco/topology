
"""Four lattice tests of topological correlation bands (Fig. 9).

Every panel uses the same overdamped response and local circular force
covariance as the main text.  Complete ribbon spectra are shown for a pinned
reinforced checkerboard, an unpinned kagome, a topologically trivial
one-site triangular lattice, and a pinned dice lattice.  Edge states are
tracked by adjacent-momentum eigenvector overlap.  Unpaired, oppositely
winding traversals on the two boundaries are solid; the remaining numerical
edge segments have colored outlines with white cores, following Fig. 6.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().with_suffix(".pdf")
I2 = np.eye(2)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
COLORS = {
    "bulk": "#D1D1D1",
    "bulk_edge": "#969696",
    "top": "#D94E12",
    "bottom": "#3661CD",
    "site_0": "#E4473D",
    "site_1": "#3478C8",
    "site_2": "#E6A229",
    "bond": "#555555",
    "pin": "#7651A8",
    "cartoon_background": "#F2F2F2",
}
MIN_EDGE_CLEARANCE = 0.18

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
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


@dataclass(frozen=True)
class Lattice:
    name: str
    a1: np.ndarray
    a2: np.ndarray
    basis: np.ndarray
    bonds: tuple[tuple[int, int, int, int] | tuple[int, int, int, int, float], ...]
    pinning: tuple[float, ...]

    @property
    def nsites(self) -> int:
        return len(self.basis)


def kagome_lattice() -> Lattice:
    root3 = np.sqrt(3.0)
    return Lattice(
        name="Unpinned kagome",
        a1=np.array([1.0, 0.0]),
        a2=np.array([0.5, root3 / 2.0]),
        basis=np.array([[0.0, 0.0], [0.5, 0.0], [0.25, root3 / 4.0]]),
        bonds=(
            (0, 1, 0, 0),
            (0, 2, 0, 0),
            (1, 2, 0, 0),
            (0, 1, -1, 0),
            (0, 2, 0, -1),
            (1, 2, 1, -1),
        ),
        pinning=(0.0, 0.0, 0.0),
    )


def checkerboard_lattice() -> Lattice:
    return Lattice(
        name="Pinned checkerboard",
        a1=np.array([1.0, 0.0]),
        a2=np.array([0.0, 1.0]),
        basis=np.array([[0.0, 0.0], [0.5, 0.5]]),
        bonds=(
            (0, 1, 0, 0),
            (0, 1, -1, 0),
            (0, 1, 0, -1),
            (0, 1, -1, -1),
        ),
        pinning=(0.85, 0.15),
    )


def reinforced_checkerboard_lattice(
    weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5),
    pinning: tuple[float, float] = (1.5, 0.5),
) -> Lattice:
    return Lattice(
        name="Pinned reinforced checkerboard",
        a1=np.array([1.0, 0.0]),
        a2=np.array([0.0, 1.0]),
        basis=np.array([[0.0, 0.0], [0.5, 0.5]]),
        bonds=(
            (0, 1, 0, 0, weights[0]),
            (0, 1, -1, 0, weights[1]),
            (0, 1, 0, -1, weights[2]),
            (0, 1, -1, -1, weights[3]),
            (0, 0, 1, 0, weights[4]),
            (0, 0, 0, 1, weights[5]),
            (1, 1, 1, 0, weights[6]),
            (1, 1, 0, 1, weights[7]),
        ),
        pinning=pinning,
    )


def lieb_lattice(pinning: tuple[float, float, float] = (0.55, 0.20, 0.85)) -> Lattice:
    return Lattice(
        name="Pinned Lieb",
        a1=np.array([1.0, 0.0]),
        a2=np.array([0.0, 1.0]),
        basis=np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]),
        bonds=(
            (0, 1, 0, 0),
            (0, 1, -1, 0),
            (0, 2, 0, 0),
            (0, 2, 0, -1),
        ),
        pinning=pinning,
    )


def triangular_lattice(pinning: float = 0.4) -> Lattice:
    root3 = np.sqrt(3.0)
    return Lattice(
        name="Unpinned triangular" if np.isclose(pinning, 0.0) else "Pinned triangular",
        a1=np.array([1.0, 0.0]),
        a2=np.array([0.5, root3 / 2.0]),
        basis=np.array([[0.0, 0.0]]),
        bonds=((0, 0, 1, 0), (0, 0, 0, 1), (0, 0, -1, 1)),
        pinning=(pinning,),
    )


def dice_lattice(
    pinning: tuple[float, float, float] = (0.40, 0.20, 0.80),
) -> Lattice:
    """Three-site dice (T3) lattice with six equal central springs per hub."""
    root3 = np.sqrt(3.0)
    return Lattice(
        name="Pinned dice",
        a1=np.array([root3, 0.0]),
        a2=np.array([root3 / 2.0, 1.5]),
        basis=np.array([[0.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
        bonds=(
            (0, 1, 0, 0),
            (0, 1, 0, -1),
            (0, 1, 1, -1),
            (0, 2, 0, 0),
            (0, 2, 0, 1),
            (0, 2, -1, 1),
        ),
        pinning=pinning,
    )


def bond_projector(
    lattice: Lattice,
    bond: tuple[int, int, int, int] | tuple[int, int, int, int, float],
) -> np.ndarray:
    i, j, dx, dy = bond[:4]
    vector = lattice.basis[j] + dx * lattice.a1 + dy * lattice.a2 - lattice.basis[i]
    unit = vector / np.linalg.norm(vector)
    return np.outer(unit, unit)


def bulk_stiffness(lattice: Lattice, u: float, v: float, kappa: float = 1.0) -> np.ndarray:
    dimension = 2 * lattice.nsites
    stiffness = np.zeros((dimension, dimension), dtype=complex)
    for site, pinning in enumerate(lattice.pinning):
        block = slice(2 * site, 2 * site + 2)
        stiffness[block, block] += pinning * I2
    for bond in lattice.bonds:
        i, j, dx, dy = bond[:4]
        weight = bond[4] if len(bond) == 5 else 1.0
        pi = slice(2 * i, 2 * i + 2)
        pj = slice(2 * j, 2 * j + 2)
        projector = bond_projector(lattice, bond)
        phase = np.exp(2.0j * np.pi * (dx * u + dy * v))
        stiffness[pi, pi] += kappa * weight * projector
        stiffness[pj, pj] += kappa * weight * projector
        stiffness[pi, pj] += -kappa * weight * phase * projector
        stiffness[pj, pi] += -kappa * weight * phase.conjugate() * projector
    return stiffness


def force_covariance(lattice: Lattice, chi: float) -> np.ndarray:
    return np.kron(np.eye(lattice.nsites), I2 + chi * SY)


def correlation_matrix(
    lattice: Lattice,
    u: float,
    v: float,
    chi: float,
    damping_frequency: float,
) -> np.ndarray:
    stiffness = bulk_stiffness(lattice, u, v)
    response = np.linalg.inv(stiffness - 1.0j * damping_frequency * np.eye(stiffness.shape[0]))
    force = force_covariance(lattice, chi)
    return response @ force @ response.conjugate().T


def gap_chern_numbers(
    lattice: Lattice,
    chi: float,
    damping_frequency: float,
    grid: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    dimension = 2 * lattice.nsites
    values = np.empty((grid, grid, dimension))
    vectors = np.empty((grid, grid, dimension, dimension), dtype=complex)
    for iu in range(grid):
        for iv in range(grid):
            spectrum, frame = np.linalg.eigh(
                correlation_matrix(lattice, iu / grid, iv / grid, chi, damping_frequency),
            )
            values[iu, iv] = spectrum
            vectors[iu, iv] = frame

    gaps = np.min(values[:, :, 1:] - values[:, :, :-1], axis=(0, 1))
    chern = np.empty(dimension - 1)
    for rank in range(1, dimension):
        ux = np.empty((grid, grid), dtype=complex)
        uy = np.empty((grid, grid), dtype=complex)
        for iu in range(grid):
            for iv in range(grid):
                frame = vectors[iu, iv, :, :rank]
                next_u = vectors[(iu + 1) % grid, iv, :, :rank]
                next_v = vectors[iu, (iv + 1) % grid, :, :rank]
                det_u = np.linalg.det(frame.conjugate().T @ next_u)
                det_v = np.linalg.det(frame.conjugate().T @ next_v)
                ux[iu, iv] = det_u / abs(det_u)
                uy[iu, iv] = det_v / abs(det_v)
        flux = np.angle(
            ux
            * np.roll(uy, -1, axis=0)
            * np.roll(ux.conjugate(), -1, axis=1)
            * uy.conjugate()
        )
        chern[rank - 1] = -flux.sum() / (2.0 * np.pi)
    return gaps, chern


def global_band_gaps(
    lattice: Lattice,
    chi: float,
    damping_frequency: float,
    grid: int = 60,
) -> np.ndarray:
    """Return gaps between the full intensity ranges of adjacent bulk bands."""
    dimension = 2 * lattice.nsites
    lower = np.full(dimension, np.inf)
    upper = np.full(dimension, -np.inf)
    for iu in range(grid):
        for iv in range(grid):
            values = np.linalg.eigvalsh(
                correlation_matrix(
                    lattice, iu / grid, iv / grid, chi, damping_frequency,
                ),
            )
            lower = np.minimum(lower, values)
            upper = np.maximum(upper, values)
    return lower[1:] - upper[:-1]


def ribbon_stiffness(
    lattice: Lattice,
    reduced_k: float,
    rows: int,
    *,
    edge_compensated: bool = True,
) -> np.ndarray:
    """Stiffness of a strip periodic along a1 and open along a2."""
    sites = lattice.nsites
    dimension = 2 * sites * rows
    stiffness = np.zeros((dimension, dimension), dtype=complex)

    def site_slice(row: int, site: int) -> slice:
        start = 2 * (row * sites + site)
        return slice(start, start + 2)

    for row in range(rows):
        for site, pinning in enumerate(lattice.pinning):
            block = site_slice(row, site)
            stiffness[block, block] += pinning * I2

    
    
    if edge_compensated:
        for row in range(rows):
            for bond in lattice.bonds:
                i, j = bond[:2]
                weight = bond[4] if len(bond) == 5 else 1.0
                projector = bond_projector(lattice, bond)
                stiffness[site_slice(row, i), site_slice(row, i)] += weight * projector
                stiffness[site_slice(row, j), site_slice(row, j)] += weight * projector

    for row in range(rows):
        for bond in lattice.bonds:
            i, j, dx, dy = bond[:4]
            other_row = row + dy
            if not 0 <= other_row < rows:
                continue
            weight = bond[4] if len(bond) == 5 else 1.0
            projector = bond_projector(lattice, bond)
            phase = np.exp(2.0j * np.pi * dx * reduced_k)
            left = site_slice(row, i)
            right = site_slice(other_row, j)
            if not edge_compensated:
                stiffness[left, left] += weight * projector
                stiffness[right, right] += weight * projector
            stiffness[left, right] += -weight * phase * projector
            stiffness[right, left] += -weight * phase.conjugate() * projector
    return stiffness


def ribbon_eigensystem(
    lattice: Lattice,
    k_values: np.ndarray,
    chi: float,
    damping_frequency: float,
    rows: int,
    edge_rows: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dimension = 2 * lattice.nsites * rows
    force = np.kron(np.eye(lattice.nsites * rows), I2 + chi * SY)
    values = np.empty((len(k_values), dimension))
    bottom_weight = np.empty_like(values)
    top_weight = np.empty_like(values)
    eigenvectors = np.empty((len(k_values), dimension, dimension), dtype=complex)
    components_per_row = 2 * lattice.nsites
    for index, reduced_k in enumerate(k_values):
        stiffness = ribbon_stiffness(lattice, reduced_k, rows)
        response = np.linalg.inv(
            stiffness - 1.0j * damping_frequency * np.eye(dimension),
        )
        spectrum = response @ force @ response.conjugate().T
        eigvalues, eigvectors = np.linalg.eigh(spectrum)
        weight = np.abs(eigvectors) ** 2
        values[index] = eigvalues
        eigenvectors[index] = eigvectors
        bottom_weight[index] = weight[: edge_rows * components_per_row].sum(axis=0)
        top_weight[index] = weight[-edge_rows * components_per_row :].sum(axis=0)
    return values, bottom_weight, top_weight, eigenvectors


def projected_bulk_bands(
    lattice: Lattice,
    k_values: np.ndarray,
    chi: float,
    damping_frequency: float,
    transverse_points: int = 151,
) -> tuple[np.ndarray, np.ndarray]:
    dimension = 2 * lattice.nsites
    minimum = np.full((len(k_values), dimension), np.inf)
    maximum = np.full((len(k_values), dimension), -np.inf)
    for index, reduced_k in enumerate(k_values):
        for transverse in np.linspace(0.0, 1.0, transverse_points, endpoint=False):
            values = np.linalg.eigvalsh(
                correlation_matrix(
                    lattice, reduced_k, transverse, chi, damping_frequency,
                ),
            )
            minimum[index] = np.minimum(minimum[index], values)
            maximum[index] = np.maximum(maximum[index], values)
    return minimum, maximum


def outside_projected_bulk(
    values: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> np.ndarray:
    outside = np.ones_like(values, dtype=bool)
    tolerance = 2.0e-5 * max(float(np.max(np.abs(values))), 1.0)
    for band in range(minimum.shape[1]):
        outside &= ~(
            (values >= minimum[:, band, None] - tolerance)
            & (values <= maximum[:, band, None] + tolerance)
        )
    return outside


def plot_ribbon_spectrum(
    axis: plt.Axes,
    lattice: Lattice,
    *,
    chi: float,
    damping_frequency: float,
    rows: int,
    chern: np.ndarray,
) -> None:
    """Draw all bulk bands and overlap-tracked numerical edge branches."""
    k_values = np.linspace(-0.5, 0.5, 161, endpoint=False)
    minimum, maximum = projected_bulk_bands(
        lattice, k_values, chi, damping_frequency,
    )
    values, bottom, top, eigenvectors = ribbon_eigensystem(
        lattice, k_values, chi, damping_frequency, rows,
    )
    for band in range(minimum.shape[1]):
        axis.fill_between(
            k_values,
            minimum[:, band],
            maximum[:, band],
            color=COLORS["bulk"],
            linewidth=0.0,
            zorder=1,
        )
        axis.plot(k_values, minimum[:, band], color=COLORS["bulk_edge"], lw=0.35)
        axis.plot(k_values, maximum[:, band], color=COLORS["bulk_edge"], lw=0.35)

    outside = outside_projected_bulk(values, minimum, maximum)
    localized = bottom + top > 0.18

    def tracked_segments(
        side_weight: np.ndarray,
        other_weight: np.ndarray,
        gap: int,
    ) -> list[dict]:
        """Track isolated edge states using adjacent-k eigenvector overlap.

        Three repeated Brillouin zones are traversed so that a branch crossing
        the plotting seam is tracked before the central zone is extracted.
        Solid/hollow classification is then made from the two numerical bulk
        boundaries reached by the completed segment, independently of Chern.
        """
        in_gap = (
            (values > maximum[:, gap, None])
            & (values < minimum[:, gap + 1, None])
        )
        candidate_mask = (
            outside & localized & (side_weight >= other_weight) & in_gap
        )
        number_k = len(k_values)
        segments: list[dict] = []
        active: list[int] = []
        for step in range(3 * number_k):
            k_index = step % number_k
            candidates = np.flatnonzero(candidate_mask[k_index])
            matched_segments: set[int] = set()
            matched_candidates: set[int] = set()
            if active and len(candidates):
                previous_states = np.array([
                    segments[index]["states"][-1] for index in active
                ], dtype=int)
                previous_k = (step - 1) % number_k
                overlap = np.abs(
                    eigenvectors[previous_k][:, previous_states].conjugate().T
                    @ eigenvectors[k_index][:, candidates]
                ) ** 2
                previous_values = values[previous_k, previous_states]
                current_values = values[k_index, candidates]
                logarithmic_jump = np.abs(np.log(
                    current_values[None, :] / previous_values[:, None]
                ))
                rows_assignment, columns_assignment = linear_sum_assignment(
                    -overlap + 0.04 * logarithmic_jump,
                )
                for row_assignment, column_assignment in zip(
                    rows_assignment, columns_assignment,
                ):
                    if (
                        overlap[row_assignment, column_assignment] < 0.08
                        or logarithmic_jump[row_assignment, column_assignment] > 0.12
                    ):
                        continue
                    segment_index = active[int(row_assignment)]
                    state = int(candidates[int(column_assignment)])
                    segments[segment_index]["steps"].append(step)
                    segments[segment_index]["states"].append(state)
                    matched_segments.add(segment_index)
                    matched_candidates.add(state)

            next_active = list(matched_segments)
            for state in candidates:
                state = int(state)
                if state in matched_candidates:
                    continue
                segments.append({"steps": [step], "states": [state]})
                next_active.append(len(segments) - 1)
            active = next_active

        visible_segments = []
        for segment in segments:
            steps = np.asarray(segment["steps"], dtype=int)
            states = np.asarray(segment["states"], dtype=int)
            if len(steps) < 3:
                continue
            unwrapped_k = steps / number_k - 1.5
            midpoint = 0.5 * (unwrapped_k[0] + unwrapped_k[-1])
            if not -0.5 <= midpoint < 0.5:
                continue
            start_index = steps[0] % number_k
            end_index = steps[-1] % number_k
            start_state = states[0]
            end_state = states[-1]

            def relative_gap_position(index: int, state: int) -> float:
                lower = maximum[index, gap]
                upper = minimum[index, gap + 1]
                return float((values[index, state] - lower) / (upper - lower))

            start_position = relative_gap_position(start_index, start_state)
            end_position = relative_gap_position(end_index, end_state)
            reaches_bulk_at_both_ends = (
                (start_position < 0.40 or start_position > 0.60)
                and (end_position < 0.40 or end_position > 0.60)
            )
            if not reaches_bulk_at_both_ends:
                continue
            if start_position < 0.5 and end_position > 0.5:
                orientation = 1
            elif start_position > 0.5 and end_position < 0.5:
                orientation = -1
            else:
                orientation = 0
            segment_values = values[steps % number_k, states]
            segment_lower = maximum[steps % number_k, gap]
            segment_upper = minimum[steps % number_k, gap + 1]
            relative_positions = (
                (segment_values - segment_lower)
                / (segment_upper - segment_lower)
            )
            maximum_clearance = float(np.max(np.minimum(
                relative_positions, 1.0 - relative_positions,
            )))
            if maximum_clearance < MIN_EDGE_CLEARANCE:
                continue
            plot_k = []
            plot_values = []
            for shift in (-1.0, 0.0, 1.0):
                shifted = unwrapped_k + shift
                visible = (shifted >= -0.5) & (shifted <= 0.5)
                if np.count_nonzero(visible) < 4:
                    continue
                plot_k.extend(shifted[visible])
                plot_values.extend(segment_values[visible])
                plot_k.append(np.nan)
                plot_values.append(np.nan)
            visible_segments.append({
                "k": np.asarray(plot_k),
                "values": np.asarray(plot_values),
                "orientation": orientation,
                "start": start_position,
                "end": end_position,
                "length": len(steps),
            })
        return visible_segments

    integer_chern = np.rint(chern).astype(int)
    numerical_winding = np.zeros((2, len(integer_chern)), dtype=int)
    segments_by_side: list[list[list[dict]]] = [
        [[] for _ in integer_chern],
        [[] for _ in integer_chern],
    ]
    for side, (side_weight, other_weight, color) in enumerate((
        (bottom, top, COLORS["bottom"]),
        (top, bottom, COLORS["top"]),
    )):
        for gap in range(len(integer_chern)):
            segments = tracked_segments(side_weight, other_weight, gap)
            segments_by_side[side][gap] = segments
            winding = int(sum(segment["orientation"] for segment in segments))
            numerical_winding[side, gap] = winding

    for gap in range(len(integer_chern)):
        bottom_winding, top_winding = numerical_winding[:, gap]
        protected_count = (
            min(abs(bottom_winding), abs(top_winding))
            if bottom_winding * top_winding < 0 else 0
        )
        for side, color in enumerate((COLORS["bottom"], COLORS["top"])):
            segments = segments_by_side[side][gap]
            protected_orientation = int(np.sign(numerical_winding[side, gap]))
            protected_remaining = protected_count
            ordered = sorted(
                segments,
                key=lambda item: (
                    item["orientation"] == protected_orientation,
                    item["length"],
                ),
                reverse=True,
            )
            for segment in ordered:
                protected = (
                    protected_remaining > 0
                    and segment["orientation"] == protected_orientation
                )
                if protected:
                    protected_remaining -= 1
                    axis.plot(
                        segment["k"], segment["values"], color=color, lw=2.15,
                        solid_capstyle="round", zorder=4,
                    )
                else:
                    axis.plot(
                        segment["k"], segment["values"], color=color, lw=2.15,
                        solid_capstyle="round", zorder=4,
                    )
                    axis.plot(
                        segment["k"], segment["values"], color="white", lw=1.05,
                        solid_capstyle="round", zorder=5,
                    )

    print(
        f"{lattice.name}: numerical edge winding "
        f"bottom={numerical_winding[0]} top={numerical_winding[1]}",
    )

    positive_minimum = float(np.min(minimum[minimum > 0.0]))
    axis.set_yscale("log")
    lower_limit = 0.88 * positive_minimum
    upper_limit = 1.12 * float(np.max(maximum))
    if lattice.name == "Unpinned triangular":
        lower_limit = min(lower_limit, 0.0095)
    if lattice.name == "Unpinned kagome":
        upper_limit = max(upper_limit, 1.05)
    axis.set_ylim(lower_limit, upper_limit)
    axis.set_xlim(k_values[0], k_values[-1])
    axis.set_xticks([-0.5, 0.0, 0.5], [r"$-\pi$", r"$0$", r"$\pi$"])
    axis.set_xlabel(r"$k_\parallel$")
    axis.set_ylabel(r"$\kappa^2s/q_0$", labelpad=-2)
    vector = ",".join(f"{value:d}" for value in integer_chern)
    axis.set_title(rf"$\boldsymbol{{\mathcal C}}=({vector})$", pad=3.0)
    axis.grid(axis="x", color="#D7D4CE", lw=0.4)


def plot_lattice(axis: plt.Axes, lattice: Lattice) -> None:
    """Draw a finite ribbon and explicitly wrap every a1-crossing bond."""
    columns = 5
    rows = {
        "Unpinned triangular": 7,
        "Pinned dice": 5,
        "Pinned reinforced checkerboard": 6,
        "Unpinned kagome": 6,
    }[lattice.name]
    period = columns * lattice.a1[0]
    right_ghosts: dict[tuple[int, float, float], tuple[int, float, float]] = {}
    wrapped_bonds: list[
        tuple[int, int, float, float, float, float, float]
    ] = []

    def wrapped_x(value: float) -> float:
        wrapped = value % period
        return 0.0 if np.isclose(wrapped, period) else wrapped

    def remember_right_ghost(site: int, x: float, y: float) -> None:
        key = (site, round(x, 8), round(y, 8))
        right_ghosts[key] = (site, x, y)

    def ghost_key(site: int, x: float, y: float) -> tuple[int, float, float]:
        return site, round(x + period, 8), round(y, 8)

    def bond_style(weight: float) -> dict[str, object]:
        return {
            "color": COLORS["bond"],
            "lw": 0.55 + 0.72 * weight,
            "solid_capstyle": "round",
            "zorder": 1,
        }

    def draw_periodic_bond(
        start: np.ndarray,
        end: np.ndarray,
        weight: float,
        start_site: int,
        end_site: int,
    ) -> None:
        start_x = wrapped_x(float(start[0]))
        end_x = wrapped_x(float(end[0]))
        delta_x = end_x - start_x
        style = bond_style(weight)
        if delta_x > 0.5 * period:
            end_image = end_x - period
            fraction = (0.0 - start_x) / (end_image - start_x)
            crossing_y = start[1] + fraction * (end[1] - start[1])
            axis.plot([start_x, 0.0], [start[1], crossing_y], **style)
            start_image = start_x + period
            axis.plot(
                [start_image, end_x], [start[1], end[1]],
                clip_on=True, **style,
            )
            remember_right_ghost(
                start_site, start_image, float(start[1]),
            )
        elif delta_x < -0.5 * period:
            end_image = end_x + period
            fraction = (period - start_x) / (end_image - start_x)
            crossing_y = start[1] + fraction * (end[1] - start[1])
            axis.plot(
                [start_x, end_image], [start[1], end[1]],
                clip_on=True, **style,
            )
            axis.plot([0.0, end_x], [crossing_y, end[1]], **style)
            remember_right_ghost(
                end_site, end_image, float(end[1]),
            )
        else:
            axis.plot([start_x, end_x], [start[1], end[1]], **style)
            wrapped_bonds.append(
                (
                    start_site, end_site, start_x, float(start[1]),
                    end_x, float(end[1]), weight,
                ),
            )

    for row in range(rows):
        for column in range(columns):
            origin = column * lattice.a1 + row * lattice.a2
            for bond in lattice.bonds:
                i, j, dx, dy = bond[:4]
                other_row = row + dy
                if not 0 <= other_row < rows:
                    continue
                weight = bond[4] if len(bond) == 5 else 1.0
                start = origin + lattice.basis[i]
                end = (
                    (column + dx) * lattice.a1
                    + other_row * lattice.a2
                    + lattice.basis[j]
                )
                draw_periodic_bond(start, end, (weight + 0.2)**2, i, j)

    
    
    
    
    
    if lattice.name == "Pinned dice":
        for site in range(lattice.nsites):
            for row in range(rows):
                for column in range(columns):
                    position = (
                        column * lattice.a1
                        + row * lattice.a2
                        + lattice.basis[site]
                    )
                    if np.isclose(wrapped_x(float(position[0])), 0.0):
                        remember_right_ghost(
                            site, period, float(position[1]),
                        )

    
    
    right_ghost_keys = set(right_ghosts)
    copied_bonds: set[
        tuple[tuple[int, float, float], tuple[int, float, float]]
    ] = set()
    for start_site, end_site, start_x, start_y, end_x, end_y, weight in wrapped_bonds:
        start_key = ghost_key(start_site, start_x, start_y)
        end_key = ghost_key(end_site, end_x, end_y)
        if start_key not in right_ghost_keys or end_key not in right_ghost_keys:
            continue
        bond_key = tuple(sorted((start_key, end_key)))
        if bond_key in copied_bonds:
            continue
        copied_bonds.add(bond_key)
        axis.plot(
            [start_x + period, end_x + period], [start_y, end_y],
            clip_on=True, **bond_style(weight),
        )

    all_points = []
    for site in range(lattice.nsites):
        points = []
        for row in range(rows):
            for column in range(columns):
                position = column * lattice.a1 + row * lattice.a2 + lattice.basis[site]
                points.append([wrapped_x(float(position[0])), position[1]])
        points = np.asarray(points)
        all_points.extend(points)
        axis.scatter(
            points[:, 0], points[:, 1], s=25,
            color=COLORS[f"site_{site}"], edgecolor="white",
            linewidth=0.35, zorder=3,
        )

    for site, x, y in right_ghosts.values():
        axis.scatter(
            [x], [y], s=25, color=COLORS[f"site_{site}"],
            edgecolor="white", linewidth=0.35, clip_on=True, zorder=3,
        )

    all_points = np.asarray(all_points)
    x_limits = (0.0, period)
    raw_y_limits = (
        float(np.min(all_points[:, 1])),
        float(np.max(all_points[:, 1])),
    )
    y_limits = raw_y_limits
    axis.add_patch(Rectangle(
        (x_limits[0], y_limits[0]), x_limits[1] - x_limits[0],
        y_limits[1] - y_limits[0], facecolor=COLORS["cartoon_background"],
        edgecolor="black", lw=0.7, zorder=0,
    ))
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    
    
    axis.set_aspect("auto")
    axis.set_anchor("N")
    axis.set_xticks([])
    axis.set_yticks([])

    boundary_height = 0.14 * (y_limits[1] - y_limits[0])
    axis.add_patch(Rectangle(
        (x_limits[0], y_limits[1]), x_limits[1] - x_limits[0], boundary_height,
        facecolor=COLORS["top"], edgecolor="black", lw=0.7,
        clip_on=False, zorder=8,
    ))
    axis.add_patch(Rectangle(
        (x_limits[0], y_limits[0] - boundary_height),
        x_limits[1] - x_limits[0], boundary_height,
        facecolor=COLORS["bottom"], edgecolor="black", lw=0.7,
        clip_on=False, zorder=8,
    ))
    axis.text(
        np.mean(x_limits), y_limits[1] + 0.5 * boundary_height,
        "Top boundary", color="white", ha="center", va="center",
        fontsize=8.4, clip_on=False, zorder=9,
    )
    axis.text(
        np.mean(x_limits), y_limits[0] - 0.5 * boundary_height,
        "Bottom boundary", color="white", ha="center", va="center",
        fontsize=8.4, clip_on=False, zorder=9,
    )
    axis.axis("off")


def make_figure() -> None:
    cases = (
        (triangular_lattice(0.0), 0.60, 3.00, 26),
        (dice_lattice((0.0, 4.0, 1.25)), 0.80, 0.75, 24),
        (reinforced_checkerboard_lattice(), 0.40, 0.25, 28),
        (kagome_lattice(), 0.40, 1.50, 24),
    )
    audited = []
    for lattice, chi, damping_frequency, rows in cases:
        gaps, chern = gap_chern_numbers(
            lattice, chi, damping_frequency, grid=49,
        )
        if np.any(gaps < 3.0e-3):
            raise RuntimeError(f"{lattice.name} contains an unresolved gap: {gaps}")
        if lattice.name in {"Unpinned triangular", "Pinned dice"}:
            range_gaps = global_band_gaps(
                lattice, chi, damping_frequency,
            )
            if np.any(range_gaps <= 0.0):
                raise RuntimeError(
                    f"{lattice.name} contains overlapping bulk-band ranges: "
                    f"{range_gaps}"
                )
            print(
                f"{lattice.name}: global band-range gaps="
                f"{np.array2string(range_gaps, precision=5)}",
            )
        elif lattice.name == "Pinned reinforced checkerboard":
            range_gaps = global_band_gaps(
                lattice, chi, damping_frequency,
            )
            if range_gaps[1] <= 0.0:
                raise RuntimeError(
                    f"{lattice.name} has an overlapping middle bulk gap: "
                    f"{range_gaps[1]}"
                )
            print(
                f"{lattice.name}: global middle band-range gap="
                f"{range_gaps[1]:.5f}",
            )
        audited.append((lattice, chi, damping_frequency, rows, gaps, chern))
        print(
            f"{lattice.name}: gaps={np.array2string(gaps, precision=5)} "
            f"C={np.rint(chern).astype(int)}",
        )

    display_names = {
        "Pinned reinforced checkerboard": "Reinforced checkerboard",
        "Unpinned kagome": "Kagome",
        "Unpinned triangular": "Triangular",
        "Pinned dice": "Dice",
    }
    figure = plt.figure(figsize=(7.5/1.3, 4.65/1.3))
    outer = figure.add_gridspec(
        1, 4, left=0.065, right=0.995, bottom=0.09, top=0.84,
        wspace=0.34,
    )
    spectrum_axes = []
    lattice_axes = []
    for index, (lattice, chi, damping_frequency, rows, _, chern) in enumerate(audited):
        cell = outer[0, index].subgridspec(
            2, 1, height_ratios=(1.20, 1.45), hspace=0.32,
        )
        lattice_axis = figure.add_subplot(cell[0, 0])
        spectrum_axis = figure.add_subplot(cell[1, 0])
        plot_lattice(lattice_axis, lattice)
        plot_ribbon_spectrum(
            spectrum_axis, lattice, chi=chi,
            damping_frequency=damping_frequency, rows=rows, chern=chern,
        )
        panel_box = outer[0, index].get_position(figure)
        letter_offset = 0.060 if index == 2 else 0.012
        figure.text(
            panel_box.x0 - letter_offset, 0.935,
            rf"\textbf{{{chr(ord('a') + index)})}}",
            ha="left", va="top", fontsize=12.0,
        )
        figure.text(
            0.5 * (panel_box.x0 + panel_box.x1), 0.935,
            rf"{display_names[lattice.name]}",
            ha="center", va="top", fontsize=9.6,
        )
        spectrum_axes.append(spectrum_axis)
        lattice_axes.append(lattice_axis)
    for axis in spectrum_axes[1:]:
        axis.set_ylabel("")
    figure.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    print(f"saved {OUTPUT}")


def scan() -> None:
    for lattice in (
        kagome_lattice(),
        checkerboard_lattice(),
        reinforced_checkerboard_lattice(),
        lieb_lattice(),
        triangular_lattice(),
    ):
        print(lattice.name)
        for damping_frequency in (0.15, 0.35, 0.7, 1.2, 2.0):
            for chi in (0.2, 0.4, 0.6, 0.8):
                gaps, chern = gap_chern_numbers(
                    lattice, chi, damping_frequency, grid=21,
                )
                visible = [
                    f"{index + 1}:{gap:.3g}/{round(number):+d}"
                    for index, (gap, number) in enumerate(zip(gaps, chern))
                    if gap > 1.0e-4
                ]
                print(f"  c={damping_frequency:.2f} chi={chi:.2f}  {' '.join(visible)}")


def optimize_checkerboard(samples: int = 240) -> None:
    """Deterministic design audit used to select a clearly gapped example."""
    from scipy.optimize import differential_evolution

    rng = np.random.default_rng(1729)
    candidates = []
    for _ in range(samples):
        weights = tuple(rng.uniform(0.20, 1.45, 8))
        pinning = tuple(rng.uniform(0.08, 1.25, 2))
        damping_frequency = float(rng.uniform(0.12, 1.20))
        chi = float(rng.uniform(0.35, 0.85))
        lattice = reinforced_checkerboard_lattice(weights, pinning)
        gaps, chern = gap_chern_numbers(
            lattice, chi, damping_frequency, grid=15,
        )
        if abs(round(chern[1])) == 1 and gaps[1] > 0.006:
            candidates.append(
                (float(gaps[1]), weights, pinning, damping_frequency, chi),
            )

    for coarse_gap, weights, pinning, damping_frequency, chi in sorted(
        candidates, reverse=True,
    )[:16]:
        lattice = reinforced_checkerboard_lattice(weights, pinning)

        def objective(point: np.ndarray) -> float:
            spectrum = np.linalg.eigvalsh(
                correlation_matrix(
                    lattice, point[0] % 1.0, point[1] % 1.0,
                    chi, damping_frequency,
                ),
            )
            return float(spectrum[2] - spectrum[1])

        result = differential_evolution(
            objective, ((0.0, 1.0), (0.0, 1.0)),
            seed=11, popsize=18, tol=1.0e-9, polish=True,
        )
        print(
            f"gap={result.fun:.8f} coarse={coarse_gap:.8f} "
            f"c={damping_frequency:.6f} chi={chi:.6f} "
            f"pin={pinning} weights={weights}",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--optimize", action="store_true")
    args = parser.parse_args()
    if args.scan:
        scan()
        return
    if args.optimize:
        optimize_checkerboard()
        return
    make_figure()


if __name__ == "__main__":
    main()
