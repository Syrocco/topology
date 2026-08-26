
"""Closed activity domains as topological fluctuation resonators.

Builds Fig. 6 and a machine-readable audit record. The mechanical matrix is
uniform and periodic; only the local active-force polarization is patterned.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sps
import scipy.sparse.linalg as spsla
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import generate_figures as g

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
COL = g.COL


def spatial_Q(chi_map: np.ndarray) -> np.ndarray:
    nx, ny = chi_map.shape
    Q = np.zeros((4*nx*ny, 4*nx*ny), complex)
    for x in range(nx):
        for y in range(ny):
            i = 4*(x*ny+y)
            q = g.I2 + chi_map[x, y]*g.SY
            Q[i:i+2, i:i+2] = q
            Q[i+2:i+4, i+2:i+4] = q
    return Q


def sparse_Ktorus(n: int) -> sps.csr_matrix:
    """Periodic mechanical matrix assembled with vectorized bond indices."""
    ncells = n*n
    dim = 4*ncells
    diagonal = np.tile([g.LA, g.LA, g.LB, g.LB], ncells)
    row_chunks = [np.arange(dim, dtype=np.int64)]
    col_chunks = [np.arange(dim, dtype=np.int64)]
    data_chunks = [diagonal]

    bonds = ((0, 0, g.Pj[0]), (1, 0, g.Pj[1]), (0, 1, g.Pj[2]))
    cells = np.arange(ncells, dtype=np.int64)
    x = cells // n
    y = cells % n
    ia = 4 * cells
    for dx, dy, block in bonds:
        neighbor = ((x + dx) % n) * n + (y + dy) % n
        jb = 4 * neighbor + 2
        component_a, component_b = np.nonzero(block)
        values = -g.KAPPA * block[component_a, component_b]

        rows_ab = (ia[:, None] + component_a[None, :]).ravel()
        cols_ab = (jb[:, None] + component_b[None, :]).ravel()
        bond_values = np.broadcast_to(values, (ncells, values.size)).ravel()
        row_chunks.extend((rows_ab, cols_ab))
        col_chunks.extend((cols_ab, rows_ab))
        data_chunks.extend((bond_values, bond_values))

    rows = np.concatenate(row_chunks)
    cols = np.concatenate(col_chunks)
    data = np.concatenate(data_chunks)
    K = sps.coo_matrix(
        (data, (rows, cols)), shape=(dim, dim), dtype=float,
    ).tocsr()
    K.sum_duplicates()
    K.sort_indices()
    return K


def sparse_spatial_Q(chi_map: np.ndarray) -> sps.csc_matrix:
    """Block-diagonal local force covariance in sparse form."""
    chi = np.asarray(chi_map, float).ravel()
    base = 4*np.arange(chi.size)
    dim = 4*chi.size
    rows = np.concatenate((np.arange(dim), base, base+1, base+2, base+3))
    cols = np.concatenate((np.arange(dim), base+1, base, base+3, base+2))
    data = np.concatenate((np.ones(dim), -1j*chi, 1j*chi, -1j*chi, 1j*chi))
    return sps.coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsc()


def correlation_metric(K: sps.csr_matrix) -> sps.csc_matrix:
    """Return A A^dagger = K^2 + (gamma*omega)^2 I for A=K-i gamma*omega I."""
    B = (K @ K).tocsc()
    B.setdiag(B.diagonal() + g.A_DAMP**2)
    B.sum_duplicates()
    B.sort_indices()
    return B


def correlation_window(
    K: sps.csr_matrix,
    B: sps.csc_matrix,
    chi_map: np.ndarray,
    lower: float,
    upper: float,
    *,
    initial_k: int = 24,
    eigenvectors: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Correlation eigenpairs in a window via a sparse generalized problem.

    If A=K-i*gamma*omega I, then S=A^-1 Q A^-dagger.  Writing v=A^dagger x
    turns S v=lambda v into Q x=lambda (A A^dagger) x.  Shift-invert ARPACK
    therefore finds only the modes around the requested gap, with no dense
    inverse, dense matrix product, or full-spectrum diagonalization.
    """
    if not lower < upper:
        raise ValueError("lower must be smaller than upper")
    dim = K.shape[0]
    Q = sparse_spatial_Q(chi_map)
    sigma = 0.5*(lower+upper)
    k = min(max(2, initial_k), dim-2)
    v0 = np.ones(dim)

    while True:
        values, vectors = spsla.eigsh(
            Q, k=k, M=B, sigma=sigma, which="LM", v0=v0,
            tol=1e-11, maxiter=max(1000, 10*dim),
        )
        order = np.argsort(values)
        values = np.asarray(values[order].real)
        vectors = vectors[:, order]
        if values[0] <= lower and values[-1] >= upper:
            break
        if k >= dim-2:
            raise RuntimeError(f"could not bracket eigenvalue window ({lower}, {upper})")
        k = min(dim-2, 2*k)

    selected = (values > lower) & (values < upper)
    values = values[selected]
    if not eigenvectors:
        return values, None

    
    
    x = vectors[:, selected]
    physical = K @ x + 1j*g.A_DAMP*x
    physical /= np.linalg.norm(physical, axis=0, keepdims=True)
    return values, physical


def real_space_coordinates(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian cell-center coordinates in the honeycomb Bravais basis."""
    center = 0.5 * (n - 1)
    u, v = np.meshgrid(
        np.arange(n, dtype=float) - center,
        np.arange(n, dtype=float) - center,
        indexing="ij",
    )
    
    
    x = 0.5 * np.sqrt(3.0) * (u + v)
    y = 0.5 * (u - v)
    return x, y


def real_space_radius(n: int) -> np.ndarray:
    """Minimum-image Cartesian radius on the oblique periodic torus."""
    center = 0.5 * (n - 1)
    u, v = np.meshgrid(
        np.arange(n, dtype=float) - center,
        np.arange(n, dtype=float) - center,
        indexing="ij",
    )
    radius_squared = np.full((n, n), np.inf)
    for shift_u in (-n, 0, n):
        for shift_v in (-n, 0, n):
            shifted_u = u + shift_u
            shifted_v = v + shift_v
            x = 0.5 * np.sqrt(3.0) * (shifted_u + shifted_v)
            y = 0.5 * (shifted_u - shifted_v)
            radius_squared = np.minimum(radius_squared, x*x + y*y)
    return np.sqrt(radius_squared)


def disk_map(
    n: int,
    radius: float,
    inside: float = 0.70,
    outside: float = 0.30,
    *,
    geometry: str = "index",
) -> np.ndarray:
    if geometry == "index":
        c = (n - 1) / 2
        X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        distance = np.hypot(X - c, Y - c)
    elif geometry == "real":
        distance = real_space_radius(n)
    else:
        raise ValueError("geometry must be 'index' or 'real'")
    out = np.full((n, n), outside, float)
    out[distance < radius] = inside
    return out


def common_gap() -> tuple[float, float]:
    
    w0 = np.linalg.eigvalsh(g.Sbulk(1/3, 2/3, 0.30))
    w1 = np.linalg.eigvalsh(g.Sbulk(1/3, 2/3, 0.70))
    return float(w0[1]), float(w1[2])


def finite_uniform_spectrum(n: int, chi: float) -> np.ndarray:
    return np.sort(bulk_spectrum_grid(n, chi).reshape(-1))


def bulk_spectrum_grid(
    n: int, chi: float, *, chunk_size: int = 64,
) -> np.ndarray:
    """Batched homogeneous spectrum on an ``n`` by ``n`` Bloch grid.

    The previous scalar Python loop repeatedly constructed and inverted one
    4x4 matrix.  Batched linear algebra is substantially faster, while row
    chunking caps temporary memory for large grids such as ``n=200``.
    """
    if n < 1 or chunk_size < 1:
        raise ValueError("n and chunk_size must be positive")
    phase = np.exp(2.0j * np.pi * np.arange(n, dtype=float) / n)
    identity_4 = np.eye(4, dtype=complex)
    force = g.Qbulk(chi)
    spectra = np.empty((n, n, 4), dtype=float)

    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        coupling = (
            g.Pj[0][None, None, :, :]
            + phase[start:stop, None, None, None] * g.Pj[1][None, None, :, :]
            + phase[None, :, None, None] * g.Pj[2][None, None, :, :]
        )
        stiffness = np.zeros((stop - start, n, 4, 4), dtype=complex)
        stiffness[..., :2, :2] = g.LA * g.I2
        stiffness[..., 2:, 2:] = g.LB * g.I2
        stiffness[..., :2, 2:] = -g.KAPPA * coupling
        stiffness[..., 2:, :2] = (
            -g.KAPPA * np.swapaxes(coupling.conj(), -1, -2)
        )
        response = np.linalg.inv(stiffness - 1.0j * g.A_DAMP * identity_4)
        covariance = (
            response @ force @ np.swapaxes(response.conj(), -1, -2)
        )
        spectra[start:stop] = np.linalg.eigvalsh(covariance)
    return spectra


def island_modes(
    n: int,
    radius: float,
    sign: float,
    lower: float,
    upper: float,
    *,
    K: sps.csr_matrix | None = None,
    B: sps.csc_matrix | None = None,
    initial_k: int = 24,
):
    chi = sign*disk_map(n, radius)
    K = sparse_Ktorus(n) if K is None else K
    B = correlation_metric(K) if B is None else B
    values, vectors = correlation_window(
        K, B, chi, lower, upper, initial_k=initial_k, eigenvectors=True,
    )
    return chi, values, vectors


def cell_projector(V: np.ndarray, ids: np.ndarray, n: int):
    modes = V[:, ids].reshape(n, n, 4, -1)
    sigma = np.block([[g.SY, np.zeros((2, 2))], [np.zeros((2, 2)), g.SY]])
    weight = np.sum(np.abs(modes)**2, axis=(2, 3)).real
    spin = np.einsum("xyim,ij,xyjm->xy", modes.conj(), sigma, modes).real
    helicity = spin/(weight + 1e-15)
    return weight, helicity


def perimeter_links(chi: np.ndarray) -> int:
    return int(np.count_nonzero(chi != np.roll(chi, 1, axis=0))
               + np.count_nonzero(chi != np.roll(chi, 1, axis=1)))


def _radius_chunk(args):
    """Solve one process-local chunk so K and K^2 are built only once per worker."""
    n, radii, lower, upper, inside, outside, geometry = args
    K = sparse_Ktorus(n)
    B = correlation_metric(K)
    out = []
    for radius in radii:
        chi = disk_map(
            n, radius, inside=inside, outside=outside, geometry=geometry,
        )
        values, _ = correlation_window(
            K, B, chi, lower, upper, initial_k=24, eigenvectors=False,
        )
        out.append((radius, perimeter_links(chi), values.tolist()))
    return out


def circumference_sweep(
    n: int,
    radii: np.ndarray,
    lower: float,
    upper: float,
    jobs: int,
    *,
    inside: float = 0.70,
    outside: float = 0.30,
    geometry: str = "index",
    progress_callback=None,
):
    workers = min(max(1, jobs), len(radii))
    chunks = [radii[i::workers].tolist() for i in range(workers)]
    args = [
        (n, chunk, lower, upper, inside, outside, geometry)
        for chunk in chunks if chunk
    ]
    total = len(radii)
    completed_summary: list[tuple[float, int]] = []

    def report(group) -> None:
        completed_summary.extend(
            (float(radius), len(values))
            for radius, _, values in group
        )
        if progress_callback is not None:
            progress_callback(
                len(completed_summary), total,
                tuple(sorted(completed_summary)),
            )

    if progress_callback is not None:
        progress_callback(0, total, ())

    if workers == 1:
        grouped = [_radius_chunk(args[0])]
        report(grouped[0])
    else:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_radius_chunk, argument) for argument in args]
                grouped = []
                for future in as_completed(futures):
                    group = future.result()
                    grouped.append(group)
                    report(group)
        except PermissionError:
            
            
            completed_summary.clear()
            if progress_callback is not None:
                progress_callback(0, total, ())
            grouped = [_radius_chunk(
                (n, radii.tolist(), lower, upper, inside, outside, geometry),
            )]
            report(grouped[0])
    by_radius = {radius: (length, values) for group in grouped
                 for radius, length, values in group}
    if geometry == "real":
        lengths = 2.0 * np.pi * np.asarray(radii, float)
    else:
        lengths = np.asarray([by_radius[float(r)][0] for r in radii], float)
    ladders = [by_radius[float(r)][1] for r in radii]
    counts = np.asarray([len(values) for values in ladders], float)
    return lengths, counts, ladders


def main(jobs: int | None = None) -> None:
    if jobs is None:
        jobs = min(4, os.cpu_count() or 1)
    if jobs < 1:
        raise ValueError("jobs must be at least one")
    lo, hi = common_gap()
    gap_width = hi-lo

    
    
    n = 42
    radius = 11.0
    K = sparse_Ktorus(n)
    B = correlation_metric(K)
    plot_lo, plot_hi = lo-0.035, hi+0.035
    chi, w, V = island_modes(
        n, radius, +1.0, plot_lo, plot_hi, K=K, B=B, initial_k=128,
    )
    ids = np.where((w > lo) & (w < hi))[0]
    weight, helicity = cell_projector(V, ids, n)

    
    chi_m, w_m, V_m = island_modes(
        n, radius, -1.0, lo, hi, K=K, B=B, initial_k=24,
    )
    ids_m = np.arange(len(w_m))
    weight_m, helicity_m = cell_projector(V_m, ids_m, n)
    H_plus = float(np.sum(weight*helicity)/np.sum(weight))
    H_minus = float(np.sum(weight_m*helicity_m)/np.sum(weight_m))

    
    inside = chi > 0.5
    boundary = (inside ^ ndi.binary_erosion(inside)) | (ndi.binary_dilation(inside) ^ inside)
    collar = ndi.binary_dilation(boundary, iterations=2)
    localization_fraction = float(weight[collar].sum()/weight.sum())

    
    uniform_trivial = finite_uniform_spectrum(n, 0.30)
    uniform_topological = finite_uniform_spectrum(n, 0.70)
    n_uniform_trivial = int(np.sum((uniform_trivial > lo) & (uniform_trivial < hi)))
    n_uniform_topological = int(np.sum((uniform_topological > lo) & (uniform_topological < hi)))

    
    
    ns = 30
    radii = np.arange(2.5, 13.0, 1.0)
    lengths, counts, ladders = circumference_sweep(ns, radii, lo, hi, jobs)
    slope, intercept = np.polyfit(lengths, counts, 1)

    
    fig = plt.figure(figsize=(7.15, 5.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 0.95], wspace=0.38, hspace=0.42)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])
    axd = fig.add_subplot(gs[1, :2])
    axe = fig.add_subplot(gs[1, 2])

    cmap_activity = LinearSegmentedColormap.from_list("activity", ["#DCEAF3", COL["red"]])
    im = axa.imshow(chi.T, origin="lower", cmap=cmap_activity, vmin=0.30, vmax=0.70,
                    interpolation="nearest", aspect="equal")
    axa.contour((chi > 0.5).T, levels=[0.5], colors="white", linewidths=1.1)
    axa.set(xlabel=r"cell coordinate $n_1$", ylabel=r"cell coordinate $n_2$",
            title="activity-written island")
    spatial_ticks = [0, (n-1)//2, n-1]
    axa.set_xticks(spatial_ticks); axa.set_yticks(spatial_ticks)
    g.panel(axa, "a", x=-0.18, y=1.08)

    vals = [uniform_trivial[(uniform_trivial > plot_lo) & (uniform_trivial < plot_hi)],
            w,
            uniform_topological[(uniform_topological > plot_lo) & (uniform_topological < plot_hi)]]
    rng = np.random.default_rng(2)
    for x0, arr, color in zip([0, 1, 2], vals, [COL["gray"], COL["red"], COL["blue"]]):
        jit = rng.uniform(-0.10, 0.10, size=len(arr))
        axb.scatter(x0+jit, arr, s=8, c=color, alpha=0.72, linewidths=0)
    axb.axhspan(lo, hi, color="#F4E6C5", alpha=0.9, zorder=-2)
    axb.hlines([lo, hi], -0.35, 2.35, colors=COL["dark"], linestyles="--", linewidth=0.7)
    axb.scatter(np.ones(len(ids)), w[ids], s=28, facecolors="white", edgecolors=COL["red"],
                linewidths=1.0, zorder=4)
    axb.set_xlim(-0.35, 2.35); axb.set_ylim(lo-0.03, hi+0.03)
    axb.set_xticks([0, 1, 2], ["uniform\ntrivial", "closed\nisland", "uniform\ntopological"])
    axb.set_ylabel("correlation eigenvalue")
    axb.set_title("discrete in-gap ladder")
    axb.text(1.72, hi-0.004, f"{len(ids)} loop modes", ha="center", va="top", fontsize=6.6,
             color=COL["red"])
    g.panel(axb, "b", x=-0.18, y=1.08)

    normw = weight/weight.max()
    im2 = axc.imshow(normw.T, origin="lower", cmap="magma", vmin=0, vmax=1,
                     interpolation="bilinear", aspect="equal")
    axc.contour((chi > 0.5).T, levels=[0.5], colors="white", linewidths=0.8, alpha=0.9)
    axc.set(xlabel=r"cell coordinate $n_1$", ylabel=r"cell coordinate $n_2$",
            title="in-gap projector weight")
    axc.set_xticks(spatial_ticks); axc.set_yticks(spatial_ticks)
    cbar = fig.colorbar(im2, ax=axc, fraction=0.046, pad=0.03)
    cbar.set_label("normalized weight", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.1)
    g.panel(axc, "c", x=-0.18, y=1.08)

    for L, eig in zip(lengths, ladders):
        axd.scatter(np.full(len(eig), L), eig, s=18, color=COL["red"], alpha=0.8)
    axd.axhspan(lo, hi, color="#F4E6C5", alpha=0.75, zorder=-2)
    axd.hlines([lo, hi], lengths.min()-4, lengths.max()+4, colors=COL["dark"],
               linestyles="--", linewidth=0.7)
    axd.set(xlabel="activity-boundary length (crossed cell links)",
            ylabel="in-gap correlation eigenvalue",
            title="finite-circumference quantization")
    axd.set_xlim(lengths.min()-4, lengths.max()+4)
    axd.text(0.02, 0.95, "more loop modes fit as the written contour grows",
             transform=axd.transAxes, ha="left", va="top", fontsize=6.7)
    g.panel(axd, "d", x=-0.09, y=1.08)

    axe.scatter(lengths, counts, s=28, color=COL["red"], zorder=3)
    xx = np.linspace(lengths.min()-2, lengths.max()+2, 100)
    axe.plot(xx, slope*xx+intercept, color=COL["dark"], linewidth=1.0,
             label=f"fit: {slope:.3f} L + {intercept:.2f}")
    axe.set(xlabel="boundary length $L$", ylabel=r"number $N_{\rm loop}$",
            title="mode-count growth")
    axe.set_ylim(0, max(counts)+1.2)
    axe.legend(frameon=False, loc="upper left")
    axe.text(0.96, 0.06, rf"$H_{{\rm loop}}={H_plus:+.3f}$"+"\n"+rf"$\Omega\!\to\!-\Omega:\ {H_minus:+.3f}$",
             transform=axe.transAxes, fontsize=6.8, ha="right", va="bottom")
    g.panel(axe, "e", x=-0.18, y=1.08)

    fig.savefig(FIG/"Fig6_resonator.pdf", bbox_inches="tight", pad_inches=0.025, facecolor="white")
    fig.savefig(FIG/"Fig6_resonator.png", bbox_inches="tight", pad_inches=0.025, facecolor="white", dpi=400)
    plt.close(fig)

    record = {
        "model": {"n_main": n, "radius_main": radius, "chi_outside": 0.30, "chi_inside": 0.70},
        "common_gap": {"lower": lo, "upper": hi, "width": gap_width},
        "uniform_controls": {"trivial_in_gap_count": n_uniform_trivial,
                             "topological_in_gap_count": n_uniform_topological},
        "island": {"in_gap_count": int(len(ids)), "in_gap_eigenvalues": w[ids].tolist(),
                   "two_cell_collar_weight_fraction": localization_fraction,
                   "loop_helicity_positive": H_plus, "loop_helicity_negative": H_minus,
                   "negative_polarization_in_gap_eigenvalues": w_m.tolist()},
        "circumference_scaling": {"torus_size": ns, "radii": radii.tolist(),
                                  "boundary_lengths": lengths.astype(int).tolist(),
                                  "counts": counts.astype(int).tolist(), "eigenvalue_ladders": ladders,
                                  "linear_fit_slope": float(slope), "linear_fit_intercept": float(intercept)}
    }
    (ROOT/"RESONATOR_AUDIT.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-j", "--jobs", type=int, default=min(4, os.cpu_count() or 1),
        help="parallel workers for the independent radius sweep (default: up to 4)",
    )
    main(parser.parse_args().jobs)
