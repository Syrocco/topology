
"""Reproduce all figures for 'Topology carried by active fluctuations'.

The script implements the overdamped honeycomb active crystal described in the
manuscript. It requires NumPy, SciPy and Matplotlib.
"""
from __future__ import annotations
import pathlib
import numpy as np
import scipy.linalg as sla
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Polygon
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.1,
    "axes.labelsize": 7.3,
    "axes.titlesize": 7.7,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.25,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "savefig.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
COL = {
    "blue": "#2878B5",
    "red": "#D64B40",
    "orange": "#E98B2A",
    "green": "#3A9D5D",
    "purple": "#7C5AA6",
    "gray": "#777777",
    "light": "#D8D8D8",
    "dark": "#202020",
    "cyan": "#3AA6A0",
}

def panel(ax, label, x=-0.105, y=1.055):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0,
            fontweight="bold", va="top", ha="left", clip_on=False)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.025,
                facecolor="white")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.025,
                facecolor="white")
    plt.close(fig)


sqrt3 = np.sqrt(3.0)
delta_vec = np.array([[0.0, -1.0], [sqrt3/2, 0.5], [-sqrt3/2, 0.5]])
Pj = [np.outer(d, d) for d in delta_vec]
I2 = np.eye(2)
SY = np.array([[0, -1j], [1j, 0]], complex)

KAPPA = 1.0
MU = 0.5
DELTA = 0.5
GAMMA = 0.2
OMEGA_OBS = 0.5
A_DAMP = GAMMA * OMEGA_OBS
LA = 1.5*KAPPA + MU + DELTA
LB = 1.5*KAPPA + MU - DELTA
DA = LA**2 + A_DAMP**2
DB = LB**2 + A_DAMP**2
CHI_C = (DA - DB) / (DA + DB)


def Tuv(u, v):
    return Pj[0] + Pj[1]*np.exp(2j*np.pi*u) + Pj[2]*np.exp(2j*np.pi*v)


def Kbulk(u, v):
    T = Tuv(u, v)
    return np.block([[LA*I2, -KAPPA*T],
                     [-KAPPA*T.conj().T, LB*I2]]).astype(complex)


def Qbulk(chi, q0=1.0):
    q = q0*(I2 + chi*SY)
    return np.block([[q, np.zeros((2, 2))],
                     [np.zeros((2, 2)), q]]).astype(complex)


def Sbulk(u, v, chi):
    K = Kbulk(u, v)
    G = np.linalg.inv(K - 1j*A_DAMP*np.eye(4))
    return G @ Qbulk(chi) @ G.conj().T


def eigvals_bulk(u, v, chi):
    return np.linalg.eigvalsh(Sbulk(u, v, chi))


def chern_fukui(chi, N=45, nocc=2, return_curv=False):
    vec = [[None for _ in range(N)] for __ in range(N)]
    for i in range(N):
        for j in range(N):
            _, V = np.linalg.eigh(Sbulk(i/N, j/N, chi))
            vec[i][j] = V[:, :nocc]

    def link(A, B):
        z = np.linalg.det(A.conj().T @ B)
        return z/(abs(z) + 1e-300)

    F = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            Ux = link(vec[i][j], vec[(i+1) % N][j])
            Uy = link(vec[i][j], vec[i][(j+1) % N])
            Uy_x = link(vec[(i+1) % N][j], vec[(i+1) % N][(j+1) % N])
            Ux_y = link(vec[i][(j+1) % N], vec[(i+1) % N][(j+1) % N])
            F[i, j] = -np.angle(Ux*Uy_x/(Ux_y*Uy))
    C = F.sum()/(2*np.pi)
    return (C, F) if return_curv else C


def determinant_wilson_phase(chi, Nu=61, Nv=101, nocc=2):
    """Determinant Wilson-loop phase along u, parameterized by v.

    With the reciprocal-cell orientation used here, C = +Delta phase/(2*pi).
    Polar decompositions make the result gauge invariant and well conditioned.
    """
    phases = []
    vs = np.arange(Nv)/Nv
    for v in vs:
        frames = []
        for i in range(Nu):
            _, V = np.linalg.eigh(Sbulk(i/Nu, v, chi))
            frames.append(V[:, :nocc])
        W = np.eye(nocc, dtype=complex)
        for i in range(Nu):
            O = frames[i].conj().T @ frames[(i+1) % Nu]
            U, _, Vh = np.linalg.svd(O)
            W = W @ (U @ Vh)
        phases.append(np.angle(np.linalg.det(W)))
    return vs, np.unwrap(np.asarray(phases))


def middle_gap(chi, N=72):
    g = np.inf
    for i in range(N):
        for j in range(N):
            w = eigvals_bulk(i/N, j/N, chi)
            g = min(g, w[2]-w[1])
    return g


def high_symmetry_path(nseg=100):
    G = np.array([0.0, 0.0])
    K = np.array([1/3, 2/3])
    M = np.array([0.5, 0.5])
    points = [G, K, M, G]
    uv = []
    s = []
    ticks = [0.0]
    total = 0.0
    for a, b in zip(points[:-1], points[1:]):
        seg = np.linspace(a, b, nseg, endpoint=False)
        ds = np.linalg.norm(b-a)/nseg
        for p in seg:
            uv.append(p)
            s.append(total)
            total += ds
        ticks.append(total)
    uv.append(points[-1]); s.append(total)
    return np.array(uv), np.array(s), ticks


def Kstrip(u, N=18, clamped=True):
    D = 4*N
    K = np.zeros((D, D), complex)
    T0 = Pj[0] + Pj[1]*np.exp(2j*np.pi*u)
    for n in range(N):
        ia, ib = 4*n, 4*n+2
        if clamped:
            K[ia:ia+2, ia:ia+2] += LA*I2
            K[ib:ib+2, ib:ib+2] += LB*I2
        else:
            K[ia:ia+2, ia:ia+2] += (MU+DELTA)*I2 + KAPPA*(Pj[0]+Pj[1])
            K[ib:ib+2, ib:ib+2] += (MU-DELTA)*I2 + KAPPA*(Pj[0]+Pj[1])
            if n < N-1:
                K[ia:ia+2, ia:ia+2] += KAPPA*Pj[2]
                jbnext = 4*(n+1)+2
                K[jbnext:jbnext+2, jbnext:jbnext+2] += KAPPA*Pj[2]
        K[ia:ia+2, ib:ib+2] += -KAPPA*T0
        K[ib:ib+2, ia:ia+2] += -KAPPA*T0.conj().T
        if n < N-1:
            jbnext = 4*(n+1)+2
            K[ia:ia+2, jbnext:jbnext+2] += -KAPPA*Pj[2]
            K[jbnext:jbnext+2, ia:ia+2] += -KAPPA*Pj[2]
    return K


def Qlayers(chis):
    N = len(chis)
    Q = np.zeros((4*N, 4*N), complex)
    for n, chi in enumerate(chis):
        q = I2 + chi*SY
        Q[4*n:4*n+2, 4*n:4*n+2] = q
        Q[4*n+2:4*n+4, 4*n+2:4*n+4] = q
    return Q


def Sstrip(u, N, chi):
    K = Kstrip(u, N, clamped=True)
    G = np.linalg.inv(K - 1j*A_DAMP*np.eye(4*N))
    return G @ Qlayers([chi]*N) @ G.conj().T


def strip_spectrum(chi, N=18, nk=121):
    us = np.linspace(0, 1, nk)
    vals = np.zeros((nk, 4*N))
    signed = np.zeros_like(vals)
    edge_abs = np.zeros_like(vals)
    for ik, u in enumerate(us):
        w, V = np.linalg.eigh(Sstrip(u, N, chi))
        vals[ik] = w
        layers = np.array([np.sum(abs(V[4*n:4*n+4, :])**2, axis=0) for n in range(N)])
        top = layers[:2].sum(axis=0)
        bottom = layers[-2:].sum(axis=0)
        signed[ik] = bottom-top
        edge_abs[ik] = bottom+top
    return us, vals, signed, edge_abs


def bulk_ranges(chi, us, nv=151):
    out = np.zeros((len(us), 4, 2))
    vv = np.linspace(0, 1, nv, endpoint=False)
    for i, u in enumerate(us):
        arr = np.array([eigvals_bulk(u, v, chi) for v in vv])
        out[i, :, 0] = arr.min(axis=0)
        out[i, :, 1] = arr.max(axis=0)
    return out


def Kcylinder(u, N=28):
    D = 4*N
    K = np.zeros((D, D), complex)
    T0 = Pj[0] + Pj[1]*np.exp(2j*np.pi*u)
    for n in range(N):
        ia, ib = 4*n, 4*n+2
        K[ia:ia+2, ia:ia+2] += LA*I2
        K[ib:ib+2, ib:ib+2] += LB*I2
        K[ia:ia+2, ib:ib+2] += -KAPPA*T0
        K[ib:ib+2, ia:ia+2] += -KAPPA*T0.conj().T
        jbnext = 4*((n+1) % N)+2
        K[ia:ia+2, jbnext:jbnext+2] += -KAPPA*Pj[2]
        K[jbnext:jbnext+2, ia:ia+2] += -KAPPA*Pj[2]
    return K


def Scylinder_interface(u, N=28, chi1=0.3, chi2=0.7):
    K = Kcylinder(u, N)
    G = np.linalg.inv(K - 1j*A_DAMP*np.eye(4*N))
    chis = [chi1 if n < N//2 else chi2 for n in range(N)]
    return G @ Qlayers(chis) @ G.conj().T


def interface_spectrum(N=28, nk=121):
    us = np.linspace(0, 1, nk)
    vals = np.zeros((nk, 4*N))
    signed = np.zeros_like(vals)
    loc = np.zeros_like(vals)
    prof_store = {}
    int1 = list(range(N//2-2, N//2+2))
    int2 = [N-2, N-1, 0, 1]
    for ik, u in enumerate(us):
        w, V = np.linalg.eigh(Scylinder_interface(u, N))
        vals[ik] = w
        layers = np.array([np.sum(abs(V[4*n:4*n+4, :])**2, axis=0) for n in range(N)])
        a = layers[int1].sum(axis=0)
        b = layers[int2].sum(axis=0)
        signed[ik] = a-b
        loc[ik] = a+b
        if abs(u-0.30) < 0.005:
            prof_store["u030"] = (w, layers)
    return us, vals, signed, loc, prof_store


def sample_covariance(S, M, rng):
    L = np.linalg.cholesky(S + 1e-12*np.eye(S.shape[0]))
    Z = (rng.normal(size=(S.shape[0], M)) + 1j*rng.normal(size=(S.shape[0], M)))/np.sqrt(2)
    X = L @ Z
    return X @ X.conj().T/M


def sampled_chern(chi, M, N=10, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    vec = [[None for _ in range(N)] for __ in range(N)]
    for i in range(N):
        for j in range(N):
            Shat = sample_covariance(Sbulk(i/N, j/N, chi), M, rng)
            _, V = np.linalg.eigh(Shat)
            vec[i][j] = V[:, :2]

    def link(A, B):
        z = np.linalg.det(A.conj().T @ B)
        return z/(abs(z)+1e-300)

    flux = 0.0
    for i in range(N):
        for j in range(N):
            Ux = link(vec[i][j], vec[(i+1) % N][j])
            Uy = link(vec[i][j], vec[i][(j+1) % N])
            Uy_x = link(vec[(i+1) % N][j], vec[(i+1) % N][(j+1) % N])
            Ux_y = link(vec[i][(j+1) % N], vec[(i+1) % N][(j+1) % N])
            flux -= np.angle(Ux*Uy_x/(Ux_y*Uy))
    return int(np.rint(flux/(2*np.pi)))


def Ktorus(Nx, Ny, disorder=0.0, rng=None):
    """Reciprocal torus with positive random bond stiffnesses.

    Each bond has kappa_b = kappa * (1 + eta_b), eta_b in [-W,W].
    Diagonal and off-diagonal spring contributions are changed together, so
    reciprocity and mechanical stability are preserved for 0 <= W < 1.
    """
    if rng is None:
        rng = np.random.default_rng()
    D = 4*Nx*Ny
    K = np.zeros((D, D), complex)
    def idx(x, y, sub):
        return 4*((x % Nx)*Ny + (y % Ny)) + 2*sub
    
    for x in range(Nx):
        for y in range(Ny):
            ia, ib = idx(x, y, 0), idx(x, y, 1)
            K[ia:ia+2, ia:ia+2] += (MU+DELTA)*I2
            K[ib:ib+2, ib:ib+2] += (MU-DELTA)*I2
    for x in range(Nx):
        for y in range(Ny):
            ia = idx(x, y, 0)
            for dx, dy, PP in [(0, 0, Pj[0]), (1, 0, Pj[1]), (0, 1, Pj[2])]:
                jb = idx(x+dx, y+dy, 1)
                kb = KAPPA*(1.0 + rng.uniform(-disorder, disorder))
                K[ia:ia+2, ia:ia+2] += kb*PP
                K[jb:jb+2, jb:jb+2] += kb*PP
                K[ia:ia+2, jb:jb+2] += -kb*PP
                K[jb:jb+2, ia:ia+2] += -kb*PP
    return K


def unitary_part(A):
    U, _, Vh = np.linalg.svd(A)
    return U @ Vh


def bott_index(chi, Nx=5, Ny=5, disorder=0.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    K = Ktorus(Nx, Ny, disorder, rng)
    D = K.shape[0]
    G = np.linalg.inv(K - 1j*A_DAMP*np.eye(D))
    q = I2 + chi*SY
    Q = np.kron(np.eye(2*Nx*Ny), q)
    S = G @ Q @ G.conj().T
    w, V = np.linalg.eigh(S)
    P = V[:, :D//2] @ V[:, :D//2].conj().T
    xy = []
    for x in range(Nx):
        for y in range(Ny):
            for _sub in range(2):
                for _pol in range(2):
                    xy.append((x/Nx, y/Ny))
    xy = np.array(xy)
    Ex = np.diag(np.exp(2j*np.pi*xy[:, 0]))
    Ey = np.diag(np.exp(2j*np.pi*xy[:, 1]))
    Id = np.eye(D)
    U = unitary_part(P@Ex@P + Id-P)
    Vv = unitary_part(P@Ey@P + Id-P)
    W = U@Vv@U.conj().T@Vv.conj().T
    B = -np.angle(np.linalg.eigvals(W)).sum()/(2*np.pi)
    return B, w[D//2]-w[D//2-1]


def figure1():
    fig = plt.figure(figsize=(7.05, 4.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1.02, .86],
                          hspace=.30, wspace=.31, left=.055, right=.985,
                          bottom=.07, top=.965)

    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    a1 = delta_vec[1]-delta_vec[0]; a2 = delta_vec[2]-delta_vec[0]
    ptsA=[]; ptsB=[]
    for n1 in range(-1,3):
        for n2 in range(-1,3):
            A=n1*a1+n2*a2; B=A+delta_vec[0]
            ptsA.append((n1,n2,A)); ptsB.append((n1,n2,B))
    for _,_,A in ptsA:
        for dd in delta_vec:
            B=A+dd
            ax.plot([A[0],B[0]],[A[1],B[1]],lw=.72,color="#B7B7B7",zorder=1)
    for _,_,A in ptsA:
        ax.add_patch(Circle(A,.088,facecolor=COL["blue"],edgecolor="white",lw=.45,zorder=3))
    for _,_,B in ptsB:
        ax.add_patch(Circle(B,.088,facecolor=COL["orange"],edgecolor="white",lw=.45,zorder=3))
    A0=np.array([0.,0.]); B0=A0+delta_vec[0]
    ax.text(A0[0]-.18,A0[1]+.17,"A",color=COL["blue"],weight="bold",fontsize=7.6)
    ax.text(B0[0]+.11,B0[1]-.01,"B",color=COL["orange"],weight="bold",fontsize=7.6)
    arrow=FancyArrowPatch((B0[0]-.27,B0[1]-.10),(B0[0]+.12,B0[1]+.24),
                          connectionstyle="arc3,rad=-0.58",arrowstyle="-|>",
                          mutation_scale=9,lw=1.25,color=COL["red"])
    ax.add_patch(arrow)
    ax.text(B0[0]-.55,B0[1]-.40,r"chiral force $\mathbf{f}$",color=COL["red"],fontsize=6.7)
    ax.text(.02,.97,r"reciprocal springs $\kappa$"+"\n"+r"pinning $\mu_A=\mu+\Delta$, $\mu_B=\mu-\Delta$",
            transform=ax.transAxes,ha="left",va="top",fontsize=6.45,color=COL["gray"],
            bbox=dict(facecolor="white",edgecolor="none",alpha=.84,pad=1.4))
    ax.set_aspect("equal"); ax.set_xlim(-2.6,2.25); ax.set_ylim(-2.50,2.50); ax.axis("off")

    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
    x=np.linspace(0,3,500); y=(10-np.sqrt(2))/7
    qp=1/(1+(x-y)**2); qm=1/(1+(x+y)**2); chi=(qp-qm)/(qp+qm)
    ax.plot(x,qp,lw=1.45,color=COL["red"],label=r"$q_+$")
    ax.plot(x,qm,lw=1.45,color=COL["blue"],label=r"$q_-$")
    ax.plot(x,chi,lw=1.25,color=COL["dark"],ls="--",label=r"$\chi$")
    ax.axvline(1,color=COL["gray"],lw=.75,ls=":")
    ax.axhline(CHI_C,color=COL["green"],lw=.85)
    ax.text(2.97,CHI_C+.025,r"$\chi_c$",ha="right",va="bottom",color=COL["green"],fontsize=6.8)
    ax.scatter([1],[2*y/(1+1+y*y)],s=19,color=COL["dark"],zorder=4)
    ax.set(xlabel=r"observation frequency $\omega\tau$",ylabel="normalized spectral power",
           xlim=(0,3),ylim=(-.02,1.05),title="Local active-force spectrum")
    ax.text(.98,.97,r"$\Omega\tau=1.2265$",transform=ax.transAxes,ha="right",va="top",fontsize=6.5)
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.52,.94))

    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c"); ax.axis("off")
    boxes=[(.01,.38,.285,.43,"Reciprocal\nresponse",r"$G=(K-i\gamma\omega)^{-1}$",r"$C[K]=0$",COL["blue"]),
           (.357,.38,.285,.43,"Local active\nnoise",r"$Q=q_0(I+\chi\sigma_y)$",r"$C[Q]=0$",COL["orange"]),
           (.704,.38,.285,.43,"Measured\ncross-spectrum",r"$S=GQG^\dagger$",r"$\mathcal C_2[S]=+1$",COL["red"])]
    for x0,y0,w,h,t,e,c,co in boxes:
        ax.add_patch(Rectangle((x0,y0),w,h,transform=ax.transAxes,facecolor="white",edgecolor=co,lw=1.1))
        ax.text(x0+w/2,y0+h-.075,t,transform=ax.transAxes,ha="center",va="top",weight="bold",fontsize=6.35,linespacing=.92)
        ax.text(x0+w/2,y0+.165,e,transform=ax.transAxes,ha="center",va="center",fontsize=6.45)
        ax.text(x0+w/2,y0+.055,c,transform=ax.transAxes,ha="center",va="center",color=co,weight="bold",fontsize=6.65)
    for x0 in (.305,.652):
        ax.annotate("",xy=(x0+.04,.595),xytext=(x0-.005,.595),xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->",lw=.85,color=COL["dark"]))
    ax.text(.5,.16,"Non-commuting stochastic filtering creates the topology.",
            transform=ax.transAxes,ha="center",va="center",fontsize=7.0)

    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d"); ax.axis("off")
    xs=[.09,.365,.655,.90]
    labs=["track\nparticles","Fourier\ntransform","diagonalize\n"+r"$S(\mathbf{k},\omega)$","integrate\ncurvature"]
    rng=np.random.default_rng(4)
    for xx in xs[0]+.072*rng.normal(size=17):
        yy=.60+.10*rng.normal()
        ax.add_patch(Circle((xx,yy),.0105,transform=ax.transAxes,facecolor=COL["blue"],edgecolor="none"))
    tt=np.linspace(0,1,150)
    ax.plot(xs[1]-.085+.17*tt,.60+.071*np.sin(2*np.pi*3*tt)+.021*np.sin(2*np.pi*8*tt),
            transform=ax.transAxes,color=COL["purple"],lw=1.15)
    for i in range(4):
        for j in range(4):
            val=np.sin((i+1)*(j+2))
            ax.add_patch(Rectangle((xs[2]-.071+j*.036,.535+i*.036),.031,.031,transform=ax.transAxes,
                                   facecolor=plt.cm.coolwarm(.5+.45*val),edgecolor="white",lw=.22))
    th=np.linspace(0,2*np.pi,7)
    poly=np.c_[xs[3]+.072*np.cos(th),.60+.072*np.sin(th)]
    ax.add_patch(Polygon(poly,closed=True,transform=ax.transAxes,facecolor="none",edgecolor=COL["dark"],lw=.9))
    ax.add_patch(Circle((xs[3]-.027,.625),.020,transform=ax.transAxes,facecolor=COL["red"],edgecolor="none",alpha=.82))
    for a,b in zip(xs[:-1],xs[1:]):
        ax.annotate("",xy=(b-.095,.60),xytext=(a+.095,.60),xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->",lw=.8))
    for x0,l in zip(xs,labs):
        ax.text(x0,.29,l,transform=ax.transAxes,ha="center",va="center",fontsize=6.4,linespacing=.92)
    ax.text(.5,.10,"Passive trajectories are sufficient; no coherent drive is required.",
            transform=ax.transAxes,ha="center",fontsize=6.8)
    save(fig,"Fig1_concept")


def figure2():
    fig=plt.figure(figsize=(7.05,4.95))
    gs=fig.add_gridspec(2,4,height_ratios=[1.02,.86],hspace=.44,wspace=.31,
                        left=.06,right=.965,bottom=.09,top=.965)
    uv,s,ticks=high_symmetry_path(85)
    colors=[COL["blue"],COL["cyan"],COL["orange"],COL["red"]]

    ax=fig.add_subplot(gs[0,0]); panel(ax,"a")
    mech=np.array([np.linalg.eigvalsh(Kbulk(*p)) for p in uv])
    for b in range(4): ax.plot(s,mech[:,b],lw=1.08,color=colors[b])
    for t in ticks: ax.axvline(t,color="#DEDEDE",lw=.55,zorder=0)
    ax.set_xticks(ticks); ax.set_xticklabels([r"$\Gamma$",r"$K$",r"$M$",r"$\Gamma$"])
    ax.set_ylabel(r"stiffness $\lambda/\kappa$")
    ax.set_title("Reciprocal mechanics")
    ax.text(.05,.94,r"$C=0$",transform=ax.transAxes,va="top",color=COL["gray"],weight="bold")

    for col,(chi,title) in enumerate([(0.30,r"$\chi=0.30$"),(CHI_C,r"$\chi=\chi_c$"),(0.70,r"$\chi=0.70$")],start=1):
        ax=fig.add_subplot(gs[0,col]); panel(ax,chr(ord('a')+col))
        corr=np.array([eigvals_bulk(*p,chi) for p in uv])
        for b in range(4): ax.plot(s,corr[:,b],lw=1.05,color=colors[b])
        for t in ticks: ax.axvline(t,color="#DEDEDE",lw=.55,zorder=0)
        ax.set_xticks(ticks); ax.set_xticklabels([r"$\Gamma$",r"$K$",r"$M$",r"$\Gamma$"])
        ax.set_ylim(.02,.75)
        if col==1: ax.set_ylabel(r"correlation power $s_n/q_0$")
        else: ax.tick_params(labelleft=False)
        ax.set_title(title)
        if chi==0.30:
            ax.text(.06,.93,r"$\mathcal C_2=0$",transform=ax.transAxes,va="top",color=COL["gray"],weight="bold",
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.82,pad=1.2))
        if chi>0.6:
            ax.text(.06,.93,r"$\mathcal C_2=+1$",transform=ax.transAxes,va="top",color=COL["red"],weight="bold",
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.82,pad=1.2))

    ax=fig.add_subplot(gs[1,:2]); panel(ax,"e")
    chis=np.linspace(0,0.9,300)
    sAp=(1+chis)/DA; sBm=(1-chis)/DB; sAm=(1-chis)/DA; sBp=(1+chis)/DB
    ax.plot(chis,sAp,color=COL["red"],lw=1.35,label=r"$K:A_{+}$")
    ax.plot(chis,sBm,color=COL["blue"],lw=1.35,label=r"$K:B_{-}$")
    ax.plot(chis,sAm,color=COL["red"],lw=1.05,ls="--",label=r"$K':A_{-}$")
    ax.plot(chis,sBp,color=COL["blue"],lw=1.05,ls="--",label=r"$K':B_{+}$")
    ax.axvline(CHI_C,color=COL["green"],lw=.9,ls=":")
    cross=2/(DA+DB)
    ax.scatter([CHI_C],[cross],s=19,color=COL["green"],zorder=5)
    ax.annotate("single-valley inversion",xy=(CHI_C,cross),xytext=(.58,.40),textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->",lw=.8,color=COL["green"]),color=COL["green"],fontsize=6.6)
    ax.set(xlabel=r"spectral polarization $\chi$",ylabel=r"valley power $s/q_0$",xlim=(0,.9),ylim=(0,.85))
    ax.legend(frameon=False,ncol=2,loc="upper left")

    ax=fig.add_subplot(gs[1,2:]); panel(ax,"f")
    chgrid=np.linspace(0.10,.85,76)
    gaps=[middle_gap(ch,N=30) for ch in chgrid]
    ax.plot(chgrid,gaps,color=COL["dark"],lw=1.35)
    ax.axvline(CHI_C,color=COL["green"],lw=.9,ls=":")
    ax.set(xlabel=r"spectral polarization $\chi$",ylabel=r"middle gap $\Delta_s$")
    ax2=ax.twinx()
    ax2.step([.10,CHI_C,.85],[0,1,1],where="post",color=COL["red"],lw=1.25)
    ax2.set_ylim(-.35,1.35); ax2.set_yticks([0,1]); ax2.set_ylabel(r"$\mathcal C_2$",color=COL["red"],labelpad=2)
    ax2.tick_params(axis="y",colors=COL["red"]); ax2.spines["right"].set_color(COL["red"])
    ax.text(.04,.94,r"$\chi_c=(D_A-D_B)/(D_A+D_B)=0.4695$",transform=ax.transAxes,va="top",fontsize=6.45,
            bbox=dict(facecolor="white",edgecolor="none",alpha=.82,pad=1.2))
    save(fig,"Fig2_transition")


def figure3():
    fig=plt.figure(figsize=(7.05,4.72))
    gs=fig.add_gridspec(2,2,hspace=.40,wspace=.35,left=.075,right=.955,bottom=.09,top=.96)
    for idx,(chi,title) in enumerate([(0.30,r"Below transition: $\chi=0.30$"),(0.70,r"Chern phase: $\chi=0.70$")]):
        ax=fig.add_subplot(gs[0,idx]); panel(ax,chr(ord('a')+idx))
        C,F=chern_fukui(chi,N=60,return_curv=True)
        Fs=np.fft.fftshift(F.T); lim=max(abs(Fs).max(),1e-9)
        im=ax.imshow(Fs,origin="lower",extent=(-.5,.5,-.5,.5),cmap="RdBu_r",aspect="equal",
                     vmin=-lim,vmax=lim,rasterized=True)
        ax.set(xlabel=r"$k_1/2\pi$",ylabel=r"$k_2/2\pi$",title=title)
        ax.text(.035,.94,fr"$\mathcal C_2={C:.0f}$",transform=ax.transAxes,va="top",weight="bold",
                bbox=dict(facecolor="white",alpha=.86,edgecolor="none",pad=1.5))
        cb=fig.colorbar(im,ax=ax,fraction=.042,pad=.025)
        cb.set_label("plaquette Berry flux",labelpad=2); cb.ax.tick_params(labelsize=6.1)

    ax=fig.add_subplot(gs[1,0]); panel(ax,"c",x=-.085,y=1.13)
    ch=np.linspace(-.9,.9,500)
    mK=.5*((1+ch)/DA-(1-ch)/DB); mKp=.5*((1-ch)/DA-(1+ch)/DB)
    ax.axvspan(-.9,-CHI_C,color=COL["blue"],alpha=.075,lw=0)
    ax.axvspan(CHI_C,.9,color=COL["red"],alpha=.075,lw=0)
    ax.plot(ch,mK,color=COL["red"],lw=1.35,label=r"$m_K$")
    ax.plot(ch,mKp,color=COL["blue"],lw=1.35,label=r"$m_{K'}$")
    ax.axhline(0,color="#999999",lw=.65)
    ax.axvline(CHI_C,color=COL["green"],lw=.8,ls=":"); ax.axvline(-CHI_C,color=COL["green"],lw=.8,ls=":")
    ax.set(xlabel=r"spectral polarization $\chi$",ylabel="Dirac mass",xlim=(-.9,.9),ylim=(-.55,.20),title="Single-valley mass inversion")
    ax.legend(frameon=False,loc="upper center",ncol=2)
    ax.text(.06,.07,r"$\mathcal C_2 = -1$",transform=ax.transAxes,color=COL["blue"],weight="bold")
    ax.text(.44,.07,r"$\mathcal C_2 = 0$",transform=ax.transAxes,color=COL["gray"],weight="bold")
    ax.text(.76,.07,r"$\mathcal C_2 = +1$",transform=ax.transAxes,color=COL["red"],weight="bold",ha="center")

    ax=fig.add_subplot(gs[1,1]); panel(ax,"d")
    tau=2.0
    om=np.logspace(-2,3,1000)
    Omega_tau=np.linspace(-10,10,801)
    OM,Y=np.meshgrid(om,Omega_tau)
    CH=2*(OM*tau)*Y/(1+(OM*tau)**2+Y**2)
    DA_om=LA**2+(GAMMA*OM)**2; DB_om=LB**2+(GAMMA*OM)**2
    chi_K=(DA_om-DB_om)/(DA_om+DB_om)
    gamma_mean=.5*(LA+LB)
    gamma_split=np.sqrt((.5*(LA-LB))**2+(1.5*KAPPA)**2)
    kgm=gamma_mean-gamma_split; kgp=gamma_mean+gamma_split
    A_gamma=kgp**2+kgm**2; B_gamma=kgp**2-kgm**2
    chi_Gamma=B_gamma/(A_gamma+2*(GAMMA*OM)**2)
    topological=(np.abs(CH)>chi_K)&(np.abs(CH)<chi_Gamma)
    C=np.zeros_like(CH)
    C[topological&(CH>0)]=+1
    C[topological&(CH<0)]=-1
    cmap=plt.matplotlib.colors.ListedColormap(["#F2B8B3","#ECECEC","#A9C8E8"])
    ax.pcolormesh(OM,Y,C,cmap=cmap,vmin=-1,vmax=1,shading="auto",rasterized=True)
    ax.contour(OM,Y,C,levels=[-.5,.5],colors=[COL["dark"]],linewidths=.62)
    Omega_path=(10-np.sqrt(2))/7
    ax.axhline(Omega_path,color=COL["dark"],lw=.70,ls=(0,(4,2)))
    ax.text(.025,Omega_path+.13,r"fixed $\Omega\tau=1.2265$; sweep $\omega$",
            fontsize=5.9,color=COL["dark"])
    ax.set_xscale("log")
    ax.set(xlabel=r"observation frequency $\omega$",ylabel=r"$\Omega\tau$ (fixed $\tau=2$)",
           xlim=(om[0],om[-1]),ylim=(Omega_tau[0],Omega_tau[-1]),
           title="Frequency-dependent topological regions")
    ax.text(.72,2.70,r"$\mathcal C_2 = +1$",color="#8F201B",weight="bold",ha="center")
    ax.text(.72,-2.95,r"$\mathcal C_2 = -1$",color="#1C5B91",weight="bold",ha="center")
    ax.text(.72,.92,r"$0\to+1\to0\to+1\to0$",transform=ax.transAxes,
            fontsize=6.0,ha="center",color=COL["gray"])
    save(fig,"Fig3_curvature_phase")


def figure4():
    fig=plt.figure(figsize=(7.05,4.62))
    gs=fig.add_gridspec(3,3,height_ratios=[.25,.055,1.0],hspace=.42,wspace=.34,
                        left=.065,right=.975,bottom=.09,top=.965)
    ax=fig.add_subplot(gs[0,:]); panel(ax,"a",x=-.02,y=1.06); ax.axis("off")
    for n in range(7):
        y=.22+n*.075
        ax.add_patch(Rectangle((.11,y),.72,.052,transform=ax.transAxes,facecolor="#E8E8E8",edgecolor="white"))
    ax.plot([.11,.83],[.19,.19],transform=ax.transAxes,color=COL["dark"],lw=1.5)
    ax.plot([.11,.83],[.76,.76],transform=ax.transAxes,color=COL["dark"],lw=1.5)
    ax.annotate(r"periodic direction $k_1$",xy=(.72,.49),xytext=(.24,.49),xycoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->",lw=.95),ha="center",va="bottom",fontsize=6.8)
    ax.text(.86,.19,"clamped",transform=ax.transAxes,va="center",fontsize=6.4)
    ax.text(.86,.76,"clamped",transform=ax.transAxes,va="center",fontsize=6.4)
    ax.text(.11,.91,"Reciprocal strip; activity changes only the noise statistics",
            transform=ax.transAxes,ha="left",va="top",fontsize=6.8)

    data=[]
    for chi in [0.30,0.70]:
        us,vals,signed,edgeabs=strip_spectrum(chi,N=18,nk=121); br=bulk_ranges(chi,us)
        data.append((chi,us,vals,signed,edgeabs,br))
    sc=None
    for idx,(chi,us,vals,signed,edgeabs,br) in enumerate(data):
        ax=fig.add_subplot(gs[2,idx]); panel(ax,chr(ord('b')+idx))
        for b in range(4): ax.fill_between(us,br[:,b,0],br[:,b,1],color="#D7D7D7",alpha=.70,lw=0)
        U=np.repeat(us,vals.shape[1]); V=vals.ravel(); E=signed.ravel(); L=edgeabs.ravel()
        ax.scatter(U[L<.35],V[L<.35],s=.9,color="#BEBEBE",alpha=.38,rasterized=True)
        sc=ax.scatter(U[L>=.35],V[L>=.35],s=3.1,c=E[L>=.35],cmap="coolwarm",vmin=-1,vmax=1,rasterized=True)
        ax.set(xlabel=r"$k_1/2\pi$",ylabel=(r"correlation power $s/q_0$" if idx==0 else ""),xlim=(0,1),ylim=(.05,.64))
        ax.set_title((r"Trivial phase: $\mathcal C_2=0$" if idx==0 else r"Chern phase: $\mathcal C_2=+1$"))
        if idx==0:
            ax.text(.055,.93,"termination modes\nnet flow = 0",transform=ax.transAxes,va="top",color=COL["gray"],fontsize=6.3,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.78,pad=1.2))
        else:
            ax.annotate("net spectral flow",xy=(.18,.21),xytext=(.44,.45),
                        arrowprops=dict(arrowstyle="->",lw=.8,color=COL["red"]),color=COL["red"],fontsize=6.5)

    cax=fig.add_subplot(gs[1,:2])
    cb=fig.colorbar(sc,cax=cax,orientation="horizontal")
    cb.set_ticks([-1,1]); cb.set_ticklabels(["upper edge","lower edge"])
    cb.set_label("signed edge localization",labelpad=1.0); cb.ax.tick_params(labelsize=6.1,pad=1)

    ax=fig.add_subplot(gs[2,2]); panel(ax,"d",x=-.10,y=1.13)
    N=18; u0=.20; w,V=np.linalg.eigh(Sstrip(u0,N,.70))
    layers=np.array([np.sum(abs(V[4*n:4*n+4,:])**2,axis=0) for n in range(N)])
    cand=np.argsort(abs(w-.215))[:12]
    upper_id=max(cand,key=lambda ii: layers[:2,ii].sum()/(1+20*abs(w[ii]-.215)))
    lower_id=max(cand,key=lambda ii: layers[-2:,ii].sum()/(1+20*abs(w[ii]-.215)))
    n=np.arange(N)
    ax.plot(n,layers[:,upper_id],"o-",ms=2.4,lw=1.05,color=COL["blue"],label="upper edge")
    ax.plot(n,layers[:,lower_id],"o-",ms=2.4,lw=1.05,color=COL["red"],label="lower edge")
    ax.set(xlabel="layer index",ylabel=r"mode weight $|\psi_n|^2$",title="Edge-mode profiles")
    ax.text(.97,.78,fr"$k_1/2\pi={u0:.2f}$",transform=ax.transAxes,ha="right",va="top",fontsize=6.3)
    ax.legend(frameon=False,loc="upper center",ncol=1)
    ax.set_xlim(0,N-1)
    save(fig,"Fig4_boundary")


def figure5():
    fig=plt.figure(figsize=(7.05,4.72))
    gs=fig.add_gridspec(2,2,hspace=.40,wspace=.35,left=.07,right=.975,bottom=.09,top=.965)
    ax=fig.add_subplot(gs[0,0]); panel(ax,"a"); ax.axis("off")
    ax.add_patch(Rectangle((.10,.20),.39,.57,transform=ax.transAxes,facecolor="#E7E7E7",edgecolor="none"))
    ax.add_patch(Rectangle((.49,.20),.39,.57,transform=ax.transAxes,facecolor="#F3C0BB",edgecolor="none"))
    ax.plot([.49,.49],[.20,.77],transform=ax.transAxes,color=COL["dark"],lw=1.35)
    ax.text(.295,.64,r"$\chi=0.30$",transform=ax.transAxes,ha="center",weight="bold")
    ax.text(.295,.53,r"$\mathcal C_2=0$",transform=ax.transAxes,ha="center")
    ax.text(.685,.64,r"$\chi=0.70$",transform=ax.transAxes,ha="center",weight="bold",color=COL["red"])
    ax.text(.685,.53,r"$\mathcal C_2=+1$",transform=ax.transAxes,ha="center",color=COL["red"])
    ax.annotate("activity-written interface",xy=(.49,.46),xytext=(.49,.91),xycoords=ax.transAxes,ha="center",
                arrowprops=dict(arrowstyle="->",lw=.9),fontsize=6.8)
    ax.annotate("periodic",xy=(.90,.54),xytext=(.90,.30),xycoords=ax.transAxes,ha="center",
                arrowprops=dict(arrowstyle="<->",lw=.8),fontsize=6.4)
    ax.text(.49,.11,r"identical reciprocal $K$ on both sides",transform=ax.transAxes,ha="center",fontsize=6.8)

    us,vals,signed,loc,store=interface_spectrum(N=28,nk=121)
    br0=bulk_ranges(.30,us); br1=bulk_ranges(.70,us)
    ax=fig.add_subplot(gs[0,1]); panel(ax,"b")
    for br in [br0,br1]:
        for b in range(4): ax.fill_between(us,br[:,b,0],br[:,b,1],color="#D0D0D0",alpha=.25,lw=0)
    U=np.repeat(us,vals.shape[1]); Vv=vals.ravel(); L=loc.ravel(); Sg=signed.ravel()
    ax.scatter(U[L<.40],Vv[L<.40],s=.85,color="#C5C5C5",alpha=.28,rasterized=True)
    ax.scatter(U[L>=.40],Vv[L>=.40],s=3.0,c=Sg[L>=.40],cmap="coolwarm",vmin=-1,vmax=1,rasterized=True)
    ax.set(xlabel=r"$k_1/2\pi$",ylabel=r"correlation power $s/q_0$",xlim=(0,1),ylim=(.05,.65),title="Interface spectral flow")
    ax.text(.53,.91,"two domain walls on the periodic cylinder",transform=ax.transAxes,ha="center",va="top",fontsize=6.2,
            bbox=dict(facecolor="white",edgecolor="none",alpha=.80,pad=1.2))
    ax.annotate("",xy=(.32,.225),xytext=(.56,.78),textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->",lw=.7,color=COL["dark"]))

    ax=fig.add_subplot(gs[1,0]); panel(ax,"c")
    N=28; u0=.30; w,V=np.linalg.eigh(Scylinder_interface(u0,N))
    layers=np.array([np.sum(abs(V[4*n:4*n+4,:])**2,axis=0) for n in range(N)])
    int1=[N//2-2,N//2-1,N//2,N//2+1]; int2=[N-2,N-1,0,1]
    cand=np.argsort(abs(w-.23))[:16]
    id1=max(cand,key=lambda ii: layers[int1,ii].sum()/(1+20*abs(w[ii]-.23)))
    id2=max(cand,key=lambda ii: layers[int2,ii].sum()/(1+20*abs(w[ii]-.23)))
    n=np.arange(N)
    ax.plot(n,layers[:,id1],"o-",ms=2.3,lw=1.05,color=COL["red"],label="central wall")
    ax.plot(n,layers[:,id2],"o-",ms=2.3,lw=1.05,color=COL["blue"],label="periodic wall")
    ax.axvline(N/2-.5,color=COL["dark"],lw=.7,ls=":"); ax.axvline(N-.5,color=COL["dark"],lw=.7,ls=":")
    ax.set(xlabel="layer index",ylabel=r"mode weight $|\psi_n|^2$",title=fr"Interface-localized modes ($k_1/2\pi={u0:.2f}$)",xlim=(0,N-1))
    ax.legend(frameon=False,loc="upper center",ncol=2)

    ax=fig.add_subplot(gs[1,1]); panel(ax,"d")
    Ms=np.array([8,10,15,20,30,50,80]); rng=np.random.default_rng(20260801); ntrial=100
    probs=[]; probs0=[]
    for M in Ms:
        vals_top=[sampled_chern(.70,int(M),N=10,rng=rng) for _ in range(ntrial)]
        vals_tri=[sampled_chern(.30,int(M),N=10,rng=rng) for _ in range(ntrial)]
        probs.append(np.mean(np.array(vals_top)==-1)); probs0.append(np.mean(np.array(vals_tri)==0))
    ax.plot(Ms,probs,"o-",lw=1.25,ms=3.4,color=COL["red"],label=r"topological, target $-1$")
    ax.plot(Ms,probs0,"s-",lw=1.25,ms=3.1,color=COL["gray"],label=r"trivial, target $0$")
    ax.set(xlabel="independent Fourier windows per wavevector",ylabel="correct-invariant fraction",ylim=(.65,1.02),xscale="log",title="Finite-data recovery")
    ax.set_xticks(Ms); ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(frameon=False,loc="lower right")
    ax.text(.05,.50,"100 trials; $10\\times10$ wavevector grid",transform=ax.transAxes,va="top",fontsize=6.3,
            bbox=dict(facecolor="white",edgecolor="none",alpha=.82,pad=1.0))
    save(fig,"Fig5_interface_measurement")


def extended1():
    fig=plt.figure(figsize=(7.05,4.12))
    gs=fig.add_gridspec(2,2,height_ratios=[.78,1.0],hspace=.34,wspace=.34,left=.065,right=.975,bottom=.09,top=.96)
    ep=np.array([1,1j])/np.sqrt(2); em=np.array([1,-1j])/np.sqrt(2); U=np.column_stack([ep,em])
    for idx,(uv,label) in enumerate([((1/3,2/3),"K"),((2/3,1/3),"K'")]):
        ax=fig.add_subplot(gs[0,idx]); panel(ax,chr(ord('a')+idx)); ax.axis("off")
        M=U.conj().T@Tuv(*uv)@U
        ax.text(.5,.88,fr"Circular-basis coupling at ${label}$",transform=ax.transAxes,ha="center",weight="bold",fontsize=7.4)
        labels=[r"$+$",r"$-$"]
        for i in range(2):
            ax.text(.28,.61-i*.24,labels[i],transform=ax.transAxes,ha="center",va="center",color=COL["blue"],weight="bold")
            ax.text(.72,.61-i*.24,labels[i],transform=ax.transAxes,ha="center",va="center",color=COL["orange"],weight="bold")
        ax.text(.28,.75,"A",transform=ax.transAxes,ha="center",color=COL["blue"],weight="bold")
        ax.text(.72,.75,"B",transform=ax.transAxes,ha="center",color=COL["orange"],weight="bold")
        for i in range(2):
            for j in range(2):
                if abs(M[i,j])>.1:
                    ax.annotate("",xy=(.66,.61-j*.24),xytext=(.34,.61-i*.24),xycoords=ax.transAxes,
                                arrowprops=dict(arrowstyle="<->",lw=1.6,color=COL["dark"]))
                    ax.text(.50,.64-(i+j)*.12,r"$3\kappa/2$",transform=ax.transAxes,ha="center",fontsize=6.7)
        ax.text(.5,.12,(r"decoupled: $A_+,B_-$" if idx==0 else r"decoupled: $A_-,B_+$"),transform=ax.transAxes,ha="center",fontsize=7.0)

    ax=fig.add_subplot(gs[1,0]); panel(ax,"c")
    chis=np.linspace(0,.85,120); gK=np.abs((1+chis)/DA-(1-chis)/DB); gKp=np.abs((1-chis)/DA-(1+chis)/DB)
    ax.plot(chis,gK,color=COL["red"],lw=1.3,label=r"$K$")
    ax.plot(chis,gKp,color=COL["blue"],lw=1.3,label=r"$K'$")
    ax.axvline(CHI_C,color=COL["green"],ls=":",lw=.85)
    ax.set(xlabel=r"spectral polarization $\chi$",ylabel="valley-level separation",title="Valley-selective closing")
    ax.legend(frameon=False,title="direct gap",title_fontsize=6.3)

    ax=fig.add_subplot(gs[1,1]); panel(ax,"d",x=-.085,y=1.13)
    rng=np.random.default_rng(4); overlaps=[]
    for _ in range(300):
        u,v=rng.random(2); _,VK=np.linalg.eigh(Kbulk(u,v)); _,VS=np.linalg.eigh(Sbulk(u,v,0))
        O=abs(VK.conj().T@VS[:,::-1])**2; overlaps.append(np.diag(O))
    overlaps=np.asarray(overlaps); mismatch=np.max(np.abs(1-overlaps),axis=0)
    bands=np.arange(1,5)
    ax.semilogy(bands,mismatch,"o-",color=COL["orange"],lw=1.15,ms=3.6)
    ax.axhline(np.finfo(float).eps,color=COL["gray"],ls=":",lw=.75,label="machine precision")
    ax.set(xlabel="band",ylabel=r"max $|1-|\langle K_n|S_{5-n}\rangle|^2|$",title="Scalar-noise eigenvectors coincide",
           xticks=bands,ylim=(1e-16,1e-14))
    ax.legend(frameon=False,loc="upper left")
    save(fig,"ExtendedData1_valleys")

def extended2():
    fig=plt.figure(figsize=(7.05,3.55))
    gs=fig.add_gridspec(1,2,wspace=.43,left=.07,right=.94,bottom=.14,top=.91)
    ax=fig.add_subplot(gs[0,0]); panel(ax,"a")
    Ws=np.linspace(0,.9,7); rng=np.random.default_rng(124); means=[]; mins=[]; frac=[]
    for W in Ws:
        bb=[]; gg=[]
        for _ in range(10):
            b,g=bott_index(.70,Nx=6,Ny=6,disorder=float(W),rng=rng); bb.append(int(np.rint(b))); gg.append(g)
        means.append(np.mean(gg)); mins.append(np.min(gg)); frac.append(np.mean(np.array(bb)==1))
    p1=ax.plot(Ws,means,"o-",color=COL["dark"],lw=1.2,ms=3.0,label="mean gap")[0]
    ax.fill_between(Ws,mins,means,color=COL["light"],alpha=.55,label="minimum-to-mean")
    ax.set(xlabel=r"bond-stiffness disorder $W$",ylabel=r"finite-torus gap $\Delta_s$",title="Reciprocal bond disorder")
    ax2=ax.twinx(); p2=ax2.plot(Ws,frac,"s--",color=COL["red"],lw=1.05,ms=2.9,label=r"Bott $=+1$")[0]
    ax2.set_ylim(-.02,1.02); ax2.set_ylabel(r"fraction with Bott $=+1$",color=COL["red"],labelpad=2); ax2.tick_params(axis="y",colors=COL["red"])
    ax.legend([p1,p2],["mean gap",r"Bott $=+1$ fraction"],frameon=False,loc="lower left")
    ax.text(.04,.94,"10 realizations; $6\\times6$ torus",transform=ax.transAxes,va="top",fontsize=6.2)

    ax=fig.add_subplot(gs[0,1]); panel(ax,"b")
    Ns=np.array([12,18,24,30,42]); C0=[]; C1=[]
    for N in Ns:
        C0.append(chern_fukui(.30,N=int(N))); C1.append(chern_fukui(.70,N=int(N)))
    ax.axhline(0,color="#D9D9D9",lw=.7); ax.axhline(1,color="#D9D9D9",lw=.7)
    ax.plot(Ns,C0,"o-",color=COL["gray"],ms=3.1,label=r"$\chi=0.30$")
    ax.plot(Ns,C1,"o-",color=COL["red"],ms=3.1,label=r"$\chi=0.70$")
    ax.set(xlabel="wavevector-grid size",ylabel=r"Fukui invariant $\mathcal C_2$",ylim=(-.12,1.12),title="Grid convergence")
    ax.legend(frameon=False,loc="center right")
    save(fig,"ExtendedData2_robustness")

def extended3():
    fig=plt.figure(figsize=(7.05,3.62))
    gs=fig.add_gridspec(1,2,wspace=.38,left=.07,right=.975,bottom=.14,top=.91)
    ax=fig.add_subplot(gs[0,0]); panel(ax,"a")
    for ch, color, label in [(0.30,COL["gray"],r"$\chi=0.30$"),(0.70,COL["red"],r"$\chi=0.70$")]:
        vv, ph=determinant_wilson_phase(ch,Nu=61,Nv=101); winding=(ph[-1]-ph[0])/(2*np.pi)
        ax.plot(vv,ph/(2*np.pi),lw=1.3,color=color,label=label+fr", $\mathcal C_2\simeq{winding:.0f}$")
    ax.set(xlabel=r"transverse coordinate $v$",ylabel=r"Wilson phase $\theta_W/2\pi$",title="Independent Wilson-loop check")
    ax.legend(frameon=False,loc="upper left")

    ax=fig.add_subplot(gs[0,1]); panel(ax,"b")
    uv,s,ticks=high_symmetry_path(80)
    response=np.array([np.linalg.svd(np.linalg.inv(Kbulk(*p)-1j*A_DAMP*np.eye(4)),compute_uv=False) for p in uv])
    for b in range(4): ax.plot(s,response[:,b],lw=1.05,color=[COL["red"],COL["orange"],COL["cyan"],COL["blue"]][b])
    for t in ticks: ax.axvline(t,color="#DDDDDD",lw=.55,zorder=0)
    ax.set_xticks(ticks); ax.set_xticklabels([r"$\Gamma$",r"$K$",r"$M$",r"$\Gamma$"])
    ax.set(xlabel="wavevector path",ylabel=r"singular value of $G(\mathbf{k},\omega)$",title="Driven response is activity-independent")
    ax.text(.05,.11,r"no response-band closing at $\chi_c$",transform=ax.transAxes,color=COL["gray"],fontsize=6.5,
            bbox=dict(facecolor="white",edgecolor="none",alpha=.80,pad=1.2))
    save(fig,"ExtendedData3_controls")

def write_numbers():
    
    out=ROOT/"source"/"computed_values.txt"
    with out.open("w") as f:
        f.write(f"chi_c = {CHI_C:.12f}\n")
        for ch in [0.30, CHI_C, 0.70]:
            gap = middle_gap(ch, N=60)
            if abs(ch - CHI_C) < 1e-12:
                f.write(f"chi={ch:.12f}, C_lower2=undefined_at_gap_closure, gap={gap:.12e}\n")
            else:
                f.write(f"chi={ch:.12f}, C_lower2={chern_fukui(ch, N=60):.12f}, gap={gap:.12e}\n")
        f.write("Parameters: kappa=1, mu=0.5, Delta=0.5, gamma=0.2, omega=0.5\n")


def main():
    figure1(); print("Figure 1 done", flush=True)
    figure2(); print("Figure 2 done", flush=True)
    figure3(); print("Figure 3 done", flush=True)
    figure4(); print("Figure 4 done", flush=True)
    figure5(); print("Figure 5 done", flush=True)
    extended1(); print("Extended Data 1 done", flush=True)
    extended2(); print("Extended Data 2 done", flush=True)
    extended3(); print("Extended Data 3 done", flush=True)
    write_numbers(); print("Computed values written", flush=True)

if __name__ == "__main__":
    main()
