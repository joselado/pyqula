"""The thermal Hall conductivity of the magnons of time-dependent
Hartree-Fock (bsetk/spinflip.py), from the lifted states of
bsetk/topology.py.

The position of a pair. The lifted state Phi_Q(k; a, b) is the amplitude
of c^dag_{a,k+Q} c_{b,k}. With c^dag_{a,k} = N^-1/2 sum_R e^{2 pi i k.R}
c^dag_{a,R}, the cell convention of pyqula's Bloch states, the mode is

  sum_{R1,R2} e^{2 pi i Q.R1} phi_Q(R1-R2; a, b) c^dag_{a,R1} c_{b,R2},
  phi_Q(rho; a, b) = N^-1 sum_k e^{2 pi i k.rho} Phi_Q(k; a, b),

so phi_Q, written in the relative cell rho = R1 - R2 of the electron and
the hole, is the cell-periodic state of the convention that puts the mode
at R1, the cell of the electron, with every orbital at the origin of its
cell; it has the fluxes of bsetk.topology.mode_berry_fluxes. A convention
that puts the mode at the position X = R1 + x(rho, a, b) of the pair, with
x unchanged by a common translation of the two, has the cell-periodic
state exp(-2 pi i Q.x) phi_Q: a diagonal phase in the basis (rho, a, b),
which is what positions= of topologytk/plaquette.mesh_berry_fluxes takes.
With the electron at R1 + x_a and the hole at R2 + x_b = R1 - rho + x_b,
the family of Davenport, Knolle and Schindler (arXiv:2507.22983, their
alpha, the weight of the hole) is

  x_alpha(rho, a, b) = (1 - alpha) x_a + alpha (x_b - rho),

alpha = 0 the electron, 1 the hole and 1/2 the center of the pair. They
write the connections as A_alpha = alpha A_v + (1-alpha) A_c, with
A_c - A_v = F(p) the exciton polarization, the mean electron-hole
separation at the momentum p, periodic in p, so every alpha gives the
same Chern number and its own curvature. Their sites sit at the center
of the cell, where the cell and the atomic conventions coincide; here the
orbitals are put at their positions x_a in the cell, as the spin waves of
spinwavestk are. The Psi block is the amplitude of the same operator, so
it takes the same transform and the same positions. rho lives on the
torus of the k-mesh, nk x nk cells, and each component takes the image
of the shortest separation of its electron and hole, which is right for a
bound mode whose amplitude has decayed at the edge of that window; the
largest weight on the edge is returned with the record.

The thermal Hall conductivity of the magnons is then the one of
topologytk/thermalhall.py, in the Casida metric diag(1,-1), the sigma_3 of
the bosonic Bogoliubov problem (Shindou et al., arXiv:1204.3349), with
convention="center" by default. What the strong-coupling limit measures
(tests/magnon/test_magnon_thermal_hall.py and the record in
future_development/topological_invariants.md) is that kappa_xy of the
TDHF magnons approaches the one of the spin waves of the local moments as
1/U^2 when the orbitals sit at their positions, with electron, hole and
center within (t/U)^3 of each other there, and that the cell convention,
every orbital at the origin of its cell, does not approach it on a
lattice whose sites have no rotation axis (6 % off on the honeycomb
lattice with three different bonds). So the center is the default by
choice, the symmetric one, and not singled out by that limit."""

import numpy as np

from .. import parallel
from .. import keywords
from ..topologytk import plaquette
from ..topologytk import thermalhall
from . import topology


# convention= of the magnon thermal Hall conductivity: name -> alpha, the
# weight of the hole in the position of the pair, with the orbitals at
# their positions in the cell; "cell" is the convention of the lifted
# states themselves, the pair at the cell of the electron with every
# orbital at the origin of its cell (the fluxes of mode_berry_fluxes)
_CONVENTIONS = {"center": 0.5, "electron": 0., "hole": 1., "cell": None}


def get_convention_names():
    """Every value convention= of magnon_thermal_hall accepts"""
    return sorted(_CONVENTIONS)


def _check_convention(convention):
    """Refuse an unknown convention and return its canonical spelling, in
    any case; its alpha is _CONVENTIONS[name]"""
    convention = keywords.canonical(convention, _CONVENTIONS)
    if convention not in _CONVENTIONS:
        raise ValueError("unknown convention %r of the position of a pair; "
            "the accepted ones are %s"%(convention, ", ".join(repr(c) for c
            in get_convention_names())))
    return convention


def orbital_positions(h):
    """The reduced coordinates (x1, x2) of every orbital of h, a spinful
    orbital at the position of its site"""
    from ..spinwavestk.lsw import fractional_positions
    x = fractional_positions(h.geometry)
    if h.has_spin: x = np.repeat(x, 2, axis=0)
    if x.shape[0] != h.intra.shape[0]:
        raise ValueError("the orbitals of h (%d) are not one per site, or "
            "two per site with spin (%d sites)"%(h.intra.shape[0],
            len(h.geometry.r)))
    return x


class PairCells():
    """The unitary map from the hole momentum k of a lifted state to the
    relative cell rho of the electron and the hole, and the positions of
    the components (rho, a, b) in a convention (module docstring).

    rho is defined modulo the nk x nk torus of the k-mesh, and the image
    taken for each component is the one with the shortest separation of
    the electron and the hole, |rho + x_a - x_b| in cartesian coordinates.
    So the image depends on the physical separation only, and not on which
    cell a site was put in: a window in rho alone would give another image
    to the pairs of a site moved by a lattice vector (measured: kappa_xy
    changed by 1e-4 of itself on the ferromagnet of the tests at U=8, which
    the image of the shortest separation removes)."""
    def __init__(self, pb, x, g):
        ks = np.array(pb.kpoints, dtype=np.float64)[:, 0:2]
        nk = int(round(np.sqrt(len(ks))))
        if nk*nk != len(ks):
            raise ValueError("the relative cell of a pair needs an nk x nk "
                "mesh of k, got %d points"%len(ks))
        r = np.arange(nk)
        self.rho = np.array([[i, j] for i in r for j in r], dtype=np.float64)
        F = np.exp(2j*np.pi*(self.rho@ks.T))/nk # (N_rho, N_k)
        if np.max(np.abs(F@np.conj(F).T - np.identity(nk*nk))) > 1e-10:
            raise ValueError("the k-points of the pair basis are not a "
                "regular nk x nk mesh, so the relative cell is not defined")
        self.F = F # the same for every image, since k is on the mesh
        self.nk = nk
        self.norb = x.shape[0]
        self.x = x
        # the image of rho of shortest separation, per component
        A = np.array([g.a1[0:2], g.a2[0:2]], dtype=np.float64).T
        d0 = (self.rho[:, None, None, :] + x[None, :, None, :]
              - x[None, None, :, :]) # (N, norb, norb, 2) reduced
        best = np.full(d0.shape[0:3], np.inf)
        img = np.zeros(d0.shape)
        for n1 in range(-2, 2):
            for n2 in range(-2, 2):
                n = nk*np.array([n1, n2], dtype=np.float64)
                dist = np.linalg.norm((d0 + n)@A.T, axis=3)
                take = dist < best - 1e-9
                best = np.where(take, dist, best)
                img = np.where(take[..., None], self.rho[:, None, None, :]
                               + n, img)
        self.image = img # (N, norb, norb, 2), the rho of each component
        # the edge of the window: the separations within one bond length
        # of the largest one
        lmin = min(np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1]))
        self.edge = (best > np.max(best) - lmin).reshape(-1)
    def transform(self, states):
        """The lifted states (n, 2 N norb^2) in the basis (rho, a, b)"""
        n, N, no = states.shape[0], self.nk**2, self.norb
        s = states.reshape(n, 2, N, no*no)
        return np.einsum("rk,ibkm->ibrm", self.F, s).reshape(n, -1)
    def positions(self, alpha):
        """The positions (2 N norb^2, 2) of the convention alpha"""
        xa = self.x[None, :, None, :] # orbital of the electron
        xb = self.x[None, None, :, :] # orbital of the hole
        x = (1.-alpha)*xa + alpha*(xb - self.image)
        x = x.reshape(-1, 2)
        return np.concatenate([x, x])
    def edge_weight(self, states):
        """The largest weight of a state on the edge of the window of
        separations, in the Euclidean norm"""
        n = states.shape[0]
        w = np.abs(states.reshape(n, 2, -1))**2
        tot = np.sum(w, axis=(1, 2))
        return float(np.max(np.sum(w[:, :, self.edge], axis=(1, 2))/tot))


def _magnon_branch(h, Q, bands, kwargs):
    """The magnons of the excitation branch at Q: the lifted states of
    bands, or of every mode below the Stoner continuum when bands is None,
    the energies of the whole branch, the continuum and the pair basis"""
    from .spinflip import magnon_matrix
    p = magnon_matrix(h, Q=Q, **kwargs)
    es, ws, norms = topology._magnon_excitations(p)
    dE = p.pb.dE[p.m1]
    continuum = float(np.min(dE)) if len(dE) > 0 else np.inf
    if bands is None:
        nb = int(np.sum(es.real < continuum))
        if nb == 0:
            raise ValueError("no magnon is below the Stoner continuum at "
                "Q=%s, so there is no bound magnon band"%(
                np.round(np.array(Q, dtype=float), 6).tolist(),))
        use = list(range(nb))
    else: use = bands
    topology._group(es, use, "magnon problem", norms=norms) # the checks
    X = ws[use, 0:p.n1]
    Y = ws[use, p.n1:] if p.n2 > 0 else None
    states = topology.lift_amplitudes(p.pb, X, Y, m1=p.m1, m2=p.m2)
    return states, np.array(es.real), continuum, p.pb


def magnon_fluxes(h, bands=None, nq=24, shift=(0., 0.), metric="casida",
        conventions=("center",), **kwargs):
    """Solve the magnons once on the mesh of Q and return a dict with, for
    each convention of conventions, the fluxes of each band (nb, nq, nq)
    and the smallest link overlap, and the energies (nb, nq, nq), the mesh,
    the bands, the gap, the distance below the continuum and the edge
    weight of the relative cell. This is what magnon_thermal_hall rests on;
    it is exposed so that the conventions can be compared on the same
    solves."""
    plaquette.require_2d(h, "a magnon band")
    topology._check_metric(metric)
    names = [_check_convention(c) for c in conventions] # canonical
    alphas = {c: _CONVENTIONS[c] for c in names}
    if bands is not None: bands = plaquette.check_bands(bands)
    qs = plaquette.mesh(nq, shift)
    nq = qs.shape[0]
    out = parallel.pcall(lambda q: _magnon_branch(h, q, bands, kwargs),
            list(qs.reshape(-1, 3)))
    if bands is None: # the bands below the continuum on the whole mesh
        bands = list(range(min(o[0].shape[0] for o in out)))
    nb = len(bands)
    states = [o[0][0:nb] for o in out]
    es = [o[1] for o in out]
    energies = np.array([e[bands] for e in es]).T.reshape(nb, nq, nq)
    gap = np.inf # between the bands of the set and to the next ones
    for e in es:
        lo, hi = max(bands[0]-1, 0), min(bands[-1]+2, len(e))
        d = np.diff(e[lo:hi])
        if len(d) > 0: gap = min(gap, float(np.min(d)))
    bound = min(o[2] - o[1][bands[-1]] for o in out)
    cells = PairCells(out[0][3], orbital_positions(h), h.geometry)
    S = topology._metric_vector(metric, states[0].shape[1])
    res = dict(energies=energies, qs=qs, bands=bands, gap=gap,
               bound=float(bound), fluxes={}, edge={}, min_overlap={})
    tstates = None
    for c, alpha in alphas.items():
        if alpha is None: V, x, res["edge"][c] = states, None, None
        else:
            if tstates is None:
                tstates = [cells.transform(s) for s in states]
            V, x = tstates, cells.positions(alpha)
            res["edge"][c] = max(cells.edge_weight(s) for s in tstates)
        fl, worst = [], 1.
        for n in range(nb):
            Vn = [[V[i*nq+j][n:n+1] for j in range(nq)] for i in range(nq)]
            f, w = plaquette.mesh_berry_fluxes(Vn, metric=S, positions=x)
            fl.append(f) ; worst = min(worst, w)
        res["fluxes"][c] = np.array(fl)
        res["min_overlap"][c] = worst
    return res


class MagnonThermalHall():
    """kappa_xy of a set of magnon bands of time-dependent Hartree-Fock,
    with what it rests on:

      T, kappa, kappa_T  the temperatures, kappa_xy and kappa_xy/T
                (k_B = hbar = 1, per unit area of the layer)
      bands     the bands that enter, counted from the lowest magnon
      chern     the Chern number of each band
      fluxes    (nb, nq, nq) the flux of each band on each plaquette, in
                the metric and the convention of the call
      energies  (nb, nq, nq) the energies of the bands on the mesh
      qs        (nq, nq, 3) the mesh
      gap       the smallest distance on the mesh between two bands of the
                set, or between the set and the next band of the branch
      bound     the smallest distance of the top band below the Stoner
                continuum of the mesh
      edge      the largest weight of a mode on the edge of the window of
                the relative cell rho (None for convention="cell"); the
                mode has to have decayed there, so it should be small
      convention, metric"""
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)
        self.kappa_T = self.kappa/self.T
        self.chern = np.sum(self.fluxes, axis=(1, 2))/(2.*np.pi)


def magnon_thermal_hall(h, T=1.0, bands=None, nq=24, shift=(0., 0.),
        convention="center", metric="casida", tol=1e-6, full_output=False,
        **kwargs):
    """The thermal Hall conductivity kappa_xy of the magnons of
    time-dependent Hartree-Fock on top of the magnetic mean field h, at the
    temperatures T (a number or a list), with k_B = hbar = 1 and per unit
    area of the layer (topologytk/thermalhall.py).

    The curvature is the one of the Casida metric diag(1,-1) (Shindou et
    al., arXiv:1204.3349) in the convention that puts a magnon, an
    electron-hole pair, at the center of the pair, with every orbital at
    its own position in the cell (convention="center", module docstring);
    "electron", "hole" and "cell" are the others of get_convention_names(),
    for comparison. metric="euclidean" is there for comparison too.

    bands: the magnon bands that enter, counted from the lowest one of the
        excitation branch, a contiguous group; None takes every band below
        the Stoner continuum at every point of the mesh. Each band needs a
        gap to the others of the set at every point of the mesh.
    nq, shift: the mesh of Q, as in mode_chern; kappa_xy converges as
        1/nq^2.
    kwargs: the keywords of bsetk.spinflip.magnon_matrix (nk, V, channel,
        ...), whose nk is the mesh of the mean field (h.nk). The relative
        cell of the pair lives on the nk x nk torus, so a bound magnon has
        to have decayed at its edge; full_output gives that weight.

    Returns kappa_xy (a number for a number T), or the MagnonThermalHall
    record with full_output=True."""
    T = thermalhall.check_temperatures(T)
    convention = _check_convention(convention) # any case
    r = magnon_fluxes(h, bands=bands, nq=nq, shift=shift, metric=metric,
            conventions=(convention,), **kwargs)
    scale = max(1., float(np.max(np.abs(r["energies"]))))
    if r["gap"] < 1e-8*scale:
        raise ValueError("two magnon bands of the set are degenerate at some "
            "point of the mesh (smallest gap %.2e), where the Berry "
            "curvature of a single band is not defined; move the mesh "
            "(shift=) or choose the bands"%r["gap"])
    plaquette.check_overlap(r["min_overlap"][convention], tol, nq,
            what="states of a magnon band",
            detail=" (smallest gap on the mesh %.3g)"%r["gap"])
    fluxes = r["fluxes"][convention]
    kappa = thermalhall.kappa_from_fluxes(fluxes, r["energies"], T,
            sign=thermalhall.orientation(h.geometry))
    if full_output:
        return MagnonThermalHall(T=T, kappa=kappa, bands=r["bands"],
                fluxes=fluxes, energies=r["energies"], qs=r["qs"],
                gap=r["gap"], bound=r["bound"], edge=r["edge"][convention],
                convention=convention, metric=metric)
    if len(T) == 1: return float(kappa[0])
    return kappa
