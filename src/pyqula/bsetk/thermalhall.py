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
from ..geometrytk.images import image_shifts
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
    from ..spinwavestk.lsw import reduced_positions
    x = reduced_positions(h.geometry)[:, 0:2]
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

    rho is defined modulo the n1 x n2 torus of the k-mesh, and the image
    taken for each component is the one with the shortest separation of
    the electron and the hole, |rho + x_a - x_b| in cartesian coordinates.
    So the image depends on the physical separation only, and not on which
    cell a site was put in: a window in rho alone would give another image
    to the pairs of a site moved by a lattice vector (measured: kappa_xy
    changed by 1e-4 of itself on the ferromagnet of the tests at U=8, which
    the image of the shortest separation removes)."""
    def __init__(self, pb, x, g):
        ks = np.array(pb.kpoints, dtype=np.float64)[:, 0:2]
        nks = [len(np.unique(np.round(ks[:, i], 10))) for i in range(2)]
        N = nks[0]*nks[1]
        self.rho = np.array([[i, j] for i in range(nks[0])
                for j in range(nks[1])], dtype=np.float64)
        F = np.exp(2j*np.pi*(self.rho@ks.T))/np.sqrt(N) # (N_rho, N_k)
        if len(ks) != N or \
                np.max(np.abs(F@np.conj(F).T - np.identity(N))) > 1e-10:
            raise ValueError("the k-points of the pair basis are not a "
                "regular n1 x n2 mesh, so the relative cell is not defined")
        self.F = F # the same for every image, since k is on the mesh
        self.norb = x.shape[0]
        self.x = x
        # the image of rho of shortest separation, per component
        A = np.array([g.a1[0:2], g.a2[0:2]], dtype=np.float64).T
        d0 = (self.rho[:, None, None, :] + x[None, :, None, :]
              - x[None, None, :, :]) # (N, norb, norb, 2) reduced
        n = np.array(nks)*image_shifts(d0@A.T, np.array(nks)[:, None]*A.T)
        dist = np.linalg.norm((d0 + n)@A.T, axis=-1) # (ncand, N, norb, norb)
        best = np.min(dist, axis=0)
        first = np.argmax(dist < best + 1e-9, axis=0) # of the equal ones
        n = np.take_along_axis(n, first[None, ..., None], axis=0)[0]
        # (N, norb, norb, 2), the rho of each component
        self.image = self.rho[:, None, None, :] + n
        # the edge of the window: the separations within one bond length
        # of the largest one
        lmin = min(np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1]))
        self.edge = (best > np.max(best) - lmin).reshape(-1)
    def transform(self, states):
        """The lifted states (n, 2 N norb^2) in the basis (rho, a, b)"""
        n, N, no = states.shape[0], len(self.rho), self.norb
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


def _thermal_channel(channel, bands):
    """The canonical channel= of the thermal Hall conductivity. None is
    "both" when no bands are asked for, and "acoustic" with bands=, which
    counts the modes of one channel"""
    from .spinflip import _check_channel
    if channel is None: return "both" if bands is None else "acoustic"
    channel = _check_channel(channel)
    if channel == "both" and bands is not None:
        raise ValueError("bands= counts the magnons of one spin-flip "
            "channel, so it does not go with channel='both'; use "
            "channel='acoustic' or channel='exchange', or bands=None, which "
            "takes every bound magnon of the two channels")
    return channel


def _channel_problems(h, Q, channel, kwargs):
    """The magnon problems at Q, as a dict {name of the channel: problem}.
    "both" is the two spin-flip channels when the state has them, and the
    acoustic one alone when the other has no excitation (a saturated
    ferromagnet) or when there are no such channels (a state that is not
    collinear), where the acoustic one is the whole pair basis"""
    from .spinflip import magnon_matrix, spinflip_channels
    first = "acoustic" if channel == "both" else channel
    p = magnon_matrix(h, Q=Q, channel=first, **kwargs)
    out = {first: p}
    if channel != "both" or p.op == 0: return out
    if np.any(spinflip_channels(p.pb)[1][0]):
        out["exchange"] = magnon_matrix(h, Q=Q, channel="exchange", **kwargs)
    return out


class _Branch():
    """The excitation branch of one channel at one Q: the lifted states of
    bands, or of every mode below the Stoner continuum when bands is None
    (nb of them), the energies of the whole branch and the continuum"""
    def __init__(self, p, bands):
        es, ws, norms = topology._magnon_excitations(p)
        dE = p.pb.dE[p.m1]
        self.continuum = float(np.min(dE)) if len(dE) > 0 else np.inf
        if bands is None:
            bands = list(range(int(np.sum(es.real < self.continuum))))
        # the checks are on the whole branch, so also with no bound mode
        topology._group(es, bands or [0], "magnon problem", norms=norms)
        X = ws[bands, 0:p.n1]
        Y = ws[bands, p.n1:] if p.n2 > 0 else None
        self.nb = len(bands)
        self.split = p.op != 0 # one spin-flip channel, or the whole basis
        self.states = topology.lift_amplitudes(p.pb, X, Y, m1=p.m1, m2=p.m2)
        self.energies = np.array(es.real)


def _magnon_branches(h, Q, bands, channel, kwargs):
    """The pair basis at Q and the _Branch of each channel there"""
    ps = _channel_problems(h, Q, channel, kwargs)
    pb = next(iter(ps.values())).pb
    return pb, {name: _Branch(p, bands) for name, p in ps.items()}


def _bound_bands(solves, qs):
    """The bands below the Stoner continuum at every Q of the mesh, as a
    dict {channel: bands}, from the output of _magnon_branches at each Q. A
    channel that is missing at some Q has none"""
    names = list(solves[0][1])
    nbs = {c: [b[c].nb if c in b else 0 for _, b in solves] for c in names}
    out = {c: list(range(min(nb))) for c, nb in nbs.items() if min(nb) > 0}
    if len(out) == 0:
        iq = int(np.argmin(np.max(list(nbs.values()), axis=0)))
        raise ValueError("no magnon is below the Stoner continuum at every "
            "point of the mesh (the fewest at Q=%s), so there is no bound "
            "magnon band"%(np.round(np.array(qs[iq], dtype=float),
            6).tolist(),))
    return out


def magnon_fluxes(h, bands=None, nq=24, shift=(0., 0.), metric="casida",
        conventions=("center",), channel=None, **kwargs):
    """Solve the magnons once on the mesh of Q and return a dict with, for
    each convention of conventions, the fluxes of each band (nb, nq, nq)
    and the smallest link overlap, and the energies (nb, nq, nq), the mesh,
    the bands and the channel of each, the gap, the distance below the
    continuum and the edge weight of the relative cell. The gap is the one
    between modes of the same channel. This is what magnon_thermal_hall
    rests on, with the same channel=; it is exposed so that the conventions
    can be compared on the same solves."""
    plaquette.require_2d(h, "a magnon band")
    topology._check_metric(metric)
    names = [_check_convention(c) for c in conventions] # canonical
    alphas = {c: _CONVENTIONS[c] for c in names}
    if bands is not None: bands = plaquette.check_bands(bands)
    channel = _thermal_channel(channel, bands)
    qs = plaquette.mesh(nq, shift)
    nq = qs.shape[0]
    qlist = list(qs.reshape(-1, 3))
    solves = parallel.pcall(lambda q: _magnon_branches(h, q, bands, channel,
            kwargs), qlist)
    if bands is None: sets = _bound_bands(solves, qlist)
    else: sets = {c: bands for c in solves[0][1]}
    cells = PairCells(solves[0][0], orbital_positions(h), h.geometry)
    res = dict(energies=[], qs=qs, bands=[], channels=[], gap=np.inf,
               bound=np.inf, fluxes={c: [] for c in alphas},
               edge={c: None if alphas[c] is None else 0. for c in alphas},
               min_overlap={c: 1. for c in alphas})
    for name, use in sets.items(): # one channel after the other
        out = [b[name] for _, b in solves]
        nb = len(use)
        res["bands"] += use
        split = all(o.split for o in out)
        res["channels"] += [name if split else "all"]*nb
        es = [o.energies for o in out]
        res["energies"].append(np.array([e[use] for e in es]).T.reshape(
                nb, nq, nq))
        for e in es: # between the bands of the set and to the next ones
            lo, hi = max(use[0]-1, 0), min(use[-1]+2, len(e))
            d = np.diff(e[lo:hi])
            if len(d) > 0: res["gap"] = min(res["gap"], float(np.min(d)))
        res["bound"] = min(res["bound"], float(min(o.continuum
                - o.energies[use[-1]] for o in out)))
        states = [o.states[0:nb] for o in out]
        S = topology._metric_vector(metric, states[0].shape[1])
        tstates = None
        for c, alpha in alphas.items():
            if alpha is None: V, x = states, None
            else:
                if tstates is None:
                    tstates = [cells.transform(s) for s in states]
                V, x = tstates, cells.positions(alpha)
                res["edge"][c] = max(res["edge"][c],
                        max(cells.edge_weight(s) for s in tstates))
            for n in range(nb):
                Vn = [[V[i*nq+j][n:n+1] for j in range(nq)]
                      for i in range(nq)]
                f, w = plaquette.mesh_berry_fluxes(Vn, metric=S, positions=x)
                res["fluxes"][c].append(f)
                res["min_overlap"][c] = min(res["min_overlap"][c], w)
    res["energies"] = np.concatenate(res["energies"])
    for c in alphas: res["fluxes"][c] = np.array(res["fluxes"][c])
    return res


class MagnonThermalHall():
    """kappa_xy of a set of magnon bands of time-dependent Hartree-Fock,
    with what it rests on:

      T, kappa, kappa_T  the temperatures, kappa_xy and kappa_xy/T
                (k_B = hbar = 1, per unit area of the layer)
      bands     the bands that enter, counted from the lowest magnon of
                their channel
      channels  the channel of each band, "acoustic" or "exchange", or
                "all" for a state with no spin-flip channels
      chern     the Chern number of each band
      fluxes    (nb, nq, nq) the flux of each band on each plaquette, in
                the metric and the convention of the call
      energies  (nb, nq, nq) the energies of the bands on the mesh
      qs        (nq, nq, 3) the mesh
      gap       the smallest distance on the mesh between two bands of the
                set in the same channel, or between the set and the next
                band of that channel
      bound     the smallest distance of the top band of a channel below its
                Stoner continuum on the mesh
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
        channel=None, **kwargs):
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

    By default it is the sum over every bound magnon. A collinear magnet has
    two spin-flip channels (bsetk.spinflip.spinflip_channels), and an
    antiferromagnet has a magnon branch in each, which carry opposite spin.
    The two are degenerate without a field, and opposite in kappa_xy when
    inversion times time reversal is a symmetry, so one channel alone gives
    a finite number where the conductivity is zero. S_z keeps the channels
    apart, so the curvature of a band is defined where it crosses a band of
    the other channel.

    bands: the magnon bands that enter, counted from the lowest one of the
        excitation branch of one channel, a contiguous group; None takes
        every band below the Stoner continuum at every point of the mesh.
        Each band needs a gap to the other modes of its channel at every
        point of the mesh.
    channel: the spin-flip channel, as in bsetk.spinflip.magnon_problems.
        None is both channels with bands=None, and "acoustic" with bands=,
        which is then one part of kappa_xy when the magnet has an exchange
        channel. "acoustic" and "exchange" give the part of one channel.
        "both" is the default with bands=None: a channel with no bound
        magnon adds nothing, and a state that is not collinear is solved in
        the whole pair basis, which holds every magnon ("all").
    nq, shift: the mesh of Q, as in mode_chern; kappa_xy converges as
        1/nq^2, and with the default nq=24 it has an error of 1 to 3% (3% for
        the local moments of a kagome ferromagnet at T=0.3, in units of the
        exchange).
    kwargs: the keywords of bsetk.spinflip.magnon_matrix (nk, V, metal,
        ...), whose nk is the mesh of the mean field (h.nk). The relative
        cell of the pair lives on the nk x nk torus, so a bound magnon has
        to have decayed at its edge; full_output gives that weight.

    Returns kappa_xy (a number for a number T), or the MagnonThermalHall
    record with full_output=True."""
    T = thermalhall.check_temperatures(T)
    convention = _check_convention(convention) # any case
    r = magnon_fluxes(h, bands=bands, nq=nq, shift=shift, metric=metric,
            conventions=(convention,), channel=channel, **kwargs)
    scale = max(1., float(np.max(np.abs(r["energies"]))))
    if r["gap"] < 1e-8*scale:
        raise ValueError("two magnon bands of one channel are degenerate "
            "at some point of the mesh (smallest gap %.2e), where the Berry "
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
                channels=r["channels"],
                fluxes=fluxes, energies=r["energies"], qs=r["qs"],
                gap=r["gap"], bound=r["bound"], edge=r["edge"][convention],
                convention=convention, metric=metric)
    if len(T) == 1: return float(kappa[0])
    return kappa
