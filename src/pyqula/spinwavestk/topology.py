"""Chern numbers and thermal Hall conductivity of linear spin waves
(spinwavestk/lsw.py).

The Berry connection of a magnon band of a bosonic Bogoliubov problem is
the one of the metric sigma_3 (Shindou et al., arXiv:1204.3349, Eqs. Ch3
and Ch4), A_n = i t_n^dag sigma_3 d_q t_n for a column t_n of the
paraunitary matrix with t_n^dag sigma_3 t_n = 1. The Euclidean overlap of
the same vectors gives the same Chern number but other local fluxes, and
the thermal Hall conductivity weights the local flux by c_2(rho(E_n(q))),
so the fluxes here are always those of sigma_3.

They are those of the atomic convention, the e^{i k.delta} of
arXiv:1802.04283, in which every boson carries the phase of its own
position: the eigenvectors are taken in the cell convention, which is
periodic in q, and the links of the plaquettes carry the phase of the
positions of the sites (positions= of topologytk/plaquette.py). The Chern
number does not depend on this; the curvature of a plaquette does, and so
can kappa_xy. The difference of the two conventions is the curl of the
mean position of the magnon, and weighted by c_2(E) it integrates to a
vector that a rotation axis through a site sends to itself, so it
vanishes when every site has one, as on the symmetric honeycomb lattice;
with three different bonds the cell convention misses kappa_xy by 17 %
(tests/magnon/test_spinwave_thermal_hall.py, where the atomic convention
also does not change when a site is moved by a lattice vector).

Two independent evaluations of the curvature are built, method= of
thermal_hall:

  "plaquette"   the plaquette product of Fukui, Hatsugai and Suzuki on the
                mesh, one flux per plaquette, weighted by the mean c_2 of
                its four corners; it converges as 1/nq^2
  "derivative"  the curvature at each point of the mesh from the
                derivatives of M(q),
                Omega_n = i s_n sum_{m != n} s_m [<n|d_1 M|m><m|d_2 M|n>
                          - (1 <-> 2)] / (lambda_n - lambda_m)^2,
                with lambda the eigenvalues of sigma_3 M, s = diag(sigma_3)
                and the sum over all 2n eigenvectors; the integrand is
                smooth and periodic, so the sum over the mesh converges
                exponentially in nq as long as nq resolves the curvature

The derivation of the second: the derivative of sigma_3 M t_n = lambda_n
t_n, projected on t_m^dag sigma_3, gives t_m^dag sigma_3 d t_n =
t_m^dag dM t_n/(lambda_n - lambda_m) for m != n, and the completeness
relation sum_m s_m t_m t_m^dag sigma_3 = 1 closes the curl of A."""

import numpy as np

from ..topologytk import plaquette
from ..topologytk import thermalhall


def _metric(n):
    return np.concatenate([np.ones(n), -np.ones(n)])


class SpinWaveMesh():
    """The positive branch of a SpinWaveHamiltonian solved once on the
    points of plaquette.mesh(nq, shift): energies (nq, nq, n) and states
    (nq, nq, n, 2n) in the cell convention"""
    def __init__(self, swh, nq, shift):
        self.qs = plaquette.mesh(nq, shift)
        nq = self.qs.shape[0]
        self.nq = nq
        n = swh.n
        self.energies = np.zeros((nq, nq, n))
        self.states = np.zeros((nq, nq, n, 2*n), dtype=np.complex128)
        for i in range(nq):
            for j in range(nq):
                e, w = swh.solve(self.qs[i, j])
                self.energies[i, j], self.states[i, j] = e, w
    def gaps(self):
        """The smallest distance over the mesh of each band to the next
        one, (n-1,)"""
        return np.min(np.diff(self.energies, axis=2), axis=(0, 1))
    def fluxes(self, bands, positions):
        """The fluxes of the group bands (nq, nq) and the smallest overlap"""
        V = [[self.states[i, j][bands] for j in range(self.nq)]
             for i in range(self.nq)]
        return plaquette.mesh_berry_fluxes(V,
                metric=_metric(self.states.shape[3]//2), positions=positions)


def _group_gap(gaps, bands, nb):
    """The smallest gap of the group bands to the other bands"""
    out = np.inf
    if bands[0] > 0: out = min(out, gaps[bands[0]-1])
    if bands[-1] < nb-1: out = min(out, gaps[bands[-1]])
    return float(out)


def magnon_chern(swh, bands=(0,), nq=plaquette.NQ, shift=(0., 0.), tol=1e-6,
        full_output=False):
    """The Chern number of the group of magnon bands bands (counted from
    the lowest) of the SpinWaveHamiltonian swh, from the plaquette sum in
    the metric sigma_3. A group degenerate with another band at a point
    of the mesh, or a link overlap below tol, raises; full_output=True
    returns the plaquette.ModeChern record (bound is None, since a spin
    wave has no continuum)."""
    plaquette.require_2d(swh.geometry, "a magnon band")
    bands = plaquette.check_bands(bands)
    if bands[-1] >= swh.n:
        raise ValueError("bands %s asks for the band %d, but this spin model "
            "has %d magnon bands"%(bands, bands[-1], swh.n))
    m = SpinWaveMesh(swh, nq, shift)
    gap = _group_gap(m.gaps(), bands, swh.n)
    scale = max(1., float(np.max(m.energies)))
    if gap < 1e-8*scale:
        raise ValueError("the magnon bands %s are degenerate with another "
            "band at some point of the mesh (smallest gap %.2e), so they "
            "have no Chern number of their own; add the other band to the "
            "group (bands=) or move the mesh (shift=)"%(bands, gap))
    fluxes, worst = m.fluxes(bands, swh.positions)
    plaquette.check_overlap(worst, tol, m.nq, what="groups of magnon bands",
            detail=" (smallest gap on the mesh %.3g)"%gap)
    out = plaquette.ModeChern(fluxes, worst, m.qs, m.energies[:, :, bands],
            gap, None)
    if full_output: return out
    return out.chern


def curvature_derivative(swh, q):
    """The energies (n,) and the Berry curvature Omega_{q1 q2} (n,) of the
    positive bands at q, in the atomic convention, from the derivatives of
    M(q) (module docstring)"""
    es, ws = swh.solve(q, atomic=True, both=True)
    s = np.concatenate([np.ones(swh.n), -np.ones(swh.n)])
    d1, d2 = swh.dhk_atomic(q)
    V1 = np.conj(ws)@d1@ws.T # V1[n,m] = t_n^dag d_1 M t_m
    V2 = np.conj(ws)@d2@ws.T
    out = np.zeros(swh.n)
    for n in range(swh.n):
        dl = es[n] - es
        dl[n] = np.inf
        terms = s*(V1[n, :]*V2[:, n] - V2[n, :]*V1[:, n])/dl**2
        out[n] = np.real(1j*s[n]*np.sum(terms))
    return es[0:swh.n], out


# method= of thermal_hall: name -> what it is
_METHODS = {"plaquette": "the plaquette product on the mesh",
            "derivative": "the curvature from the derivatives of M(q)"}


def get_method_names():
    """Every value method= of thermal_hall accepts"""
    return sorted(_METHODS)


class ThermalHall():
    """kappa_xy of a set of bands, with what it rests on:

      T         the temperatures
      kappa     kappa_xy at each temperature, k_B = hbar = 1, per unit
                area of the layer (topologytk/thermalhall.py)
      kappa_T   kappa_xy / T, the dimensionless number
      chern     the Chern number of each band (the plaquette sum; with
                method="derivative" the integral of the curvature on the
                mesh, an integer only once the mesh resolves it)
      fluxes    (nb, nq, nq) the flux of each band on each plaquette
                ("plaquette") or Omega/nq^2 at each point ("derivative")
      energies  (nb, nq, nq) the energies on the points of the mesh
      qs        (nq, nq, 3) the points of the mesh
      gap       the smallest distance between two of the bands on the mesh
      method    the method"""
    def __init__(self, T, kappa, fluxes, energies, qs, gap, method):
        self.T = np.array(T, dtype=np.float64)
        self.kappa = np.array(kappa, dtype=np.float64)
        self.kappa_T = self.kappa/self.T
        self.fluxes = np.array(fluxes, dtype=np.float64)
        self.energies = np.array(energies, dtype=np.float64)
        self.chern = np.sum(self.fluxes, axis=(1, 2))/(2.*np.pi)
        self.qs = qs
        self.gap = float(gap)
        self.method = method


def _check_method(method):
    if method not in _METHODS:
        raise ValueError("unknown method %r of the thermal Hall "
            "conductivity; the accepted ones are %s"%(method,
            ", ".join(repr(m) for m in get_method_names())))


def thermal_hall(swh, T=1.0, nq=24, shift=(0., 0.), method="derivative",
        tol=1e-6, full_output=False):
    """The thermal Hall conductivity kappa_xy of the magnons of the
    SpinWaveHamiltonian swh at the temperatures T (a number or a list),
    in units k_B = hbar = 1 and per unit area of the layer, the formula of
    Matsumoto and Murakami in the metric sigma_3 and the atomic convention
    (topologytk/thermalhall.py). Every magnon band enters, and each one
    needs a gap to the others at every point of the mesh, since the
    curvature of a band is not defined at a touching point; the bands are
    solved once on the mesh, so a list of temperatures costs the same as
    one. method is one of get_method_names(): "derivative" converges
    exponentially with nq, to 1e-5 of the result at nq=24 for a Kitaev magnet,
    where "plaquette" has an error of 3% that falls as 1/nq^2. Returns
    kappa_xy, a number for a number T, or with full_output=True the
    ThermalHall record."""
    _check_method(method)
    T = thermalhall.check_temperatures(T)
    sign = thermalhall.orientation(swh.geometry)
    nb = swh.n
    if method == "plaquette":
        m = SpinWaveMesh(swh, nq, shift)
        qs, energies = m.qs, np.moveaxis(m.energies, 2, 0)
        gaps = m.gaps()
        gap = float(np.min(gaps)) if nb > 1 else np.inf
        scale = max(1., float(np.max(energies)))
        if gap < 1e-8*scale:
            raise ValueError("two magnon bands are degenerate at some point "
                "of the mesh (smallest gap %.2e), where the Berry curvature "
                "of a single band is not defined; the thermal Hall "
                "conductivity of touching bands is not built. Move the mesh "
                "(shift=) when the touching is at one point"%gap)
        fluxes = []
        for n in range(nb):
            f, worst = m.fluxes([n], swh.positions)
            plaquette.check_overlap(worst, tol, m.nq,
                    what="states of the magnon band %d"%n,
                    detail=" (smallest gap on the mesh %.3g)"%gap)
            fluxes.append(f)
        fluxes = np.array(fluxes)
        kappa = thermalhall.kappa_from_fluxes(fluxes, energies, T, sign=sign)
    else:
        qs = plaquette.mesh(nq, shift)
        nq = qs.shape[0]
        energies = np.zeros((nb, nq, nq))
        curv = np.zeros((nb, nq, nq))
        for i in range(nq):
            for j in range(nq):
                e, b = curvature_derivative(swh, qs[i, j])
                energies[:, i, j], curv[:, i, j] = e, b
        gap = float(np.min(np.diff(energies, axis=0))) if nb > 1 else np.inf
        scale = max(1., float(np.max(energies)))
        if gap < 1e-8*scale:
            raise ValueError("two magnon bands are degenerate at some point "
                "of the mesh (smallest gap %.2e), where the Berry curvature "
                "of a single band is not defined; move the mesh "
                "(shift=)"%gap)
        kappa = thermalhall.kappa_from_curvature(curv, energies, T,
                sign=sign)
        fluxes = curv/nq**2
    out = ThermalHall(T, kappa, fluxes, energies, qs, gap, method)
    if full_output: return out
    if len(T) == 1: return float(kappa[0])
    return kappa
