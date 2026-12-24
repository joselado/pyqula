"""Junctions whose hoppings reach beyond the neighboring cell. The oracle
is the matching of waves: on a chain with one site per cell the wave
lambda^n solves E = sum_d t_d lambda^d, so on each side of the scatterer
psi is a sum of the four solutions, and the transmission follows from a
linear system on a few sites, with no Green's function and no layers."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures

E = 0.3
IMPURITY = [0.8, -0.5, 0.3, 1.1] # onsite energies of the central region


def _waves(e, t0, t1, t2):
    """The solutions of the clean chain that leave the scatterer to the
    right (propagating or decaying), those that come from the left, and
    the group velocity of the propagating ones"""
    ts = {0: t0, 1: t1, 2: t2, -1: np.conjugate(t1), -2: np.conjugate(t2)}
    poly = [ts[2], ts[1], ts[0]-e, ts[-1], ts[-2]] # sum_d t_d lambda^(d+2)
    right, left = [], []
    for lam in np.roots(poly):
        v = np.real(1j*sum(n*t*lam**n for (n, t) in ts.items()))
        if abs(abs(lam)-1.)<1e-6: # propagating
            (right if v>0 else left).append((lam, abs(v)))
        else: (right if abs(lam)<1. else left).append((lam, 0.))
    return ts, right, left


def transmission(e, t0, t1, t2, eps):
    """The total transmission through the onsite energies eps, summed over
    the propagating waves that come from the left"""
    ts, right, left = _waves(e, t0, t1, t2)
    n = len(eps)
    # psi = incoming + left waves for sites <0 and right waves for sites
    # >=n; unknowns: 2 left amplitudes, n sites, 2 right amplitudes
    def expand(i): # psi_i as a row of the unknowns
        row = np.zeros(n+4, dtype=complex)
        if i<0: row[0:2] = [lam**i for (lam, v) in left]
        elif i<n: row[2+i] = 1.
        else: row[n+2:] = [lam**(i-n) for (lam, v) in right]
        return row
    out = 0.
    for (lam0, v0) in right: # the incoming waves move to the right
        if v0==0.: continue
        inc = lambda i: lam0**i if i<0 else 0.
        a, b = [], []
        for i in range(-2, n+2): # the equations that see the scatterer
            on = eps[i] if 0<=i<n else 0.
            row = (on-e)*expand(i)
            rhs = -(on-e)*inc(i)
            for (d, t) in ts.items():
                row = row + t*expand(i+d)
                rhs = rhs - t*inc(i+d)
            a.append(row); b.append(rhs)
        x = np.linalg.solve(np.array(a), np.array(b))
        out += sum(v*abs(c)**2/v0 for ((lam, v), c) in zip(right, x[n+2:]))
    return out


def _chain(t0, t1, t2):
    h = geometry.chain().get_hamiltonian(has_spin=False, tij=[1., 1.])
    h = h.get_multicell()
    h.intra = h.intra*0. + t0
    ts = {1: t1, 2: t2, -1: np.conjugate(t1), -2: np.conjugate(t2)}
    for t in h.hopping: t.m = t.m*0. + ts[int(t.dir[0])]
    return h


def _with_impurities(h, ns):
    """The supercell ns of h with the energies of IMPURITY on its layers"""
    hc = h.get_supercell(ns).get_dense()
    hc.intra = np.array(hc.intra) + np.diag(IMPURITY)
    return hc


def test_a_scatterer_on_a_chain_with_complex_second_neighbor_hopping():
    """With one and with two open channels"""
    t = (0.1, 1., 0.6*np.exp(0.7j))
    h = _chain(*t)
    ht = heterostructures.build(h, h, central=[_with_impurities(h, 4)])
    ht.delta = 1e-9
    ts = []
    for e in [-0.5, 1.5]:
        ts.append(transmission(e, *t, IMPURITY))
        assert np.isclose(ht.landauer(energy=e), ts[-1], atol=1e-6)
        assert np.isclose(ht.didv(energy=e), ts[-1], atol=1e-6)
    assert np.isclose(transmission(-0.5, *t, [0.]), 2.) # two channels
    assert max(ts)<0.8 # not a trivial limit


def test_a_2d_junction_with_long_range_hoppings():
    """The square lattice with hoppings up to the third neighbor is, at the
    transverse momentum k, a chain with the onsite energy and the first
    hopping dressed by k, and the average is per transverse unit cell"""
    (t1, t2, t3) = (1., 0.3, 0.2)
    h = geometry.square_lattice().get_hamiltonian(has_spin=False,
                                                  tij=[t1, t2, t3])
    ht = heterostructures.build(h, h, central=[_with_impurities(h, (1, 4))])
    ht.delta = 1e-9
    nk = 5
    exact = []
    for k in 2*np.pi*np.arange(nk)/nk:
        exact.append(transmission(E, 2*t1*np.cos(k)+2*t3*np.cos(2*k),
                                  t1+2*t2*np.cos(k), t3, IMPURITY))
    assert np.isclose(ht.landauer(energy=E, nk=nk), np.mean(exact), atol=1e-6)
    assert np.isclose(ht.didv(energy=E, nk=nk), np.mean(exact), atol=1e-6)


def test_a_1d_lead_on_a_2d_one_with_long_range_hoppings():
    """The 2D lead enters by the Green's function of one site, a sum over
    its Bloch states"""
    delta = 0.1
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    h2 = geometry.square_lattice().get_hamiltonian(has_spin=False,
                                                   tij=[1., 0.3, 0.2])
    ks = 2*np.pi*np.arange(300)/300
    (kx, ky) = np.meshgrid(ks, ks)
    ek = 2*(np.cos(kx)+np.cos(ky)) + 4*0.3*np.cos(kx)*np.cos(ky) \
            + 2*0.2*(np.cos(2*kx)+np.cos(2*ky))
    z = E + 1j*delta
    sr = np.mean(1./(z-ek)) # the hopping between the two leads is 1
    sl = (z - 1j*np.sqrt(4.-z**2))/2. # and the one of the 1D lead
    exact = 4*sl.imag*sr.imag/abs(z-sl-sr)**2
    ht = heterostructures.build(h1, h2)
    assert np.isclose(ht.landauer(energy=E, delta=delta), exact, rtol=2e-3)


def test_a_central_region_that_is_no_multiple_of_the_layer_is_refused():
    """Three cells do not hold a whole number of layers of two cells, and
    in the 2x2 cell of a 2D lattice the cells across the junction would be
    taken as layers along it"""
    h = _chain(0., 1., 0.6)
    with pytest.raises(ValueError, match="get_supercell"):
        heterostructures.build(h, h, central=[h.get_supercell(3)])
    h = geometry.square_lattice().get_hamiltonian(has_spin=False,
                                                  tij=[1., 0.3, 0.2])
    with pytest.raises(ValueError, match="across the junction"):
        heterostructures.build(h, h, central=[h.get_supercell(2)])
    with pytest.raises(ValueError, match="across the junction"):
        heterostructures.build(h, h,
                central=[h.get_supercell([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])])


def test_a_central_cell_of_another_lattice():
    """A honeycomb cell between triangular leads has a longer first lattice
    vector, and it is no supercell of the lead. At the transverse momentum
    k its two sites are two slices, coupled by its Bloch phases"""
    (e, mu, nk) = (0.2, 0.3, 5)
    lead = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    lead.add_onsite(mu)
    hc = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    ht = heterostructures.build(lead, lead, central=[hc])
    ht.delta = 1e-9
    def chain(h, k): # onsite and hopping of the chain along a2, by hand
        (ons, hop) = (np.array(h.intra, dtype=complex), 0.*h.intra+0j)
        for t in h.get_multicell().hopping:
            m = np.array(t.m)*np.exp(2j*np.pi*k*t.dir[0])
            if t.dir[1]==0: ons = ons + m
            if t.dir[1]==1: hop = hop + m
        return ons, hop
    exact = []
    for k in np.arange(nk)/nk:
        (e0, t) = [m[0, 0] for m in chain(lead, k)]
        ons = chain(hc, k)[0]
        x = (e-e0)/(2*abs(t)) + 0j
        # the surface Green's function of the chain, times |t|^2
        s = abs(t)*(x - (np.sign(x.real)*np.sqrt(x*x-1) if abs(x)>1
                         else 1j*np.sqrt(1-x*x)))
        g = np.linalg.inv(e*np.identity(2) - ons - s*np.identity(2))
        exact.append(4*s.imag**2*abs(g[1, 0])**2)
    assert np.isclose(ht.landauer(energy=e, nk=nk), np.mean(exact), atol=1e-6)
    assert np.mean(exact)>0.1
