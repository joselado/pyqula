import numpy as np
import pytest
from scipy.optimize import brentq

from pyqula import algebra
from pyqula import embedding
from pyqula import geometry


def _dimer_chain(V):
    """The infinite gapped chain of two sites per cell, with the onsite V
    added on one site of one cell"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    m = np.array(h.intra)
    m[0, 0] += V
    return h, embedding.Embedding(h, m=m)


def test_ingap_state_of_an_impurity():
    """An attractive impurity on the site of the empty band binds a state
    in the gap, at the energy of the level of a long ring with the same
    impurity. A repulsive one binds none, and there is no energy to
    return"""
    V = -1.5
    h, eb = _dimer_chain(V)
    hr = h.get_supercell(101)
    m = algebra.todense(hr.get_hk_gen()([0., 0., 0.]))
    m[0, 0] += V
    es = np.linalg.eigvalsh(m)
    e0 = es[np.argmin(np.abs(es))]
    assert abs(e0) < 0.4 # a state inside the gap
    assert abs(eb.get_energy_ingap_state() - e0) < 2e-3
    with pytest.raises(ValueError, match="in-gap"):
        _dimer_chain(2.)[1].get_energy_ingap_state()


def test_the_ingap_state_is_the_highest_peak_of_two():
    """Two different impurities in one defect cell give two levels in the gap,
    and the energy returned is the one with the larger DOS in the cell, not
    the one next to zero or the first one found. The levels are the ones of a
    ring with the same two impurities, and the DOS of each its weight on
    the defect cell"""
    V = -1.5
    h = _dimer_chain(0.)[0].get_supercell(8).get_dense()
    n = h.intra.shape[0]
    d = np.zeros(n)
    (d[0], d[8]) = (V, 0.8*V)
    eb = embedding.Embedding(h, m=np.array(h.intra)+np.diag(d))
    m = algebra.todense(h.get_supercell(11).get_hk_gen()([0., 0., 0.]))
    m[:n, :n] += np.diag(d)
    (es, vs) = np.linalg.eigh(m)
    inds = np.where(np.abs(es) < 0.4)[0]
    assert len(inds) == 2
    weights = np.sum(np.abs(vs[:n, inds])**2, axis=0)
    e0 = es[inds[np.argmax(weights)]]
    assert np.argmin(np.abs(es[inds])) != np.argmax(weights)
    assert abs(eb.get_energy_ingap_state() - e0) < 5e-3


@pytest.mark.parametrize("J", [1.96, 2.04, 2.02238])
def test_the_shiba_state_crosses_zero_at_one_exchange_only(J):
    """A site with an exchange J on a half-filled chain with a pairing D has
    two levels at E and -E, with J^2 (D-E)/(D+E) = 4 + D^2 - E^2, and E is
    zero only at J = sqrt(4+D^2) = 2.0224. At both sides of it the two levels
    are closer than the broadening of the first search, and they are still
    two, of which the negative one is returned. At the last J, E is 8e-7"""
    D = 0.3
    h = geometry.chain().get_hamiltonian()
    h.add_swave(D)
    hd = h.copy()
    hd.add_exchange([0., 0., J])
    e = brentq(lambda E: J**2*(D-E) - (4.+D**2-E**2)*(D+E), -0.29, 0.29,
            xtol=1e-14)
    assert 1e-7 < abs(e) < 1e-2
    e0 = embedding.Embedding(h, m=hd).get_energy_ingap_state()
    assert abs(e0 + abs(e)) < 1e-9


def test_the_ingap_state_is_the_closest_of_two_levels_of_the_same_height():
    """A level of an impurity split by a weak field into two that are not
    symmetric around zero, at 2.4e-4 and -8e-5. The level of each spin is
    the solution of 1 = V g(E) with g the Green's function of the crystal on
    the site of the impurity, a sum over a k-mesh. The one closest to zero
    is returned"""
    h = geometry.bichain().get_hamiltonian(has_spin=True)
    h.add_sublattice_imbalance(0.5)
    f2 = 2. + 2.*np.cos(2.*np.pi*np.arange(4000)/4000) # |f_k|^2, t=1
    m0 = h.intra[0, 0].real # the mass on this site
    g = lambda E: np.mean((E+m0)/(E**2-m0**2-f2))
    Vs = [1./g(E) for E in (2.4e-4, -8e-5)] # potential of each spin
    m = np.array(h.intra) + np.diag([Vs[0], Vs[1], 0., 0.])
    e0 = embedding.Embedding(h, m=m).get_energy_ingap_state()
    assert abs(e0 + 8e-5) < 1e-9


def test_the_shiba_state_of_a_square_lattice():
    """A site with an exchange J in a square lattice with a pairing D. The
    levels are the zeros of det(1 - J g(E)), with g the Green's function of
    one site in the electron-hole space of one spin, a sum over a k-mesh,
    which converges exponentially inside the gap"""
    (D, J) = (0.4, 3.)
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(1.)
    h.add_swave(D)
    hd = h.copy()
    hd.add_exchange([0., 0., J])
    c = 2.*np.cos(2.*np.pi*np.arange(400)/400)
    ek = 1. + c[:, None] + c[None, :]
    def det(E):
        d = E**2 - ek**2 - D**2
        g = [[np.mean((E+ek)/d), np.mean(D/d)],
                [np.mean(D/d), np.mean((E-ek)/d)]]
        return np.linalg.det(np.identity(2) - J*np.array(g))
    e = brentq(det, -0.37, 0.37, xtol=1e-13)
    e0 = embedding.Embedding(h, m=hd).get_energy_ingap_state()
    assert abs(e0 + abs(e)) < 1e-8


def _pristine_chain():
    """The chain with a cell of three dimers, and a function that gives its
    DOS at one k-point, one Lorentzian per band, at two energies"""
    h = geometry.bichain().get_supercell(3).get_hamiltonian(has_spin=False)
    (energies, delta) = (np.array([-0.5, 0.3]), 0.1)
    def kdos(k):
        es = np.linalg.eigvalsh(algebra.todense(h.get_hk_gen()(k)))
        return np.sum(delta/np.pi/((energies[:, None]-es)**2+delta**2), axis=1)
    return h, dict(energies=energies, delta=delta), kdos


def test_the_dos_file_of_the_embedding_maps_counts_every_site():
    """The DOS written next to the maps of an embedding without a defect is
    the one of the six bands of the cell"""
    (h, kw, kdos) = _pristine_chain()
    embedding.Embedding(h).multildos(write=True, **kw)
    dos = np.loadtxt("MULTILDOS/DOS.OUT")[:, 1]
    ref = np.mean([kdos([k, 0., 0.]) for k in np.arange(400)/400], axis=0)
    assert np.max(np.abs(dos-ref)) < 1e-3*np.max(ref)


def test_the_kdos_of_an_embedded_hamiltonian_is_one_lorentzian_per_band():
    """Without a selfenergy, a Lorentzian of unit area for each band"""
    (h, kw, kdos) = _pristine_chain()
    k = [0.13, 0., 0.]
    d = embedding.embed_hamiltonian(h).get_kdos(kpath=[k], write=False,
            **kw)[2]
    assert np.max(np.abs(d-kdos(k))) < 1e-8
