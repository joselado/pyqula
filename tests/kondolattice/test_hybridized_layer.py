"""A localized site on top of every site of a lattice, coupled to it with the
hybridization JK, gives the two bands e/2 +- sqrt(e^2/4 + JK^2) for every
band e of the lattice, in any dimension and at any height of the lattice. In
the cubic crystal the localized site falls on the conduction site of the next
cell, and the coupling still joins only the two sites of a pair."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.htk.eigenvectors import peigvalsh_bloch
from pyqula.specialhamiltonian import H2HFH, three_band_tmdc


def _check_weights(h, es, ws):
    """E f = JK c for each state, so its weights on the two sites have the
    ratio of E^2 to JK^2"""
    P = [np.array(h.get_operator(name).get_matrix().todense())
         for name in ("kondo_sites", "dispersive_electrons")]
    (wf, wc) = [np.sum(ws.conj()*(p@ws), axis=0).real for p in P]
    assert np.allclose(wf + wc, 1., atol=1e-10)
    assert np.allclose(0.3**2*wc, es**2*wf, atol=1e-10)


@pytest.mark.parametrize("lattice", [geometry.chain,
        geometry.honeycomb_lattice, geometry.cubic_lattice])
def test_the_bands_of_a_lattice_with_localized_sites_on_top(lattice):
    g = lattice()
    g.r[:, 2] += 2. # any height
    g.r2xyz()
    h = g.get_hamiltonian()
    h.add_zeeman([0.1, 0.2, 0.3])
    k = np.array([0.13, 0.21, 0.37])
    e = np.linalg.eigvalsh(h.get_hk_gen()(k))
    r = np.sqrt(e**2/4. + 0.3**2)
    hf = H2HFH(h, JK=0.3)
    (es, ws) = np.linalg.eigh(hf.get_dense().get_hk_gen()(k))
    assert np.allclose(es, np.sort([e/2. - r, e/2. + r], axis=None),
                       atol=1e-10)
    _check_weights(hf, es, ws)


@pytest.mark.parametrize("height", [1., 2.])
def test_a_matrix_supercell_of_a_stacked_lattice(height):
    """The cell of the supercell holds the pairs of the unit cell: the
    hybridization added to it gives the same bands, and its operators find
    the localized sites. At height 2 the localized site of a layer is
    halfway to the next layer, at the same distance from both"""
    g = geometry.square_lattice()
    g.a3 = np.array([0., 0., height])
    g.dimensionality = 3
    h = g.get_hamiltonian()
    M = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    k = np.array([0.13, 0.21, 0.37])
    e = np.linalg.eigvalsh(h.get_hk_gen()(k))
    r = np.sqrt(e**2/4. + 0.3**2)
    hf = H2HFH(h, JK=0.).get_supercell(M)
    hf.add_kondo(0.3)
    (es, ws) = np.linalg.eigh(hf.get_dense().get_hk_gen()(M@k))
    for ei in np.concatenate([e/2. - r, e/2. + r]):
        assert np.min(np.abs(es - ei)) < 1e-10
    _check_weights(hf, es, ws)


def test_every_orbital_has_its_own_localized_site():
    """In the three-band model of MoS2 the three d orbitals are sites at the
    same position. Each one is coupled only to its own localized site, so
    the bands are again e/2 +- sqrt(e^2/4 + JK^2) for every band e, also when
    the hybridization is added to a supercell. The hopping J also joins only
    equal orbitals, so every localized band has the dispersion of the
    triangular lattice"""
    h = three_band_tmdc("MoS2")
    M = np.array([[1, 1, 0], [-1, 2, 0], [0, 0, 1]])
    k = np.array([0.13, 0.21, 0.])
    e = np.linalg.eigvalsh(h.get_hk_gen()(k))
    r = np.sqrt(e**2/4. + 0.3**2)
    ref = np.sort([e/2. - r, e/2. + r], axis=None)
    es = np.linalg.eigvalsh(H2HFH(h, JK=0.3).get_dense().get_hk_gen()(k))
    assert np.allclose(es, ref, atol=1e-10)
    hf = H2HFH(h, JK=0.).get_supercell(M)
    hf.add_kondo(0.3)
    es = np.linalg.eigvalsh(hf.get_dense().get_hk_gen()(M@k))
    assert np.max(np.min(np.abs(es[:, None] - ref), axis=0)) < 1e-10
    hk = H2HFH(h, J=0.1).get_dense().get_hk_gen()
    n = len(e) # the localized sites come after the conduction ones
    (e0, ek) = [np.linalg.eigvalsh(hk(q)[n:, n:]) for q in (0.*k, k)]
    f = 2.*np.sum(np.cos(2.*np.pi*np.array([k[0], k[1], k[0] + k[1]])))
    assert np.allclose(ek - e0, 0.1*(f - 6.), atol=1e-10)


def test_the_hamiltonian_of_the_caller_stays_spinless():
    """H2HFH returns a new Hamiltonian, so the bands computed afterwards from
    the one it was given are the same"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    k = [0.13, 0.21, 0.]
    e = np.linalg.eigvalsh(h.get_hk_gen()(k))
    H2HFH(h, JK=0.3, J=0.1)
    es = np.linalg.eigvalsh(h.get_hk_gen()(k))
    assert len(es) == 2 and np.allclose(es, e, atol=1e-12)


def test_the_localized_layer_is_half_filled():
    """On the triangular lattice, which has no particle-hole symmetry, the
    localized sites hold one electron each without hybridization, counted on
    a k-mesh with no point in common with the one of the model"""
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_onsite(100.) # the conduction band is empty
    n = 150
    ks = [[(i + .5)/n, (j + .5)/n, 0.] for i in range(n) for j in range(n)]
    es = peigvalsh_bloch(H2HFH(h, J=1.).get_dense().get_hk_gen(), ks)
    assert abs(np.sum(es < 0.)/n**2 - 1.) < 1e-2
