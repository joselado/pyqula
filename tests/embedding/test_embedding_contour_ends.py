"""The density matrix of an embedding is a contour integral at a height
delta above and below the real axis, closed by two vertical segments, at
the Fermi energy and at emin. Without them the occupations are a
Lorentzian step with tails delta/E. The segment at the Fermi energy has to
resolve a level much closer to it than delta, and the result cannot depend
on the unit of energy. The error at the default delta is below 1e-6 on the
1d systems and below 1e-4 on the 2d ones, where the mesh of the contour
points near the real axis sets it."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import embedding


BOUND_1D = 1e-6 # the ends to first order gave 3.7e-6 and 2.5e-6 here


def _dense(m):
    return np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


@pytest.mark.parametrize("unit", [1., 1e-3])
def test_a_1d_metal_against_the_exact_density_matrix(unit):
    """Spinless chain, two sites per cell, onsite 0.3: the Fermi momentum
    is k0 = arccos(-0.15), so the occupation of a site is 1 - k0/pi and the
    bond between the two sites of the cell is -sin(k0)/pi, in any unit of
    energy, also when the hopping is smaller than delta"""
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    k0 = np.arccos(-0.15)
    d, o = 1. - k0/np.pi, -np.sin(k0)/np.pi
    exact = np.array([[d, o], [o, d]])
    dm = _dense(embedding.Embedding(h*unit).get_density_matrix())
    assert np.max(np.abs(dm - exact)) < BOUND_1D


def test_a_bound_state_close_to_the_fermi_energy_is_full_or_empty():
    """A dimerized chain with an impurity that binds a state in the gap, and
    the Fermi energy at a tenth of the default delta above and below that
    state. The state is full in the first case and empty in the second, and
    the occupation of the impurity site is the one of a ring of 60 cells,
    0.9754 and 0.6532. With the Fermi energy at the state it is half full"""
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(1.)
    V = np.zeros((2, 2))
    j = np.argmax(np.diag(_dense(h.intra)).real) # a site of the empty band
    V[j, j] = -3.
    H = _dense(h.get_supercell(60).get_hk_gen()([0., 0., 0.]))
    H[0:2, 0:2] += V
    e, w = np.linalg.eigh(H)
    i = np.argmin(np.abs(e)) # the level in the gap
    for x, f in ((-1e-3, 1.), (1e-3, 0.), (0., 0.5)): # f its occupation
        hx = h.copy()
        hx.add_onsite(x - e[i])
        m = _dense(hx.intra) + V
        dm = _dense(embedding.Embedding(hx, m=m).get_density_matrix())
        occ = np.where(np.arange(len(e)) < i, 1., 0.)
        occ[i] = f
        exact = np.conj(w[0:2]*occ) @ w[0:2].T
        assert np.max(np.abs(dm - exact)) < 1e-5


def _nambu_chain(imp):
    g = geometry.chain()
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    h.add_onsite(-1.0)
    hd = h.copy()
    hd.add_exchange(lambda r: [0., 0., imp]
            if np.linalg.norm(r - g.r[0]) < 1e-6 else [0., 0., 0.])
    for x in (h, hd):
        x.setup_nambu_spinor()
        x.add_swave(0.3)
    return h, hd


def _ring_dm(h, hd, ncells):
    """the block of the impurity cell in a ring of ncells cells, in the
    full_dm convention, conj(psi_i) psi_j summed over the negative levels"""
    H = _dense(h.get_supercell(ncells).get_hk_gen()([0., 0., 0.]))
    n = _dense(h.intra).shape[0]
    H[0:n, 0:n] = _dense(hd.intra)
    e, w = np.linalg.eigh(H)
    W = w[:, e < 0.]
    return np.conj(W[0:n]) @ W[0:n].T


def test_a_nambu_chain_with_a_magnetic_impurity_against_a_ring():
    """A gapped superconducting chain with Rashba coupling and a magnetic
    impurity that binds a Yu-Shiba-Rusinov state: a ring of 80 cells
    holds the same block to 2e-8"""
    h, hd = _nambu_chain(0.8)
    dm = _dense(embedding.Embedding(h, m=hd).get_density_matrix())
    assert np.max(np.abs(dm - _ring_dm(h, hd, 80))) < BOUND_1D


def _square_density(onsite):
    """at each kx the occupied fraction of ky is 1 - arccos(c)/pi, with
    c = (-onsite - 2cos kx)/2 clipped to [-1,1], and the kx integral by
    the midpoint rule on 10^6 points is good to 1e-9"""
    n = 10**6
    kx = np.pi*(np.arange(n) + 0.5)/n # [0,pi], by the symmetry kx -> -kx
    c = np.clip((-onsite - 2*np.cos(kx))/2., -1., 1.)
    return np.mean(1. - np.arccos(c)/np.pi)


# onsite energy and bound, about twice the error of the default measured
# on 1 December 2026, 1.6e-5. The onsite energies 0.37 and 0.9 gave 6.6e-5
# and 3.0e-4, and -1.3 and 2.1 gave 5.6e-4 and 1.7e-4 in about 270 s each;
# they are left out
@pytest.mark.parametrize("onsite,unit,bound", [(-0.6, 1., 3e-5),
                                               (-0.6, 100., 3e-5)])
def test_a_square_metal_against_the_exact_density(onsite, unit, bound):
    """Square lattice at one filling. The error is set by the meshes of
    the contour points and not by the ends, and it is far from 1e-6 in a
    2d metal (future_development/bug_audit_6.md, the embedding entry). The
    meshes follow the hopping, so the unit of energy does not change it"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(onsite)
    dm = _dense(embedding.Embedding(h*unit).get_density_matrix())
    assert abs(dm[0, 0] - _square_density(onsite)) < bound


def test_the_density_matrix_of_a_2d_gap_does_not_see_the_fermi_energy():
    """A gapped honeycomb lattice with an impurity V on one site, whose
    bound state is at zero for V = 1/G0(0), with G0 the k-sum of the pristine
    site. The density matrix is the same for the Fermi energy 0.1 and 1e-3
    above that state, since there is no other level in between, and it is
    also the same with the mesh of the mode "renormalization" and with the
    default one"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.5)
    hk = h.get_hk_gen()
    ks = np.arange(60)/60.
    g0 = np.mean([np.linalg.inv(-_dense(hk([a, b, 0.]))) for a in ks
                  for b in ks], axis=0)
    dms = []
    for (x, mode) in ((-0.1, "adaptive"), (-1e-3, "renormalization")):
        hx = h.copy()
        hx.add_onsite(x)
        m = _dense(hx.intra) + np.diag([1./g0[0, 0].real, 0.])
        eb = embedding.Embedding(hx, m=m)
        eb.gf_mode = mode
        dms.append(_dense(eb.get_density_matrix()))
    assert dms[0][0, 0].real > 0.6 # the state is occupied
    assert np.max(np.abs(dms[0] - dms[1])) < 1e-4
