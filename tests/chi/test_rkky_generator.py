"""Tests for chitk.magneticresponse.rkky_generator.

The coupling is J_ij(R) = -chi_ij(R), with chi the static spin response of
one spin species at temperature T, taken as a Matsubara sum. It is checked
against the double sum over pairs of states written out directly, with the
exact weight f'(e) of a degenerate pair, and it must converge in the mesh
at a fixed temperature: the old routine tied its smearing to the mesh,
delta=1/nk, so it never converged."""
import numpy as np
import pytest

from pyqula import algebra, geometry
from pyqula.chitk.localspinchi import is_spin_degenerate
from pyqula.chitk.magneticresponse import rkky_generator
from pyqula.rkky import rkky_map


def _model():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_onsite(0.2)
    return h


def _rkky_reference(h, R, ii, jj, nk, T):
    """The double sum over the pairs of states (a,b) of the mesh,
    -(1/N_k^2) sum e^{i(k_a-k_b).R} psi_a(i) psi_a*(j) psi_b(j) psi_b*(i)
    (f_a-f_b)/(e_a-e_b), with f'(e_a) for a degenerate pair"""
    h = h.copy()
    h.remove_spin()
    es, ws, ks = h.get_eigenvectors(kpoints=True, nk=nk)
    es, ws, ks = np.array(es), np.array(ws), np.array(ks)
    phis = np.array([h.geometry.bloch_phase(np.array(R), k) for k in ks])
    a = phis*ws[:, ii]*np.conjugate(ws[:, jj])
    b = np.conjugate(phis)*ws[:, jj]*np.conjugate(ws[:, ii])
    f = 1./(1. + np.exp(es/T))
    de = es[:, None] - es[None, :]
    deg = np.abs(de) < 1e-9
    F = np.where(deg, -f[:, None]*(1. - f[:, None])/T,
                 (f[:, None] - f[None, :])/np.where(deg, 1., de))
    nkt = len(es)/len(h.geometry.r)
    return -(a@F@b).real/nkt**2


@pytest.mark.parametrize("T", [0.05])
def test_rkky_generator_matches_the_double_sum(T):
    """Several R and site pairs of a spinful honeycomb lattice away from
    half filling"""
    h = _model()
    nk = 8
    get = rkky_generator(h, T=T, nk=nk)
    for R in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -2, 0]):
        for (ii, jj) in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            ref = _rkky_reference(h, R, ii, jj, nk, T)
            assert abs(get(R, ii, jj) - ref) < 1e-8*abs(ref) + 1e-12, R


def test_linear_response_needs_a_host_with_equal_spins():
    """The sum over one spin species is the coupling only when the two are
    the same. An exchange field or a spin-orbit coupling is refused, and
    the residual moment that a loop leaves in a nonmagnetic state is not
    one: at half filling the mean field of U is a constant, so the coupling
    is the one of the free electrons"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    free = rkky_generator(h, nk=12)([1, 0, 0], 0, 0)
    for add in (lambda h1: h1.add_zeeman([0.3, 0., 0.]),
                lambda h1: h1.add_rashba(0.3)):
        h1 = h.copy()
        add(h1)
        with pytest.raises(NotImplementedError):
            rkky_generator(h1, nk=12)
    np.random.seed(1)  # the random guess of the loop
    hmf = h.get_mean_field_hamiltonian(U=1.5, filling=0.5, nk=8, mf="random")
    assert not is_spin_degenerate(hmf)  # the residual moment is there
    assert abs(rkky_generator(hmf, nk=12)([1, 0, 0], 0, 0) - free) < 1e-6


def test_rkky_sign_rule_of_a_bipartite_lattice():
    """At half filling the coupling is ferromagnetic (positive) within a
    sublattice and antiferromagnetic (negative) between the two"""
    h = geometry.chain().get_hamiltonian()
    get = rkky_generator(h, nk=200)
    js = np.array([get([d, 0, 0], 0, 0) for d in range(1, 8)])
    assert np.all(js[0::2] < 0.) and np.all(js[1::2] > 0.)


def test_rkky_pair_against_the_finite_difference_of_a_supercell():
    """J(R,ii,jj) is minus the change of the density on site ii of the cell
    at R per unit of a potential on site jj of the cell at the origin. A
    6x6 supercell at Gamma holds the states of the nk=6 mesh"""
    T, nk, dv = 0.3, 6, 1e-3
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    g = h.geometry
    hs = h.get_supercell(nk)
    rs, H0 = hs.geometry.r, algebra.todense(hs.get_hk_gen()([0., 0., 0.]))
    lat = np.array([hs.geometry.a1, hs.geometry.a2])

    def site(r):  # the site of the supercell equivalent to the position r
        d = (rs - r)@np.linalg.pinv(lat)
        return np.argmin(np.linalg.norm((d - np.round(d))@lat, axis=1))

    def density(v):  # density with a potential v on site jj of the origin
        H = H0.copy()
        H[0, 0] += v
        es, ws = np.linalg.eigh(H)
        return (np.abs(ws)**2)@(1./(1. + np.exp(es/T)))
    dn = (density(dv) - density(-dv))/(2.*dv)
    get = rkky_generator(h, T=T, nk=nk)
    for R in ([1, 0, 0], [-1, 0, 0]):  # not the same distance
        i = site(rs[0] + g.r[1] - g.r[0] + R[0]*g.a1)
        assert abs(get(R, 1, 0) + dn[i]) < 1e-6


def test_total_energy_map_follows_the_linear_response():
    """The map of total energies puts every coupling at the position of its
    pair of sites: at each distance the couplings are the same, by the
    symmetry of the honeycomb lattice, and close to the linear response"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    pm = rkky_map(h, n=1, mode="pm", nk=2, fsuper=6)
    lr = rkky_map(h, n=1, mode="LR", nk=24)
    assert np.allclose(pm[:, 0:3], lr[:, 0:3])
    d = np.linalg.norm(pm[:, 0:3], axis=1)
    for di in (1., np.sqrt(7.)):
        js = pm[np.abs(d - di) < 1e-3, 3]
        assert len(js) > 1 and np.ptp(js) < 1e-6
    assert np.max(np.abs(pm[:, 3] - lr[:, 3])) < 4e-3


def _two_orbital_chain():
    """Two different orbitals at every site of a chain, coupled in the same
    site and between neighbors: as two sites at one position, and as a chain
    of one site per cell with 2x2 matrices"""
    from pyqula.multihopping import MultiHopping
    m0 = np.array([[0.3, 0.2], [0.2, -0.4]], dtype=complex)
    m1 = np.array([[1., 0.3], [-0.1, 0.6]], dtype=complex)
    d = {(0, 0, 0): m0, (1, 0, 0): m1, (-1, 0, 0): m1.T}
    out = []
    for m in (1, 2):
        g = geometry.chain()
        g.x, g.y, g.z = np.zeros(m), np.zeros(m), np.zeros(m)
        g.has_sublattice = False
        g.xyz2r()
        h = g.get_hamiltonian(has_spin=False, is_multicell=True,
                              tij=lambda r1, r2: 0.)
        h.set_multihopping(MultiHopping(d))
        out.append(h)
    return out


def test_the_coupling_with_several_orbitals_per_site():
    """The linear response does not depend on whether two orbitals are
    written as two sites or as one site with a 2x2 matrix"""
    one, two = [rkky_generator(h, T=0.2, nk=12) for h in _two_orbital_chain()]
    for (ii, jj) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        ref = two([1, 0, 0], ii, jj)
        assert abs(ref) > 1e-3
        assert abs(one([1, 0, 0], ii, jj) - ref) < 1e-10


def test_total_energy_map_of_decoupled_orbitals():
    """Two orbitals at each site of a chain with no hopping between them:
    each one has the coupling of the chain of one orbital, and there is none
    between the two"""
    from pyqula.multihopping import MultiHopping
    h = _two_orbital_chain()[1]
    one = np.identity(2, dtype=complex)
    h.set_multihopping(MultiHopping({(0, 0, 0): 0.4*one, (1, 0, 0): one,
                                     (-1, 0, 0): one}))
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    h1.add_onsite(0.4)
    ref = rkky_map(h1, n=1, mode="pm", nk=4, fsuper=5)
    out = rkky_map(h, n=1, mode="pm", nk=4, fsuper=5)
    x = np.round(out[:, 0]).astype(int)
    assert np.sum(x == 0) == 1 # the two orbitals of the reference site
    for (d, j) in zip(np.round(ref[:, 0]).astype(int), ref[:, 3]):
        js = out[x == d, 3]
        assert abs(j) > 1e-2
        assert np.allclose(js, [j, 0.], atol=1e-8)
    assert abs(out[x == 0, 3][0]) < 1e-8


def test_total_energy_map_of_a_finite_system():
    """A finite chain with a gap between its levels has the coupling of the
    linear response from the total energies too, for a small field"""
    g = geometry.chain(4)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    h.add_onsite([0.5, -0.5, 0.5, -0.5])
    pm = rkky_map(h, n=1, mode="pm", dj=0.01)
    lr = rkky_map(h, n=1, mode="LR", T=0.01)
    assert np.max(np.abs(lr[:, 3])) > 0.1
    assert np.max(np.abs(pm - lr)) < 1e-5
