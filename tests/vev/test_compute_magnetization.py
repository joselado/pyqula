"""magnetism.compute_magnetization against the operator route spectrum.ev.

The two read the same density matrix in different ways: one takes the
spin components from its 2x2 blocks site by site, the other traces it
against the Pauli matrices. In `/2..real` the `.real` was bound to the
literal 2, so mz came out complex while mx and my were real.
"""
import numpy as np

from pyqula import geometry, magnetism, spectrum


def test_magnetization_is_real_and_matches_the_pauli_expectation_values():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange([0.2,-0.3,0.4]) # tilted, so all three components are on
    h.add_rashba(0.2)
    h.add_sublattice_imbalance(0.3)
    m = magnetism.compute_magnetization(h,nk=6)
    for name,mi in zip(["sx","sy","sz"],m):
        assert np.isrealobj(mi)
        sigma = h.get_operator(name).matrix
        total = spectrum.ev(h,operator=[sigma],nk=6)[0]
        assert abs(total.imag) < 1e-10
        # the magnetization is S = sigma/2
        assert abs(np.sum(mi) - total.real/2.) < 1e-10


def test_magnetization_of_a_superconductor_is_the_sum_over_bdg_states():
    """With pairing, <c^dag_a c_b> is the sum over the Bogoliubov-de Gennes
    states of negative energy of their electron components, the first two
    of the four of every site, and an electron counts once"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange([0.2,-0.3,0.4])
    h.add_rashba(0.2)
    h.add_sublattice_imbalance(0.3)
    h.add_onsite(0.4)
    h.add_swave(0.3)
    m = np.array(magnetism.compute_magnetization(h,nk=6))
    pauli = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    hk,ks = h.get_hk_gen(),h.geometry.get_kmesh(nk=6)
    ref = np.zeros((3,2))
    for k in ks:
        e,v = np.linalg.eigh(np.asarray(hk(k)))
        for i in range(2):
            w = v[4*i:4*i+2,e<0.] # electron up and down of the site
            ref[:,i] += np.einsum("an,cab,bn->c",w.conj(),pauli,w).real/2.
    ref /= len(ks)
    assert np.min(np.abs(ref)) > 1e-3 # every component of both sites
    assert np.max(np.abs(m - ref)) < 1e-8
