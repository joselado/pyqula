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
