"""The quantities whose formula takes one orthogonal set of eigenstates
refuse a Hamiltonian with gain and loss. A Hermitian solver reads the real
part of the diagonal, so they would return the numbers of the Hamiltonian
without the gain and the loss, with nothing said."""

import numpy as np
import pytest

from pyqula import geometry


def _chain(gain):
    g = geometry.bichain()
    h = g.get_hamiltonian(has_spin=False, non_hermitian=gain != 0.)
    h.add_onsite(lambda r: (0.3 + 1j*gain)*np.sign(r[0]))
    return h


def _quantities(h):
    return [lambda: h.get_gap(),
            lambda: h.get_bandwidth(),
            lambda: h.get_optical_conductivity(energies=[2.5], nk=4, T=0.05),
            lambda: h.get_optical_conductivity(energies=[2.5], nk=4, T=0.05,
                                               integration="kpm", delta=0.5),
            lambda: h.get_sum_rule_weight(nk=4, T=0.05),
            lambda: h.get_drude_weight(nk=4, T=0.05),
            lambda: h.get_shg_conductivity(energies=[2.5], nk=4, T=0.05),
            lambda: h.get_nonlinear_conductivity(energies=[2.5], nk=4,
                                                 T=0.05),
            lambda: h.get_injection_current(energies=[2.5], nk=4, T=0.05),
            lambda: h.get_shift_current(energies=[2.5], nk=4, T=0.05),
            lambda: h.get_entanglement_entropy(nsuper=4),
            lambda: h.get_topological_invariant(nk=10),
            lambda: h.get_quantum_metric(k=[0.13, 0., 0.]),
            lambda: h.get_exciton_energies(V=np.zeros((2, 2)), nk=4)]


def test_gain_and_loss_is_refused():
    for f in _quantities(_chain(0.)):
        f()  # the Hermitian chain has them all
    for f in _quantities(_chain(0.5)):
        with pytest.raises(NotImplementedError, match="ermitian"):
            f()
