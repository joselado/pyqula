"""The quantities whose formula takes one orthogonal set of eigenstates
refuse a Hamiltonian with gain and loss. A Hermitian solver reads the real
part of the diagonal, so they would return the numbers of the Hamiltonian
without the gain and the loss, with nothing said."""

import numpy as np
import pytest

from pyqula import current, geometry, topology
from pyqula.multihopping import MultiHopping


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
            lambda: h.get_exciton_energies(V=np.zeros((2, 2)), nk=4),
            lambda: h.get_multildos(energies=[0.2], delta=0.1, nk=4),
            lambda: h.get_dos(energies=[0.2], nk=4, delta=0.1,
                              integration="triangle"),
            lambda: current.gs_current(h, nk=4)]


def _paired(gain):
    """A gapped superconducting honeycomb lattice with spin splitting"""
    h = geometry.honeycomb_lattice().get_hamiltonian(non_hermitian=gain != 0.)
    h.add_onsite(lambda r: (0.3 + 1j*gain)*np.sign(r[0]))
    h.add_kane_mele(0.1)
    h.add_swave(0.4)
    return h


def _two_dimensional(h):
    hn = h.copy()
    hn.remove_nambu()
    return [lambda: h.get_superfluid_weight(nk=2, T=0.02),
            lambda: h.get_bkt_temperature(nk=4),
            lambda: hn.get_spin_chern(nk=4),
            lambda: topology.operator_berry(hn, k=[0.13, 0.31]),
            lambda: topology.operator_berry_bands(hn, k=[0.13, 0.31]),
            lambda: hn.get_average_spin_splitting(nk=2),
            lambda: hn.get_supercell(2).get_bott_index()]


def test_gain_and_loss_is_refused():
    for f in _quantities(_chain(0.)):
        f()  # the Hermitian chain has them all
    for f in _quantities(_chain(0.5)):
        with pytest.raises(NotImplementedError, match="ermitian"):
            f()


def test_gain_and_loss_is_refused_in_two_dimensions():
    for f in _two_dimensional(_paired(0.)):
        f()
    for f in _two_dimensional(_paired(0.5)):
        with pytest.raises(NotImplementedError, match="ermitian"):
            f()


def test_the_winding_of_a_nonreciprocal_chain_is_refused():
    """With the intracell hoppings 1.6 and 0.6 of the two directions and 1.2
    between the cells, the open chain has the zero modes of the reciprocal
    one with sqrt(1.6*0.6)<1.2, and the windings of the two blocks of H(k)
    are 0 and 1, so neither of them counts these modes"""
    h = geometry.bichain().get_hamiltonian(has_spin=False, non_hermitian=True)
    inter = np.array([[0., 0.], [1.2, 0.]], dtype=complex)
    h.set_multihopping(MultiHopping({
        (0, 0, 0): np.array([[0., 1.6], [0.6, 0.]], dtype=complex),
        (1, 0, 0): inter, (-1, 0, 0): inter.T}))
    with pytest.raises(NotImplementedError, match="ermitian"):
        h.get_winding_number()
