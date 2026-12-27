"""The valley operators are hoppings between sites, so in an orbital magnetic
field they carry the Peierls phase of each bond"""
import numpy as np
import pytest

from pyqula import geometry, islands, peierls
from pyqula.operatortk.inplane_valley import get_valley_taux
from pyqula.operatortk.valley import get_valley


def test_valley_does_not_depend_on_the_gauge():
    """The valley of an eigenstate is an observable, so the same field in two
    gauges gives the same number. The onsite energies remove the
    degeneracies of the island"""
    g = islands.get_geometry(name="honeycomb", n=4, nedges=6)
    for operator in [get_valley, get_valley_taux]:
        out = []
        for gauge in ["Landau", "symmetric"]:
            h = g.get_hamiltonian(has_spin=False)
            h.add_onsite(lambda r: 0.3*np.sin(1.3*r[0]+0.4*r[1]))
            peierls.add_bfield(h, b=0.03, mode="offplane", gauge=gauge)
            w = np.linalg.eigh(h.intra)[1]
            m = np.asarray(operator(h))
            out.append(np.einsum("in,ij,jn->n", w.conj(), m, w).real)
        assert np.max(np.abs(out[0])) > 0.1
        assert np.max(np.abs(out[0]-out[1])) < 1e-8


def test_zeroth_landau_level_is_valley_polarized():
    """With a mass the zeroth Landau level of each valley sits on one
    sublattice only, at the energy -m of one valley and m of the other. The
    level has one state per flux quantum, all of the same valley"""
    h = geometry.honeycomb_lattice().get_supercell((6, 6)).get_hamiltonian(
            has_spin=False)
    h.add_sublattice_imbalance(0.1)
    h.add_periodic_peierls(1)
    k = [0.1, 0.2, 0.]
    e, w = np.linalg.eigh(h.get_hk_gen()(k))
    m = np.asarray(get_valley(h)(k=k))
    tau = np.einsum("in,ij,jn->n", w.conj(), m, w).real
    below, above = np.argmin(np.abs(e+0.1)), np.argmin(np.abs(e-0.1))
    assert abs(e[below]+0.1) < 1e-6 and abs(e[above]-0.1) < 1e-6
    assert tau[below]*tau[above] < 0.
    # in the field the operator commutes with the magnetic translations, so
    # all the magnetic momenta give the same number
    assert abs(tau[below]) > 0.9 and abs(tau[above]) > 0.9


def test_sum_of_two_different_fields_has_no_valley():
    """The sum of two Hamiltonians with different fields has two phases on
    each bond, and none of them is the one of the valley operator"""
    g = islands.get_geometry(name="honeycomb", n=2, nedges=6)
    def field(b):
        h = g.get_hamiltonian(has_spin=False)
        peierls.add_bfield(h, b=b, mode="offplane")
        return h
    same = np.asarray(get_valley(field(0.03)+field(0.03)))
    assert np.allclose(same, np.asarray(get_valley(field(0.03))))
    h = field(0.03)
    h.add_hamiltonian(field(-0.01))
    for h in [field(0.03)+field(-0.01), h]:
        with pytest.raises(NotImplementedError): get_valley(h)
