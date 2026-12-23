import numpy as np
import pytest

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
