"""The current through a junction does not depend on how the matrices of the
leads are stored. A supercell is sparse, and a chain made spinful by an exchange
field is dense, and both give the numbers of the same lead built dense from the
start, with several cells in the central part and with a voltage bias. The
current at a bias takes the leads through their selfenergies at many energies
at once, which are those computed one by one.
"""

import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk.selfenergy import get_selfenergy_batch


def supercell():
    h = geometry.chain().get_hamiltonian().get_supercell(2)
    assert h.is_sparse
    return h, h.get_dense()


def exchange():
    out = []
    for has_spin in (False, True):
        h = geometry.chain().get_hamiltonian(has_spin=has_spin)
        h.add_exchange([0., 0., 0.3])
        out.append(h)
    return out


@pytest.mark.parametrize("leads", [supercell, exchange])
def test_landauer_and_selfenergies(leads):
    G, S = [], []
    es = np.array([-0.3, 0.1, 0.7])
    for h in leads():
        ht = heterostructures.build(h, h, central=[h, h])
        G.append(ht.landauer(energy=0.3))
        S.append([get_selfenergy_batch(ht, es, lead=i) for i in (0, 1)])
        one = [[ht.get_selfenergy(e, lead=i) for e in es] for i in (0, 1)]
        assert np.max(np.abs(S[-1] - np.array(one))) < 1e-8
    assert abs(G[0] - G[1]) < 1e-8 and abs(G[0] - 2.) < 1e-2
    assert np.max(np.abs(np.array(S[0]) - np.array(S[1]))) < 1e-8


def test_dc_current():
    I = []
    for h in exchange():
        h2 = h.copy()
        h2.turn_nambu()
        h1 = h.copy()
        h1.add_swave(0.2)
        ht = heterostructures.build(h2, h1)
        ht.set_coupling(0.3)
        ht.delta = 1e-2
        I.append(ht.get_dc_current(0.15))
    assert abs(I[0] - I[1]) < 1e-8 and I[0] > 1e-3
