import numpy as np
import pytest

from pyqula import geometry
from pyqula.sctk import pairing


def _shell_amplitudes(mode, nn):
    """Largest pairing on the first and on the second neighbor shell of a
    finite triangular flake"""
    g = geometry.triangular_lattice().get_supercell(4)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=True)
    h.add_pairing(delta=0.2, mode=mode, nn=nn)
    m = np.array(h.intra.todense()) if hasattr(h.intra, "todense") \
        else np.array(h.intra)
    r = np.array(g.r)
    d1, d2 = g.get_neighbor_distances(n=2)[:2]
    a1, a2 = 0., 0.
    for i in range(len(r)):
        for j in range(len(r)):
            dij = np.linalg.norm(r[i] - r[j])
            v = np.max(np.abs(m[4*i:4*i+2, 4*j+2:4*j+4]))
            if abs(dij - d1) < 1e-3: a1 = max(a1, v)
            if abs(dij - d2) < 1e-3: a2 = max(a2, v)
    return a1, a2


@pytest.mark.parametrize("mode", ["chiral_pwave"])
def test_second_shell_pairing(mode):
    """With nn=2, extended_swave stopped with 'multiple values for keyword
    nn' and triplet, pwave and chiral_pwave with 'unexpected keyword nn'.
    The pairing now sits on the second shell and nowhere else"""
    a1, a2 = _shell_amplitudes(mode, 2)
    assert a2 > 1e-3 and a1 < 1e-12, (mode, a1, a2)
