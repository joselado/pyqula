"""The map of the singlet pairing in reciprocal space."""
import numpy as np

from pyqula import geometry
from pyqula import spectrum


def test_singlet_map_trace_adds_the_pairings_with_their_phase(
        tmp_path, monkeypatch):
    """With an onsite pairing 0.2 on one sublattice and 0.35 i on the other
    one, the trace of the singlet pairing matrix is their sum at every k"""
    monkeypatch.chdir(tmp_path)
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    rA = g.r[0]
    h.add_swave(lambda r: 0.2 if np.linalg.norm(r-rA) < 1e-3 else 0.35j)
    spectrum.singlet_map(h, nk=4, nsuper=1, mode="trace")
    m = np.genfromtxt("SINGLET_MAP.OUT")
    assert len(m) == 16
    assert np.allclose(m[:, 2]+1j*m[:, 3], 0.2+0.35j)
