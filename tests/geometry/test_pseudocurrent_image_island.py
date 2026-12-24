import os
import numpy as np

from pyqula import geometry
from pyqula import sculpt
from pyqula import pseudocontact

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def test_pseudocurrent_image_island_matches_reference(tmp_path, monkeypatch):
    """Regression check for a pseudo-contact correlator on an island built
    from a bitmap image, at a smaller island size (size=10 instead of 20):
    the summed correlator written to CORRELATOR.OUT must match the value
    recorded from a known-good run."""
    monkeypatch.chdir(tmp_path)  # write_correlator writes CORRELATOR.OUT to cwd
    g = geometry.honeycomb_lattice()
    imfile = os.path.join(DATA_DIR, "contact.png")
    g0 = sculpt.image2island(imfile, g, size=10, color="black")
    gc = sculpt.image2island(imfile, g, size=10, color="red")
    g = sculpt.add(g0, gc)
    g = g.clean()
    h = g.get_hamiltonian(has_spin=False, is_sparse=True)
    h.add_peierls(0.02)
    indexes = sculpt.common(g, gc)
    pseudocontact.write_correlator(h, index=indexes, e=0.4)
    d = np.genfromtxt("CORRELATOR.OUT")
    assert np.isclose(np.sum(d), 335.61398621256933, atol=1e-2)


def test_the_correlator_of_a_spinful_island_sums_both_spins():
    """sum |G_ji|^2 over the contacted sites i and over the spin at both
    ends, from the inverse of E + i delta - H, with a spin-mixing Rashba
    hopping and a tilted exchange field"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.dimensionality = 0
    h = g.get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.2, 0.3])
    pseudocontact.write_correlator(h, index=[1, 6], e=0.4, delta=0.2)
    d = np.genfromtxt("CORRELATOR.OUT")[:, 2]
    m = np.asarray(h.intra)
    G = np.linalg.inv((0.4 + 0.2j)*np.eye(len(m)) - m)
    w = np.sum(np.abs(G[:, [2, 3, 12, 13]])**2, axis=1)
    ref = w[0::2] + w[1::2]
    assert np.max(np.abs(d - ref)) < 1e-4*np.max(ref)
