import numpy as np

from pyqula import geometry


def marks_of_the_path():
    """The high-symmetry points that BANDLINES.OUT holds"""
    with open("BANDLINES.OUT") as f:
        return {l.split()[1]: float(l.split()[0]) for l in f}


def test_K_is_the_same_valley_on_every_path():
    """In a honeycomb lattice with a sublattice imbalance m and a Haldane
    coupling the two valleys have the gaps 2(m +- M), 1.05 and 0.15 here. The
    letters K and K' of BANDLINES.OUT give each gap to the same valley on the
    default path and on a path through the letters, for the two angles
    between the lattice vectors"""
    for turn in (False, True): # lattice vectors at 120 and at 60 degrees
        g = geometry.honeycomb_lattice()
        if turn: g = g.get_supercell([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
        h = g.get_hamiltonian(has_spin=False)
        h.add_sublattice_imbalance(0.3)
        h.add_haldane(0.05)
        gaps = []
        for kpath in (None, ["G", "K", "M", "K'", "G"]):
            (k, e) = h.get_bands(kpath=kpath, nk=60, write=True) \
                    if kpath is None else h.get_bands(kpath=kpath, write=True)
            marks = marks_of_the_path()
            gaps.append([np.ptp(e[k == marks[l]]) for l in ("K", "K'")])
        assert np.allclose(np.sort(gaps[0]), [0.15, 1.05], atol=1e-6)
        assert np.allclose(gaps[0], gaps[1], atol=1e-2) # K between two points


def test_the_square_path_reaches_both_band_edges():
    """The band of the square lattice has its two edges at Gamma and M"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    (k, e) = h.get_bands(nk=30, write=True)
    m = marks_of_the_path()["M"]
    assert abs(e[k == 0.][0]*e[k == m][0] + 16.) < 1e-10 # +4 and -4
