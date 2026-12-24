import numpy as np

from pyqula import geometry


def test_the_labels_of_the_default_path_are_at_their_points():
    """BANDLINES.OUT gives the index of every high-symmetry point of the path:
    the bands of graphene cross at the ones of K and K', and the band of the
    square lattice has its two edges at Gamma and M"""
    def bands(g):
        h = g.get_hamiltonian(has_spin=False)
        (k, e) = h.get_bands(nk=30, write=True)
        with open("BANDLINES.OUT") as f:
            marks = [(l.split()[1], float(l.split()[0])) for l in f]
        return k, e, marks
    k, e, marks = bands(geometry.honeycomb_lattice())
    for label in ("K", "K'"):
        at = e[k == dict(marks)[label]]
        assert len(at) == 2 and np.max(np.abs(at)) < 1e-10
    k, e, marks = bands(geometry.square_lattice())
    m = dict(marks)["M"]
    assert abs(e[k == 0.][0]*e[k == m][0] + 16.) < 1e-10 # +4 and -4
