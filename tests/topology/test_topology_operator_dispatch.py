import numpy as np

from pyqula import geometry, topology

KPATH = [[0.0, 0.0, 0.0], [0.3, 0.2, 0.0], [0.5, 0.5, 0.0], [0.1, 0.4, 0.0]]


def _hamiltonian():
    """A Kane-Mele Hamiltonian, whose spin- and valley-resolved Berry
    curvatures are genuinely different quantities."""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=True)
    h.add_kane_mele(0.05)
    h.add_sublattice_imbalance(0.2)
    return h


def _curvature(h, operator):
    return np.array(topology.get_berry_curvature_path(h, kpath=KPATH,
                                                      operator=operator,
                                                      nk=len(KPATH)))


def test_matrix_operator_is_not_dropped():
    """`type(op)==np.array` is never true (np.array is a function, not a
    type), so a raw matrix used to fall off the end of get_operator and
    come back as None, i.e. unprojected."""
    h = _hamiltonian()
    m = np.array(h.get_operator("sz").get_matrix().todense())
    assert np.max(np.abs(_curvature(h, m) - _curvature(h, "sz"))) < 1e-10
    # and it must differ from the unprojected calculation
    assert np.max(np.abs(_curvature(h, m) - _curvature(h, None))) > 1e-3
