"""h.align_magnetism() turns the spin of each site so that its moment lies
along +z. The size of a moment does not depend on the spin frame, so after the
call every site must have mx = my = 0 and mz equal to the length of the moment
it had before. The moments have x, y and z components, different on the two
sites: a moment in the xz plane does not see the sign of the azimuthal angle.
"""

import numpy as np

from pyqula import geometry

NK = 6


def test_moments_with_a_y_component_end_along_z():
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange(np.array([[0.1, 0.5, 0.2], [-0.4, 0.2, -0.3]])) # per site
    m0 = h.get_magnetization(nk=NK)
    h.align_magnetism(vectors=m0)
    m1 = h.get_magnetization(nk=NK)
    assert np.min(np.abs(m0[:, 1])) > 1e-2 # there is a y component
    assert np.max(np.abs(m1[:, 0:2])) < 1e-8
    assert np.max(np.abs(m1[:, 2] - np.linalg.norm(m0, axis=1))) < 1e-8


def test_a_superconductor_rotates_its_hole_pair_with_its_electrons():
    """The s-wave pairing is a singlet, so it does not see the spin frame:
    rotating the normal state and then adding it is the same as rotating
    the superconductor. A hole pair in another frame than the electron one
    would change the pairing."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange(np.array([[0.1, 0.5, 0.2], [-0.4, 0.2, -0.3]])) # per site
    h.add_rashba(0.3)
    hsc = h.copy()
    hsc.add_swave(0.3)
    m0 = hsc.get_magnetization(nk=NK)
    hsc.align_magnetism(vectors=m0)
    m1 = hsc.get_magnetization(nk=NK)
    assert np.max(np.abs(m1[:, 0:2])) < 1e-8
    assert np.max(np.abs(m1[:, 2] - np.linalg.norm(m0, axis=1))) < 1e-8
    h.align_magnetism(vectors=m0)
    h.add_swave(0.3)
    k = [0.13, 0.41, 0.]
    assert np.max(np.abs(hsc.get_hk_gen()(k) - h.get_hk_gen()(k))) < 1e-8
