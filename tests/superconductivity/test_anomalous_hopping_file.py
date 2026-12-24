"""h.write_anomalous_hopping() writes the bonds of the supercell that carry
a pairing. The block of a bond is (psi + d.sigma) i sigma_y, with a singlet
part psi and a d-vector d, and the strength of the bond is
sqrt(|psi|^2+|d|^2), the same for every direction of the spin axis.
"""

import numpy as np

from pyqula import geometry


def written_bonds(h):
    """Length and strength of the bonds inside a 3x3 patch"""
    h.write_anomalous_hopping(nrep=3)
    m = np.atleast_2d(np.genfromtxt("ANOMALOUS_HOPPING.OUT"))
    return np.hypot(m[:, 0]-m[:, 2], m[:, 1]-m[:, 3]), m[:, 4]


def test_strength_of_a_singlet_and_triplet_pairing_in_any_spin_frame():
    singlet, triplet = 0.3, 0.2
    for d in ([0., 0., 1.], [1., 1j, 0.]): # a unitary and a non-unitary one
        h = geometry.square_lattice().get_hamiltonian()
        h.add_pairing(delta=singlet, mode="dx2y2")
        h.add_pairing(delta=triplet, mode="pwave", d=d)
        strength = np.sqrt(singlet**2 + triplet**2*np.linalg.norm(d)**2)
        for angle in (0., 0.125, 0.3): # rotate the spin axis
            hr = h.copy()
            hr.global_spin_rotation(vector=[1., 2., 0.5], angle=angle)
            length, t = written_bonds(hr)
            assert len(t) == 12 # every first-neighbor bond of the patch
            assert np.max(np.abs(length - 1.)) < 1e-6
            assert np.max(np.abs(t - strength)) < 1e-4 # digits of the file


def test_every_bond_of_a_dwave_pairing_is_written():
    h = geometry.square_lattice().get_hamiltonian()
    h.add_pairing(delta=0.3, mode="dx2y2")
    length, t = written_bonds(h)
    assert len(t) == 12
    assert np.max(np.abs(length - 1.)) < 1e-6
    assert np.max(np.abs(t - 0.3)) < 1e-6


def test_a_pairing_weaker_than_1e_3_is_written():
    """The strength of a weak complex d-wave pairing, against the bonds of
    the patch counted by hand"""
    delta = 2.5e-4*np.exp(0.7j)
    h = geometry.square_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_exchange([0.2, 0.1, 0.3])
    h.add_pairing(delta=delta, mode="dx2y2")
    length, t = written_bonds(h)
    assert len(t) == 12
    assert np.max(np.abs(length - 1.)) < 1e-6
    assert np.max(np.abs(t/np.abs(delta) - 1.)) < 0.01
