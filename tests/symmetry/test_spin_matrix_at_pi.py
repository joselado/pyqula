"""The spin matrix of a rotation by exactly pi does not depend on how its
3x3 matrix was built.

A rotation by pi about n and about -n is the same 3x3 matrix, while their
spin matrices are -i n.sigma and +i n.sigma. The axis is taken with its
first nonzero component positive, so the sign is fixed by the operation
and not by the roundoff of the matrix, which before gave C4^-2 and C6^-3
the opposite sign of C4 C4 and C6^3. The explicit SU(2) rotation
exp(-i pi n.sigma/2) = -i n.sigma is the reference.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyqula.symmetrytk.pointgroup import SymmetryOperation

SIGMA = [np.array([[0, 1], [1, 0]], dtype=complex),
         np.array([[0, -1j], [1j, 0]], dtype=complex),
         np.array([[1, 0], [0, -1]], dtype=complex)]


def _D(matrix):
    return SymmetryOperation(matrix).spin_matrix()


def _rotation(axis, angle):
    axis = np.array(axis, dtype=float)
    return Rotation.from_rotvec(angle*axis/np.linalg.norm(axis)).as_matrix()


def _minus_i_nsigma(axis):
    n = np.array(axis, dtype=float)/np.linalg.norm(axis)
    return -1j*sum(c*s for (c, s) in zip(n, SIGMA))


def test_c2_about_z_is_the_same_however_it_is_built():
    C4, C6 = _rotation([0, 0, 1], np.pi/2), _rotation([0, 0, 1], np.pi/3)
    inv = np.linalg.inv
    builds = {"rotvec": _rotation([0, 0, 1], np.pi),
              "rotvec about -z": _rotation([0, 0, -1], np.pi),
              "diag(-1,-1,1)": np.diag([-1., -1., 1.]),
              "C4 C4": C4@C4, "C4^-2": inv(C4)@inv(C4),
              "C6^3": C6@C6@C6, "C6^-3": np.linalg.matrix_power(inv(C6), 3)}
    ref = _minus_i_nsigma([0, 0, 1])
    for (name, m) in builds.items():
        assert np.max(np.abs(_D(m) - ref)) < 1e-12, name


@pytest.mark.parametrize("axis", [[1, -1, 0], [-1, 1, 0], [0, -1, 2],
                                  [np.sqrt(3), 1, 0], [-np.sqrt(3), 1, 0]])
def test_an_in_plane_or_tilted_c2_takes_the_first_component_positive(axis):
    """Both signs of the axis give the same spin matrix, -i n.sigma with
    the first nonzero component of n positive"""
    n = np.array(axis, dtype=float)
    first = n[np.nonzero(n)[0][0]]
    ref = _minus_i_nsigma(np.sign(first)*n)
    assert np.max(np.abs(_D(_rotation(n, np.pi)) - ref)) < 1e-12
    assert np.max(np.abs(_D(_rotation(-n, np.pi)) - ref)) < 1e-12


def test_the_mirror_keeps_minus_i_sz():
    """The mirror z -> -z is the inversion times C2 about z, and spin is a
    pseudovector, so it gets the spin matrix of that C2, -i sz, the sign
    the spin mirror Chern number is defined with"""
    assert np.max(np.abs(_D(np.diag([1., 1., -1.]))
                         - _minus_i_nsigma([0, 0, 1]))) < 1e-12


def test_a_spin_matrix_away_from_pi_is_the_explicit_rotation():
    """Below pi the convention changes nothing: C4 and C3 about a tilted
    axis are exp(-i theta n.sigma/2)"""
    for (axis, angle) in (([0, 0, 1], np.pi/2), ([1, 2, -0.5], 2*np.pi/3)):
        n = np.array(axis, dtype=float)/np.linalg.norm(axis)
        ns = sum(c*s for (c, s) in zip(n, SIGMA))
        ref = np.cos(angle/2)*np.eye(2) - 1j*np.sin(angle/2)*ns
        assert np.max(np.abs(_D(_rotation(axis, angle)) - ref)) < 1e-12
