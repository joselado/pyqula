import numpy as np
import pytest

from pyqula import geometry


def test_shift_vector_commutes_with_a_geometry():
    """v + g and g + v shift every site by the same vector"""
    g = geometry.honeycomb_lattice()
    v = np.array([0.3, -0.2, 0.1])
    assert np.allclose((v + g).r, (g + v).r)
    assert np.allclose((v + g).r, g.r + v)


def test_builtin_sum_of_geometries_equals_chained_addition():
    """sum() starts from 0, which must not change the geometry"""
    g1 = geometry.chain()
    g2 = g1 + np.array([0., 1., 0.])
    s = sum([g1, g2])
    assert np.allclose(s.r, (g1 + g2).r)
    assert len(s.r) == 2


def test_adding_something_else_still_raises():
    g = geometry.chain()
    with pytest.raises(TypeError):
        "a" + g
