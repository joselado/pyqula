import numpy as np

from pyqula import islands, specialgeometry


def test_the_two_layers_of_a_flower_have_the_same_cut():
    """The two layers of AB graphene are the same lattice, moved by a bond,
    and around a dimer they are the inversion of each other, so the flower
    has as many sites in both"""
    g = specialgeometry.multilayer_graphene(l=[0, 1])
    o = islands.get_geometry(shape="flower", geo=g, name="honeycomb", r=5.)
    top = o.r[:, 2] > 0.
    assert np.sum(top) == np.sum(~top) > 50
    assert np.isclose(*[np.max(np.hypot(*o.r[s, :2].T)) for s in (top, ~top)])
