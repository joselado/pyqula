"""The handedness of the lattice vectors of the built-in lattices.

h.get_chern() and the Bott index follow the order of a1 and a2 (the
decision of 4 November 2026 in future_development/topological_invariants.md),
while h.get_anomalous_hall_conductivity() is Cartesian. On a pair with
(a1 x a2)_z < 0 the two have opposite signs. These tests pin which built-in
cells are left-handed, so that a change of a factory, which would flip the
sign of get_chern for its users, is caught. The record is in
future_development/internal_consistency.md, section "The handedness of the
built-in lattices"."""
import inspect

import numpy as np
import pytest

from pyqula import geometry
from pyqula import specialgeometry
from pyqula.geometrytk import lattices


# sign of (a1 x a2)_z for a 2D lattice, of a1.(a2 x a3) for a 3D one,
# with the default arguments of every factory of geometrytk/lattices.py
handedness = {
    # two dimensions
    "buckled_honeycomb_lattice": +1,
    "honeycomb_lattice": +1,
    "honeycomb_lattice_C6": +1,
    "honeycomb_lattice_armchair": +1,
    "honeycomb_lattice_square_cell": +1,
    "honeycomb_lattice_zigzag": +1,
    "kagome_lattice": +1,
    "lieb_lattice": +1,
    "rectangular_kagome_lattice": +1,
    "single_square_lattice": +1,
    "square_lattice": +1,
    "square_lattice_bipartite": +1,
    "tetrahedral_lattice": +1,
    "triangular_lattice": +1,
    "triangular_lattice_tripartite": +1,
    # three dimensions
    "cubic_diamond_lattice": +1,
    "cubic_lattice": +1,
    "cubic_lattice_bipartite": +1,
    "cubic_lattice_minimal": +1,
    "cubic_lieb_lattice": +1,
    "diamond_lattice": -1,
    "diamond_lattice_minimal": -1,
    "hyperhoneycomb_lattice": +1,
    "pyrochlore_lattice": -1,
}

# functions of lattices.py that build no geometry with their defaults:
# get_geometry is a lookup, and triangular_lattice_pentapartite raises
# (29 November 2026). sierpinski builds a 0D cluster, which the table skips
not_built = {"get_geometry", "triangular_lattice_pentapartite"}


def orientation(g):
    """sign of (a1 x a2)_z in 2D and of a1.(a2 x a3) in 3D"""
    a1, a2, a3 = (np.array(v, dtype=float) for v in (g.a1, g.a2, g.a3))
    if g.dimensionality == 2:
        return int(np.sign(np.cross(a1, a2)[2]))
    return int(np.sign(np.dot(a1, np.cross(a2, a3))))


def default_factories():
    """the functions of lattices.py that take no required argument"""
    out = {}
    for name, f in inspect.getmembers(lattices, inspect.isfunction):
        if f.__module__ != lattices.__name__ or name.startswith("_"):
            continue
        required = [p for p in inspect.signature(f).parameters.values()
                    if p.default is p.empty]
        if not required and name not in not_built:
            out[name] = f
    return out


def test_every_lattice_factory_is_in_the_table():
    """a new 2D or 3D factory fails here until its handedness is recorded"""
    built = {}
    for name, f in default_factories().items():
        g = f()
        if g.dimensionality in (2, 3):
            built[name] = orientation(g)
    assert set(built) == set(handedness)


@pytest.mark.parametrize("name", sorted(handedness))
def test_lattice_handedness(name):
    g = getattr(geometry, name)()
    assert orientation(g) == handedness[name]


def test_the_film_of_a_left_handed_crystal_is_right_handed():
    """films.geometry_film puts a1 x a2 along +z, so the 2D films of the two
    left-handed 3D lattices are right-handed in the plane"""
    from pyqula import films
    for name in ("diamond_lattice", "pyrochlore_lattice"):
        g = films.geometry_film(getattr(geometry, name)(), nz=2)
        assert orientation(g) == +1


# The cells below are left-handed for some sizes. They come from
# supercell.target_angle_volume, whose search does not fix the orientation of
# the pair it returns. Whether it should is open for the maintainer
# (internal_consistency.md); these tests record the current state, so that a
# change shows up as a deliberate one.

@pytest.mark.parametrize("name", ["honeycomb_lattice", "triangular_lattice",
                                  "kagome_lattice"])
def test_handedness_of_the_rotated_supercells(name):
    expected = {3: +1, 4: -1, 7: -1, 9: -1, 12: +1, 13: -1}
    for n, s in expected.items():
        assert orientation(getattr(geometry, name)(n)) == s, n


def test_handedness_of_the_supercells_by_volume():
    """get_supercell with a non-integer factor goes through the same search"""
    sqrt3 = {"honeycomb_lattice": +1, "triangular_lattice": +1,
             "kagome_lattice": +1, "square_lattice": -1, "lieb_lattice": -1}
    for name, s in sqrt3.items():
        g = getattr(geometry, name)()
        assert orientation(g.get_supercell(np.sqrt(3))) == s, name
        assert orientation(g.get_supercell(np.sqrt(7))) == -1, name
        assert orientation(g.get_supercell(2)) == +1, name


def test_the_twisted_bilayers_are_left_handed():
    for m0 in (1, 2, 3):
        g = specialgeometry.twisted_bilayer(m0)
        assert orientation(g) == -1, m0


def haldane(g):
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    return h


@pytest.mark.parametrize("n", [1, 4])
def test_chern_follows_the_lattice_vectors_and_the_hall_conductivity_not(n):
    """The same Haldane insulator in a right-handed (n=1) and a left-handed
    (n=4) cell: the Cartesian Hall conductivity is +1 in both, get_chern
    and the Bott index carry the sign of (a1 x a2)_z"""
    g = geometry.honeycomb_lattice(n)
    h = haldane(g)
    c = h.get_chern(nk=20)
    s = float(np.squeeze(h.get_anomalous_hall_conductivity(nk=30)))
    b = h.get_supercell(4).get_bott_index()
    assert abs(s - 1.) < 1e-4 # 2e-8 at nk=30 in the primitive cell
    assert abs(c - orientation(g)) < 1e-6
    assert abs(b - c) < 1e-6
