"""The handedness of the lattice vectors of the built-in lattices.

h.get_chern() and the Bott index follow the order of a1 and a2 (the
decision of 4 November 2026 in future_development/topological_invariants.md),
while h.get_anomalous_hall_conductivity() is Cartesian. On a pair with
(a1 x a2)_z < 0 the two have opposite signs. These tests pin the handedness
of every factory, so that a change of a factory, which would flip the sign
of get_chern for its users, is caught. Every 2D factory is right-handed,
and so are the supercells that supercell.target_angle_volume searches for,
which keep the orientation of the cell they are built from: a supercell
has the Chern number of its primitive cell. The record is in
future_development/internal_consistency.md, section "The handedness of the
built-in lattices"."""
import inspect

import numpy as np
import pytest

from pyqula import geometry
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
    "triangular_lattice_pentapartite": +1,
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
# get_geometry is a lookup. sierpinski builds a 0D cluster, which the table
# skips anyway
not_built = {"get_geometry"}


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
    """every 2D or 3D factory has the handedness recorded in the table, so a
    new factory or a flipped one fails here"""
    built = {}
    for name, f in default_factories().items():
        g = f()
        if g.dimensionality in (2, 3):
            built[name] = orientation(g)
    assert built == handedness


# The supercells that supercell.target_angle_volume searches for keep the
# orientation of the cell they are built from: the matrix of the supercell
# has a positive determinant. Every 2D factory is right-handed, so these
# supercells are right-handed too, and the twisted multilayers with them.


def haldane(g):
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    return h


def test_searched_supercells_are_right_handed():
    """one cell for each route into the search: the hexagonal supercells of
    the factories (angle, equal length and volume), a non-integer factor
    (volume only) on a geometry and on a Hamiltonian, the orthogonal cell
    (angle only) and a twisted bilayer"""
    from pyqula import specialgeometry
    g0 = geometry.honeycomb_lattice()
    cells = [geometry.honeycomb_lattice(n) for n in (4, 7, 9, 13)]
    cells += [geometry.triangular_lattice(4), geometry.kagome_lattice(4)]
    cells += [g0.get_supercell(np.sqrt(7)),
              geometry.square_lattice().get_supercell(np.sqrt(3)),
              g0.get_hamiltonian(has_spin=False).get_supercell(
                  np.sqrt(7)).geometry,
              g0.get_orthogonal(), geometry.kagome_lattice().get_orthogonal(),
              specialgeometry.twisted_bilayer(1)]
    assert [orientation(g) for g in cells] == [1]*len(cells)


def test_supercell_has_the_chern_number_of_its_primitive_cell():
    """The Haldane insulator in honeycomb_lattice(4), a cell that the
    search builds: get_chern is the one of the primitive cell, +1, and it
    equals the Cartesian Hall conductivity and the Bott index"""
    c0 = haldane(geometry.honeycomb_lattice()).get_chern(nk=20)
    h = haldane(geometry.honeycomb_lattice(4))
    c = h.get_chern(nk=20)
    s = float(np.squeeze(h.get_anomalous_hall_conductivity(nk=30)))
    b = h.get_supercell(4).get_bott_index()
    assert abs(c0 - 1.) < 1e-6
    assert abs(c - c0) < 1e-6
    assert abs(s - c) < 1e-4 # 2e-8 at nk=30 in the primitive cell
    assert abs(b - c) < 1e-6


def test_chern_follows_the_lattice_vectors_and_the_hall_conductivity_not():
    """The convention on a left-handed pair, here the primitive honeycomb
    cell with a1 and a2 exchanged: get_chern carries the sign of
    (a1 x a2)_z, and the Cartesian Hall conductivity does not"""
    g = geometry.honeycomb_lattice().get_supercell([[0, 1, 0], [1, 0, 0],
                                                    [0, 0, 1]])
    assert orientation(g) == -1
    h = haldane(g)
    c = h.get_chern(nk=20)
    s = float(np.squeeze(h.get_anomalous_hall_conductivity(nk=30)))
    assert abs(c + 1.) < 1e-6
    assert abs(s - 1.) < 1e-4
