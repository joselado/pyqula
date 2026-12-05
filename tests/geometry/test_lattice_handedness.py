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


# The cells below are left-handed for some sizes. They come from
# supercell.target_angle_volume, whose search does not fix the orientation of
# the pair it returns. Whether it should is open for the maintainer
# (internal_consistency.md); these tests record the current state, so that a
# change shows up as a deliberate one.


def haldane(g):
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    return h


@pytest.mark.parametrize("n", [4])
def test_chern_follows_the_lattice_vectors_and_the_hall_conductivity_not(n):
    """The Haldane insulator in a left-handed (n=4) cell: the Cartesian Hall
    conductivity is +1 as in the primitive cell, while get_chern and the
    Bott index carry the sign of (a1 x a2)_z"""
    g = geometry.honeycomb_lattice(n)
    h = haldane(g)
    c = h.get_chern(nk=20)
    s = float(np.squeeze(h.get_anomalous_hall_conductivity(nk=30)))
    b = h.get_supercell(4).get_bott_index()
    assert abs(s - 1.) < 1e-4 # 2e-8 at nk=30 in the primitive cell
    assert abs(c - orientation(g)) < 1e-6
    assert abs(b - c) < 1e-6
