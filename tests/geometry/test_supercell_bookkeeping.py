"""Every supercell builder records which primal replica each of its atoms
came from.

unfolding.bloch_projector consumes that record. It used to be written only
by the general (matrix) builder, and it then travelled with the geometry
through Geometry.copy() without any of the diagonal builders replacing it,
so a supercell of a supercell carried a replica array describing a
different set of atoms.
"""

import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("name,nsuper", [
    ("honeycomb_lattice", [3, 2]),
])
def test_diagonal_builders_record_a_consistent_replica_map(name, nsuper):
    """Every atom must sit at r0[primal] + n@A0, up to the rigid shift the
    builders apply when they center the cell"""
    from pyqula.unfolding import describes_supercell
    g0 = getattr(geometry, name)()
    g = g0.get_supercell(nsuper)
    assert len(g.supercell_replica) == len(g.r)
    assert len(g.supercell_primal_index) == len(g.r)
    ns = np.array(nsuper if np.ndim(nsuper) else [nsuper])
    expected = np.diag(list(ns) + [1] * (3 - len(ns)))
    assert np.all(g.supercell_matrix == expected)
    assert describes_supercell(g, g0, g.supercell_replica,
                               g.supercell_primal_index)


def test_a_supercell_of_a_supercell_replaces_the_record():
    """The stale record from the first (matrix) supercell must not survive
    into the second one, where it describes a different atom count"""
    g0 = geometry.honeycomb_lattice()
    g1 = g0.get_supercell([[2, 1, 0], [0, 1, 0], [0, 0, 1]])
    g2 = g1.get_supercell([2, 2, 1])
    from pyqula.unfolding import describes_supercell
    assert len(g2.supercell_replica) == len(g2.r)
    assert np.all(g2.supercell_matrix == np.diag([2, 2, 1]))
    assert describes_supercell(g2, g1, g2.supercell_replica,
                               g2.supercell_primal_index)
    # and it must not claim to describe g2 in terms of the original primal
    assert not describes_supercell(g2, g0, g2.supercell_replica,
                                   g2.supercell_primal_index)
