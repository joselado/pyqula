"""The Coulomb interactions of the old scfclass are removed.

meanfield.coulomb_interaction and fast_coulomb_interaction set
g.ncells on the caller's geometry, a box of cells set by |a1| only, and
then called g.replicas(d) positionally, while Geometry.replicas takes
keywords only. So both raised TypeError at the first cell, and their only
caller, scfclass.setup_interaction(mode="Coulomb"), raised it too. The
maintainer chose to delete them, with kanemele.add_kane_mele_old, which
added the coupling only to the cells that already had a hopping. An
interaction mode was then refused with the accepted ones, and scfclass
itself, with no caller left, was removed later.
"""

import pytest

from pyqula import kanemele
from pyqula import meanfield
from pyqula import scftypes


@pytest.mark.parametrize("name", ["coulomb_interaction",
    "fast_coulomb_interaction", "coulomb_interaction_spinless",
    "coulomb_interaction_spinful"])
def test_the_coulomb_builders_are_gone(name):
    assert not hasattr(meanfield, name)


def test_the_old_kane_mele_is_gone():
    assert not hasattr(kanemele, "add_kane_mele_old")


def test_the_old_scf_object_is_gone():
    """scfclass, the only caller of the Coulomb modes, had no caller
    left and was removed with scftk/updatescf.py"""
    assert not hasattr(scftypes, "scfclass")
