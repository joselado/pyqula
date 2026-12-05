"""The BSE refuses what it cannot do before it does any work, and does not
return a quietly different answer from the one asked for.

Each case here used to be one of two things: an error raised only after
the expensive part had run (the diagonalization of the mesh, the screened
interaction), or a result that silently differed from the request (the
number of exciton bands, the kernel of a complex interaction).
"""
import pytest

from testutils import gapped_ionic_chain
from pyqula.bsetk.interaction import density_interaction, bare_interaction


def test_a_complex_density_interaction_is_refused():
    """W(-Q) is taken as conj(W(Q)) throughout the kernel, which holds for
    the real W(d) of every density-density interaction and would be
    silently wrong at finite Q for a complex one"""
    h = gapped_ionic_chain()
    W = density_interaction(h, U=1.0, V1=0.5)
    W[(1, 0, 0)] = W[(1, 0, 0)]*(1. + 0.1j)
    with pytest.raises(ValueError, match="real"):
        bare_interaction(h, V=W)
