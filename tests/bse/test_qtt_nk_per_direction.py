"""nk given per direction to the quantics BSE solver.

PairOracle and solve_qtt took int(nk), so nk=[8,8] or an array raised a
raw TypeError from int(). The quantics grid gives every k-direction the
same number of bits, so a list of equal entries is the same mesh as the
single number, and a rectangular one is refused with a message naming
that requirement.
"""
import numpy as np
import pytest

from testutils import gapped_honeycomb
from pyqula.bsetk.oracle import PairOracle
from pyqula.bsetk.solve import BSE


@pytest.mark.parametrize("nk", [[8,8], np.array([8,8]), [8]])
def test_equal_entries_are_the_square_mesh(nk):
    h = gapped_honeycomb()
    ref = PairOracle(h, nk=8, coarse_nk=8)
    po = PairOracle(h, nk=nk, coarse_nk=8)
    assert po.nk == 8 and po.npair == ref.npair
    idx = np.arange(po.npair)
    for a, b in zip(po.pair_arrays(idx), ref.pair_arrays(idx)):
        assert np.max(np.abs(a - b)) < 1e-12


def test_a_rectangular_mesh_is_refused_by_name():
    h = gapped_honeycomb()
    with pytest.raises(ValueError, match="same nk in every direction"):
        PairOracle(h, nk=[8,4])
    with pytest.raises(ValueError, match="same nk in every direction"):
        BSE(h, nk=[16,8], solver="qtt", tda=True)


def test_bse_qtt_takes_nk_per_direction():
    """The public route: the lowest exciton of BSE(solver='qtt') with nk
    per direction is the one with the single number, and the dense one"""
    pytest.importorskip("dmrgpy", reason="the quantics BSE solver uses "
                        "dmrgpy.pyitensor's DMRG")
    from pyqula.bsetk.interaction import density_interaction
    h = gapped_honeycomb(spinful=False)
    V = density_interaction(h, V1=0.6, V2=0.2)
    kw = dict(V=V, tda=True, solver="qtt", neig=1, tolerance=1e-10,
              coarse_nk=4)
    ref = h.get_bse(V=V, nk=4, tda=True).get_energies(n=1)[0].real
    one = h.get_bse(nk=4, **kw).get_energies()[0].real
    two = h.get_bse(nk=[4,4], **kw).get_energies()[0].real
    assert abs(two - one) < 1e-10
    assert abs(two - ref) < 1e-6
