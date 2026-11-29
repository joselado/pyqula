"""The junction LDOS and the central Green's function of every cell come
from one sweep from each side of the central region, where one gauss_inverse
per cell made a whole sweep per cell (bug_audit_9.md #33). The brute-force
inversion of the whole matrix (green.mode_block_inverse="full") is an
independent route to the same blocks."""
import numpy as np

from pyqula import geometry, heterostructures, green
from pyqula.transporttk import fullgreen


def _junction(nc=4):
    """A ribbon junction whose cells differ, with Rashba and exchange, so
    that swapped or transposed blocks show"""
    g = geometry.square_ribbon(3)
    h = g.get_hamiltonian()
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0.2, 0.3])
    cs = []
    for i in range(nc):
        c = h.copy()
        c.add_onsite(lambda r: 0.3*np.sin(1.3*i + r[1]))
        cs.append(c)
    ht = heterostructures.build(h, h, central=cs)
    ht.delta = 1e-3
    return ht


def _blocks(ht, ic):
    return fullgreen.get_full_green(ht, 0.3, mode="central", ic=ic)


def test_every_cell_matches_the_single_cell_call():
    ht = _junction()
    gs = _blocks(ht, range(4))
    for i in range(4):
        g = _blocks(ht, i) # one cell at a time
        assert np.max(np.abs(np.array(gs[i])-g)) < 1e-10*np.max(np.abs(g))
    gall = _blocks(ht, None) # the lead cells too
    assert len(gall) == 6
    for i in range(4):
        assert np.max(np.abs(gall[i+1]-gs[i])) < 1e-12*np.max(np.abs(gs[i]))


def test_the_ldos_matches_the_full_inversion(monkeypatch):
    ht = _junction()
    (x, y, d) = ht.get_ldos(energy=0.3, write=False)
    monkeypatch.setattr(green, "mode_block_inverse", "full")
    (x2, y2, d2) = ht.get_ldos(energy=0.3, write=False)
    assert len(d) == 4*3 and np.min(d) > 1e-2
    assert np.max(np.abs(d-d2)) < 1e-8*np.max(np.abs(d))
