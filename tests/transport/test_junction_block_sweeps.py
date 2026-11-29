"""The junction LDOS and the central Green's function of every cell come
from one sweep from each side of the central region, where one gauss_inverse
per cell made a whole sweep per cell (bug_audit_9.md #33), and the four
corner blocks of the S-matrix from one sweep (#69). The brute-force
inversion of the whole matrix (green.mode_block_inverse="full") is an
independent route to the same blocks."""
import numpy as np
import pytest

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


@pytest.mark.parametrize("nc", [1, 4])
def test_the_smatrix_matches_the_full_inversion(nc, monkeypatch):
    ht = _junction(nc)
    s = heterostructures.get_smatrix(ht, energy=0.3, check=False)
    monkeypatch.setattr(green, "mode_block_inverse", "full")
    ref = heterostructures.get_smatrix(ht, energy=0.3, check=False)
    for i in range(2):
        for j in range(2):
            a, b = np.array(s[i][j]), np.array(ref[i][j])
            assert np.max(np.abs(a-b)) < 1e-8*max(1., np.max(np.abs(b)))
    assert np.max(np.abs(np.array(s[0][1]))) > 1e-2 # it transmits


def test_an_ill_conditioned_smatrix_matches_the_full_inversion(monkeypatch):
    """A two-orbital lead with a state at E=0 and a broadening raised from
    1e-12: the conductance is 7e-10, and the corners of a single sweep from
    the left gave -1e-7. Each corner from its own sweep agrees with the
    brute-force inversion"""
    import warnings
    from pyqula import multihopping
    g = geometry.chain().supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    d = h.get_multihopping().get_dict()
    t = np.array([[0.3, 0.9], [0.1, 0.4]], dtype=complex)
    d[(1, 0, 0)] = np.matrix(t)
    d[(-1, 0, 0)] = np.matrix(t.conj().T)
    d[(0, 0, 0)] = np.matrix(np.zeros((2, 2), dtype=complex))
    h.set_multihopping(multihopping.MultiHopping(d))
    ht = heterostructures.build(h, h)
    ht.set_coupling(0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = ht.didv(energy=0.0)
        monkeypatch.setattr(green, "mode_block_inverse", "full")
        b = ht.didv(energy=0.0)
    assert abs(a-b) < 1e-12
