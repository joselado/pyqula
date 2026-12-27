"""A central region given as a supercell of the lead cell is cut into
slices of the lead cell (transporttk/slicing.py), so that the recursive
sweep over the slices replaces the inversion of one dense block.

The slicing only reorganizes the same infinite system, so the oracles are
other constructions of that system: the same junction with supercell
leads, which takes the old path of one dense central block, and the same
central region given as a list of lead-sized cells."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures

L = 4
ENERGIES = [-1.3, 0.2, 0.9]


def _onsite(r):
    """A deterministic disorder, a function of the position only"""
    return 0.4*np.sin(13.1*r[0] + 7.3*r[1]) + 0.3*np.cos(5.7*r[0])


def _ribbon():
    """Spinful armchair ribbon with Rashba and an exchange field, so the
    blocks are complex and not spin diagonal"""
    g = geometry.honeycomb_armchair_ribbon(3)
    h = g.get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.3, 0.1, 0.2])
    return g, h


def _central(g, L=L):
    """Supercell of L cells with disorder and a different exchange"""
    gs = g.get_supercell(L)
    hc = gs.get_hamiltonian(has_spin=True)
    hc.add_rashba(0.2)
    hc.add_exchange([0.1, 0.5, 0.])
    hc.add_onsite(_onsite)
    return hc


@pytest.mark.parametrize("ncentral", [2])
def test_primitive_leads_give_the_supercell_leads_conductance(ncentral):
    """The same junction with leads given as the primitive cell (sliced
    central region) and as the supercell (one dense block per supercell)"""
    g, h = _ribbon()
    hs = h.get_supercell(L)
    central = [_central(g) for i in range(ncentral)]
    new = heterostructures.build(h, h, central=central)
    old = heterostructures.build(hs, hs, central=central)
    for e in ENERGIES:
        assert np.isclose(new.landauer(e), old.landauer(e), rtol=1e-9,
                          atol=1e-10)


def test_supercell_with_mixed_site_order_is_refused():
    """Sites not ordered cell by cell couple slices that are not first
    neighbors, which the slicing cannot represent"""
    g, h = _ribbon()
    hc = _central(g).get_no_multicell()
    rng = np.random.default_rng(1)
    p = rng.permutation(hc.intra.shape[0])
    hc.intra = np.asarray(hc.intra.todense() if hasattr(hc.intra, "todense")
                          else hc.intra)[np.ix_(p, p)]
    with pytest.raises(ValueError, match="not first neighbors"):
        heterostructures.build(h, h, central=[hc])


def test_one_given_coupling_leaves_the_other_one_as_it_is():
    """With only one of the two couplings given, the other is the hopping of
    the lead on the cell of the central region that touches it. The oracle is
    the sliced junction, where both are the hoppings of the leads"""
    g, h = _ribbon()
    hc = _central(g)
    ref = heterostructures.build(h, h, central=[hc])
    n, N = h.intra.shape[0], hc.intra.shape[0]
    t = np.asarray(h.get_no_multicell().inter)
    right, left = np.zeros((N, n), dtype=complex), np.zeros((N, n), dtype=complex)
    right[N-n:] = t
    left[:n] = t.conj().T
    for kw in [dict(right_coupling=right), dict(left_coupling=left)]:
        ht = heterostructures.build(h, h, central=[hc], **kw)
        for e in ENERGIES:
            assert np.isclose(ht.landauer(e), ref.landauer(e), rtol=1e-6)
