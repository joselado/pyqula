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


def test_supercell_central_is_cut_into_lead_cells():
    g, h = _ribbon()
    ht = heterostructures.build(h, h, central=[_central(g)])
    n = h.get_no_multicell().intra.shape[0]
    assert ht.block_diagonal
    assert len(ht.central_intra) == L
    assert all(ht.central_intra[i][i].shape == (n, n) for i in range(L))


@pytest.mark.parametrize("ncentral", [1, 2])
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


def test_sliced_didv_converges_to_the_supercell_leads_one():
    """The S-matrix adds one lead cell to the central region with the
    broadening, a primitive cell here and a supercell there, so the two
    differ by a term linear in the broadening"""
    g, h = _ribbon()
    hs = h.get_supercell(L)
    central = [_central(g)]
    new = heterostructures.build(h, h, central=central)
    old = heterostructures.build(hs, hs, central=central)
    new.delta = old.delta = 1e-9
    for e in ENERGIES:
        assert np.isclose(new.didv(energy=e), old.didv(energy=e), atol=1e-6)


def test_sliced_supercell_is_the_list_of_its_cells():
    """A supercell with an onsite disorder is the list of its L cells,
    each with the disorder of its own positions (get_supercell centers the
    supercell, so the cell i sits at r + (i-(L-1)/2) a1)"""
    g, h = _ribbon()
    cells = []
    for i in range(L):
        hi = h.copy()
        hi.add_onsite(lambda r: _onsite(r + (i-(L-1)/2.)*g.a1))
        cells.append(hi)
    hc = g.get_supercell(L).get_hamiltonian(has_spin=True)
    hc.add_rashba(0.2)
    hc.add_exchange([0.3, 0.1, 0.2])
    hc.add_onsite(_onsite)
    a = heterostructures.build(h, h, central=[hc])
    b = heterostructures.build(h, h, central=cells)
    for e in ENERGIES:
        a.delta = b.delta = 1e-8
        assert np.isclose(a.didv(energy=e), b.didv(energy=e), rtol=1e-9)
        assert np.isclose(a.landauer(e), b.landauer(e), rtol=1e-9)


def test_2d_junction_with_a_supercell_central_region():
    """A 2D junction whose central region is a supercell along the
    junction, a2 (generate(k) gives the chain along a2 at the momentum k
    along a1), is the one with the list of its cells"""
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(0.5)
    a = heterostructures.build(h, h, central=[h.get_supercell([1, 3])])
    b = heterostructures.build(h, h, central=[h, h, h])
    kw = dict(energy=0.3, imode="grid", nk=4)
    assert np.isclose(a.didv(**kw), b.didv(**kw), rtol=1e-9)


def test_2d_supercell_across_the_junction_is_refused():
    """A supercell along a1, across the junction, is not a set of slices
    of the lead cell at the momentum k"""
    h = geometry.square_lattice().get_hamiltonian()
    a = heterostructures.build(h, h, central=[h.get_supercell([3, 1])])
    with pytest.raises(ValueError, match="not first neighbors"):
        a.didv(energy=0.3, imode="grid", nk=2)


def test_the_slices_rebuild_a_non_hermitian_central_region():
    """The blocks of the sliced region are the blocks of its matrix, the
    ones below the diagonal included, so a non-reciprocal hopping inside
    the supercell is kept exactly"""
    from pyqula import algebra
    g, h = _ribbon()
    hc = _central(g).get_no_multicell()
    m = algebra.todense(hc.intra).copy()
    n = h.get_no_multicell().intra.shape[0]
    m[n:2*n, :n] += 0.3*np.exp(0.7j)*np.identity(n) # only below the diagonal
    hc.intra = m
    ht = heterostructures.build(h, h, central=[hc])
    blocks = [[np.zeros((n, n)) if b is None else b for b in row]
              for row in ht.central_intra]
    assert np.allclose(np.block(blocks), m, rtol=0, atol=1e-14)


def test_explicit_couplings_keep_the_central_region_as_one_block():
    """Couplings to the leads given as matrices of the size of the central
    region keep it as one block, and that junction is the sliced one"""
    from pyqula import algebra
    g, h = _ribbon()
    hc = _central(g)
    hn = h.get_no_multicell()
    n = hn.intra.shape[0]
    t = algebra.todense(hn.inter)
    lc = np.zeros((L*n, n), dtype=complex)
    lc[:n, :] = algebra.dagger(t) # the first slice to the left lead
    rc = np.zeros((L*n, n), dtype=complex)
    rc[-n:, :] = t # the last slice to the right lead
    dense = heterostructures.build(h, h, central=[hc], left_coupling=lc,
                                   right_coupling=rc)
    sliced = heterostructures.build(h, h, central=[hc])
    assert not dense.block_diagonal
    for e in ENERGIES:
        assert np.isclose(dense.landauer(e), sliced.landauer(e), rtol=1e-9)


def test_dimension_not_a_multiple_of_the_lead_cell_is_refused():
    g, h = _ribbon()
    gc = geometry.honeycomb_armchair_ribbon(4) # a wider ribbon
    hc = gc.get_hamiltonian(has_spin=True)
    with pytest.raises(ValueError, match="not a multiple"):
        heterostructures.build(h, h, central=[hc])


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
