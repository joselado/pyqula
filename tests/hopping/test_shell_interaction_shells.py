"""The neighbor shells of an interaction given as a list of couplings,
built by specialhopping.shell_interaction for the mean field, the RPA and
the Bethe-Salpeter kernel. Every coupling of the list must reach its shell.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula import specialhopping


def test_every_shell_of_the_list_is_taken():
    """On the chain of one site the n-th shell is the pair n cells away.
    shell_interaction asked neighbor_distances for its default of four
    shells, so a fifth coupling was dropped with no warning"""
    g = geometry.chain()
    v = specialhopping.shell_interaction(g,[0.,0.,0.,0.,0.7])
    for d in [(5,0,0),(-5,0,0)]:
        assert d in v
        assert abs(v[d][0,0]-0.7)<1e-12
    total = sum(np.sum(m) for m in v.values()) # the k=0 coupling
    assert abs(total-1.4)<1e-12


def _rounded_flake(decimals):
    """A honeycomb flake with its positions rounded, as in a file, and the
    matrix of the distances of the perfect one"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.dimensionality = 0
    r = np.array(g.r)
    d = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
    g.r = np.round(r, decimals)
    g.r2xyz()
    return g, d


@pytest.mark.parametrize("decimals", [3, 4, 6])
def test_the_shells_of_rounded_positions(decimals):
    """The rounding of the positions splits the length of the equal bonds,
    and they are still one shell: the hopping and the interaction of each
    shell, with dense and with sparse storage, against the distances of the
    perfect lattice"""
    from pyqula.scftk import sparsemeanfield
    g, d = _rounded_flake(decimals)
    def exact(cs): # the coupling of each shell, by hand
        return sum(c*(np.abs(d - x) < 0.1)
                   for (c, x) in zip(cs, [1., np.sqrt(3.), 2.]))
    h = g.get_hamiltonian(has_spin=False, tij=[1., 0.2, 0.1])
    assert np.max(np.abs(h.intra - exact([1., 0.2, 0.1]))) < 1e-12
    vs = [1., 0.5, 0.3]
    v = specialhopping.shell_interaction(g, vs)[(0, 0, 0)]
    assert np.max(np.abs(v - exact(vs))) < 1e-12
    v = sparsemeanfield.interaction(h, V1=1., V2=0.5, V3=0.3)[(0, 0, 0)]
    assert np.max(np.abs(2.*v.toarray() - exact(vs))) < 1e-12
    for nn in (1, 2): # the pairing on each shell
        hs = g.get_hamiltonian(tij=[0.])
        hs.add_pairing(mode="extended_swave", delta=0.1, nn=nn)
        assert (np.count_nonzero(np.abs(hs.intra) > 1e-6)
                == 4*np.count_nonzero(exact([1., 0.] if nn == 1 else [0., 1.])))


def test_two_shells_that_are_close_stay_apart():
    """A chain with bonds of 0.995 and 1.005 has two different first
    shells, so t1 and t2 are the hoppings of the dimerized chain, with gap
    2|t1-t2|"""
    g = geometry.chain().get_supercell(2)
    g.r = np.array(g.r) + 0.005*np.array([[0., 0., 0.], [1., 0., 0.]])
    g.r2xyz()
    h = g.get_hamiltonian(has_spin=False, tij=[1., 0.7])
    assert abs(h.get_gap() - 0.6) < 1e-6
