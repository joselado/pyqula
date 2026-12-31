"""The surface density of states of a crystal whose hoppings reach several
cells. Written with a cell of n of them along the last lattice vector, the
same crystal has hoppings to the neighboring cell only, and the density of
states of its outermost cell is the one of the outermost n cells, so its
part on the first of them, or on the last one for the opposite surface, is
the surface density of states of the crystal."""
import numpy as np
import pytest

from pyqula import dos, geometry
from pyqula.multicell import Hopping


def _crystal(dim, reach):
    """A chain or a 2D lattice with two different sites per cell and generic
    hoppings up to `reach` cells along the last lattice vector, so that its
    two surfaces are different"""
    g = geometry.bichain() if dim == 1 else geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False).get_multicell()
    ts = {(0, 1): 1., (0, 2): .5*np.exp(.7j), (0, 3): .3*np.exp(-.4j)}
    ts = {d: t for (d, t) in ts.items() if d[1] <= reach}
    if dim == 2: ts.update({(1, 0): .6*np.exp(.3j), (1, 2): .2*np.exp(1j)})
    sites = np.array([[.3, 1.], [.2j, -.6]])
    h.intra = np.array([[.1, .4], [.4, -.3]])+0j
    h.hopping = [Hopping(d=(d[2-dim:]+(0, 0))[:3], m=t*sites)
                 for (d, t) in ts.items()]
    h.hopping += [Hopping(d=[-x for x in t.dir], m=t.m.conj().T)
                  for t in h.hopping]
    return h


@pytest.mark.parametrize("dim,reach", [(1, 3), (2, 2)])
def test_the_surface_dos_with_hoppings_to_several_cells(dim, reach):
    h = _crystal(dim, reach)
    layer = h.get_supercell(reach if dim == 1 else [1, reach])
    ds = []
    for (reverse, cell) in ((False, 0), (True, reach-1)):
        kw = dict(energies=[-.7, .2], delta=.1, reverse=reverse)
        outer = np.kron(np.diag(np.arange(reach) == cell), np.eye(2))
        ref = dos.surface_dos(layer, operator=outer, **kw)[1]
        ds.append(dos.surface_dos(h, **kw)[1])
        assert np.allclose(ds[-1], ref, rtol=2e-2)
    assert not np.allclose(ds[0], ds[1], rtol=.1) # the surfaces differ
