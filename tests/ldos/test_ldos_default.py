# The LDOS of a crystal with the default options, against closed forms: the
# k-integral has to resolve the broadening in one, two and three dimensions,
# and the cell chosen for the crystal is not in the result.
import numpy as np
import pytest

from pyqula import geometry, operators


def _ham(g):
    return g.get_hamiltonian(has_spin=False)


def _ldos(h, e, **kwargs):
    return np.array(h.get_ldos(e=e, nrep=1, write=False, **kwargs)[2])


def _square_dos(z):
    """-Im G(z)/pi per site of the square lattice at a complex energy,
    G = 1/(z M) with M the arithmetic-geometric mean of 1 and
    sqrt(1-(4/z)^2)"""
    z = np.asarray(z, dtype=complex)
    a, b = np.ones_like(z), np.sqrt(1. - (4./z)**2)
    for i in range(40):
        s = np.sqrt(a*b)
        a, b = (a + b)/2., np.where((s/a).real < 0., -s, s)
    return -(1./(z*a)).imag/np.pi


def _cubic_dos(z):
    """The cubic lattice is the square one averaged over the energies
    -2cos(k) of the third direction"""
    ks = np.pi*(np.arange(20000) + 0.5)/20000
    return np.mean(_square_dos(z - 2.*np.cos(ks)))


@pytest.mark.parametrize("cell", [1, 2])
def test_chain(cell):
    """1/(pi sqrt(4-E^2)) on every site, however the cell is chosen, and at
    E=0 too, where the bands of the cell of two sites cross"""
    h = _ham(geometry.chain().get_supercell(cell))
    es = np.array([0., 0.3, 0.618, 1.5])
    ref = 1./(np.pi*np.sqrt(4. - es**2))
    for (e, r) in zip(es, ref):
        assert np.allclose(_ldos(h, e), r, rtol=1e-3)
    maps = np.array(h.get_multildos(energies=es, write=False)[3])
    assert np.allclose(maps, ref[:, None], rtol=1e-2)


@pytest.mark.parametrize("cell", [1, 2])
@pytest.mark.parametrize("lattice,exact,delta", [
    (geometry.square_lattice, _square_dos, 0.05),
    (geometry.cubic_lattice, _cubic_dos, 1./6.)])
def test_crystal_and_its_supercell(lattice, exact, delta, cell):
    """The default map is the exact one at the default broadening, for the
    crystal and for its supercell, also at E=0, where the folded bands of
    the supercell cross"""
    h = _ham(lattice().get_supercell(cell))
    es = np.array([0., 0.37, 1.])
    maps = np.array(h.get_multildos(energies=es, write=False)[3])
    for (e, m) in zip(es, maps):
        ref = exact(e + 1j*delta)
        assert np.allclose(_ldos(h, e), ref, rtol=0.02)
        assert np.allclose(m, ref, rtol=0.02)


def test_long_cell_in_another_unit_of_energy():
    """A cell of 20 unit cells in a row gives the map of the unit cell, and
    with every hopping multiplied by 2.7 the LDOS is divided by 2.7"""
    g = geometry.honeycomb_lattice()
    ref = np.mean(_ldos(_ham(g), 1.))
    h = 2.7*_ham(g.get_supercell((20, 1)))
    assert np.allclose(_ldos(h, 2.7)*2.7, ref, rtol=0.01)


def test_operator_that_needs_the_states():
    """The identity as a function, that has no matrix, gives the LDOS of the
    default route"""
    h = _ham(geometry.honeycomb_lattice())
    h.add_haldane(0.1)
    one = operators.Operator(lambda w, k=None: w)
    assert np.allclose(_ldos(h, 0.5, operator=one), _ldos(h, 0.5), rtol=0.01)


@pytest.mark.parametrize("lattice,exact,rtol", [
    (geometry.square_lattice, _square_dos, 1e-4),
    (geometry.cubic_lattice, _cubic_dos, 1e-2)])
def test_broadening_below_the_one_of_the_default_mesh(lattice, exact, rtol):
    """A small delta is resolved too"""
    h = _ham(lattice())
    for e in [0.3, 1.3]:
        assert np.allclose(_ldos(h, e, delta=1e-3), exact(e + 1e-3j),
                           rtol=rtol)


def test_kagome_lattice_next_to_its_flat_band():
    """The bands of the kagome lattice are a flat one at E=-2, with one of
    the three states of the cell, and those of the honeycomb lattice shifted
    by one. At the flat band the Green's function is as large as 1/delta"""
    hk = _ham(geometry.kagome_lattice())
    hh = _ham(geometry.honeycomb_lattice())
    delta = 1e-3
    for e in [-2., -1.99]:
        flat = delta/((e + 2.)**2 + delta**2)/np.pi
        ref = flat + np.sum(_ldos(hh, e - 1., delta=delta, mode="green"))
        assert np.isclose(np.sum(_ldos(hk, e, delta=delta)), ref, rtol=1e-3)


def test_atomic_map_does_not_depend_on_the_cell():
    """The map with atomic orbitals is a property of the crystal: with the
    default mesh and broadening a chain gives the same one in a cell of one
    and of two sites, up to what is left of the mesh"""
    means = []
    for cell in (1, 2):
        h = _ham(geometry.chain().get_supercell(cell))
        (x, y, d) = h.get_ldos(e=0.3, nrep=3, projection="atomic", dr=0.1,
                               write=False)
        means.append(np.mean(d[np.abs(x) < 0.5]))  # one period of the chain
    assert np.isclose(means[0], means[1], rtol=0.3)
