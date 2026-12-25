"""The maps drawn over several cells give each value at the site it belongs
to, for a cell whose sites do not average to the origin and for an even
number of cells."""
import numpy as np
import pytest

from pyqula import geometry


@pytest.mark.parametrize("nrep", [5, 2])
def test_every_point_of_a_map_is_a_site_with_its_own_value(nrep):
    """A honeycomb supercell with a vacancy and an onsite energy that is
    different on every site"""
    g = geometry.honeycomb_lattice().get_supercell(2).remove(0)
    n = len(g.r)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(np.linspace(-1., 1., n))
    kw = dict(e=0.2, delta=0.3, nk=2, write=False)
    d0 = h.get_ldos(nrep=1, **kw)[2]  # one cell, in the order of the sites
    assert np.min(np.diff(np.sort(d0))) > 1e-5  # the sites are told apart
    g.write_profile(d0, name="PROFILE.OUT", nrep=nrep)
    profile = np.loadtxt("PROFILE.OUT")[:, 0:3].T
    g.write_positions(nrep=nrep)  # the same sites, in the same order
    assert np.allclose(np.loadtxt("POSITIONS.OUT")[:, 0:2], profile[0:2].T)
    cells = np.arange(-nrep, nrep+1)
    for (x, y, d) in [h.get_ldos(nrep=nrep, **kw), profile]:
        assert len(d) == n*nrep**2
        for i in range(n):  # the points with the value of the site i
            ind = np.abs(d-d0[i]) < 4e-6
            assert np.sum(ind) == nrep**2
            sites = np.array([(g.r[i]+n1*g.a1+n2*g.a2)[0:2]
                              for n1 in cells for n2 in cells])
            for p in np.array([x, y]).T[ind]:
                assert np.min(np.linalg.norm(sites-p, axis=1)) < 1e-6


def test_written_bonds_join_sites_of_the_crystal():
    """The bonds of the same cell, whose ends are first neighbors"""
    g = geometry.honeycomb_lattice().get_supercell(2).remove(0)
    h = g.get_hamiltonian(has_spin=False)
    h.write_hopping(nrep=3)
    m = np.loadtxt("HOPPING.OUT")
    cells = np.arange(-3, 4)
    sites = np.array([(r+n1*g.a1+n2*g.a2)[0:2]
                      for r in g.r for n1 in cells for n2 in cells])
    for p in np.concatenate([m[:, 0:2], m[:, 2:4]]):
        assert np.min(np.linalg.norm(sites-p, axis=1)) < 1e-6
    assert np.allclose(np.linalg.norm(m[:, 0:2]-m[:, 2:4], axis=1), 1.)
