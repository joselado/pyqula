import numpy as np

from pyqula import geometry
from pyqula import classicalspin


def test_add_tensor_matches_add_heisenberg():
    """add_tensor with a Heisenberg-generating function must reproduce
    the same energy as add_heisenberg's Hamiltonian-based pair
    construction -- two independent code paths for the same model"""
    g = geometry.chain()
    g = g.get_supercell(4)
    g.dimensionality = 0

    sm1 = classicalspin.SpinModel(g)
    sm1.add_heisenberg(Jij=[1.0], Jm=[1., 1., 1.])

    sm2 = classicalspin.SpinModel(g)
    fun = classicalspin.generating_functions(name="Heisenberg", J=1.0)
    sm2.add_tensor(fun)

    np.random.seed(2)
    theta = np.random.random(len(g.r)) * np.pi
    phi = np.random.random(len(g.r)) * np.pi * 2
    sm1.theta, sm1.phi = theta.copy(), phi.copy()
    sm2.theta, sm2.phi = theta.copy(), phi.copy()
    assert np.isclose(sm1.energy(), sm2.energy())


def test_local_energies_add_up_with_pairs_of_a_site_with_its_images():
    """On the periodic 2x2 cell of the triangular lattice the third shell,
    at distance 2, is a lattice vector of the cell, so every site is coupled
    to its own six images, a pair (i,i) with J_ii=6*0.2=1.2. The local
    energy halved that pair too, as if it were a bond between two sites,
    and the local energies added up to 2.4 less than the energy"""
    np.random.seed(3)
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1., 0.5, 0.2])
    diag = (sm.pairs[:, 0] == sm.pairs[:, 1]) & (np.abs(sm.j[:, 0, 0]) > 1e-8)
    assert np.any(diag) # the pairs of a site with its own images are there
    sm.add_field([0.1, -0.2, 0.3])
    sm.theta = np.random.random(sm.nspin)*np.pi # a generic state
    sm.phi = np.random.random(sm.nspin)*2.*np.pi
    local = sm.get_local_energy()
    assert np.isclose(np.sum(local), sm.energy(), atol=1e-4)


def _local_energy_from_the_total_energy(sm, ii):
    """The local energy of site ii through the total energy of a copy that
    keeps only the field on ii and the pairs touching ii, half of a bond
    and the whole of a pair of ii with its own images"""
    s = sm.copy()
    pairs, js = [], []
    for (p, j) in zip(sm.pairs, sm.j):
        if ii in p:
            pairs.append(p)
            js.append(j if p[0] == p[1] else j/2.)
    s.pairs = np.array(pairs).reshape((-1, 2))
    s.j = np.array(js).reshape((-1, 3, 3))
    s.b = sm.b*0.
    s.b[ii] = sm.b[ii]
    return s.get_energy()


def test_local_energy_is_the_energy_of_the_pairs_of_each_site():
    """The vectorized local energy against the total energy of the pairs of
    each site, on a cell with pairs of a site with its own images, an
    anisotropic exchange and a field, in a generic state"""
    np.random.seed(5)
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites
    sm = classicalspin.SpinModel(g)
    sm.add_heisenberg(Jij=[1., 0.5, 0.2], Jm=[1., 0.7, 1.3])
    sm.add_field([0.1, -0.2, 0.3])
    sm.theta = np.random.random(sm.nspin)*np.pi
    sm.phi = np.random.random(sm.nspin)*2.*np.pi
    local = sm.get_local_energy()
    ref = [_local_energy_from_the_total_energy(sm, i) for i in range(sm.nspin)]
    assert np.max(np.abs(local-np.array(ref))) < 1e-5


def test_a_cutoff_beyond_the_range_of_the_coupling_keeps_every_pair():
    """A coupling that vanishes beyond its range gives the same pairs and
    tensors, in the same order, whether add_tensor_2d calls it on every
    pair or only on the pairs within a cutoff larger than that range. The
    tensor is anisotropic, odd in the bond and rotated by a spiral, so a
    pair with its ends swapped or from the wrong image would show up"""
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites

    def fun(r1, r2): # first and second neighbors, with a bond-odd part
        dr = r2 - r1
        d = np.sqrt(dr.dot(dr))
        if d < 0.1 or d > 1.8: return np.zeros((3, 3))
        return np.diag([1., 0.6, 0.3])/d + np.outer(dr, [0.2, -0.1, 0.4])

    sm1 = classicalspin.SpinModel(g)
    sm1.add_tensor_2d(fun, ncells=2, vspiral=[0.1, 0.3])
    sm2 = classicalspin.SpinModel(g)
    sm2.add_tensor_2d(fun, ncells=2, vspiral=[0.1, 0.3], cutoff=2.)
    assert len(sm1.pairs) > 1 + 4*6 # the second shell is there
    assert np.array_equal(sm1.pairs, sm2.pairs)
    assert np.array_equal(sm1.j, sm2.j)
