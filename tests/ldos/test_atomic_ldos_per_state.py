import numpy as np

from pyqula import geometry

# The "atomic" projection writes each eigenstate in real space as
# Psi(r) = sum_n Psi(n) phi(r-r_n) with an exponential orbital phi. The
# orbitals overlap, so |Psi(r)|^2 carries the cross terms between
# neighboring sites, and without a normalization per state a bonding state
# (same sign on neighbors) came out about 50 times brighter than the
# antibonding one at the same density of states. Each state is now
# normalized on the grid so that its integral is the weight it carries in
# the tight-binding map. On a bipartite lattice the spectrum is symmetric,
# so the integrated map at w and -w must be equal, and both must be the
# sum of the tight-binding map at that energy.

DELTA = 0.2
NK = 20
# a coarse grid and a short orbital tail: the normalization is exact on
# any grid, so resolving the profile is not the point here
GRID = dict(dr=0.4, ratomic=1.0)


def _cell_area(x, y):
    xs, ys = np.unique(np.round(x, 10)), np.unique(np.round(y, 10))
    return (xs[1]-xs[0])*(ys[1]-ys[0])


def test_atomic_map_integrates_to_the_tb_map_on_a_ribbon():
    h = geometry.honeycomb_zigzag_ribbon(3).get_hamiltonian(has_spin=False)
    energies = np.array([-2.0, -1.5, -0.5, 0.5, 1.5, 2.0])
    (x, y, es, atomic) = h.get_multildos(projection="atomic",
            energies=energies, delta=DELTA, nk=NK, write=False, **GRID)
    (_, _, _, tb) = h.get_multildos(projection="TB", energies=energies,
            delta=DELTA, nk=NK, write=False)
    integral = np.sum(atomic, axis=1)*_cell_area(x, y)
    reference = np.sum(tb, axis=1)
    assert np.max(np.abs(integral-reference)) < 1e-6*np.max(reference)
    # the spectrum of the bipartite ribbon is symmetric about zero
    assert np.max(np.abs(integral-integral[::-1])) < 1e-6*np.max(integral)


def _honeycomb(onsite, nambu=False, pairing=0.):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_onsite(onsite)
    h.add_sublattice_imbalance(0.4)
    if nambu: h.setup_nambu_spinor()
    if pairing != 0.: h.add_swave(pairing)
    return h


def test_the_density_of_a_superconductor_integrates_to_its_electrons():
    """The electron part of the states below zero is the number of
    electrons, whatever the pairing: an empty band has none, although half
    of the states of the Nambu Hamiltonian are below zero"""
    for (onsite, pairing) in ((4., 0.01), (1.5, 0.3)):
        h = _honeycomb(onsite, pairing=pairing)
        (x, y, d) = h.get_density(nk=6, nrep=1, write=False, **GRID)
        n = np.sum(h.get_vev(nk=6)) # electrons of the cell
        assert abs(np.sum(d)*_cell_area(x, y) - n) < 1e-8


def test_the_atomic_map_counts_the_holes_of_a_nambu_hamiltonian():
    """Without pairing the map of the Nambu Hamiltonian at e is the one of
    the electrons at e plus the one at -e, since the holes have the same
    profile, and it integrates to the tight-binding map, with pairing too"""
    kw = dict(delta=0.1, nk=6, nrep=1, write=False)
    h, hb = _honeycomb(0.7), _honeycomb(0.7, nambu=True)
    maps = [np.array(x.get_ldos(e=e, projection="atomic", **GRID, **kw)[2])
            for (x, e) in ((hb, 0.3), (h, 0.3), (h, -0.3))]
    assert np.max(np.abs(maps[0]-maps[1]-maps[2])) < 1e-8*np.max(maps[0])
    hs = _honeycomb(0.7, pairing=0.2)
    (x, y, d) = hs.get_ldos(e=0.3, projection="atomic", **GRID, **kw)
    tb = hs.get_ldos(e=0.3, projection="TB", **kw)[2]
    assert abs(np.sum(d)*_cell_area(x, y) - np.sum(tb)) < 1e-6


def test_a_few_states_per_kpoint_are_the_ones_at_the_energy_of_the_map():
    """With num_bands the states come from around the energies, not from
    around zero, so away from zero the map of a sparse supercell is the one
    of every state up to the Lorentzian tails of the farther states"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h = h.get_supercell(4) # a sparse Hamiltonian of 32 states
    kw = dict(projection="atomic", energies=[2.0], delta=0.05, nk=3,
            nrep=1, write=False, **GRID)
    full = np.array(h.get_multildos(**kw)[3])
    few = np.array(h.get_multildos(num_bands=6, **kw)[3])
    assert np.max(np.abs(few-full)) < 0.06*np.max(full)
