import numpy as np

from pyqula import geometry
from pyqula import latticegas


def _small_lattice_gas(seed=0, filling=1./3.):
    """Small 0d lattice-gas instance with a couple of interaction shells,
    small enough that the tests below run in well under a second"""
    np.random.seed(seed)
    g = geometry.triangular_lattice()
    g = g.get_supercell(3) # 9 sites
    g.dimensionality = 0
    lg = latticegas.LatticeGas(g, filling=filling)
    lg.mu = np.random.uniform(-1., 1., lg.nsites)
    lg.add_interaction(Jij=[1., 0.5, 0.2])
    return lg


def _naive_structure_factor(r, den, q):
    """Independent, unoptimized reimplementation of S(q), used as a
    ground truth for get_structure_factor"""
    den0 = den - np.mean(den)
    phase = r[:, 0] * q[0] + r[:, 1] * q[1] + r[:, 2] * q[2]
    s = np.sum(den0 * np.exp(-1j * phase))
    return np.abs(s) ** 2 / len(den)


def test_local_mu_is_the_energy_of_adding_a_particle():
    """get_local_mu is E(n_i=1) - E(n_i=0) with the other sites as they
    are, from the total energy"""
    lg = _small_lattice_gas()
    local_mu = lg.get_local_mu()
    for ii in range(lg.nsites):
        den1, den0 = lg.den.copy(), lg.den.copy()
        den1[ii], den0[ii] = 1., 0.
        expected = (latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den1)
                - latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den0))
        assert np.isclose(local_mu[ii], expected)


def test_swap_delta_energy_matches_brute_force_recompute():
    """swap_delta_energy (O(degree), used by the annealer's hot loop)
    must agree with recomputing the full energy before/after the swap
    from scratch (O(n_pairs)) -- this is the correctness guarantee for
    the incremental-energy optimization in optimize_discrete"""
    np.random.seed(2)
    lg = _small_lattice_gas(seed=2)
    n = lg.nsites
    ptr, idx, jarr = latticegas._build_adjacency(n, lg.pairs, lg.j)
    for _ in range(200):
        den = latticegas.random_density(n, np.random.randint(1, n))
        i1, i2 = np.random.choice(n, 2, replace=False)
        e_before = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den)
        den2 = den.copy()
        den2[i1], den2[i2] = den2[i2], den2[i1]
        e_after = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den2)
        delta_fast = latticegas.swap_delta_energy(lg.mu, ptr, idx, jarr, den, i1, i2)
        assert np.isclose(e_after - e_before, delta_fast, atol=1e-10)


def test_optimize_energy_running_total_matches_full_recompute():
    """The incrementally-tracked running energy returned in `es` must
    not drift (via floating-point accumulation or a resync bug) from
    the energy of the actual final density it reports"""
    lg = _small_lattice_gas(seed=3)
    np.random.seed(3)
    es = lg.optimize_energy(temp=1.0, ntries=5000, resync_every=17)
    recomputed = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, lg.den)
    assert np.isclose(es[-1], recomputed, atol=1e-8)


def test_flip_delta_energy_matches_brute_force_recompute():
    """flip_delta_energy (the grand-canonical move, O(degree)) must
    agree with recomputing the full energy before/after the flip from
    scratch (O(n_pairs)) -- same correctness guarantee as
    test_swap_delta_energy_matches_brute_force_recompute, for the
    single-site-flip move instead of the swap move"""
    np.random.seed(5)
    lg = _small_lattice_gas(seed=5)
    n = lg.nsites
    ptr, idx, jarr = latticegas._build_adjacency(n, lg.pairs, lg.j)
    for _ in range(200):
        den = latticegas.random_density(n, np.random.randint(0, n + 1))
        i = np.random.randint(0, n)
        e_before = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den)
        den2 = den.copy()
        den2[i] = 1. - den2[i]
        e_after = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den2)
        delta_fast = latticegas.flip_delta_energy(lg.mu, ptr, idx, jarr, den, i)
        assert np.isclose(e_after - e_before, delta_fast, atol=1e-10)


def test_optimize_grand_canonical_running_total_matches_full_recompute():
    lg = _small_lattice_gas(seed=9)
    np.random.seed(9)
    es, ns = lg.optimize_grand_canonical(temp=1.0, ntries=3000, resync_every=17)
    recomputed = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, lg.den)
    assert np.isclose(es[-1], recomputed, atol=1e-8)
    assert np.isclose(ns[-1], np.sum(lg.den))


def test_a_coupling_given_once_per_bond_moves_with_its_energy():
    """The energy depends on J_ij+J_ji alone, so a function that gives each
    bond once is a model as any other. The energy that the swaps and the
    flips add up is n.J.n of the state they end in, and the local mu is the
    cost of a particle, in any unit of energy"""
    def fun(r1, r2): # a decaying coupling, only to the sites on the right
        dr = r2 - r1
        if dr[0] < 1e-3: return 0.
        return (1. + 0.3*np.sin(r1[0]))/np.linalg.norm(dr)**2

    for unit in (1., 1e-9):
        np.random.seed(10)
        g = geometry.triangular_lattice().get_supercell(3) # 9 sites
        g.dimensionality = 0
        lg = latticegas.LatticeGas(g, filling=1./3.)
        lg.mu = unit*np.random.uniform(-1., 1., lg.nsites)
        lg.add_tensor(lambda r1, r2: unit*fun(r1, r2))
        J = unit*np.array([[fun(r1, r2) for r2 in g.r] for r1 in g.r])
        energy = lambda n: lg.mu@n + n@J@n
        opts = dict(temp=unit, ntries=300, resync_every=0)
        es = lg.optimize_energy(**opts) # swaps
        assert abs(es[-1] - energy(lg.den)) < 1e-10*unit
        es, ns = lg.optimize_grand_canonical(**opts) # flips
        assert abs(es[-1] - energy(lg.den)) < 1e-10*unit
        for (i, mu) in enumerate(lg.get_local_mu()):
            n0, n1 = lg.den.copy(), lg.den.copy()
            n0[i], n1[i] = 0., 1.
            assert abs(mu - energy(n1) + energy(n0)) < 1e-10*unit


def test_structure_factor_matches_naive_reference():
    lg = _small_lattice_gas(seed=13)
    qs = [[0.3, 0., 0.], [0., 0.7, 0.], [0.5, 0.5, 0.]]
    qpath, sq = lg.get_structure_factor(qpath=qs)
    for i, q in enumerate(qs):
        expected = _naive_structure_factor(lg.geometry.r, lg.den, q)
        assert np.isclose(sq[i], expected)


def _periodic_gas_with_self_images(seed=0, filling=0.5):
    """A periodic 2x2 cell of the triangular lattice with three shells.
    The third shell, at distance 2, is a lattice vector of the cell, so
    every site is coupled to its own six images: pairs (i,i) in the folded
    couplings, next to the bonds between different sites"""
    np.random.seed(seed)
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites
    lg = latticegas.LatticeGas(g, filling=filling)
    lg.mu = np.random.uniform(-1., 1., lg.nsites)
    lg.add_interaction(Jij=[1., 0.5, 0.2])
    diag = (lg.pairs[:, 0] == lg.pairs[:, 1]) & (np.abs(lg.j) > 1e-8)
    assert np.any(diag) # the pairs of a site with its own images are there
    return lg


def test_moves_with_self_image_pairs_match_brute_force_recompute():
    """A pair (i,i) is one term J_ii*den_i**2 of the energy. The
    incremental energies counted it as a bond of i with a neighbor, so
    occupying an empty site missed its J_ii and a swap was off by J_ii
    of the two sites"""
    lg = _periodic_gas_with_self_images(seed=4)
    # pairs (i,i) that differ between sites, so that a swap sees J_ii-J_jj
    lg.pairs = np.concatenate([lg.pairs, [[0, 0], [1, 1]]])
    lg.j = np.concatenate([lg.j, [0.7, -0.4]])
    lg._adjacency = None
    n = lg.nsites
    ptr, idx, jarr = lg._get_adjacency()
    for _ in range(100):
        den = latticegas.random_density(n, np.random.randint(1, n))
        e0 = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den)
        i = np.random.randint(0, n)
        den2 = den.copy()
        den2[i] = 1. - den2[i]
        e2 = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den2)
        delta = latticegas.flip_delta_energy(lg.mu, ptr, idx, jarr, den, i)
        assert np.isclose(e2 - e0, delta, atol=1e-10)
        i1, i2 = np.random.choice(n, 2, replace=False)
        den3 = den.copy()
        den3[i1], den3[i2] = den3[i2], den3[i1]
        e3 = latticegas.energy_numba(lg.mu, lg.pairs, lg.j, den3)
        delta = latticegas.swap_delta_energy(lg.mu, ptr, idx, jarr, den, i1, i2)
        assert np.isclose(e3 - e0, delta, atol=1e-10)


def test_anneal_keeps_the_lowest_energy_it_visits():
    """A schedule that ends hot leaves its best state in the middle of a
    temperature stage, and the energy of the configuration that is kept is
    the lowest one of the whole trajectory"""
    for seed in range(3):
        lg = _small_lattice_gas(seed=seed)
        es = lg.anneal(temps=[6., 4.5], ntries=200)
        assert es[199] > np.min(es) and es[-1] > np.min(es) # both stages
        assert np.isclose(lg.get_energy(), np.min(es))


def test_a_new_filling_does_not_empty_the_configuration_kept_before():
    lg = _small_lattice_gas()
    best, kept = lg.den, lg.den.copy()
    lg.set_filling(1./3.)
    assert np.sum(best) == 3 and np.array_equal(best, kept)
