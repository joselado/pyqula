import numpy as np

from pyqula import geometry
from pyqula import latticeising


def _small_lattice_ising(seed=0, m=0.0):
    """Small 0d Ising instance with a couple of interaction shells,
    small enough that the tests below run in well under a second"""
    np.random.seed(seed)
    g = geometry.triangular_lattice()
    g = g.get_supercell(3) # 9 sites
    g.dimensionality = 0
    li = latticeising.LatticeIsing(g, m=m)
    li.b = np.random.uniform(-1., 1., li.nsites)
    li.add_interaction(Jij=[1., 0.5, 0.2])
    return li


def test_ferromagnetic_coupling_orders_on_bipartite_lattice():
    """Sign-convention check: positive J must be ferromagnetic (favors
    alignment), not the LatticeGas convention (positive J repels).
    Uses a bipartite (square) lattice so ferromagnetic order is not
    frustrated"""
    np.random.seed(0)
    g = geometry.square_lattice().get_supercell(6)
    g.dimensionality = 0
    li = latticeising.LatticeIsing(g, m=0.0)
    li.add_interaction(Jij=[1.])
    li.anneal(temps=np.geomspace(3.0, 0.05, 10), ntries=2000)
    assert abs(li.get_magnetization()) > 0.9


def test_antiferromagnetic_coupling_orders_away_from_q_zero():
    """Negative J on a bipartite lattice must order into a checkerboard
    pattern, peaking the structure factor away from q=0"""
    np.random.seed(0)
    g = geometry.square_lattice().get_supercell(6)
    g.dimensionality = 0
    li = latticeising.LatticeIsing(g, m=0.0)
    li.add_interaction(Jij=[-1.])
    li.anneal(temps=np.geomspace(3.0, 0.05, 10), ntries=2000)
    _, sq0 = li.get_structure_factor(qpath=[[0., 0., 0.]])
    _, sq = li.get_structure_factor(nq=10)
    assert sq0[0] < 1e-10
    assert np.max(sq) > 1.0


def test_local_field_matches_flip_delta_identity():
    """get_local_field()[i] must satisfy flip_delta_energy_ising(...,i)
    == 2*s[i]*local_field[i] exactly, by construction"""
    li = _small_lattice_ising(seed=1)
    ptr, idx, jarr = li._get_adjacency()
    field = li.get_local_field()
    for i in range(li.nsites):
        delta = latticeising.flip_delta_energy_ising(li.b, ptr, idx, jarr, li.s, i)
        assert np.isclose(delta, 2. * li.s[i] * field[i])


def test_flip_delta_energy_matches_brute_force_recompute():
    np.random.seed(5)
    li = _small_lattice_ising(seed=5)
    n = li.nsites
    ptr, idx, jarr = latticeising._build_adjacency(n, li.pairs, li.j)
    for _ in range(200):
        s = latticeising.random_spins(n, np.random.randint(0, n + 1))
        i = np.random.randint(0, n)
        e_before = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s)
        s2 = s.copy()
        s2[i] = -s2[i]
        e_after = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s2)
        delta_fast = latticeising.flip_delta_energy_ising(li.b, ptr, idx, jarr, s, i)
        assert np.isclose(e_after - e_before, delta_fast, atol=1e-10)


def test_swap_delta_energy_matches_brute_force_recompute():
    np.random.seed(2)
    li = _small_lattice_ising(seed=2)
    n = li.nsites
    ptr, idx, jarr = latticeising._build_adjacency(n, li.pairs, li.j)
    for _ in range(200):
        s = latticeising.random_spins(n, np.random.randint(1, n))
        i1, i2 = np.random.choice(n, 2, replace=False)
        e_before = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s)
        s2 = s.copy()
        s2[i1], s2[i2] = s2[i2], s2[i1]
        e_after = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s2)
        delta_fast = latticeising.swap_delta_energy_ising(li.b, ptr, idx, jarr, s, i1, i2)
        assert np.isclose(e_after - e_before, delta_fast, atol=1e-10)


def test_optimize_energy_running_total_matches_full_recompute():
    li = _small_lattice_ising(seed=3)
    np.random.seed(3)
    es, ms = li.optimize_energy(temp=1.0, ntries=5000, resync_every=17)
    recomputed = latticeising.ising_energy_numba(li.b, li.pairs, li.j, li.s)
    assert np.isclose(es[-1], recomputed, atol=1e-8)
    assert np.isclose(ms[-1], np.sum(li.s))


def test_optimize_conserved_preserves_magnetization():
    li = _small_lattice_ising(seed=6)
    m0 = np.sum(li.s)
    np.random.seed(6)
    li.optimize_conserved(temp=0.5, ntries=1000)
    assert np.sum(li.s) == m0


def test_optimize_energy_zero_temperature_never_accepts_uphill_move():
    li = _small_lattice_ising(seed=7)
    np.random.seed(7)
    es, ms = li.optimize_energy(temp=0.0, ntries=2000)
    assert np.all(np.isfinite(es))
    assert np.all(np.diff(es) <= 1e-10)


def _periodic_ising_with_self_images(seed=0):
    """A periodic 2x2 cell of the triangular lattice with three shells.
    The third shell, at distance 2, is a lattice vector of the cell, so
    every site is coupled to its own six images: pairs (i,i) in the folded
    couplings, next to the bonds between different sites"""
    np.random.seed(seed)
    g = geometry.triangular_lattice().get_supercell(2) # 4 sites
    li = latticeising.LatticeIsing(g)
    li.b = np.random.uniform(-1., 1., li.nsites)
    li.add_interaction(Jij=[1., 0.5, 0.2])
    diag = (li.pairs[:, 0] == li.pairs[:, 1]) & (np.abs(li.j) > 1e-8)
    assert np.any(diag) # the pairs of a site with its own images are there
    return li


def test_moves_with_self_image_pairs_match_brute_force_recompute():
    """A pair (i,i) has the energy -J_ii*s_i**2 = -J_ii, which no flip and
    no swap changes. The incremental energies counted it as a bond of i
    with a neighbor, so on this cell every flip was charged 4*J_ii too
    much, and the local field had a spurious 2*J_ii*s_i"""
    li = _periodic_ising_with_self_images(seed=4)
    n = li.nsites
    ptr, idx, jarr = li._get_adjacency()
    for _ in range(100):
        s = latticeising.random_spins(n, np.random.randint(1, n))
        e0 = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s)
        i = np.random.randint(0, n)
        s2 = s.copy()
        s2[i] = -s2[i]
        e2 = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s2)
        delta = latticeising.flip_delta_energy_ising(li.b, ptr, idx, jarr, s, i)
        assert np.isclose(e2 - e0, delta, atol=1e-10)
        li.s = s
        field = li.get_local_field()
        assert np.isclose(delta, 2. * s[i] * field[i], atol=1e-10)
        i1, i2 = np.random.choice(n, 2, replace=False)
        s3 = s.copy()
        s3[i1], s3[i2] = s3[i2], s3[i1]
        e3 = latticeising.ising_energy_numba(li.b, li.pairs, li.j, s3)
        delta = latticeising.swap_delta_energy_ising(li.b, ptr, idx, jarr, s, i1, i2)
        assert np.isclose(e3 - e0, delta, atol=1e-10)


def test_a_coupling_given_once_per_bond_moves_with_its_energy():
    """The energy depends on J_ij+J_ji alone, so a function that gives each
    bond once is a model as any other: the energy that the flips and the
    exchanges add up is -b.s - s.J.s of the state they end in, and a flip
    costs twice the local field"""
    def fun(r1, r2): # a decaying coupling, only to the sites on the right
        dr = r2 - r1
        if dr[0] < 1e-3: return 0.
        return (1. + 0.3*np.sin(r1[0]))/np.linalg.norm(dr)**2

    np.random.seed(11)
    g = geometry.triangular_lattice().get_supercell(3) # 9 sites
    g.dimensionality = 0
    li = latticeising.LatticeIsing(g)
    li.add_field(np.random.uniform(-1., 1., li.nsites))
    li.add_tensor(fun)
    J = np.array([[fun(r1, r2) for r2 in g.r] for r1 in g.r])
    energy = lambda s: -li.b@s - s@J@s
    es = li.optimize_conserved(temp=1., ntries=300, resync_every=0)
    assert abs(es[-1] - energy(li.s)) < 1e-10
    es, ms = li.optimize_energy(temp=1., ntries=300, resync_every=0)
    assert abs(es[-1] - energy(li.s)) < 1e-10
    for (i, field) in enumerate(li.get_local_field()):
        s = li.s.copy()
        s[i] = -s[i]
        assert abs(2.*li.s[i]*field - energy(s) + energy(li.s)) < 1e-10


def test_anneal_keeps_the_lowest_energy_it_visits():
    """A schedule that ends hot leaves its best state in the middle of a
    temperature stage, and the energy of the configuration that is kept is
    the lowest one of the whole trajectory"""
    for seed in range(3):
        li = _small_lattice_ising(seed=seed)
        es, ms = li.anneal(temps=[8., 6.], ntries=200)
        assert es[199] > np.min(es) and es[-1] > np.min(es) # both stages
        assert np.isclose(li.get_energy(), np.min(es))


def test_multistart_of_hot_runs_finds_the_ground_state():
    """A ferromagnetic ring of 16 spins at a temperature twice its coupling
    per bond is aligned only about one percent of the time, so the last
    configuration of a run is a thermal one. The runs visit the ground
    state, with energy -2J per bond, and that is the one to keep"""
    np.random.seed(3)
    li = latticeising.LatticeIsing(geometry.chain().get_supercell(16))
    li.add_interaction(Jij=[1.])
    e = li.optimize_energy_multistart(nstart=10, temp=4., ntries=3000)
    assert np.isclose(e, -32.)
    assert np.isclose(li.get_energy(), e)
