import numpy as np

from pyqula import embedding, geometry, heterostructures


def _bulk_dos(energy, delta, nk=4000):
    """The local density of states of the square lattice, the average over
    k of the one of a chain with the onsite energy 2 cos(2 pi k)"""
    z = energy + 1j*delta - 2.*np.cos(2.*np.pi*np.arange(nk)/nk)
    return np.mean(np.abs(np.imag(1./np.sqrt(z**2-4.+0j))))/np.pi


def test_the_mean_over_k_counts_every_kpoint_once():
    """A transparent junction of the square lattice is the crystal, so the
    LDOS of its central cells is the one of the bulk, and so is the bulk
    density of states of embedding.bulk_and_surface (without its 1/pi).
    The mean over a periodic mesh converges exponentially at a finite
    broadening, and counting k=0 and k=1, the same point, as two leaves an
    error of 1/nk"""
    energy, delta = -3.5, 0.1
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    ref = _bulk_dos(energy, delta)
    ht = heterostructures.build(h, h, central=[h, h])
    d = ht.get_ldos(energy=energy, delta=delta, write=False)[2]
    assert np.max(np.abs(d - ref)) < 1e-3*ref
    db = embedding.bulk_and_surface(h, energies=np.array([energy]),
            delta=delta, write=False)[1]
    assert abs(db[0]/np.pi - ref) < 1e-3*ref


def test_the_map_places_each_site_where_the_crystal_has_it():
    """The junction runs along a2 of the leads and the interface along a1.
    The oracle is the periodic crystal of 16 cells along a2 with the same
    barrier: the LDOS of each site around the barrier, and its position
    with a2 turned to x, are those of the map, on a cell with two sites, a
    sublattice imbalance and lattice vectors at 60 degrees"""
    energy, delta, nk = 0.5, 0.4, 24
    g = geometry.honeycomb_lattice().get_supercell([2, 1]) # 4 sites
    h = g.get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.6)
    hb = h.copy()
    hb.add_onsite(4.)
    ks = np.arange(nk)/nk
    ht = heterostructures.build(h, h, central=[h, hb, h])
    (x, y, d) = ht.get_ldos(energy=energy, delta=delta, kpath=ks, nsuper=2,
                            write=False)
    # the crystal, a supercell along a2 with the barrier in its cell 8
    n, nc = len(g.r), 16
    hs = g.get_supercell([1, nc]).get_hamiltonian(has_spin=False)
    hs.add_sublattice_imbalance(0.6)
    barrier = np.diag(np.repeat(np.eye(nc)[8], n)*4.)
    hk = hs.get_hk_gen()
    ref = 0.
    for k in ks:
        m = np.array(hk([k, 0., 0.])) + barrier
        G = np.linalg.inv((energy + 1j*delta)*np.eye(n*nc) - m)
        ref = ref - np.diag(G).imag/np.pi/nk
    (c, s) = g.a2[:2]/np.linalg.norm(g.a2)
    R = np.array([[c, s], [-s, c]]) # turns a2 to x
    near = np.arange(7*n, 10*n) # the barrier and its neighbors
    r = hs.geometry.r[near]
    pos = [R@ri[:2] for ri in np.concatenate([r, r + g.a1])] # two copies
    val = np.concatenate([ref[near], ref[near]])
    pos = np.array(pos) - np.mean(pos, axis=0)
    out = np.array([x, y]).T - np.array([np.mean(x), np.mean(y)])
    for (p, v) in zip(pos, val): # the site of the map at each position
        dis = np.linalg.norm(out - p, axis=1)
        assert np.min(dis) < 1e-8
        assert abs(d[np.argmin(dis)] - v) < 1e-3*np.max(val)


def _barrier_dos(energy, delta, V, k=None):
    """The density of states of a site of energy V between two ends of the
    chain, G = 1/(z - V - 2 Sigma) with Sigma = (z - sqrt(z^2-4))/2, the
    average over k of the ones of the square lattice when k is given"""
    z = energy + 1j*delta - (0. if k is None else 2.*np.cos(2.*np.pi*k))
    s = z*np.sqrt(1. - 4./z**2 + 0j) # the branch that decays at large z
    return np.mean(-np.imag(1./(z - V - (z - s))))/np.pi


def test_a_central_region_of_one_cell():
    """The barrier of one site, a central region that is one block, has the
    LDOS and the DOS of its Green's function by hand, in 1D, in 2D with the
    average over k, and for one site given as a finite system"""
    energy, delta, V, nk = 0.4, 0.3, 1.5, 20
    kw = dict(energy=energy, delta=delta)
    ks = np.arange(nk)/nk
    for (g, k) in [(geometry.chain(), None), (geometry.square_lattice(), ks)]:
        h = g.get_hamiltonian(has_spin=False)
        hb = h.copy()
        hb.add_onsite(V)
        ht = heterostructures.build(h, h, central=[hb])
        ref = _barrier_dos(energy, delta, V, k)
        (x, y, d) = ht.get_ldos(kpath=k, write=False, **kw)
        assert len(d) == 1 and abs(d[0] - ref) < 1e-6*ref
        assert abs(ht.get_coupled_central_dos(nk=nk, **kw) - ref) < 1e-6*ref
    g = geometry.chain()
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(V)
    d = h.get_central_heterostructure().get_ldos(write=False, **kw)[2]
    ref = _barrier_dos(energy, delta, V)
    assert len(d) == 1 and abs(d[0] - ref) < 1e-6*ref
