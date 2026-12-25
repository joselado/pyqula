import numpy as np

from pyqula import geometry

# The "atomic" projection writes each eigenstate in real space as
# Psi(r) = sum_n Psi(n) phi(r-r_n) with an exponential orbital phi. The
# orbitals overlap, so |Psi(r)|^2 carries the cross terms between
# neighboring sites, and without a normalization per state a bonding state
# (same sign on neighbors) is about 50 times brighter than the antibonding
# one at the same density of states. In a system in the plane z=0 each state
# is normalized so that its integral over one unit cell is the weight it
# carries in the tight-binding map, so the integral of a map over one cell is
# the sum of the tight-binding map. A map does not depend on the points that
# are drawn.

DELTA = 0.2
NK = 20
# a coarse grid and a short orbital tail, for what does not integrate the map
GRID = dict(dr=0.4, ratomic=1.0)


def _integral(x, y, d, period_y=False):
    """The integral of a map over a window of one period along x, and along y
    if period_y: the last points of a periodic direction repeat the first"""
    xs, ys = np.unique(np.round(x, 10)), np.unique(np.round(y, 10))
    d = np.reshape(d, (len(xs), len(ys)))[:-1]
    if period_y: d = d[:, :-1]
    return np.sum(d)*(xs[1]-xs[0])*(ys[1]-ys[0])


def _honeycomb_window():
    """The rectangle 3 x sqrt(3) of the honeycomb lattice, two unit cells"""
    r = geometry.honeycomb_lattice().r
    (dx, dy) = ([3., np.sqrt(3.)] - np.ptp(r[:, :2], axis=0))/2.
    return dict(deltax=dx, deltay=dy, dr=0.1, ratomic=1.0)


def test_atomic_map_integrates_to_the_tb_map_on_a_ribbon():
    h = geometry.honeycomb_zigzag_ribbon(3).get_hamiltonian(has_spin=False)
    g = h.geometry
    energies = np.array([-2.0, -1.5, -0.5, 0.5, 1.5, 2.0])
    (x, y, es, atomic) = h.get_multildos(projection="atomic",
            energies=energies, delta=DELTA, nk=NK, write=False,
            deltax=(g.a1[0]-np.ptp(g.r[:, 0]))/2., deltay=6.,
            dr=0.1, ratomic=1.0)
    (_, _, _, tb) = h.get_multildos(projection="TB", energies=energies,
            delta=DELTA, nk=NK, write=False)
    integral = np.array([_integral(x, y, d) for d in atomic])
    reference = np.sum(tb, axis=1)/len(tb[0])*len(g.r) # of one cell
    assert np.max(np.abs(integral-reference)) < 2e-3*np.max(reference)
    # the spectrum of the bipartite ribbon is symmetric about zero
    assert np.max(np.abs(integral-integral[::-1])) < 2e-3*np.max(integral)


def _common(x, y, d, half):
    """The map on the points of a grid of step 1/4 inside the square of side
    2 half"""
    inds = (np.abs(x) < half+1e-6) & (np.abs(y) < half+1e-6)
    return d[inds]


def test_the_atomic_map_does_not_depend_on_the_window_nor_on_the_cell():
    """The LDOS at a point of a crystal is the same whatever is drawn around
    it, and in a supercell. At e=0 the 3x3 supercell folds k-points of the
    square lattice with different profiles, (0,1/2) and (1/3,1/6), to one
    level"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    kw = dict(e=0., delta=0.05, ratomic=0.7, projection="atomic", write=False)
    # windows of 5, 17 and 25 points of step 1/4
    small = h.get_ldos(nk=6, nrep=1, deltax=0.5, deltay=0.5, dr=0.199, **kw)
    large = h.get_ldos(nk=6, nrep=2, deltax=1., deltay=1., dr=0.235, **kw)
    hs = h.get_supercell((3, 3))
    folded = hs.get_ldos(nk=2, nrep=1, deltax=2., deltay=2., dr=0.2399, **kw)
    maps = [_common(*m, 0.5) for m in (small, large, folded)]
    assert [len(m) for m in maps] == [25, 25, 25]
    assert np.ptp(maps[0]) > 0.1*np.max(maps[0])
    assert np.max(np.abs(maps[0]-maps[1])) < 1e-8*np.max(maps[0])
    assert np.max(np.abs(maps[0]-maps[2])) < 1e-8*np.max(maps[0])


def _three_arms(p):
    """A site with three arms, which has two zero modes, with p added to the
    Hamiltonian"""
    g = geometry.square_lattice()
    g.dimensionality = 0
    g.r = np.array([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.]])
    g.r2xyz()
    g.has_sublattice = False
    h = g.get_hamiltonian(has_spin=False)
    h.intra = np.array(h.intra) + p
    return h


def test_the_atomic_map_of_a_degenerate_level_has_the_symmetry_of_the_system():
    """The two zero modes overlap in real space, and the diagonalization
    returns any basis of them, which a perturbation of 1e-10 changes. The
    map has to be the same, with the mirror x -> -x, and the same in a larger
    window"""
    kw = dict(e=0., delta=0.05, projection="atomic", write=False)
    p = np.random.RandomState(1).normal(size=(4, 4))*1e-10
    maps = [] # windows of side 4, and 8 in the last one, with step 1/4
    for (q, margin, dr) in ((0., 1., 0.235), (p+p.T, 1., 0.235),
                            (0., 3., 0.2424)):
        (x, y, d) = _three_arms(q).get_ldos(deltax=margin, deltay=margin+0.5,
                dr=dr, **kw)
        inds = (np.abs(x) < 2.+1e-6) & (np.abs(y-0.5) < 2.+1e-6)
        maps.append(d[inds].reshape(17, 17))
    assert np.max(np.abs(maps[0]-maps[0][::-1])) < 1e-8*np.max(maps[0])
    assert np.max(np.abs(maps[0]-maps[1])) < 1e-6*np.max(maps[0])
    assert np.max(np.abs(maps[0]-maps[2])) < 1e-8*np.max(maps[0])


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
        (x, y, d) = h.get_density(nk=6, nrep=1, write=False,
                **_honeycomb_window())
        n = np.sum(h.get_vev(nk=6)) # electrons of the cell
        assert abs(_integral(x, y, d, period_y=True)/2. - n) < 2e-3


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
    (x, y, d) = hs.get_ldos(e=0.3, projection="atomic",
            **_honeycomb_window(), **kw)
    tb = np.sum(hs.get_ldos(e=0.3, projection="TB", **kw)[2])
    assert abs(_integral(x, y, d, period_y=True)/2. - tb) < 2e-3*tb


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


def test_the_atomic_map_of_an_operator_is_its_local_matrix_element():
    """The map of sy, whose matrix is imaginary, on a chain with two sites
    per cell, Rashba spin-orbit coupling and a tilted exchange field: the
    states written in real space here, cell by cell with their Bloch phase,
    weighted with Re Psi^*(r) (sy Psi)(r) and normalized with the integral of
    |Psi(r)|^2 over one unit cell, on a mesh of its own"""
    h = geometry.bichain().get_hamiltonian(has_spin=True)
    h.add_rashba(0.3)
    h.add_exchange([0.1, 0.3, 0.2])
    h.add_sublattice_imbalance(0.4)
    (e0, delta, nk, ratomic) = (0.5, 0.2, 3, 0.5)
    (x, y, d) = h.get_ldos(e=e0, delta=delta, nk=nk, projection="atomic",
            operator="sy", nrep=1, dr=0.4, ratomic=ratomic, write=False)
    (r, a1) = (h.geometry.r, h.geometry.a1)
    # one period along x and the whole width along y, step 1/40
    (xc, yc) = [m.ravel() for m in np.meshgrid((np.arange(80)+0.5)/40.-1.,
            (np.arange(320)+0.5)/40.-4., indexing="ij")]
    def psi(v, k, x, y): # up and down
        out = np.zeros((2, len(x)), dtype=complex)
        for n in range(-8, 9):
            for i in range(len(r)):
                c = r[i]+n*a1
                phi = np.exp(-np.sqrt((x-c[0])**2+(y-c[1])**2)/ratomic)
                out += np.outer(v[2*i:2*i+2], phi)*np.exp(2j*np.pi*k*n)
        return out
    ref = np.zeros(len(x))
    for k in np.arange(nk)/nk:
        (es, vs) = np.linalg.eigh(np.array(h.get_hk_gen()([k, 0., 0.])))
        for (e, v) in zip(es, vs.T):
            norm = np.sum(np.abs(psi(v, k, xc, yc))**2)/40.**2
            (up, dn) = psi(v, k, x, y)
            sy = 2.*np.imag(np.conjugate(up)*dn)
            ref += sy/norm*delta/np.pi/((e-e0)**2+delta**2)/nk
    assert np.max(np.abs(ref)) > 0.02
    assert np.max(np.abs(d-ref)) < 1e-3*np.max(np.abs(ref))


def test_the_atomic_map_of_a_layer_out_of_the_plane():
    """The map at z=0 of a honeycomb layer at z=3, against the Bloch sums
    written here cell by cell, each state normalized over the volume, times
    the ratio 2 ratomic of the integrals of one orbital in the volume and in
    the plane. The mesh contains K, where the level is degenerate and
    its density in the plane is the smallest"""
    (z, e0, delta, nk, ratomic) = (3., 0., 0.1, 3, 1.)
    g = geometry.honeycomb_lattice()
    g.r = g.r + np.array([0., 0., z])
    g.r2xyz()
    h = g.get_hamiltonian(has_spin=False)
    (x, y, d) = h.get_ldos(e=e0, delta=delta, nk=nk, projection="atomic",
            nrep=1, dr=0.8, ratomic=ratomic, write=False)
    cells = [(i, j) for i in range(-9, 10) for j in range(-9, 10)]
    def bloch(k, r): # the sums of the two orbitals, on the points r
        out = np.zeros((2, len(r)), dtype=complex)
        for (i, j) in cells:
            for n in range(2):
                dr = r - g.r[n] - i*g.a1 - j*g.a2
                out[n] += np.exp(2j*np.pi*(k[0]*i+k[1]*j)
                        - np.sqrt(np.sum(dr**2, axis=1))/ratomic)
        return out
    # the volume of one cell, 10 x 10 points in the plane and step 1/4 in z
    (u, dz) = ((np.arange(10)+0.5)/10., 0.25)
    (u1, u2, zs) = [m.ravel() for m in np.meshgrid(u, u,
            np.arange(-28, 29)*dz+z, indexing="ij")]
    cell = np.outer(u1, g.a1) + np.outer(u2, g.a2)
    cell[:, 2] = zs
    dv = np.linalg.norm(np.cross(g.a1, g.a2))/100.*dz
    points = np.array([x, y, 0.*x]).T
    ref = np.zeros(len(x))
    for k in [(i/nk, j/nk) for i in range(nk) for j in range(nk)]:
        (es, vs) = np.linalg.eigh(np.array(h.get_hk_gen()([*k, 0.])))
        (fv, fp) = (bloch(k, cell), bloch(k, points))
        if es[1]-es[0] < 1e-6: levels = [[0, 1]] # at K
        else: levels = [[0], [1]]
        for l in levels:
            (psi, m) = (vs[:, l].T@fv, vs[:, l].T@fp)
            overlap = np.conjugate(psi)@psi.T*dv
            density = np.sum(np.conjugate(m)
                    * np.linalg.solve(overlap.T, m), axis=0).real
            ref += 2.*ratomic*density*delta/np.pi/(
                    (es[l[0]]-e0)**2+delta**2)/nk**2
    assert np.max(np.abs(d-ref)) < 5e-3*np.max(ref)


def test_the_atomic_map_with_wide_orbitals_integrates_to_the_tb_map():
    """With an orbital three times wider than the distance of the sites, an
    antibonding state cancels almost completely in real space"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    for e in (-3.9, 3.9): # one of them is the antibonding edge
        kw = dict(e=e, delta=0.1, nk=4, nrep=1, write=False)
        m = h.get_ldos(projection="atomic", deltax=0.5, deltay=0.5, dr=0.02,
                ratomic=3., **kw)
        tb = np.sum(h.get_ldos(projection="TB", **kw)[2])
        assert abs(_integral(*m, period_y=True)-tb) < 5e-3*tb
