"""h.add_periodic_peierls(nphi) puts nphi flux quanta through a periodic 2D cell.

h.add_peierls(B) evaluates the Cartesian Landau gauge on every replica, so on
a periodic supercell it is periodic only when B*a_y*dx is an integer for
every bond crossing the boundary. add_periodic_peierls uses the Landau gauge
in the fractional coordinates of the cell, plus the phase of the magnetic
translation on the bonds that cross the a2 boundary, which is periodic for any
integer nphi and any pair of lattice vectors. These tests hold it to
gauge-invariant facts: the flux through every plaquette, Hermiticity, the
Landau level counts, the Hofstadter spectrum of an independent Harper matrix,
the TKNN Chern numbers, and the spectrum of add_peierls where that one is right.
"""
import numpy as np
import pytest
from scipy.sparse import issparse
from pyqula import geometry
from pyqula.geometrytk import lattices

KS = [[0.13, 0.37, 0.], [0.71, 0.29, 0.], [0.45, 0.83, 0.]]


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if issparse(m) else np.asarray(m)


def _eig(h, k):
    return np.linalg.eigvalsh(_hk(h, k))


def _area(g):
    return abs(g.a1[0]*g.a2[1] - g.a1[1]*g.a2[0])


def test_the_bloch_hamiltonian_is_hermitian_for_every_integer_flux():
    cells = [geometry.honeycomb_lattice().get_supercell(4),
             lattices.honeycomb_lattice_square_cell().get_supercell([2, 3]),
             geometry.square_lattice().get_supercell([[5, 0], [2, 4]])]
    for g in cells:
        for nphi in [1, 2, 3, 5, 7, -2]:
            h = g.get_hamiltonian(has_spin=False, tij=[1., 0.4])
            h.add_periodic_peierls(nphi)
            for k in KS:
                m = _hk(h, k)
                assert np.max(np.abs(m - m.conj().T)) < 1e-12, (nphi, k)


def _plaquette_errors(h, loops, nphi_per_area):
    """Product of the hopping phases around each loop of lattice points,
    against exp(-2 pi i B area): the sign of add_peierls for B>0"""
    g = h.geometry
    a = np.array([g.a1[:2], g.a2[:2]]).T
    def locate(p):  # site index and cell of the lattice point p
        for i, ri in enumerate(g.r):
            s = np.linalg.solve(a, np.array(p, dtype=float) - ri[:2])
            if np.max(np.abs(s - np.round(s))) < 1e-8:
                return i, np.round(s).astype(int)
        raise ValueError("no site at " + str(p))
    def element(p, q):  # hop from the point q to the point p
        (i, ci), (j, cj) = locate(p), locate(q)
        d = cj - ci
        if d[0] == 0 and d[1] == 0: m = h.intra
        else:
            m = [t.m for t in h.hopping
                 if t.dir[0] == d[0] and t.dir[1] == d[1]][0]
        return complex(m[i, j])
    errors = []
    for loop, area in loops:
        p = 1.
        for start, end in zip(loop, loop[1:] + loop[:1]):
            e = element(end, start)
            p *= e/abs(e)
        errors.append(abs(p - np.exp(-2j*np.pi*nphi_per_area*area)))
    return max(errors)


def _square_and_triangle_loops(L):
    """Every unit square and both of its triangles on an LxL torus, counter
    clockwise, the ones that cross the boundaries and the corner included"""
    loops = []
    for x in range(L):
        for y in range(L):
            loops.append(([(x, y), (x+1, y), (x+1, y+1), (x, y+1)], 1.))
            loops.append(([(x, y), (x+1, y), (x+1, y+1)], 0.5))
            loops.append(([(x, y), (x+1, y+1), (x, y+1)], 0.5))
    return loops


def test_every_plaquette_carries_the_flux_of_add_peierls():
    """The flux through each plaquette, at the two boundaries and at the
    corner (second-neighbour diagonals) too, in the direction of
    add_peierls for the same B, for a1 and a2 in either order"""
    L = 5
    loops = _square_and_triangle_loops(L)
    g = geometry.square_lattice().get_supercell(L)
    swapped = g.copy()
    swapped.a1, swapped.a2 = g.a2.copy(), g.a1.copy()
    for cell in [g, swapped]:
        for nphi in [1, 2, 3, -1]:
            h = cell.get_hamiltonian(has_spin=False, tij=[1., 0.5])
            h.add_periodic_peierls(nphi)
            assert _plaquette_errors(h, loops, nphi/L**2) < 1e-12, nphi
    # the reference sign: add_peierls where its gauge is periodic
    h = g.get_hamiltonian(has_spin=False, tij=[1., 0.5])
    h.add_peierls(L/L**2)
    assert _plaquette_errors(h, loops, L/L**2) < 1e-12


def test_graphene_on_a_torus_has_two_zero_modes_per_flux_quantum():
    g = geometry.honeycomb_lattice().get_supercell(12)
    for nphi in [1, 2, 3]:
        h = g.get_hamiltonian(has_spin=False)
        h.add_periodic_peierls(nphi)
        for k in KS[:2]:
            e = np.sort(np.abs(_eig(h, k)))
            assert e[2*nphi-1] < 1e-5  # the n=0 Landau level
            assert e[2*nphi] > 0.2  # the n=1 level, 0.27t at nphi=1
    # in the gauge of add_peierls the same field is not periodic on this
    # cell (its H(k) was not Hermitian), so add_peierls refuses it
    h = g.get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError, match="not periodic"):
        h.add_peierls(1./_area(g))


def test_the_lowest_landau_level_of_the_square_lattice_holds_nphi_states():
    L = 24
    g = geometry.square_lattice().get_supercell(L)
    for nphi in [2, 3, 5]:  # nphi/L is not an integer: add_peierls fails
        h = g.get_hamiltonian(has_spin=False)
        h.add_periodic_peierls(nphi)
        for k in KS[:2]:
            e = _eig(h, k)
            assert e[nphi-1] - e[0] < 1e-8  # degenerate
            assert e[nphi] - e[nphi-1] > 0.03  # gap to the next level
            hbarwc = 4*np.pi*nphi/L**2  # cyclotron energy, 2 t B 2 pi
            assert abs(e[0] - (-4 + hbarwc/2)) < 0.1*hbarwc


def _harper(q, kx, ky, t=-1.):
    """The q x 1 magnetic unit cell of the square lattice at flux 1/q, in
    the Landau gauge with the vector potential along y"""
    m = np.zeros((q, q), dtype=complex)
    for x in range(q):
        m[x, x] = 2*t*np.cos(ky + 2*np.pi*x/q)
        hop = t*(np.exp(1j*kx*q) if x == q-1 else 1.)
        m[(x+1) % q, x] += hop
        m[x, (x+1) % q] += np.conj(hop)
    return m


def test_the_hofstadter_spectrum_of_the_minimal_magnetic_cell():
    """On a q x 1 cell with one flux quantum, the characteristic polynomial
    of H(k) is P(E) minus a function of k only (Chambers), so every
    coefficient but the constant one is that of the Harper matrix"""
    for q in [3, 4, 5, 7]:
        g = geometry.square_lattice().get_supercell([q, 1])
        h = g.get_hamiltonian(has_spin=False)
        h.add_periodic_peierls(1)
        ref = np.poly(np.linalg.eigvalsh(_harper(q, 0.3, 0.7)))
        for k in KS:
            c = np.poly(_eig(h, k))
            assert np.max(np.abs(c[:-1] - ref[:-1])) < 1e-9, (q, k)


def test_the_hofstadter_bands_of_a_large_torus():
    """An LxL torus at nphi/L^2 = 1/q, with nphi/L not an integer: each of
    the q Harper bands holds nphi states, and none falls in a gap"""
    kk = np.linspace(0, 2*np.pi, 41)
    for L, q in [(6, 4), (6, 9), (4, 8)]:
        nphi = L*L//q
        bands = np.array([np.linalg.eigvalsh(_harper(q, kx/q, ky))
                          for kx in kk for ky in kk])
        lo, hi = bands.min(axis=0) - 1e-6, bands.max(axis=0) + 1e-6
        g = geometry.square_lattice().get_supercell(L)
        h = g.get_hamiltonian(has_spin=False)
        h.add_periodic_peierls(nphi)
        for k in KS[:2]:
            e = _eig(h, k)
            counts = [np.sum((e > lo[i]) & (e < hi[i])) for i in range(q)]
            assert counts == [nphi]*q, (L, q, counts)


def _tknn(r, q):
    """Hall conductance of the r lowest bands at flux 1/q: r = q s + t
    with |t| < q/2 (q odd)"""
    t = r % q
    return t - q if t > q/2 else t


def _gap_centers(h, nbands):
    kk = np.linspace(0, 1, 9)
    es = np.array([_eig(h, [a, b, 0.]) for a in kk for b in kk])
    return [(es[:, r-1].max() + es[:, r].min())/2 for r in range(1, nbands)]


def test_the_chern_number_of_each_hofstadter_gap():
    """The TKNN value, with the sign of add_peierls where that one is right
    (a q x q cell with q flux quanta)"""
    q = 5
    g = geometry.square_lattice().get_supercell([q, 1])
    h = g.get_hamiltonian(has_spin=False)
    h.add_periodic_peierls(1)
    h0 = geometry.square_lattice().get_supercell(q).get_hamiltonian(
            has_spin=False)
    h0.add_peierls(1./q)
    for r, eg in enumerate(_gap_centers(h, q), 1):
        hc = h.copy()
        hc.add_onsite(-eg)
        c = hc.get_chern(nk=20, write=False)
        assert abs(c - _tknn(r, q)) < 1e-6, (r, c)
        hc = h0.copy()  # the same values from add_peierls
        hc.add_onsite(-eg)
        assert abs(hc.get_chern(nk=8, write=False) - _tknn(r, q)) < 1e-6


def test_the_spectrum_of_add_peierls_where_its_gauge_is_periodic():
    """Where B a_y dx is an integer on every crossing bond, the two gauges
    differ (the Bloch matrices are not the same on these cells) but give
    the same spectrum at every k"""
    gs = geometry.square_lattice().get_supercell([[6, 0], [1, 6]])
    gh = geometry.honeycomb_lattice().get_supercell(4)
    gr = lattices.honeycomb_lattice_square_cell().get_supercell([2, 6])
    for g, nphi in [(gs, 6), (gh, 24), (gr, 12)]:
        h0 = g.get_hamiltonian(has_spin=False)
        h0.add_peierls(nphi/_area(g))
        h1 = g.get_hamiltonian(has_spin=False)
        h1.add_periodic_peierls(nphi)
        if g is not gr:  # on an axis-aligned cell the matrices coincide
            assert np.max(np.abs(_hk(h0, KS[0]) - _hk(h1, KS[0]))) > 0.5
        for k in KS:
            assert np.max(np.abs(_eig(h0, k) - _eig(h1, k))) < 1e-10


def test_spin_and_nambu_commute_with_the_field():
    """The field acts on the orbital part only, and the hole block takes
    the conjugate phase, so adding it before or after turn_spinful or
    turn_nambu gives the same Bloch matrix"""
    g = geometry.honeycomb_lattice().get_supercell(3)
    before = g.get_hamiltonian(has_spin=False)
    before.add_periodic_peierls(2)
    before.turn_spinful()
    after = g.get_hamiltonian(has_spin=True)
    after.add_periodic_peierls(2)
    for k in KS:
        assert np.max(np.abs(_hk(before, k) - _hk(after, k))) < 1e-12
    before.turn_nambu()
    after = g.get_hamiltonian(has_spin=True)
    after.turn_nambu()
    after.add_periodic_peierls(2)
    for k in KS:
        m1, m2 = _hk(before, k), _hk(after, k)
        assert np.max(np.abs(m2 - m2.conj().T)) < 1e-12
        assert np.max(np.abs(m1 - m2)) < 1e-12


def test_a_sparse_hamiltonian_stays_sparse():
    g = geometry.honeycomb_lattice().get_supercell(4)
    hs = g.get_hamiltonian(has_spin=False, is_sparse=True)
    hs.add_periodic_peierls(3)
    assert issparse(hs.intra) and all(issparse(t.m) for t in hs.hopping)
    hd = g.get_hamiltonian(has_spin=False)
    hd.add_periodic_peierls(3)
    for k in KS:
        assert np.max(np.abs(_hk(hs, k) - _hk(hd, k))) < 1e-14


def test_refusals():
    h = geometry.honeycomb_lattice().get_supercell(3).get_hamiltonian()
    with pytest.raises(ValueError, match="integer number of flux"):
        h.copy().add_periodic_peierls(1.5)
    with pytest.raises(TypeError):
        h.copy().add_periodic_peierls("one")
    with pytest.raises(ValueError, match="two-dimensional"):
        geometry.honeycomb_zigzag_ribbon(4).get_hamiltonian(
                ).add_periodic_peierls(1)
    hp = h.copy()
    hp.add_swave(0.1)
    with pytest.raises(NotImplementedError):
        hp.add_periodic_peierls(1)
    h.add_periodic_peierls(2.0)  # an integral float is accepted
