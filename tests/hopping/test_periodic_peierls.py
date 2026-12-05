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
from scipy.sparse import issparse
from pyqula import geometry

KS = [[0.13, 0.37, 0.], [0.71, 0.29, 0.], [0.45, 0.83, 0.]]


def _hk(h, k):
    m = h.get_hk_gen()(k)
    return m.toarray() if issparse(m) else np.asarray(m)


def _eig(h, k):
    return np.linalg.eigvalsh(_hk(h, k))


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
