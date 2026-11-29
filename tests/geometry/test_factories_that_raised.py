"""Lattice factories that raised with their own defaults or with reasonable
inputs, until 29 November 2026. The record is in
future_development/internal_consistency.md, section "The factories that
raised". Each test checks an invariant of the object built: the number of
sites, the lattice vectors, or the spectrum of its Hamiltonian."""
import numpy as np
import pytest

from pyqula import geometry


def distinct_sites(g):
    """number of distinct positions, to 1e-6"""
    return len(np.unique(np.round(np.array(g.r), 6), axis=0))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_sierpinski_default_is_the_gasket(n):
    """the default mode is the triangular gasket: 3**n distinct sites, each
    with the two other corners of its smallest triangle at distance one,
    inside a triangle of side 2**n-1"""
    g = geometry.sierpinski(n=n)
    assert g.dimensionality == 0
    assert len(g.r) == 3**n
    assert distinct_sites(g) == 3**n
    r = np.array(g.r)
    d = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
    nn = np.sum(np.abs(d - 1.) < 1e-6, axis=1)
    assert nn.min() >= 2
    assert np.max(d) < 2**n - 1 + 1e-6


def test_sierpinski_default_equals_triangular_mode():
    g0 = geometry.sierpinski(n=3)
    g1 = geometry.sierpinski(n=3, mode="triangular")
    assert np.allclose(g0.r, g1.r)


def test_sierpinski_unknown_mode_names_it():
    with pytest.raises(ValueError, match="'triangle'"):
        geometry.sierpinski(mode="triangle")


def test_pentapartite_cell_has_five_sites():
    """five sites in a cell of five times the primitive area, two lattice
    vectors of equal length, and the six first neighbors of the triangular
    lattice around every site"""
    g0 = geometry.triangular_lattice()
    g = geometry.triangular_lattice_pentapartite()
    assert len(g.r) == 5
    area0 = np.linalg.norm(np.cross(g0.a1, g0.a2))
    assert abs(np.linalg.norm(np.cross(g.a1, g.a2)) - 5 * area0) < 1e-8
    assert abs(np.linalg.norm(g.a1) - np.linalg.norm(g.a2)) < 1e-8
    # first neighbors, with the images in the neighboring cells
    rs = [ri + i * g.a1 + j * g.a2 for ri in g.r
          for i in range(-2, 3) for j in range(-2, 3)]
    rs = np.array(rs)
    for ri in g.r:
        d = np.linalg.norm(rs - ri, axis=1)
        assert np.sum(np.abs(d - 1.) < 1e-6) == 6


def supercell_matrix_of(g, g0):
    """the integer 2x2 matrix M with A_S = M A up to a rotation of the
    plane, from the Gram matrices of the two pairs of lattice vectors"""
    A = np.array([g0.a1, g0.a2])[:, 0:2]
    S = np.array([g.a1, g.a2])[:, 0:2]
    rng = range(-4, 5)
    for m in np.array(np.meshgrid(rng, rng, rng, rng)).reshape(4, -1).T:
        M = m.reshape(2, 2)
        if np.allclose(M @ A @ A.T @ M.T, S @ S.T, atol=1e-8):
            return M
    raise AssertionError("no integer supercell matrix found")


def folded_spectrum(h0, M, k):
    """the eigenvalues of the unit cell h0 at the |det M| points of its
    Brillouin zone that fold onto the point k (fractional, in the
    reciprocal lattice of the supercell of matrix M)"""
    Minv = np.linalg.inv(M.astype(float))
    n = int(round(abs(np.linalg.det(M))))
    ks = []
    for G in np.array(np.meshgrid(range(-n, n + 1), range(-n, n + 1))
                      ).reshape(2, -1).T:
        kp = Minv @ (np.array(k[0:2]) + G)
        kp = np.mod(np.round(kp, 10), 1.)
        if not any(np.allclose(kp, q) for q in ks):
            ks.append(kp)
    assert len(ks) == n
    hk = h0.get_hk_gen()
    es = [np.linalg.eigvalsh(hk([q[0], q[1], 0.])) for q in ks]
    return np.sort(np.concatenate(es))


def test_pentapartite_bands_fold_the_triangular_band():
    """the five bands of the supercell at a generic k are the triangular
    band at the five k of the primitive zone that fold onto it"""
    g0 = geometry.triangular_lattice()
    g = geometry.triangular_lattice_pentapartite()
    M = supercell_matrix_of(g, g0)
    assert abs(round(np.linalg.det(M))) == 5
    h0 = g0.get_hamiltonian(has_spin=False)
    h = g.get_hamiltonian(has_spin=False)
    for k in ([0., 0.], [0.13, 0.31], [0.5, 0.2]):
        hk = h.get_hk_gen()([k[0], k[1], 0.])
        assert np.allclose(hk, np.conj(hk).T)
        e = np.sort(np.linalg.eigvalsh(hk))
        assert np.allclose(e, folded_spectrum(h0, M, k), atol=1e-8)


hexagonal = {"honeycomb_lattice": 2, "triangular_lattice": 1,
             "kagome_lattice": 3}  # sites per primitive cell


def loeschian(n):
    return any(i * i + i * j + j * j == n
               for i in range(n + 1) for j in range(n + 1))


@pytest.mark.parametrize("name", sorted(hexagonal))
@pytest.mark.parametrize("n", [2, 5, 6, 8, 10, 11, 14])
def test_hexagonal_supercell_that_cannot_exist_is_refused(name, n):
    """no pair of equal length at 60 degrees spans these n unit cells"""
    assert not loeschian(n)
    with pytest.raises(ValueError, match=r"i\^2\+ij\+j\^2"):
        getattr(geometry, name)(n)


@pytest.mark.parametrize("name", sorted(hexagonal))
@pytest.mark.parametrize("n", [3, 7, 27, 28, 49])
def test_hexagonal_supercell_of_n_cells(name, n):
    """n unit cells (27 and beyond are outside the default search window of
    target_angle_volume), with two lattice vectors of equal length at 60
    degrees and the area of n primitive cells"""
    assert loeschian(n)
    g0 = getattr(geometry, name)()
    g = getattr(geometry, name)(n)
    assert len(g.r) == n * hexagonal[name]
    l1, l2 = np.linalg.norm(g.a1), np.linalg.norm(g.a2)
    assert abs(l1 - l2) < 1e-8
    assert abs(g.a1 @ g.a2 / (l1 * l2) - 0.5) < 1e-8
    area0 = np.linalg.norm(np.cross(g0.a1, g0.a2))
    assert abs(np.linalg.norm(np.cross(g.a1, g.a2)) - n * area0) < 1e-6
    assert distinct_sites(g) == len(g.r)


def layers(g):
    """the sites of g grouped by their height, bottom first"""
    z = np.round(np.array(g.r)[:, 2], 6)
    return [np.array(g.r)[z == zi] for zi in np.unique(z)]


@pytest.mark.parametrize("m0", [1, 2])
def test_twisted_trilayer_is_the_bilayer_cell_with_three_layers(m0):
    """the cell of the twisted bilayer of the same m0, three layers of the
    same number of sites, the outer two aligned and the middle one rotated"""
    from pyqula import specialgeometry
    g2 = specialgeometry.twisted_bilayer(m0)
    g3 = specialgeometry.twisted_trilayer(m0)
    assert np.allclose(g3.a1, g2.a1) and np.allclose(g3.a2, g2.a2)
    assert 2 * len(g3.r) == 3 * len(g2.r)
    l3 = layers(g3)
    assert len(l3) == 3
    assert len(l3[0]) == len(l3[1]) == len(l3[2])
    def xy(r): return np.round(r[np.lexsort(r[:, 0:2].T), 0:2], 6)
    assert np.allclose(xy(l3[0]), xy(l3[2]))  # the outer layers aligned
    assert not np.allclose(xy(l3[0]), xy(l3[1]))  # the middle one rotated


def test_generalized_twisted_multilayer_defaults_to_graphene():
    """with its defaults, four layers of graphene, two rotated, in the cell
    of the twisted bilayer; a bilayer of two honeycomb layers has the cell
    and the sites of twisted_bilayer"""
    from pyqula import specialgeometry
    m0 = 2
    g2 = specialgeometry.twisted_bilayer(m0)
    g4 = specialgeometry.generalized_twisted_multilayer(m0)
    assert len(layers(g4)) == 4
    assert len(g4.r) == 2 * len(g2.r)
    assert np.allclose(g4.a1, g2.a1) and np.allclose(g4.a2, g2.a2)
    g0 = geometry.honeycomb_lattice()
    gb = specialgeometry.generalized_twisted_multilayer(m0, gf=[g0, g0],
                                                        rot=[1, 0])
    assert len(gb.r) == len(g2.r)
    assert np.allclose(gb.a1, g2.a1) and np.allclose(gb.a2, g2.a2)
    assert g0.has_sublattice  # the geometry passed in is not changed


def haldane_with_mass(g):
    """a Hamiltonian with E(k) != E(-k), so that a supercell built with the
    transposed matrix, or folded with -k, would not pass"""
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.2)
    return h


# sqrt(52) and sqrt(53) need entries beyond the default search window of 5
@pytest.mark.parametrize("f", [np.sqrt(3), np.sqrt(7), np.sqrt(13),
                               np.sqrt(52), np.sqrt(53)])
def test_hamiltonian_supercell_of_a_non_integer_factor(f):
    """h.get_supercell(np.sqrt(7)) has the cell of g.get_supercell(np.sqrt(7))
    in the frame of h, and its spectrum folds the one of the unit cell"""
    g0 = geometry.honeycomb_lattice()
    h0 = haldane_with_mass(g0)
    h = h0.get_supercell(f)
    gs = g0.get_supercell(f)
    n = int(round(f * f))
    assert len(h.geometry.r) == len(gs.r) == 2 * n
    assert h.intra.shape[0] == 2 * n
    for a, b in ((h.geometry.a1, gs.a1), (h.geometry.a2, gs.a2)):
        assert abs(np.linalg.norm(a) - np.linalg.norm(b)) < 1e-8
    assert abs(h.geometry.a1 @ h.geometry.a2 - gs.a1 @ gs.a2) < 1e-8
    assert abs(np.cross(h.geometry.a1, h.geometry.a2)[2]
               - np.cross(gs.a1, gs.a2)[2]) < 1e-8
    # not rotated: A_S = M A with M integer, in the frame of h
    A = np.array([g0.a1, g0.a2])[:, 0:2]
    S = np.array([h.geometry.a1, h.geometry.a2])[:, 0:2]
    M = S @ np.linalg.inv(A)
    assert np.allclose(M, np.round(M), atol=1e-8)
    M = np.round(M).astype(int)
    assert abs(round(np.linalg.det(M))) == n
    for k in ([0.13, 0.31], [-0.27, 0.08], [0.41, -0.36]):
        hk = h.get_hk_gen()([k[0], k[1], 0.])
        if hasattr(hk, "toarray"): hk = hk.toarray()  # sparse by default
        assert np.allclose(hk, np.conj(hk).T)
        e = np.sort(np.linalg.eigvalsh(hk))
        assert np.allclose(e, folded_spectrum(h0, M, k), atol=1e-8)
    # the folding test can tell k from -k on this Hamiltonian
    assert not np.allclose(folded_spectrum(h0, M, [0.13, 0.31]),
                           folded_spectrum(h0, M, [-0.13, -0.31]), atol=1e-4)


def test_folded_spectrum_tells_a_matrix_from_its_transpose():
    """control of folded_spectrum on a supercell of a non-symmetric matrix,
    since the matrix of the sqrt(7) cell happens to be symmetric"""
    h0 = haldane_with_mass(geometry.honeycomb_lattice())
    M = np.array([[2, 1], [0, 3]])
    h = h0.get_supercell(M)
    k = [0.13, 0.31]
    hk = h.get_hk_gen()([k[0], k[1], 0.])
    if hasattr(hk, "toarray"): hk = hk.toarray()
    e = np.sort(np.linalg.eigvalsh(hk))
    assert np.allclose(e, folded_spectrum(h0, M, k), atol=1e-8)
    assert not np.allclose(e, folded_spectrum(h0, M.T, k), atol=1e-4)


def test_hamiltonian_supercell_of_a_non_integer_factor_needs_2d():
    h = geometry.chain().get_hamiltonian(has_spin=False)
    with pytest.raises(NotImplementedError, match="only implemented in 2d"):
        h.get_supercell(np.sqrt(7))


def test_generalized_twisted_multilayer_one_geometry_per_layer():
    from pyqula import specialgeometry
    g0 = geometry.honeycomb_lattice()
    with pytest.raises(ValueError, match="one geometry per layer"):
        specialgeometry.generalized_twisted_multilayer(2, gf=[g0],
                                                       rot=[1, 0])
