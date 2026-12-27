"""A Hamiltonian read from the hopping file of Wannier90 has every hopping of
the file, and its supercell has the bands of the unit cell folded, with one
site per orbital."""
import numpy as np
import pytest

from pyqula import geometry, topology, wannier

WIN = """begin unit_cell_cart
ang
3.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 9.0
end unit_cell_cart
begin atoms_frac
Se 0.1 0.0 0.0
Nb 0.4 0.3 0.0
end atoms_frac
begin projections
Se:px
Nb:dz2
end projections
"""


def test_the_bands_of_a_file_with_hoppings_beyond_the_first_cells():
    rng = np.random.default_rng(0)
    m0 = rng.normal(size=(2, 2))
    hoppings = {(0, 0): m0 + m0.T}
    for d in ((1, 0), (0, 1), (1, -1), (2, 0), (1, -3)):
        m = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
        hoppings[d] = m
        hoppings[(-d[0], -d[1])] = m.conj().T
    with open("wannier.win", "w") as f: f.write(WIN)
    with open("hr.dat", "w") as f:
        for d, m in hoppings.items():
            for (i, j), t in np.ndenumerate(m):
                f.write("%d %d 0 %d %d %.10f %.10f\n"%(
                    *d, i + 1, j + 1, np.real(t), np.imag(t)))
    def bands(k): # from the hoppings, by hand
        return np.linalg.eigvalsh(sum(
            m*np.exp(2j*np.pi*np.dot(d, k)) for d, m in hoppings.items()))
    k = np.array([0.13, 0.27])
    h = wannier.read_hamiltonian("hr.dat")
    assert np.allclose(np.linalg.eigvalsh(h.get_hk_gen()([*k, 0.])), bands(k), atol=1e-8)
    h = wannier.read_supercell_hamiltonian("hr.dat", nsuper=2)
    folded = [bands((k + np.array([i, j]))/2.) for i in range(2) for j in range(2)]
    assert np.allclose(np.linalg.eigvalsh(h.get_hk_gen()([*k, 0.])),
                       np.sort(np.ravel(folded)), atol=1e-8)
    assert len(h.geometry.r) == h.intra.shape[0] == 8


def test_the_unit_of_the_cell():
    """The unit line of the cell is optional, with the Angstrom by default,
    and it can be bohr: the three files are one crystal. The positions in an
    atoms_cart block are not read, and the file is refused"""
    np.savetxt("hr.dat", [[0, 0, 0, i, i, i, 0] for i in (1, 2)])
    bohr = WIN.replace("ang", "bohr")
    for x in ("3.0", "4.0", "9.0"):
        bohr = bohr.replace(x, "%.10f"%(float(x)/0.529177210903))
    for win in (WIN, WIN.replace("ang\n", ""), bohr):
        with open("wannier.win", "w") as f: f.write(win)
        g = wannier.read_hamiltonian("hr.dat").geometry
        assert np.allclose([g.a1, g.a2, g.a3], np.diag([3., 4., 9.]))
        assert np.allclose(g.r, [[0.3, 0., 0.], [1.2, 1.2, 0.]])
    with open("wannier.win", "w") as f:
        f.write(WIN.replace("atoms_frac", "atoms_cart"))
    with pytest.raises(ValueError, match="atoms_cart"):
        wannier.read_hamiltonian("hr.dat")


def test_a_three_dimensional_file():
    """One orbital on the cubic lattice: the default k-path reaches the
    bottom of the band at -6t, a supercell of 2 has 8 sites, and the Drude
    weight is the same along the three axes and equal to the one of the
    cubic lattice of the package"""
    hc = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    with open("hr.dat", "w") as f:
        for d, m in hc.get_multihopping().get_dict().items():
            f.write("%d %d %d 1 1 %.10f 0.0\n"%(*d, np.real(m[0, 0])))
    h = wannier.read_multicell_hamiltonian("hr.dat", dim=3)
    e = h.get_bands(write=False)[1]
    assert np.allclose([np.min(e), np.max(e)], [-6., 6.])
    assert len(h.get_supercell(2).geometry.r) == 8
    D, Dc = [x.get_drude_weight(nk=8, T=0.5) for x in (h, hc)]
    assert np.allclose(D, Dc) and np.isclose(D[0, 0], D[2, 2])


def test_a_three_dimensional_cell_with_tilted_vectors():
    """The cubic lattice written in the cell of two sites with lattice
    vectors (1,1,0), (1,-1,0) and (1,0,1): the sites keep the fractions of
    the file, and the bands and the Drude weight are the ones of the cubic
    lattice"""
    A = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1]])
    fr = np.array([[0., 0., 0.], [-0.5, -0.5, 1.]])  # the second at (0,0,1)
    x = fr@A
    with open("hr.dat", "w") as f:
        for d in np.ndindex(5, 5, 5):
            d = np.array(d) - 2
            for i in range(2):
                for j in range(2):
                    r = d@A + x[j] - x[i]
                    if np.isclose(r@r, 1.):  # first neighbors
                        f.write("%d %d %d %d %d -1.0 0.0\n"%(*d, i+1, j+1))
    with open("wannier.win", "w") as f:
        f.write("begin unit_cell_cart\nang\n"
                + "\n".join("%d %d %d"%tuple(a) for a in A)
                + "\nend unit_cell_cart\nbegin projections\nCu:s\n"
                "end projections\nbegin atoms_frac\nCu 0 0 0\n"
                "Cu -0.5 -0.5 1\nend atoms_frac\n")
    h = wannier.read_multicell_hamiltonian("hr.dat", dim=3, skip_win=False)
    out = h.geometry.frac_r
    assert np.allclose(out[1] - out[0], fr[1] - fr[0])
    k = np.array([0.13, 0.21, 0.34])
    K = np.linalg.solve(A, 2.*np.pi*k)
    e = 2.*np.sum(np.cos(K))
    assert np.allclose(np.linalg.eigvalsh(h.get_hk_gen()(k)), [-abs(e), abs(e)])
    D = h.get_drude_weight(nk=8, T=0.5)
    hc = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    Dc = hc.get_drude_weight(nk=16, T=0.5)
    assert np.allclose(D, Dc, rtol=1e-2, atol=1e-6)


def test_the_invariant_of_a_spinful_file():
    """The Kane-Mele model written as a file with spinors has its Z2 number
    when it is read back. Read as spinless it would have the Chern number,
    which is zero with time reversal"""
    g = geometry.honeycomb_lattice()
    g.get_fractional()
    hkm = g.get_hamiltonian(has_spin=True)
    hkm.add_kane_mele(0.1)
    with open("hr.dat", "w") as f:
        for d, m in hkm.get_multihopping().get_dict().items():
            for (i, j), t in np.ndenumerate(np.asarray(m)):
                f.write("%d %d %d %d %d %.10f %.10f\n"%(
                    *d, i + 1, j + 1, t.real, t.imag))
    with open("wannier.win", "w") as f:
        f.write("spinors = .true. ! both spins\nbegin unit_cell_cart\n"
                + "\n".join("%.10f %.10f %.10f"%tuple(a)
                            for a in (g.a1, g.a2, g.a3))
                + "\nend unit_cell_cart\nbegin projections\nC:pz\n"
                "end projections\nbegin atoms_frac\n"
                + "".join("C %.10f %.10f 0.0\n"%tuple(r[0:2]) for r in g.frac_r)
                + "end atoms_frac\n")
    h = wannier.read_hamiltonian("hr.dat")
    assert len(h.geometry.r) == 2  # one site per orbital of both spins
    for hi in (h, wannier.read_multicell_hamiltonian("hr.dat", has_spin=True)):
        assert topology.z2_invariant(hi, nk=20, nt=20) == -1  # topological
