"""kpm.edge_dos, the KPM local density of states of the first cell of a
ribbon of w cells (and of its middle cell with bulk=True), behind the 2D
branch of kdos.write_surface_kpm. It crashed on every input, adding the
complex profile of the moments to a real array."""
import numpy as np

from pyqula import geometry


def test_the_edge_dos_of_a_crystal_and_of_its_ribbon():
    """The DOS of the cell at the edge integrates to the number of orbitals
    of a cell for any width of the ribbon. A ribbon of ten cells is a 1D
    Hamiltonian, whose first tenth is that cell, and its DOS is the one of
    the 2D crystal cut in ten cells, energy by energy"""
    from pyqula import kdos
    h = geometry.square_lattice().get_supercell((1, 2)).get_hamiltonian(
        has_spin=False)
    norb, k = h.intra.shape[0], 0.13
    out = []
    for w in (10, 20):
        kdos.write_surface_kpm(h, klist=[k], w=w, npol=60, ne=2000)
        out.append(np.loadtxt("KDOS.OUT").T[1:])
        for d in out[-1][1:]:
            assert abs(np.trapezoid(d, out[-1][0]) - norb) < 2e-2*norb
    intra, inter = h.kchain(k)
    r = geometry.chain().get_supercell(10*norb).get_hamiltonian(has_spin=False)
    r.intra = np.kron(np.eye(10), intra) + np.kron(np.eye(10, k=1), inter) \
        + np.kron(np.eye(10, k=-1), np.conjugate(inter).T)
    r.inter = 0.*r.intra
    np.random.seed(1)
    kdos.write_surface_kpm(r, klist=[k], npol=60, scale=4., ntries=2000)
    es, ds = np.loadtxt("KDOS.OUT").T[1:3]
    ref = np.interp(es, out[0][0], out[0][1])
    assert np.max(np.abs(ds - ref)) < 5e-2*np.max(ref)


def test_the_surface_dos_of_a_chain_of_one_site():
    """At a fixed k a chain of one site is one level at 2t cos(2 pi k)"""
    from pyqula import kdos
    h = geometry.chain().get_hamiltonian(has_spin=False)
    kdos.write_surface_kpm(h, klist=[0.1], npol=200)
    k, es, ds, dsb = np.loadtxt("KDOS.OUT").T
    for d in (ds, dsb):
        assert abs(np.trapezoid(d, es) - 1.) < 1e-2
        assert abs(np.trapezoid(d*es, es) - 2.*np.cos(0.2*np.pi)) < 1e-2


def test_the_edge_dos_of_a_rescaled_chain_has_its_own_hopping():
    """The mean square of the energy in a local density of states is the sum
    of the squared hoppings of the site, 2t^2 in a chain. Twice a
    Hamiltonian keeps its hoppings in the multicell form, and
    write_surface_kpm read the ones of the original, t in place of 2t"""
    from pyqula import kdos
    h = geometry.chain().get_supercell(10).get_hamiltonian(has_spin=False)
    np.random.seed(1)
    kdos.write_surface_kpm(h*2., klist=[0.13], npol=200)
    k, es, ds, dsb = np.loadtxt("KDOS.OUT").T
    for d in (ds, dsb):
        assert abs(np.sum(d*es**2)/np.sum(d) - 2*2.**2) < 0.05*2*2.**2


def test_the_window_of_the_surface_dos_holds_the_spectrum():
    """The bands of the triangular lattice go to 6t, outside a window of 4t.
    At k = 0 the ribbon is a chain of 20 sites with hopping 2t and onsite
    energy 2t, and the weight of its middle site above a cut is the
    one of the levels of that chain"""
    from pyqula import kdos
    h = geometry.triangular_lattice().get_hamiltonian(has_spin=False)
    kdos.write_surface_kpm(h, klist=[0.], npol=200)
    k, es, ds, dsb = np.loadtxt("KDOS.OUT").T
    w, cut = 20, 0.27 # the cut is between two levels
    m = 2.*(np.eye(w) + np.eye(w, k=1) + np.eye(w, k=-1))
    e, u = np.linalg.eigh(m)
    weight = np.sum(u[w//2, (e > cut) & (e < es[-1])]**2)
    assert es[-1] > 5.
    y = np.where(es > cut, dsb, 0.)
    assert abs(np.trapezoid(y, es) - weight) < 0.03
