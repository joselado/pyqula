"""kpm.edge_dos, the KPM local density of states of the first cell of a
ribbon of w cells (and of its middle cell with bulk=True), behind the 2D
branch of kdos.write_surface_kpm. It crashed on every input, adding the
complex profile of the moments to a real array."""
import numpy as np

from pyqula import geometry


def test_the_edge_dos_holds_one_state_per_orbital():
    """Every local density of states integrates to one state, so the edge
    DOS, summed over the orbitals of a cell and divided by w, integrates to
    norb/w, and so does the bulk one"""
    from pyqula import kpm
    h = geometry.chain().get_supercell(2).get_hamiltonian(has_spin=False)
    w = 10
    norb = h.intra.shape[0]
    es, ds, dsb = kpm.edge_dos(h.intra, h.inter, scale=4., w=w, npol=100,
            ne=2000, bulk=True)
    assert np.isrealobj(ds) and np.isrealobj(dsb)
    for d in (ds, dsb):
        assert abs(np.trapezoid(d, es) - norb/w) < 2e-2*norb/w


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
    y = np.where(es > cut, dsb, 0.)*w # the output is divided by w
    assert abs(np.trapezoid(y, es) - weight) < 0.03
