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
