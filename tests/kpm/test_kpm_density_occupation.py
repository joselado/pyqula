import numpy as np

from pyqula import geometry
from pyqula.kpmtk.density import get_density


def _chain(n=400):
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.3*np.cos(0.7*r[0])) # away from half filling
    m = h.intra
    return m, np.array(m.todense()) if hasattr(m, "todense") else np.array(m)


def test_density_matches_exact_occupation_at_any_fermi():
    """kpmtk.density.get_density used the Fermi energy without dividing it
    by the scale of the expansion and had the wrong constant term, so it
    was right only at fermi=0 and changed with the scale elsewhere. The
    occupation of a site below fermi must match the one from exact
    diagonalization at every fermi, and must not depend on the scale."""
    m, md = _chain()
    e, v = np.linalg.eigh(md)
    i = 200
    for fermi in [-1., -0.5, 0., 0.5, 1.]:
        exact = np.sum(np.abs(v[i, e < fermi])**2)
        ns = [get_density(m, fermi=fermi, i=i, scale=s, npol=400)
              for s in [3., 6.]]
        assert abs(ns[0] - exact) < 1e-2
        assert abs(ns[1] - exact) < 1e-2
        assert abs(ns[0] - ns[1]) < 1e-2
