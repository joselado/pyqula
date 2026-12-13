import numpy as np

from pyqula import geometry, dos


def test_surface_dos_of_a_bipartite_lattice_is_even_in_energy():
    """The square lattice is bipartite and its edge keeps the two
    sublattices, so the surface DOS averaged over the Brillouin zone is the
    same at E and -E: the map k -> k+1/2 along the surface takes one onto
    the other. The default k-list counted the zone boundary k=-1/2 and
    k=1/2 twice and k=0 not at all, so at E=-3.8, where the weight sits at
    the zone boundary, it was 15% above its value at E=3.8"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    es = np.array([-3.8, -0.4, 0.4, 3.8])
    d = dos.surface_dos(h, energies=es, delta=0.05)[1]
    assert np.allclose(d, d[::-1], rtol=1e-6, atol=0.)
