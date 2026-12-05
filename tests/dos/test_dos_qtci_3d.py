"""integration="qtci" of the DOS in 3D (dostk/simplexdos.py): the tetrahedron
integration on a 2^R x 2^R x 2^R mesh whose band energies come from a
quantics cross interpolation with three quantics coordinates.

The invariants: on the same mesh it is the tetrahedron DOS to the
interpolation tolerance, checked in the interleaved bit ordering; and a
stack of decoupled layers gives the 2D qtci DOS of the layer. The six
tetrahedra of a cube share its main diagonal, so their projections on the
layer are the two triangles of the square cut along (0,0)-(1,1), while the
2D triangles cut it along (1,0)-(0,1). So the stack is compared with the layer in the lattice
basis (a1,-a2). With a band independent of kz the tetrahedron interpolation
is the triangle one of the layer, and the three tetrahedra above one
triangle fill its prism uniformly, so for the DOS (unit weights) the two
agree exactly, not only to second order.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.dostk import simplexdos


@pytest.mark.parametrize("ordering", ["interleaved"])
def test_qtci_3d_is_the_tetrahedron_dos_on_the_same_mesh(ordering):
    """On the cubic lattice the qtci DOS is the tetrahedron DOS of the
    same 16^3 mesh to the interpolation tolerance, at finite delta and at
    delta=0, in the interleaved bit ordering"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    es = np.linspace(-6.5, 6.5, 131)+0.0037
    for delta in (1e-2, 0.):
        _, d_tet, n_tet = simplexdos.dos_triangle_counted(h, es, nk=16,
                delta=delta)
        _, d_q, n_q, ranks = simplexdos.dos_qtci_counted(h, es, nk=16,
                delta=delta, tolerance=1e-10, ordering=ordering)
        assert np.max(np.abs(d_q-d_tet)) < 1e-6*np.max(d_tet)
        assert n_q <= n_tet
