"""Expectation values of an operator applied inside the sum over kpoints.

spectrum.ev contracts an operator matrix with densitymatrix.full_dm, which
has already summed over the Brillouin zone. An operator that acts with a
different matrix at every kpoint (the unfolding projector) cannot be used
that way at all, and one defined only by its action on a wavefunction has
no matrix to contract. Those go through vev.kresolved_orbital_vev instead,
which must agree with spectrum.ev wherever both apply.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula.operators import Operator


def blind_copy(op):
    """The same operator, with its matrix representation hidden, so it has
    to take the kpoint-resolved route"""
    m = op.get_matrix()
    out = Operator(lambda v, k=None: m @ v)
    assert out.matrix is None
    return out


@pytest.mark.parametrize("name,has_spin,nambu", [
    ("honeycomb_lattice", True, False),
])
def test_kresolved_vev_agrees_with_the_density_matrix(name, has_spin, nambu):
    g = getattr(geometry, name)()
    h = g.get_supercell(2).get_hamiltonian(has_spin=has_spin)
    if nambu: h.setup_nambu_spinor()
    if has_spin: h.add_zeeman([0., 0., 0.3])
    op = h.get_operator("sz" if has_spin else "xposition")
    direct = h.get_vev(operator=op, nk=6)
    kresolved = h.get_vev(operator=blind_copy(op), nk=6)
    assert np.allclose(direct, kresolved, atol=1e-10)


def test_unfolding_vev_empties_the_defect_site():
    """A site pushed far above the Fermi level holds no weight, and the
    weight it lost shows up on its neighbors"""
    g0 = geometry.honeycomb_lattice()
    g = g0.get_supercell(2, store_primal=True)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 100.0 if np.sum((r - g.r[0]) ** 2) < 1e-2 else 0.0)
    v = h.get_vev(operator="unfold", nk=8)
    assert np.isclose(v[0], 0.0, atol=1e-2)
    assert np.max(v) > 0.6
