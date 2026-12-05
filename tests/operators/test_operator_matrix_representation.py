"""An Operator built from a function has no matrix representation.

Some of them cannot have one at all: the unfolding projector acts with a
different matrix at every kpoint. get_matrix() used to return None for
those, and a routine that needed a matrix then carried None into its
calculation, so the operator was quietly dropped instead of refused.
"""

import numpy as np
import pytest

from pyqula import geometry, operators
from pyqula.operators import Operator


def matrix_less(f=lambda v, k=None: v):
    """An operator defined only by its action on a wavefunction"""
    op = Operator(f)
    assert op.matrix is None
    return op


@pytest.mark.parametrize("combine", [lambda a, b: a * b])
def test_combining_with_a_matrix_less_operator_leaves_no_matrix(combine):
    """Operator(self) copies self's matrix, and the combination used to keep
    it: get_matrix() then returned the left operand alone and the right one
    was silently dropped"""
    g = geometry.chain()
    h = g.get_supercell(4).get_hamiltonian(has_spin=False)
    n = h.intra.shape[0]
    A = operators.index(h, n=[0])          # a matrix-backed projector
    B = matrix_less(lambda v, k=None: 2.0 * v)  # no matrix
    out = combine(A, B)
    assert out.matrix is None
    with pytest.raises(ValueError):
        out.get_matrix()
    # and the action itself is, and always was, correct
    v = np.ones(n, dtype=np.complex128)
    expected = combine(A, B).m(v)
    assert np.allclose(out.m(v), expected)


def test_get_vev_honours_a_matrix_less_operator():
    """It used to return exactly the numbers it returns with no operator at
    all: the per-site projector composed with the operator kept only the
    projector's matrix, so the operator was dropped. It is now applied
    inside the sum over kpoints (see vev.kresolved_orbital_vev)."""
    g = geometry.chain()
    h = g.get_supercell(4).get_hamiltonian(has_spin=False)
    bare = h.get_vev(nk=4)
    zero = h.get_vev(operator=matrix_less(lambda v, k=None: 0.0 * v), nk=4)
    assert not np.allclose(zero, bare)   # the operator is not ignored
    assert np.allclose(zero, 0.0)        # and it annihilates everything


def test_kpm_kdos_refuses_a_k_dependent_operator():
    """It sampled the operator as a matrix, got None, and produced an
    unweighted KDOS without saying so. The unfolding operator is no longer
    an example, since the KPM kdos takes it exactly from its factor (see
    tests/unfolding/test_unfolding_kpm.py), so the operator here is a
    k-dependent one with neither a matrix nor a factor"""
    from pyqula.operators import Operator
    g0 = geometry.honeycomb_lattice()
    g = g0.get_supercell(2, store_primal=True)
    h = g.get_hamiltonian(has_spin=False)
    op = Operator(lambda v, k=None: np.cos(2. * np.pi * k[0]) * v)
    with pytest.raises(NotImplementedError):
        h.get_kdos_bands(operator=op, mode="KPM", nk=2,
                         energies=np.linspace(-1., 1., 3))
