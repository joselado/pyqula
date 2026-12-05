"""The spin and Nambu operators are the same 2x2 or 4x4 block on every
site. They are built with a kron; here they are checked against the
explicit block diagonal matrix, written out site by site."""
import numpy as np
import scipy.linalg as lg

from pyqula import geometry
from pyqula import operators
from pyqula import superconductivity
from pyqula.operatortk import spin
from pyqula.spin import sx, sy, sz


def _block_diagonal(block, n):
    """The block repeated n times on the diagonal, as a dense array"""
    return lg.block_diag(*[np.array(block.todense()) for i in range(n)])


def _dense(m):
    return np.array(m.todense())


def _geometry():
    return geometry.honeycomb_lattice().get_supercell(3) # 18 sites


def test_spin_operators_are_the_pauli_matrices_on_every_site():
    g = _geometry()
    h = g.get_hamiltonian(has_spin=True)
    n = len(g.r)
    for (f, s) in [(spin.get_sx, sx), (spin.get_sy, sy), (spin.get_sz, sz)]:
        assert np.max(np.abs(_dense(f(h)) - _block_diagonal(s, n))) == 0.
    h.setup_nambu_spinor() # the Nambu form of the same operators
    for (f, s) in [(spin.get_sx, sx), (spin.get_sy, sy), (spin.get_sz, sz)]:
        ref = superconductivity.build_eh(_block_diagonal(s, n))
        assert np.max(np.abs(_dense(f(h)) - np.array(ref))) == 0.


def test_nambu_projectors_and_pairing_are_the_block_on_every_site():
    g = _geometry()
    h = g.get_hamiltonian(has_spin=True)
    h.setup_nambu_spinor()
    n = len(g.r)
    cases = [(operators.get_electron, superconductivity.proje),
             (operators.get_hole, superconductivity.projh),
             (operators.get_pairing, superconductivity.spair)]
    for (f, block) in cases:
        assert np.max(np.abs(_dense(f(h)) - _block_diagonal(block, n))) == 0.
    pe, ph = _dense(operators.get_electron(h)), _dense(operators.get_hole(h))
    assert np.max(np.abs(pe + ph - np.identity(4*n))) == 0.
