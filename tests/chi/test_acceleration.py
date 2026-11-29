import numpy as np

from pyqula import geometry
from pyqula.chitk import rpa
from testutils import assert_all_consistent, random_hermitian_hamiltonian, temporary_attr

ENERGIES = np.linspace(0., 5.0, 400)


def _compute(h, mode):
    with temporary_attr(rpa, "mode_rpa", mode):
        _, _, chis = h.get_qdos_iets(nk=8, nq=16, energies=ENERGIES)
    return chis


def test_rpa_susceptibility_modes_are_consistent():
    """The sequential and vectorized RPA susceptibility implementations
    must produce the same result."""
    h = random_hermitian_hamiltonian(geometry.bichain, supercell=2)
    outs = [_compute(h, mode) for mode in ("sequential", "vectorized")]
    assert_all_consistent(outs, 1e-4, "RPA susceptibility modes")


def test_the_two_rpa_modes_give_the_same_matrix_not_only_its_trace():
    """The sequential route put <<A_i;B_j>> in block (j,i), so its response
    was block transposed against the vectorized one. The trace, which the
    test above compares, cannot see that; the whole matrix can, on a model
    where chi_xy differs from chi_yx"""
    from pyqula.chitk import spinchi
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange([0., 0., 0.4]); h.add_rashba(0.3)
    h.add_sublattice_imbalance(0.2)
    ops = spinchi._full_spin_operators(h)
    kw = dict(energies=np.array([0.3, 0.7]), delta=0.05, nk=8,
            q=[0.13, 0.05, 0.])
    outs = []
    for mode in ("sequential", "vectorized"):
        with temporary_attr(rpa, "mode_rpa", mode):
            outs.append(np.array(rpa.chi_ops_RPA(h, ops=ops, V=None, **kw)[1]))
    assert np.max(np.abs(outs[0])) > 1e-2
    assert np.max(np.abs(outs[0] - outs[1])) < 1e-10


def test_chi_with_a_single_operator_is_refused():
    """chiAB_q replaced a lone A (or B) by the identity and returned the
    density response without a word"""
    import pytest
    from pyqula.chitk.chiAB import chiAB_q
    h = geometry.chain().get_hamiltonian()
    with pytest.raises(ValueError, match="both operators"):
        chiAB_q(h, A="sx", energies=np.array([0.2]), nk=4, q=[0.1, 0., 0.])


def test_the_accelerated_full_matrix_refuses_a_spinless_hamiltonian():
    """The guard goes through check.require_spin, whose message names the
    remedy, instead of a NotImplementedError saying only 'spinless'"""
    import pytest
    from pyqula.chitk.chiAB import chiAB_matrix_ksum
    h = geometry.chain().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError, match="spinful"):
        chiAB_matrix_ksum(h, [[0., 0., 0.]], [0.1, 0., 0.],
                np.array([0.1]), None, None, 0.01, 0.01)
