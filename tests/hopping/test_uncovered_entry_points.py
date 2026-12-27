"""Public Hamiltonian and Geometry methods that had no test, no example and
no user-guide entry (bug_audit_2 finding 61).  They were smoke-probed and
found correct, so what is missing is a statement of the invariant that keeps
them correct -- which is what this file adds.

Every check here is an invariant or a second code path in the repo computing
the same quantity, never a recorded number."""
import numpy as np
import pytest

from pyqula import geometry


# --------------------------------------------- has_time_reversal_symmetry

def test_time_reversal_is_detected_on_the_textbook_cases():
    """A Zeeman field and a Haldane flux break time reversal; Kane-Mele
    spin-orbit and Rashba spin-orbit do not.  These four are the standard
    counterexamples, and they pin the difference between "breaks TRS" and
    "merely breaks SU(2)"."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    assert h.has_time_reversal_symmetry()
    for term, breaks in [(lambda x: x.add_zeeman([0., 0., 0.3]), True),
                         (lambda x: x.add_haldane(0.2), True),
                         (lambda x: x.add_kane_mele(0.2), False),
                         (lambda x: x.add_rashba(0.2), False)]:
        h1 = h.copy()
        term(h1)
        assert h1.has_time_reversal_symmetry() == (not breaks), term


# --------------------------------------------------------- same_hamiltonian

def test_same_hamiltonian_separates_equal_from_merely_similar():
    """It compares Bloch matrices at random k, so a term that only shows up
    away from the zone centre must still be caught, in any unit of energy.
    So h.reduce() keeps the spin of a crystal with an exchange field."""
    np.random.seed(0)
    h = geometry.honeycomb_lattice().get_hamiltonian()
    assert h.same_hamiltonian(h.copy())
    for term in [lambda x: x.add_zeeman([0., 0., 0.9]),
                 lambda x: x.add_haldane(0.5),   # zero at Gamma, nonzero at K
                 lambda x: x.add_onsite(0.1)]:
        h1 = h.copy()
        term(h1)
        assert not h.same_hamiltonian(h1), term
        assert not (h*1e-6).same_hamiltonian(h1*1e-6), term
    h.turn_spinful()
    h0 = h.copy()
    h.add_exchange([0., 0., 0.3])
    assert (h*1e-6).reduce().has_spin
    # also next to a strong potential on one sublattice, or without hopping
    h.add_sublattice_imbalance(1e6)
    assert h.reduce().has_spin
    assert (h - h0).reduce().has_spin


# -------------------------------------------------------- to_canonical_gauge

def test_the_canonical_gauge_is_a_unitary_change_of_basis():
    """The two gauges differ by a diagonal unitary, so the Bloch matrix must
    stay Hermitian and its eigenvalues must not move."""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    hk = h.get_hk_gen()
    for k in [[0., 0., 0.], [0.3, 0.17, 0.], [0.5, 0.5, 0.]]:
        m = np.array(hk(k))
        mc = np.array(h.to_canonical_gauge(m, k))
        assert np.allclose(mc, np.conjugate(mc.T), atol=1e-10), k
        e0 = np.sort(np.linalg.eigvalsh(m))
        e1 = np.sort(np.linalg.eigvalsh(mc))
        assert np.allclose(e0, e1, atol=1e-10), (k, e0, e1)
    # with Nambu, the gauge of the canonical Green's function, where the
    # holes take the same phase as the electrons
    h.add_onsite(0.3)
    h.add_rashba(0.2)
    h.add_swave(0.2)
    k = [0.1, 0.23, 0.]
    mc = np.array(h.to_canonical_gauge(np.array(h.get_hk_gen()(k)), k))
    gi = h.get_gk_gen(delta=0., canonical_phase=True)(k=k, e=0., inv=True)
    assert np.allclose(mc, -np.array(gi), atol=1e-10)
