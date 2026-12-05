import numpy as np

from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

# An external Zeeman field couples EXACTLY to both fermion species here --
# the conduction electron (an ordinary electron) and the localized moment
# (S_j = 1/2 f_j^dagger sigma f_j, already bilinear in f, see
# kondolattice.py's module docstring) -- so it is a single-particle term
# added to h0 via the ordinary inherited Hamiltonian.add_zeeman/add_exchange
# BEFORE get_mean_field_hamiltonian, exactly like SpinonHamiltonian (see
# tests/spinon/test_spinon_zeeman.py); kondo_lattice_mean_field's own
# hop0 = h1.get_dict() carries it through every SCF iteration unchanged, no
# new code path needed. What IS specific to this class: the local
# constraint only applies to the f-sites (a total-occupation constraint,
# unaffected by the field), and -- genuine physics, not a bug -- a strong
# enough field destroys the Kondo hybridization, the same "decays toward
# the trivial V=0 branch" non-convergence signal
# test_subcritical_J_does_not_falsely_converge already exercises for
# subcritical J.


def _chain():
    gc = geometry.chain()
    hc = gc.get_hamiltonian(has_spin=True)
    return KondoLatticeHamiltonian(hc)


def test_zero_J_field_reproduces_bare_zeeman_on_both_sublattices():
    """With J=0 there is no Kondo coupling at all: the converged
    Hamiltonian is exactly the bare (field-split) conduction + f bands, so
    get_magnetization(mode="field") must reproduce the input field
    exactly on BOTH the
    conduction site and the f site -- a convention-free sign/normalization
    check, same idea as the analogous spinon test."""
    h = _chain()
    h.add_zeeman([0., 0., 0.3])
    h2 = h.get_mean_field_hamiltonian(J=0.0, filling=0.5, nk=60, mix=0.5,
            tol=1e-7, maxiter=500)
    assert h2 is not None, "SCF did not converge"
    assert np.allclose(h2.local_occupation, 1.0, atol=1e-3)
    assert np.allclose(h2.hybridization, 0.0, atol=1e-8)
    # mode="field": this pins the sign/normalization of the readout of
    # the magnetic term in the Hamiltonian against a known input field,
    # not the moment it induces (which is get_magnetization's default)
    assert np.allclose(h2.get_magnetization(mode="field"),
            [[0., 0., 0.3], [0., 0., 0.3]],
            atol=1e-6)
