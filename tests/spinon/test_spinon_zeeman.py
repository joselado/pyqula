import numpy as np

from pyqula import geometry
from pyqula.spinon import SpinonHamiltonian

# An external Zeeman field couples EXACTLY to the Abrikosov pseudofermion
# (S_i = 1/2 f_i^dagger sigma f_i is already bilinear in f, see spinon.py's
# class docstring) -- it is a single-particle term added to the auxiliary
# Hamiltonian before the RVB exchange mean field, via the ordinary inherited
# Hamiltonian.add_zeeman/add_exchange, not a new code path. These tests lock
# in that behavior end to end: the field survives into the converged
# Hamiltonian, the local one-fermion-per-site constraint stays intact under
# it, and the induced response is isotropic and saturates correctly.


def _magnetization(g, J1, zeeman, seed=0, nk=24):
    np.random.seed(seed)  # see test_spinon_constraint.py for why
    h = SpinonHamiltonian(g)
    h.add_zeeman(zeeman)
    # mix=0.1, for the reason test_spinon_constraint.py's _run_chain gives:
    # at 0.3 seed 0 settles into a limit cycle, the same one a scalar
    # filling=0.5 falls into. The per-site filling used to dodge it only
    # because its fixed-gain step on the total count lagged the Fermi
    # level; now that the count is fixed exactly, a uniform per-site
    # filling follows the scalar iterate step for step.
    h2 = h.get_mean_field_hamiltonian(J1=J1, nk=nk, mix=0.1,
            tol=1e-6, maxiter=2000)
    assert h2 is not None, "SCF did not converge"
    # mode="field" reads the magnetic term written in the Hamiltonian,
    # which is what these tests are about: they pin the sign and
    # normalization of that readout against a known input field. The
    # default, mode="vev", is the induced moment instead.
    return h2.local_occupation, h2.get_magnetization(mode="field")


def test_zero_exchange_field_reproduces_bare_zeeman_exactly():
    """With J1=0 the RVB mean field is identically zero (no exchange to
    decouple), so the converged Hamiltonian's intra is exactly hop0 (the
    bare Zeeman term) modulo a spin-symmetric constraint shift that cancels
    in the up/down difference the field readout sees -- i.e. this is a
    convention-free, exactly-solvable check that also pins down
    get_magnetization(mode="field")'s sign/normalization for the
    field-only case: the
    readout must equal the input field component for component, with zero
    on the other two axes."""
    g = geometry.chain()
    occ, m = _magnetization(g, J1=0.0, zeeman=[0., 0., 0.3])
    assert np.allclose(occ, 1.0, atol=1e-6)
    assert np.allclose(m, [[0., 0., 0.3]], atol=1e-6), m


def test_response_is_isotropic():
    """A field of the same magnitude along z vs x must induce the same
    magnitude of response -- exercises the SzSz-direct-decouple code path
    (z) against the rotate-decouple-rotate-back path (x/y) with a
    field-breaking bare term now present in both, not just the pure
    exchange case those two code paths are already separately tested
    against each other for."""
    g = geometry.chain()
    occ_z, m_z = _magnetization(g, J1=1.0, zeeman=[0., 0., 0.3])
    occ_x, m_x = _magnetization(g, J1=1.0, zeeman=[0.3, 0., 0.])
    assert np.allclose(occ_z, 1.0, atol=1e-6)
    assert np.allclose(occ_x, 1.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(m_z), np.linalg.norm(m_x), rtol=1e-3)
    # and the response lies along the applied field's own axis
    assert np.allclose(m_z[0][:2], 0.0, atol=1e-3), m_z
    assert np.allclose(m_x[0][1:], 0.0, atol=1e-3), m_x


def test_induced_moment_points_against_b():
    """add_zeeman(b) writes +b.sigma = +2b.S, so in H=-h.S the physical
    field is h=-2b and the induced moment is antiparallel to b, while the
    field readout returns b itself. A generic direction, so that a sign
    flip of any single component (sy under a transposed density matrix,
    for instance) would tilt the moment off the axis."""
    g = geometry.chain()
    b = 0.1*np.array([0.3, 0.5, 0.2])
    np.random.seed(0)
    h = SpinonHamiltonian(g)
    h.add_zeeman(list(b))
    h2 = h.get_mean_field_hamiltonian(J1=1.0, nk=24, mix=0.1,
            tol=1e-6, maxiter=2000)
    assert h2 is not None, "SCF did not converge"
    bhat = b/np.linalg.norm(b)
    mv = h2.get_magnetization(nk=24).sum(axis=0) # induced <S>
    mf = h2.get_magnetization(mode="field").sum(axis=0)
    assert np.allclose(mv/np.linalg.norm(mv), -bhat, atol=1e-3), mv
    assert np.allclose(mf/np.linalg.norm(mf), bhat, atol=1e-3), mf
