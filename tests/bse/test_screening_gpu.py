"""The jax/GPU static polarizability must reproduce the numba one.

bsetk/screeningjax.py rewrites bsetk/screening.py's `polarizability_jit`
-- a five-fold loop over q, the Brillouin zone, both band indices and the
orbital outer product -- as one GEMM per q-point over every transition,
with the contributing ones selected by a mask built on the device rather
than by a host-side gather (the module docstring says why this kernel
masks where chitk/chijax.py gathers, and what was measured).

The mask carries both of the numba kernel's skips: an occupation
difference of exactly zero, and a transition excluded by the cRPA window.
Getting either wrong still produces a plausible-looking response, so these
tests diff against the numba kernel rather than against expectations.

They run through jax's CPU fallback on a machine with no GPU, which
validates correctness and says nothing about speed; the device
measurements, including where this kernel does NOT pay, are in
future_development/gpu_rpa_spin_response.md.
"""
import numpy as np
import pytest

from testutils import gapped_ionic_chain, gpu_backend
from pyqula.bsetk import screening as sc
from pyqula.bsetk.interaction import density_interaction

NK = 4  # small on purpose: these are correctness tests, not benchmarks
# chi_prec and the relative agreement with the double precision numba
# kernel it must reach
PRECISIONS = [("double", 1e-10)]


def _magnetic_chain():
    """A gapped chain with neither time-reversal nor a spin axis, which is
    the case that separates a correctly summed chi0 from one that took the
    'twice one ordering' shortcut"""
    h = gapped_ionic_chain()
    h.add_zeeman([0., 0., 0.3])
    h.add_exchange(lambda r: [0.15, 0.05, 0.25])
    return h


def _models():
    return [("magnetic", _magnetic_chain())]


# ------------------------------------------------------------- the kernel


@pytest.mark.parametrize("name,h", _models())
@pytest.mark.parametrize("chi_prec,tol", PRECISIONS)
def test_gpu_polarizability_matches_the_numba_kernel(name, h, chi_prec, tol):
    """The device path is a drop-in for polarizability_jit: same
    (nq,norb,norb) output, to the last bits of complex128 in double"""
    pytest.importorskip("jax")
    qs, ref = sc.static_polarizability(h, nk=NK)
    with gpu_backend():
        qs2, got = sc.static_polarizability(h, nk=NK, chi_prec=chi_prec)
    assert got.shape == ref.shape
    assert got.dtype == np.complex128
    assert np.max(np.abs(ref)) > 1e-3, "this model has no response to check"
    assert np.max(np.abs(qs - qs2)) == 0.
    assert np.max(np.abs(ref - got)) < tol*np.max(np.abs(ref))


def test_the_crpa_window_reaches_the_device_kernel():
    """`allowed` is the second of the two masks, and it is what makes cRPA
    cRPA: a device path that ignored it would silently return the full RPA
    polarizability, which is a larger screening, not an error"""
    pytest.importorskip("jax")
    from pyqula import geometry
    onsite = [1.3, -0.9, 0.6, -1.1]
    h = geometry.chain().supercell(4).get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: onsite[int(round(r[0] - 0.5)) % 4])
    h = h.get_multicell().get_dense()
    exclude = ([1], [2])  # the frontier pair only, a genuine subset
    _, ref = sc.static_polarizability(h, nk=NK, exclude=exclude)
    _, full = sc.static_polarizability(h, nk=NK)
    with gpu_backend():
        got = sc.static_polarizability(h, nk=NK, exclude=exclude,
                                       chi_prec="double")[1]
    assert np.max(np.abs(ref - got)) < 1e-10*np.max(np.abs(full))
    # and the window actually removed something, so the check has teeth
    assert np.max(np.abs(full - ref)) > 1e-6*np.max(np.abs(full))


# ------------------------------------------------------------ reachability


class _Spy:
    """Wrap screeningjax.polarizability_gpu and count how often it is used"""

    def __init__(self, monkeypatch):
        from pyqula.bsetk import screeningjax
        self.calls = 0
        self.precisions = []
        real = screeningjax.polarizability_gpu

        def wrapper(*args, **kwargs):
            self.calls += 1
            self.precisions.append(kwargs.get("chi_prec"))
            return real(*args, **kwargs)

        monkeypatch.setattr(screeningjax, "polarizability_gpu", wrapper)


def test_the_switch_reaches_the_kernel_from_every_entry_point(monkeypatch):
    """Right answers are not evidence the switch works: the CPU path also
    gives right answers. Assert the device code actually ran"""
    pytest.importorskip("jax")
    spy = _Spy(monkeypatch)
    h = gapped_ionic_chain()
    V = density_interaction(h, U=0.6, V1=0.4)
    with gpu_backend():
        h.get_polarizability(nk=NK)
        assert spy.calls > 0, "get_polarizability ignored the switch"
        n = spy.calls
        h.get_screened_interaction(V=V, nk=NK)
        assert spy.calls > n, "get_screened_interaction ignored the switch"
        n = spy.calls
        h.get_bse(V=V, nk=NK, screening="rpa", nv=1, nc=1)
        assert spy.calls > n, "get_bse(screening='rpa') ignored the switch"
    # and single precision is what an unset chi_prec means on the device
    assert spy.precisions[0] == "single"
