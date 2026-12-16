"""The jax/GPU Lindhard kernel must reproduce the numba one exactly.

chitk/chijax.py rewrites chiAB_matrix's four-fold loop as one GEMM per
frequency over a *gathered* list of the (a,b) pairs that survive the
occupation cutoff, padded to a fixed length so that jax compiles the
kernel once for a whole k-mesh instead of once per k-point. Both of those
-- the gather and the padding -- are places where a wrong index or an
off-by-one would still produce a plausible-looking response, so the tests
here diff against the numba kernel rather than against expectations.

They run through jax's transparent CPU fallback on a machine without a
GPU, which validates correctness and says nothing at all about speed: see
future_development/gpu_rpa_spin_response.md for why any speedup number has
to come from a measurement on an actual device.

The end-to-end tests assert that pyqula.gpu.set_gpu(True) *reaches* the
kernel, with a spy, not merely that the answer is right -- a backend that
never took effect would silently give the right answer on the CPU, which
is exactly how the analogous KPM switch landed broken the first time.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.chitk import chiAB as chiAB_mod
from pyqula.chitk.rpa import build_ops_projectors
from pyqula.chitk.spinchi import _full_spin_operators
from testutils import gpu_backend

NK = 4  # small on purpose: these are correctness tests, not benchmarks
ENERGIES = np.linspace(0.01, 1.0, 12)
DELTA = 0.05
# chi_prec and the relative agreement with the double precision numba
# kernel it must reach, for the bare response and for the RPA-dressed one
PRECISIONS = [("double", 1e-10, 1e-10)]


# ---------------------------------------------------------------- systems


def _doped_ferro_chain():
    """A partially filled (metallic) ferromagnetic two-site chain"""
    h = geometry.chain().supercell(2).get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=2.0, filling=0.3, mf="ferro",
                                        nk=NK, tol=1e-8)


SYSTEMS = {"metallic": _doped_ferro_chain}


def _kernel_input(h, q, nops=3, temp=DELTA, delta=DELTA):
    """Everything chiAB_matrix takes, built the way chiAB_q builds it"""
    from pyqula import algebra
    hk = h.get_hk_gen()
    k = np.array([0.1, 0.2, 0.])[:3]
    es1, ws1 = algebra.eigh(hk(k))
    es2, ws2 = algebra.eigh(hk(k + np.array(q)))
    ws1 = np.array(ws1.T, dtype=np.complex128)  # states as rows
    ws2 = np.array(ws2.T, dtype=np.complex128)
    ops = _full_spin_operators(h)[:nops]
    pAs, pBs = build_ops_projectors(h, ops)
    return (ws1, es1, ws2, es2, ENERGIES, np.array(pAs), np.array(pBs),
            temp, delta)


# ------------------------------------------------------------- the kernel


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("q", [[0.2, 0.1, 0.]])
@pytest.mark.parametrize("nops", [3])  # the full response
@pytest.mark.parametrize("chi_prec,tol", [("double", 1e-10), ("single", 1e-6)])
def test_gpu_kernel_matches_the_numba_kernel(system, q, nops, chi_prec, tol):
    """chiAB_matrix_gpu is a drop-in for chiAB_matrix: same input, same
    (nw,ni,nj) output, to the last bits of complex128 in double precision
    and to the float32 rounding of the contraction in single precision,
    whose energy denominators are formed in double"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = SYSTEMS[system]()
    args = _kernel_input(h, q, nops=nops)
    ref = chiAB_mod.chiAB_matrix(*args)
    got = chijax.chiAB_matrix_gpu(*args, chi_prec=chi_prec)
    assert got.shape == ref.shape
    assert np.max(np.abs(ref - got)) < tol*np.max(np.abs(ref))


# ----------------------------------------------------------- the k-mesh


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("q", [[0.2, 0.1, 0.]])
@pytest.mark.parametrize("rpa", [True])
@pytest.mark.parametrize("chi_prec,tol_bare,tol_rpa", PRECISIONS)
@pytest.mark.parametrize("on_gpu", [True])
def test_spinchi_full_matches_the_double_precision_cpu(system, q, rpa, chi_prec,
                                                       tol_bare, tol_rpa, on_gpu):
    """The whole chain get_spinchi_full -> chi_ops_RPA ->
    _chi_ops_matrix_vectorized -> chiAB -> chiAB_q -> kernel, on both
    backends, including the RPA dressing"""
    pytest.importorskip("jax")
    h = SYSTEMS[system]()
    # T=delta and not the default, the temperature of the loop, at which
    # the dressing of the metal amplifies the rounding of either backend
    # by max|chi0|/max|chi|, of order 1e5
    kw = dict(q=q, nk=NK, energies=ENERGIES, delta=DELTA, RPA=rpa, T=DELTA)
    _, cpu = h.get_spinchi_full(**kw)
    with gpu_backend(on_gpu):
        _, got = h.get_spinchi_full(chi_prec=chi_prec, **kw)
    cpu, got = np.array(cpu), np.array(got)
    assert got.dtype == np.complex128
    tol = tol_rpa if rpa else tol_bare
    assert np.max(np.abs(cpu - got)) < tol*np.max(np.abs(cpu))


def test_single_precision_does_not_grow_with_small_delta():
    """The device default, chi_prec="single", rounds only the operator
    tensors and the GEMM: the energy denominators D = fac/(dE-w+i*delta)
    are formed in double, since dE-w is a near cancellation where the
    response is large. Rounding dE and w to float32 first gives an error
    of about 6e-8*max|dE|/delta, so a narrow broadening is what shows it.
    A spinful metal at delta=1e-4 must stay at the float32 rounding of
    the contraction against the double precision CPU response"""
    pytest.importorskip("jax")
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0., 0.3])
    h.add_onsite(0.4)  # a metal
    kw = dict(energies=np.linspace(0.05, 2.5, 30), q=[0.2, 0.1, 0.], nk=6,
              delta=1e-4, T=0.05, mode="matrix")
    cpu = np.array(chiAB_mod.chiAB_q(h, chi_prec="double", **kw)[1])
    with gpu_backend():
        got = np.array(chiAB_mod.chiAB_q(h, **kw)[1])  # single on the device
    err = np.max(np.abs(cpu - got))/np.max(np.abs(cpu))
    assert err < 1e-6, err
    # at delta=0 and omega=0 the padding pairs of the device (fac=0, dE=0)
    # must add zero, not 0/0
    kw = dict(kw, energies=[0.], delta=0.)
    cpu = np.array(chiAB_mod.chiAB_q(h, chi_prec="double", **kw)[1])
    with gpu_backend():
        got = np.array(chiAB_mod.chiAB_q(h, **kw)[1])
    assert np.all(np.isfinite(got))
    assert np.max(np.abs(cpu - got)) < 1e-6*np.max(np.abs(cpu))


def test_chunked_relabelled_mesh_matches_the_direct_diagonalization(
        monkeypatch):
    """The device sums the mesh in chunks of k-points and the pairs in
    blocks, within chijax.max_memory_gb, and for a q on the mesh takes the
    bands at k+q from the diagonalization of the mesh, relabelled
    (simplexchi.mesh_shift). On a spinful honeycomb metal with neither
    inversion nor time reversal, a wrong relabelling (-q, say) changes the
    response at q=(1/6,2/6). The reference is the CPU sum with no cache at
    all, simplexchi.max_memory_gb at zero, which diagonalizes H(k+q)
    itself at every k"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax, simplexchi
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.1, 0., 0.3])
    h.add_onsite(0.4)  # a metal
    pAs, pBs = build_ops_projectors(h, _full_spin_operators(h))
    kw = dict(q=[1/6., 2/6., 0.], nk=6, energies=ENERGIES, delta=DELTA,
              T=DELTA, pAs=pAs, pBs=pBs, mode="matrix", chi_prec="double")
    with monkeypatch.context() as m:
        m.setattr(simplexchi, "max_memory_gb", 1e-12)  # no cache
        ref = chiAB_mod.chiAB_q(h, **kw)[1]
    monkeypatch.setattr(chijax, "max_memory_gb", 9e-5)
    kc, pmax = chijax.chunk_sizes(4, 6, 6, len(ENERGIES), 36, "double")
    assert 1 < kc < 36 and 36 % kc != 0 and pmax < 128  # a ragged chunk
    shifts = []
    real_shift = simplexchi.mesh_shift
    def shift(*args):
        shifts.append(real_shift(*args))
        return shifts[-1]
    monkeypatch.setattr(simplexchi, "mesh_shift", shift)
    with gpu_backend():
        got = chiAB_mod.chiAB_q(h, **kw)[1]
    assert len(shifts) == 1 and shifts[0] is not None  # relabelled
    assert np.max(np.abs(ref - got)) < 1e-10*np.max(np.abs(ref))


# ------------------------------------------------------- reachability


class _Spy:
    """Wrap chijax.chi_matrix_kmesh_gpu and count how often it is used"""

    def __init__(self, monkeypatch):
        from pyqula.chitk import chijax
        self.calls = 0
        real = chijax.chi_matrix_kmesh_gpu

        self.precisions = []

        def wrapper(*args, **kwargs):
            self.calls += 1
            self.precisions.append(kwargs.get("chi_prec"))
            return real(*args, **kwargs)

        monkeypatch.setattr(chijax, "chi_matrix_kmesh_gpu", wrapper)


def test_the_switch_reaches_the_kernel_from_every_entry_point(monkeypatch):
    """Right answers are not evidence the switch works: the CPU path also
    gives right answers. Assert the device code actually ran"""
    pytest.importorskip("jax")
    spy = _Spy(monkeypatch)
    h = _doped_ferro_chain()
    with gpu_backend():
        h.get_spinchi_full(q=[0.2, 0., 0.], nk=NK, energies=ENERGIES,
                           delta=DELTA)
        assert spy.calls > 0, "get_spinchi_full ignored the switch"
        n = spy.calls
        h.get_spinchi_ladder(q=[0.2, 0., 0.], nk=NK, energies=ENERGIES,
                             delta=DELTA)
        assert spy.calls > n, "get_spinchi_ladder ignored the switch"
        n = spy.calls
        h.get_iets_ldos(nk=NK, delta=DELTA, e=0.1)
        assert spy.calls > n, "get_iets_ldos ignored the switch"
        n = spy.calls
        h.get_magnon_bands(method="rpa", nq=2, nk=NK, energies=ENERGIES,
                           delta=DELTA)
        assert spy.calls > n, "get_magnon_bands(method='rpa') ignored the switch"
        n = spy.calls
        h.get_qdos_iets(energies=ENERGIES, nq=2, nk=NK, delta=DELTA)
        assert spy.calls > n, "get_qdos_iets ignored the switch"
        n = spy.calls
        h.get_densitychi_RPA(V1=0.5, q=[0.2, 0., 0.], nk=NK, energies=ENERGIES,
                             delta=DELTA)
        assert spy.calls > n, "get_densitychi_RPA ignored the switch"


# --------------------------------------------------- refusals, not fallbacks


def test_unsupported_settings_raise_rather_than_falling_back():
    """A silent fallback to the CPU is the failure mode this switch exists
    to avoid, so every combination the device path does not implement is
    an error"""
    h = _doped_ferro_chain()
    ops = _full_spin_operators(h)
    pAs, pBs = build_ops_projectors(h, ops)
    common = dict(q=[0.2, 0., 0.], nk=2, energies=ENERGIES, delta=DELTA)
    from pyqula import gpu
    with pytest.raises(ValueError):  # not a backend name
        gpu.set_gpu("gpu")
    with gpu_backend():
        with pytest.raises(ValueError):  # trace/diagonal use a different kernel
            chiAB_mod.chiAB_q(h, mode="trace", **common)
        with pytest.raises(ValueError, match="chi_prec"):  # not a precision
            chiAB_mod.chiAB_q(h, pAs=pAs, pBs=pBs, chi_prec="half", **common)
    with pytest.raises(NotImplementedError, match="chi_prec"):  # other kernel
        chiAB_mod.chiAB_q(h, mode="trace", chi_prec="single", **common)
