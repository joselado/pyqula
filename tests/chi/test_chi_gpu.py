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
# kernel it must reach, for the bare response and for the RPA-dressed one:
# the last bits for double, rounding for single. A float32 GEMM puts the
# bare response ~1e-7 from double however carefully its inputs are formed,
# and the dressing amplifies that by the condition number of 1-V*chi0 --
# on the gapped Neel honeycomb at q=0, next to its Goldstone mode, to
# 2.6e-4. That is a property of the RPA near an instability, not a defect
# of the single precision kernel, so the dressed tolerance is looser.
PRECISIONS = [("double", 1e-10, 1e-10), ("single", 1e-5, 1e-3)]


# ---------------------------------------------------------------- systems


def _honeycomb_neel():
    """A gapped antiferromagnetic insulator"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=3.0, filling=0.5, mf="antiferro",
                                        nk=NK, tol=1e-8)


def _doped_ferro_chain():
    """A partially filled (metallic) ferromagnetic two-site chain"""
    h = geometry.chain().supercell(2).get_hamiltonian()
    return h.get_mean_field_hamiltonian(U=2.0, filling=0.3, mf="ferro",
                                        nk=NK, tol=1e-8)


SYSTEMS = {"gapped": _honeycomb_neel, "metallic": _doped_ferro_chain}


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
@pytest.mark.parametrize("q", [[0., 0., 0.], [0.2, 0.1, 0.]])
@pytest.mark.parametrize("nops", [1, 3])  # the ladder and the full response
def test_gpu_kernel_matches_the_numba_kernel(system, q, nops):
    """chiAB_matrix_gpu is a drop-in for chiAB_matrix: same input, same
    (nw,ni,nj) output, to the last bits of complex128"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = SYSTEMS[system]()
    args = _kernel_input(h, q, nops=nops)
    ref = chiAB_mod.chiAB_matrix(*args)
    got = chijax.chiAB_matrix_gpu(*args, chi_prec="double")
    assert got.shape == ref.shape
    assert np.max(np.abs(ref - got)) < 1e-10*np.max(np.abs(ref))


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("nops", [1, 3])
def test_single_precision_kernels_are_close_to_the_double_one(system, nops):
    """chi_prec="single" rounds the contraction in complex64: on the device
    the result comes back complex128, on the CPU the numba kernel follows
    the dtype of its input. Both agree with double precision to rounding
    -- and not to the last bit, which would mean single never ran"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = SYSTEMS[system]()
    args = _kernel_input(h, [0.2, 0.1, 0.], nops=nops)
    ref = chiAB_mod.chiAB_matrix(*args)
    got = chijax.chiAB_matrix_gpu(*args, chi_prec="single")
    assert got.dtype == np.complex128
    ws1, es1, ws2, es2, energies, pAs, pBs, temp, delta = args
    c64 = lambda x: np.array(x, dtype=np.complex64)
    cpu = chiAB_mod.chiAB_matrix(c64(ws1), es1, c64(ws2), es2, energies,
                                 c64(pAs), c64(pBs), temp, delta)
    assert cpu.dtype == np.complex64
    for out in (got, cpu):
        err = np.max(np.abs(ref - out))/np.max(np.abs(ref))
        assert 1e-12 < err < 1e-5, f"relative error {err}"


def test_gpu_kernel_matches_at_low_temperature():
    """The pair cutoff |fac| < PAIR_TOL*delta discards every
    occupied-occupied and empty-empty pair once temp << the gap, which is
    the regime where the gather has the most to get wrong"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = _honeycomb_neel()
    args = _kernel_input(h, [0.2, 0.1, 0.], temp=1e-3, delta=1e-2)
    ref = chiAB_mod.chiAB_matrix(*args)
    got = chijax.chiAB_matrix_gpu(*args, chi_prec="double")
    assert np.max(np.abs(ref - got)) < 1e-10*np.max(np.abs(ref))


@pytest.mark.parametrize("extra", [1, 7, 33])
def test_padding_does_not_change_the_answer(extra):
    """Padding entries carry f_a-f_b = 0, so a pair list padded to a
    length that is not the survivor count -- and not a round number
    either -- must give exactly the same response"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = _doped_ferro_chain()
    args = _kernel_input(h, [0.2, 0., 0.])
    ws1, es1, ws2, es2 = args[0], args[1], args[2], args[3]
    n = len(es1)
    # how many pairs actually survive the cutoff, without any padding
    fac = chijax._pair_factors(es1, es2, DELTA, DELTA)[0]
    count = int(np.sum(chijax.pair_survivors(fac, DELTA)))
    assert 0 < count < n*n, "this system does not exercise the gather at all"
    ref = chiAB_mod.chiAB_matrix(*args)
    got = chijax.chiAB_matrix_gpu(*args, pair_pad=min(count + extra, n*n),
                                  chi_prec="double")
    assert np.max(np.abs(ref - got)) < 1e-10*np.max(np.abs(ref))


def test_too_small_a_pair_pad_raises_instead_of_truncating():
    """Silently dropping contributing pairs would be a wrong answer that
    still looks like a response function"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = _doped_ferro_chain()
    _, es1, _, es2 = _kernel_input(h, [0.2, 0., 0.])[:4]
    with pytest.raises(ValueError):
        chijax.pair_plan(es1, es2, DELTA, DELTA, pair_pad=1)


# ----------------------------------------------------------- the k-mesh


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("q", [[0., 0., 0.], [0.2, 0.1, 0.]])
@pytest.mark.parametrize("rpa", [True, False])
@pytest.mark.parametrize("chi_prec,tol_bare,tol_rpa", PRECISIONS)
@pytest.mark.parametrize("on_gpu", [True, False])
def test_spinchi_full_matches_the_double_precision_cpu(system, q, rpa, chi_prec,
                                                       tol_bare, tol_rpa, on_gpu):
    """The whole chain get_spinchi_full -> chi_ops_RPA ->
    _chi_ops_matrix_vectorized -> chiAB -> chiAB_q -> kernel, on both
    backends, including the RPA dressing"""
    pytest.importorskip("jax")
    h = SYSTEMS[system]()
    # T=delta and not the default, the temperature of the loop: see
    # test_the_dressed_metal_at_the_loop_temperature_agrees_to_its_condition
    kw = dict(q=q, nk=NK, energies=ENERGIES, delta=DELTA, RPA=rpa, T=DELTA)
    _, cpu = h.get_spinchi_full(**kw)
    with gpu_backend(on_gpu):
        _, got = h.get_spinchi_full(chi_prec=chi_prec, **kw)
    cpu, got = np.array(cpu), np.array(got)
    assert got.dtype == np.complex128
    tol = tol_rpa if rpa else tol_bare
    assert np.max(np.abs(cpu - got)) < tol*np.max(np.abs(cpu))


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("chi_prec,tol_bare,tol_rpa", PRECISIONS)
@pytest.mark.parametrize("on_gpu", [True, False])
def test_spinchi_ladder_matches_the_double_precision_cpu(system, chi_prec,
                                                         tol_bare, tol_rpa, on_gpu):
    pytest.importorskip("jax")
    h = SYSTEMS[system]()
    kw = dict(q=[0.2, 0.1, 0.], nk=NK, energies=ENERGIES, delta=DELTA,
              T=DELTA) # as in test_spinchi_full_matches_the_double_precision_cpu
    _, cpu = h.get_spinchi_ladder(**kw)
    with gpu_backend(on_gpu):
        _, got = h.get_spinchi_ladder(chi_prec=chi_prec, **kw)
    cpu, got = np.array(cpu), np.array(got)
    assert np.max(np.abs(cpu - got)) < tol_rpa*np.max(np.abs(cpu))  # RPA=True


def test_the_dressed_metal_at_the_loop_temperature_agrees_to_its_condition():
    """At its default T the dressed spin response of a mean field takes the
    temperature of the loop, here 1e-7. The doped chain has levels at the
    Fermi energy, so its bare response at q=0 is of order 1/T (7.7e4) and
    the RPA cancels it down to 0.6: the dressing multiplies the rounding of
    either backend by kappa = max|chi0|/max|chi|, 1.2e5. Measured, the bare
    responses agree to 2.8e-14 at every T and the dressed ones to 3.7e-8 at
    T=1e-7, 3.7e-12 at T=1e-3 and 7e-14 at T=0.05, the 1/T of kappa. So the
    two backends agree to the conditioning of the dressing, which is what
    this checks; the tests above compare them at T=delta, where it is of
    order one."""
    pytest.importorskip("jax")
    h = SYSTEMS["metallic"]()
    kw = dict(q=[0., 0., 0.], nk=NK, energies=ENERGIES, delta=DELTA)
    # the bare response keeps T=delta by default, so its T is given here
    _, bare = h.get_spinchi_full(RPA=False, T=h.temperature, **kw)
    _, cpu = h.get_spinchi_full(**kw)
    with gpu_backend(True):
        _, got = h.get_spinchi_full(chi_prec="double", **kw)
    bare, cpu, got = np.array(bare), np.array(cpu), np.array(got)
    kappa = np.max(np.abs(bare))/np.max(np.abs(cpu))
    assert kappa > 1e3 # the loop temperature, not T=delta
    assert np.max(np.abs(cpu - got)) < 1e-11*kappa*np.max(np.abs(cpu))


def test_the_kernel_is_compiled_once_for_a_whole_q_scan():
    """A shape that varies with k or q turns one compilation into one per
    iteration and would eat the entire speedup -- this is the single
    largest implementation risk of the port, so it is asserted rather
    than assumed"""
    pytest.importorskip("jax")
    from pyqula.chitk import chijax
    h = _doped_ferro_chain()
    hk = h.get_hk_gen()
    ks = h.geometry.get_kmesh(nk=6)
    ops = _full_spin_operators(h)
    pAs, pBs = build_ops_projectors(h, ops)
    before = chijax._chi_from_tensors_jit._cache_size()
    for q in ([0., 0., 0.], [0.1, 0., 0.], [0.3, 0., 0.]):
        hks1 = np.array([hk(k) for k in ks])
        hks2 = np.array([hk(np.array(k) + np.array(q)) for k in ks])
        chijax.chi_matrix_kmesh_gpu(hks1, hks2, ENERGIES, np.array(pAs),
                                    np.array(pBs), DELTA, DELTA)
    grown = chijax._chi_from_tensors_jit._cache_size() - before
    assert grown <= 1, f"{grown} new compilations over a 3-q, 6-k scan"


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


def test_chi_prec_reaches_the_kernel_and_defaults_to_single(monkeypatch):
    """chi_prec travels a kwarg chain of its own, so it can be dropped
    somewhere along it; a dropped chi_prec would silently run the default
    precision, which on the GPU is single"""
    pytest.importorskip("jax")
    spy = _Spy(monkeypatch)
    h = _doped_ferro_chain()
    kw = dict(q=[0.2, 0., 0.], nk=NK, energies=ENERGIES, delta=DELTA)
    with gpu_backend():
        h.get_spinchi_full(**kw)
        h.get_spinchi_full(chi_prec="double", **kw)
        h.get_magnon_bands(method="rpa", nq=2, nk=NK, energies=ENERGIES,
                           delta=DELTA, chi_prec="double")
    assert spy.precisions == ["single", "double", "double", "double"]


def test_the_default_backend_never_touches_the_device_code(monkeypatch):
    """The switch defaults to the CPU, and jax must stay out of the way there
    -- importing chijax flips process-global jax configuration, which the
    fork-based parallel.pcall pool of the CPU path must not inherit"""
    pytest.importorskip("jax")
    spy = _Spy(monkeypatch)
    h = _doped_ferro_chain()
    h.get_spinchi_full(q=[0.2, 0., 0.], nk=NK, energies=ENERGIES,
                       delta=DELTA)
    assert spy.calls == 0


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
        with pytest.raises(ValueError):  # the adaptive integrator is per-point
            chiAB_mod.chiAB_q(h, pAs=pAs, pBs=pBs, imode="adaptive", **common)
        with pytest.raises(ValueError, match="chi_prec"):  # not a precision
            chiAB_mod.chiAB_q(h, pAs=pAs, pBs=pBs, chi_prec="half", **common)
    with pytest.raises(NotImplementedError, match="chi_prec"):  # other kernel
        chiAB_mod.chiAB_q(h, mode="trace", chi_prec="single", **common)


# ------------------------------------------------------ physics invariants


@pytest.mark.slow
def test_goldstone_mode_survives_the_gpu_path():
    """The site-basis Goldstone check of test_magnon_goldstone_doped_chain,
    re-run on the device path: a saturated ferromagnetic chain's q=0,w=0
    RPA kernel residual must be a pure delta artifact (residual/delta
    roughly constant as delta shrinks), not a gap. Numerical agreement
    with the CPU kernel does not by itself guarantee this, because the
    kernel is inverted afterwards and the Goldstone eigenvalue is the
    small difference of large numbers."""
    pytest.importorskip("jax")
    from pyqula.chitk.rpa import rpa_kernel_ops
    from pyqula.chitk.spinchi import _full_spin_U
    h = geometry.chain().get_hamiltonian()
    hmf = h.get_mean_field_hamiltonian(U=10.0, filling=0.2, mf="ferro", nk=300)
    Ss = _full_spin_operators(hmf)
    Uv = _full_spin_U(hmf)

    def residual(delta, on_gpu, chi_prec=None):
        with gpu_backend(on_gpu):
            _, kernels = rpa_kernel_ops(hmf, ops=Ss, V=Uv, q=[0., 0., 0.],
                                         energies=np.array([0.0]), delta=delta,
                                         nk=300, chi_prec=chi_prec)
        return np.min(np.abs(np.linalg.eigvals(kernels[0])))

    for delta in (0.02, 0.005):  # the two backends must not merely agree
        cpu = residual(delta, False)   # with each other, they must both
        on_device = residual(delta, True, "double")  # show the delta-linear
        assert abs(cpu - on_device) < 1e-8*max(abs(cpu), 1e-12)  # signature
    for chi_prec in ("double", "single"):  # single rounding must not open a gap
        ratio1 = residual(0.02, True, chi_prec)/0.02
        ratio2 = residual(0.005, True, chi_prec)/0.005
        assert 0.5 < ratio1/ratio2 < 2.0, (f"{chi_prec}: residual/delta "
            f"moved from {ratio1} to {ratio2}: not a Goldstone mode")
