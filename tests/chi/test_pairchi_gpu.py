"""The jax/GPU pair-basis Lindhard kernel must reproduce the CPU one.

chitk/pairchijax.py rewrites the band-pair sum of chitk/pairchi.py's
`_accumulate` (a numba four-fold loop until finding 9 of bug_audit_9.md)
as one GEMM per frequency over a *gathered* list of the band pairs that
contribute, padded to a fixed length so that jax compiles the kernel once
for a whole k-mesh rather than once per k-point. The gather and the
padding are both places where a wrong index would still produce a
plausible-looking response, so these tests diff against the numba kernel
rather than against expectations.

The selection rule is this module's own: `_accumulate` drops a band pair
only when its factor (f_n - f_m, or i*delta*f' for a degenerate pair, as
on the site-basis route) is exactly zero, where an absolute cutoff such as
delta/100 would drop more. Reproducing
the wrong one would be invisible at zero temperature and wrong at finite
temperature, so the kernel is compared at finite temperature.

The end-to-end tests assert with a spy that pyqula.gpu.set_gpu(True)
*reaches* the kernel, not merely that the answer is right: a backend that
never took effect would silently give the right answer on the CPU, which
is how the analogous KPM switch landed broken the first time. Note that
this route used to refuse the device outright (chitk/spinchi.py raised for
any interaction that couples different sites), so "the switch is honoured
here at all" is itself the new behaviour.

They run through jax's CPU fallback on a machine with no GPU, which
validates correctness and says nothing about speed -- see
future_development/gpu_rpa_spin_response.md for the device measurements.
"""
import functools

import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk.interaction import bare_interaction
from pyqula.chitk import pairchi
from pyqula.meanfield import VJinteraction
from testutils import gpu_backend

NK = 4  # small on purpose: these are correctness tests, not benchmarks
ENERGIES = np.linspace(0.05, 1.2, 8)
DELTA = 0.05
# chi_prec and the relative agreement with the double precision numba
# kernel it must reach, for the bare response and for the RPA-dressed one,
# the same shape as tests/chi/test_chi_gpu.py's table
PRECISIONS = [("double", 1e-10, 1e-10)]
# The two backends diagonalize H(k) with different eigensolvers (LAPACK
# through scipy on the CPU, a batched jnp.linalg.eigh on the device), and
# their levels differ by a few machine epsilon, 2.8e-15 at most on the
# systems below. That is invisible unless a level sits within the
# temperature of the Fermi energy, where the occupation moves by
# delta_e/(4T). The metallic chain at T=None does exactly that: its mean
# field was converged at T=1e-7 and nk=4, so the Fermi level is pinned on a
# partly filled level 4e-8 above it (f=0.4), and the 2.8e-15 becomes a
# relative 3e-9 to 7e-9 in chi0 and 3e-8 dressed, with both kernels fed the
# same eigenvalues agreeing to 1e-15. So each comparison is bounded by its
# own tolerance plus the change of the response under a shift of every
# level by LEVEL_ROUNDOFF, measured on the CPU (see _level_roundoff), and
# LEVEL_ROUNDOFF is the measured 2.8e-15 with a margin of three or so.
LEVEL_ROUNDOFF = 1e-14


# ---------------------------------------------------------------- systems


@functools.lru_cache(maxsize=None)
def _neel_exchange():
    """A J1 Neel honeycomb: an exchange interaction, so the pair basis
    carries the transverse rung through the recorded spin channels"""
    g = geometry.honeycomb_lattice()
    return VJinteraction(g.get_hamiltonian(), filling=0.5, mf="antiferro",
                         nk=NK, tol=1e-9, mix=0.3, maxiter=3000,
                         J1=3.0).hamiltonian


@functools.lru_cache(maxsize=None)
def _doped_v1_chain():
    """A partially filled (metallic) chain ordered by a neighbour-shell V1,
    where the occupations are not a clean step and every band pair counts"""
    g = geometry.chain().get_supercell(2)
    g.get_sublattice()
    return VJinteraction(g.get_hamiltonian(), filling=0.3, mf="ferro",
                         nk=NK, tol=1e-9, mix=0.3, maxiter=3000,
                         U=2.0, V1=0.5).hamiltonian


# the SCFs above are the slow part of this file, so they are cached and the
# tests share the converged Hamiltonians rather than re-converging them
SYSTEMS = {"metallic": _doped_v1_chain}


def _pairs(h):
    norb = h.get_multicell().get_dense().intra.shape[0]
    return pairchi.spinorbital_pairs(bare_interaction(h), norb)[0]


def _chi0(h, pairs, on_gpu, chi_prec=None, q=(0.2, 0.1, 0.), T=None):
    with gpu_backend(on_gpu):
        return pairchi.pair_chi0(h, pairs, q=list(q), energies=ENERGIES,
                                 delta=DELTA, nk=NK, T=T, chi_prec=chi_prec)


def _level_roundoff(response, h, ref):
    """The relative change of response(h) when every level of h moves by
    LEVEL_ROUNDOFF, measured by a finite difference: response is a CPU
    call, ref its value on h. A gapped state or a temperature well above
    the roundoff gives a negligible number here, so the bound of those
    cases stays the tolerance itself"""
    shift = 1e-12  # well inside the linear regime, down to T=1e-7
    hs = h.copy()
    hs.add_onsite(shift)
    change = np.max(np.abs(response(hs) - ref))/np.max(np.abs(ref))
    return change*LEVEL_ROUNDOFF/shift


# ------------------------------------------------------------- the kernel


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("q", [[0.2, 0.1, 0.]])
@pytest.mark.parametrize("T", [DELTA])
def test_gpu_kernel_matches_the_numba_kernel(system, q, T):
    """The device path is a drop-in for the per-k loop over _accumulate:
    same (npair,npair,nw) output, to 1e-10 plus the roundoff of the two
    eigensolvers carried through the occupations (see LEVEL_ROUNDOFF).
    T=delta is the finite-temperature case, where _accumulate keeps
    essentially all of the band pairs"""
    pytest.importorskip("jax")
    h = SYSTEMS[system]()
    pairs = _pairs(h)
    ref = _chi0(h, pairs, False, q=q, T=T)
    got = _chi0(h, pairs, True, chi_prec="double", q=q, T=T)
    assert got.shape == ref.shape
    assert got.dtype == np.complex128
    assert np.max(np.abs(ref)) > 1e-3, "this system has no response to check"
    tol = 1e-10 + _level_roundoff(lambda x: _chi0(x, pairs, False, q=q, T=T),
                                  h, ref)
    assert np.max(np.abs(ref - got)) < tol*np.max(np.abs(ref))


# --------------------------------------------------------------- the ladder


@pytest.mark.parametrize("chi_prec,tol_bare,tol_rpa", PRECISIONS)
def test_the_public_spin_response_matches_the_cpu(chi_prec, tol_bare, tol_rpa):
    """get_spinchi_full on a Hamiltonian whose interaction couples
    different sites is rerouted to the pair basis by chitk/spinchi.py, and
    that reroute used to refuse the device outright"""
    pytest.importorskip("jax")
    h = _neel_exchange()
    kw = dict(q=[0.15, 0., 0.], energies=ENERGIES, delta=DELTA, nk=NK)
    _, cpu = h.get_spinchi_full(**kw)
    with gpu_backend():
        _, got = h.get_spinchi_full(chi_prec=chi_prec, **kw)
    cpu, got = np.array(cpu), np.array(got)
    assert np.max(np.abs(cpu)) > 1e-3
    assert np.max(np.abs(cpu - got)) < tol_rpa*np.max(np.abs(cpu))


# ------------------------------------------------------------ reachability


class _Spy:
    """Wrap pairchijax.pair_chi0_kmesh_gpu and count how often it is used"""

    def __init__(self, monkeypatch):
        from pyqula.chitk import pairchijax
        self.calls = 0
        self.precisions = []
        real = pairchijax.pair_chi0_kmesh_gpu

        def wrapper(*args, **kwargs):
            self.calls += 1
            self.precisions.append(kwargs.get("chi_prec"))
            return real(*args, **kwargs)

        monkeypatch.setattr(pairchijax, "pair_chi0_kmesh_gpu", wrapper)


def test_the_switch_reaches_the_kernel_from_every_entry_point(monkeypatch):
    """Right answers are not evidence the switch works: the CPU path also
    gives right answers. Assert the device code actually ran"""
    pytest.importorskip("jax")
    spy = _Spy(monkeypatch)
    h = _neel_exchange()
    kw = dict(q=[0.15, 0., 0.], energies=ENERGIES, delta=DELTA, nk=NK)
    with gpu_backend():
        h.get_spinchi_full(**kw)
        assert spy.calls > 0, "get_spinchi_full ignored the switch"
        n = spy.calls
        h.get_spinchi_ladder(**kw)
        assert spy.calls > n, "get_spinchi_ladder ignored the switch"
        n = spy.calls
        h.get_transverse_spinchi(**kw)
        assert spy.calls > n, "get_transverse_spinchi ignored the switch"
        n = spy.calls
        h.get_magnon_bands(method="pair", nq=2, nk=NK, energies=ENERGIES,
                           delta=DELTA)
        assert spy.calls > n, "get_magnon_bands(method='pair') ignored it"
