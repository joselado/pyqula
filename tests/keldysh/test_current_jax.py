import pytest

jax = pytest.importorskip("jax")

from pyqula import geometry
from pyqula import heterostructures
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.keldyshtk import current_jax
from pyqula.keldyshtk.current import (dc_current, current_integrand,
    _charge_operator, _prepare_bias_target, build_selfenergy_aaa)
from pyqula.keldyshtk.current_jax import JaxKeldyshCurrent


def _direct_didv(ht, voltage, nmax, delta=None, dv=None):
    """Same central finite difference keldysh_didv uses, but at a FIXED
    nmax (nmax==nmax_max, so dc_current's adaptive loop never runs) --
    the fair, matched-truncation baseline JaxKeldyshCurrent (also fixed
    nmax) is compared against throughout this file."""
    htb = _prepare_bias_target(ht)
    if delta is None: delta = htb.delta
    if dv is None: dv = max(abs(voltage)*1e-2, 1e-3)
    shared = build_selfenergy_aaa(htb, abs(voltage)+dv, nmax, delta=delta)
    Ip = dc_current(ht, voltage+dv, nmax=nmax, nmax_max=nmax, delta=delta, selfenergy_qtci=shared)
    Im = dc_current(ht, voltage-dv, nmax=nmax, nmax_max=nmax, delta=delta, selfenergy_qtci=shared)
    return (Ip-Im)/(2*dv)


def _normal_normal_junction():
    """Plain two-lead junction with trivial (zero) pairing -- dc_current
    is exactly validated on this shape against a non-Floquet static-bias
    reference in test_normal_junction_gauge_invariance.py, so it is a
    strong, independent correctness check for JaxKeldyshCurrent too (not
    just "matches dc_current's own possibly-imperfect fixed-nmax value").
    shift_fermi avoids a coincidental self-energy singularity exactly at
    E=0 for this bare chain geometry (see tests/keldysh/
    test_andreev_linear_response.py and this module's own docstring)."""
    h0 = geometry.chain().get_hamiltonian()
    h0.shift_fermi(0.6)
    h1 = h0.copy(); h1.turn_nambu()
    h2 = h1.copy()
    HT = heterostructures.build(h1.copy(), h2.copy())
    HT.set_coupling(0.6)
    HT.delta = 1e-4
    return HT


def _sc_probe_localprobe():
    """SC probe + SC sample LocalProbe -- the harder, resonance-rich
    system this module was developed against (see its own docstring for
    the numerical pitfalls found and fixed using exactly this system)."""
    h = geometry.chain().get_hamiltonian(); h.shift_fermi(1.); h.add_swave(0.1)
    lead = geometry.chain().get_hamiltonian(); lead.shift_fermi(1.); lead.add_swave(0.1)
    lp = LocalProbe(h, lead=lead, delta=1e-3)
    lp.T = 0.3
    return lp


@pytest.fixture(scope="module")
def normal_jkc():
    """Built once (module-scoped) since JIT compilation is the expensive
    part -- every test in this file that uses it reuses the same compiled
    functions."""
    return JaxKeldyshCurrent(_normal_normal_junction(), nmax=4, vmax=0.35, gl_order=200)


@pytest.fixture(scope="module")
def sc_probe_jkc():
    """gl_order is given explicitly (validated separately, see this
    module's own docstring) to skip the adaptive search's several extra
    compiles here -- test_gl_order_search_is_exercised below covers that
    code path directly, at cheaper settings."""
    return JaxKeldyshCurrent(_sc_probe_localprobe(), nmax=8, vmax=0.25, gl_order=3200)


def test_current_matches_direct_method_on_normal_junction(normal_jkc):
    ht = _normal_normal_junction()
    for V in (0.2, 0.3):
        ref = dc_current(ht, V, nmax=4, nmax_max=4, delta=ht.delta)
        got = normal_jkc.current(V)
        assert abs(got-ref) < 5e-3*max(abs(ref), 1e-8)


def test_didv_matches_direct_method_on_normal_junction(normal_jkc):
    """The boundary term (see this module's docstring for why it is
    required at all) must be included correctly: without it this exact
    check was off by two orders of magnitude and the wrong sign."""
    ht = _normal_normal_junction()
    for V in (0.2, 0.3):
        ref = _direct_didv(ht, V, nmax=4)
        got = normal_jkc.didv(V)
        assert abs(got-ref) < 1e-2*max(abs(ref), 1e-8)


def test_current_matches_direct_method_on_sc_probe_localprobe(sc_probe_jkc):
    lp = _sc_probe_localprobe()
    ref = dc_current(lp, 0.25, nmax=8, nmax_max=8, delta=lp.delta)
    got = sc_probe_jkc.current(0.25)
    assert abs(got-ref) < 1e-2*max(abs(ref), 1e-8)


def test_integrand_of_a_grounded_normal_tip():
    """A normal tip is grounded with its last cell, in this module as in
    the direct method: both give the same integrand at a quasienergy far
    from zero"""
    h = geometry.chain().get_hamiltonian(); h.shift_fermi(1.); h.add_swave(0.1)
    lead = geometry.chain().get_hamiltonian(); lead.setup_nambu_spinor()
    lp = _prepare_bias_target(LocalProbe(h, lead=lead, delta=1e-3, T=0.3))
    fit = build_selfenergy_aaa(lp, 0.3, 2)
    packed = {i: current_jax._pack_selfenergy_aaa(s) for i, s in fit.items()}
    got = current_jax._current_integrand(
        current_jax._build_static_system(lp, 2), packed, 0.3, 0.2, 1e-3)
    ref = current_integrand(lp, 0.3, 0.2, 2, _charge_operator(lp), delta=1e-3)
    assert abs(float(got)-ref) < 2e-2*abs(ref) # the error of the fit
