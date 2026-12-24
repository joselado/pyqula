import numpy as np
import pytest
from scipy.integrate import quad

from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.operators import get_electron, get_hole


def _tauz(h):
    return np.array((get_electron(h)-get_hole(h)).todense())


def test_keldysh_linear_response_matches_equilibrium_andreev_for_localprobe():
    """For a LocalProbe with a normal (zero-pairing but Nambu) probe and a
    superconducting sample, the zero-bias slope of the Floquet-Keldysh
    current (LocalProbe.get_dc_current) must match the existing
    equilibrium Andreev conductance (LocalProbe.didv, via
    transporttk.didv.didv_BdG) -- the two are the same physical quantity
    computed by independent code paths, exactly as already checked for a
    two-lead Heterostructure in test_andreev_linear_response.py."""
    g = geometry.chain()
    h = g.get_hamiltonian(); h.shift_fermi(1.); h.turn_nambu()
    lead = geometry.chain().get_hamiltonian(has_spin=False); lead.turn_nambu()
    delta = 0.3
    h.add_swave(delta)
    lp = LocalProbe(h, lead=lead, delta=1e-4)
    lp.T = 0.5

    Gref = lp.didv(energy=1e-4, method="smatrix")
    dv = 0.02*delta
    Gkeldysh = lp.didv(energy=0.0, method="keldysh", dv=dv,
                        nmax=4, nmax_max=10, tol=1e-2)
    assert abs(Gkeldysh-Gref) < 0.05*max(Gref, 1e-8)


@pytest.mark.parametrize("voltage", [0.3])
def test_localprobe_normal_junction_matches_static_bias_reference(voltage):
    """A LocalProbe between two plain (non-superconducting) leads, promoted
    to trivial (zero-pairing) Nambu form so the Floquet-Keldysh machinery
    applies, must approximately reduce to ordinary (non-Floquet) biased
    Landauer transport: the DC current from get_dc_current should be close
    to the current obtained by directly biasing the probe and the sample
    (a rigid, symmetric +/-V/2 split) and integrating the resulting static
    transmission over the bias window.

    Unlike the analogous two-lead Heterostructure check in
    test_normal_junction_gauge_invariance.py, this is only approximate,
    not exact, for a LocalProbe: keldyshtk.current._prepare_bias_target
    grounds a normal probe (its last cell and its self-energy stay at
    absolute energy 0, the convention of didv(method="smatrix")) instead
    of letting its bands float with the bias like the rigid +/-V/2
    reference does. The two are the same for a wide-band lead; the plain
    1D chain used here isn't perfectly wide-band, so a residual of a
    fraction of a percent is expected."""
    g = geometry.chain()
    h = g.get_hamiltonian(); h.shift_fermi(1.); h.turn_nambu()
    lead = geometry.chain().get_hamiltonian(has_spin=False); lead.turn_nambu()
    transparency = 0.4
    lp = LocalProbe(h, lead=lead, delta=1e-4)
    lp.T = transparency

    Icalc = lp.get_dc_current(voltage, nmax=6, nmax_max=16, tol=1e-3)

    tz_h = _tauz(h)
    hb = h.copy(); hb.intra = hb.intra - (voltage/2)*tz_h
    tz_l = _tauz(lead)
    leadb = lead.copy(); leadb.intra = leadb.intra + (voltage/2)*tz_l
    lpb = LocalProbe(hb, lead=leadb, delta=1e-4)
    lpb.T = transparency
    f = lambda e: lpb.didv(energy=e, method="smatrix")
    Iref, _ = quad(f, -abs(voltage)/2, abs(voltage)/2, limit=100, epsrel=1e-5)
    Iref *= np.sign(voltage)

    assert abs(Icalc-Iref) < 1e-2*max(abs(Iref), 1e-8)


def _nambu_chain(pairing=0.):
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(0.3)
    if pairing != 0.: h.add_swave(pairing)
    else: h.setup_nambu_spinor()
    return h


def test_slope_of_the_current_of_a_normal_tip_is_the_andreev_conductance():
    """The slope of the Floquet-Keldysh current of a normal tip on a
    superconductor is the conductance of the scattering matrix also at
    finite bias, above the gap of the sample. Both ground the whole tip,
    its last cell included, so they agree beyond the wide-band limit."""
    lp = LocalProbe(_nambu_chain(0.2), lead=_nambu_chain(), delta=1e-5, T=0.2)
    V, dv = 0.6, 1e-3
    Ip, Im = [lp.get_dc_current(v, fixed_nmax=2, tol=1e-6)
              for v in (V+dv, V-dv)]
    G = lp.didv(energy=V, method="smatrix")
    assert abs((Ip-Im)/(2*dv)-G) < 1e-3*G


def test_delta_of_a_call_is_the_delta_of_the_probe():
    """Between two superconductors the broadening rounds the edges of both
    gaps, so a delta given to the current, or to the fit of the
    selfenergies that a voltage sweep shares, gives the numbers of a probe
    built with it"""
    f = lambda **kw: LocalProbe(_nambu_chain(0.2), lead=_nambu_chain(0.2),
                                T=0.3, **kw)
    delta, kw = 1e-2, dict(fixed_nmax=3, nmax_max=3)
    I0 = f(delta=delta).get_dc_current(0.35, **kw)
    assert abs(f().get_dc_current(0.35, delta=delta, **kw)-I0) < 1e-8*I0
    I = f().get_iv_curve([0.35], delta=delta, **kw)[0]
    assert abs(I-I0) < 1e-3*I0
