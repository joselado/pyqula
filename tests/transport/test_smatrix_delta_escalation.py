import numpy as np
import pytest
import warnings

from pyqula import geometry, heterostructures, multihopping


def _lead():
    """A two-orbital 1d lead whose inter-cell hopping is genuinely
    non-Hermitian and non-symmetric, with a vanishing onsite block.

    Both properties matter. A one-orbital chain cannot exercise any of
    this: its decimation is exact (residual 0.0 even at delta=1e-12), so
    the surface Green's function always resolves. 62 of the 63 lead
    geometries in tests/keldysh and tests/transport were
    geometry.chain(), which is why this went unnoticed."""
    g = geometry.chain().supercell(2)
    h = g.get_hamiltonian(has_spin=False)
    d = h.get_multihopping().get_dict()
    t = np.array([[0.3, 0.9], [0.1, 0.4]], dtype=complex)
    d[(1, 0, 0)] = np.matrix(t)
    d[(-1, 0, 0)] = np.matrix(t.conj().T)
    d[(0, 0, 0)] = np.matrix(np.zeros((2, 2), dtype=complex))
    h.set_multihopping(multihopping.MultiHopping(d))
    return h


def test_smatrix_raises_its_broadening_instead_of_failing():
    """get_smatrix clamped the lead broadening to delta_smatrix=1e-12
    unconditionally. On a lead with a state essentially at the evaluated
    energy the surface Green's function grows like 1/delta, and at 1e-12
    on a multi-orbital lead the cancellation needed is ~1e-12 out of
    numbers of size 1e11 -- which double precision cannot carry, so
    greentk.rg refuses it rather than return a wrong Green's function.
    didv() therefore could not produce a conductance at that energy at
    all, while landauer() on the identical junction could, because it
    uses the junction's own delta.

    The broadening is now raised only as far as it must be and never past
    the junction's own delta, so the call returns."""
    ht = heterostructures.build(_lead(), _lead())
    ht.set_coupling(0.3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g = ht.didv(energy=0.0)
        assert any("delta" in str(w.message) for w in caught), \
            "a raised broadening must be reported, not applied silently"
    assert np.isfinite(g) and g >= 0.


def test_escalation_agrees_with_the_landauer_route():
    """The independent check: landauer() evaluates the same transmission
    without going through the Fisher-Lee S-matrix, and never had the
    clamp. The two must agree at the energy that used to fail, and away
    from it."""
    central = [_lead() for _ in range(3)]
    ht = heterostructures.build(_lead(), _lead(), central=central)
    ht.set_coupling(0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for energy in [0.0, 0.2, 0.5]:
            d = ht.didv(energy=energy)
            ll = ht.landauer(energy=energy)
            assert abs(d - ll) < 1e-3 + 1e-2*abs(ll)


@pytest.mark.parametrize("spin", [True])
@pytest.mark.parametrize("disorder", [True])
@pytest.mark.parametrize("energy", [0.0])
def test_an_end_state_of_the_lead_does_not_close_the_channel(disorder,
                                                             energy, spin):
    """The semi-infinite lead of a metallic armchair ribbon has an end
    state at E=0, a pole of its surface Green's function. At E=0 the lead
    is not resolved at delta_smatrix, and the escalation stopped at
    delta=1e-10, where the decimation passes its own check. At E=3e-10 or
    1e-9 the decimation passes at 1e-12 already. In both cases the
    roundoff of the central Green's function, which cancels a selfenergy
    of order 1/|E|, closed the open channels: didv was 0 instead of 1 or
    2. The end state belongs to where the lead is cut, so the conductance
    is continuous across E=0, and the reference is its mean at +-1e-5."""
    h = geometry.honeycomb_armchair_ribbon(4).get_hamiltonian(has_spin=spin)
    hc = h.get_supercell(8)
    if disorder:
        hc.add_onsite(lambda r: 0.5*np.sin(7.3*r[0] + 3.1*r[1]))
    ht = heterostructures.build(h, h, central=[hc])
    ht.delta = 1e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = (ht.didv(energy=1e-5) + ht.didv(energy=-1e-5))/2.
        g = ht.didv(energy=energy)
    assert ref > 0.5 # an open channel
    assert abs(g - ref) < 1e-4


@pytest.mark.parametrize("n,energy,t", [(13, 0.0, 1.0), (10, 3e-7, 1.0),
                                        (7, 1e-6, 2700.0)])
def test_a_clean_metallic_ribbon_conducts_next_to_its_end_state(n, energy, t):
    """A clean metallic armchair ribbon has one open channel next to E=0,
    for every width and in every unit of energy, although the cut end of
    each lead has a state there. The energy is in units of the hopping t.
    At this distance from the state the roundoff of the lead selfenergy in
    double precision closes the channel."""
    h = geometry.honeycomb_armchair_ribbon(n).get_hamiltonian(has_spin=False)*t
    ht = heterostructures.build(h, h)
    ht.delta = 1e-4*t
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert abs(ht.didv(energy=energy*t) - 1.) < 1e-4
        assert abs(ht.landauer(energy=energy*t) - 1.) < 1e-4


@pytest.mark.parametrize("t", [2700.0])
def test_the_channels_do_not_depend_on_the_unit_of_energy(t):
    """A chain with an exchange field J has its two spin channels open at
    E = -J, |E| + J < 2t, also with the energies in meV"""
    h = geometry.chain().get_hamiltonian()
    h.add_exchange([0.3, 0.2, 0.35])
    h = h*t
    ht = heterostructures.build(h, h.copy())
    ht.delta = 1e-4*t
    J = np.linalg.norm([0.3, 0.2, 0.35])*t
    assert abs(ht.didv(energy=-J) - 2.) < 1e-6


@pytest.mark.parametrize("angle", [0.1 + 1.4*i/11 for i in (1, 8)])
def test_a_decoupled_level_of_the_lead_does_not_close_the_channel(angle):
    """A chain with one more level per cell, coupled to nothing, conducts as
    the chain, also at the energy of the level, and whatever the orbitals of
    the cell. The surface Green's function grows like 1/delta there, as for
    a flat band, and the selfenergy of the lead does not."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    h = geometry.chain().get_supercell(2).get_hamiltonian(has_spin=False)
    h.intra = (R@np.diag([0., 0.3])@R.T).astype(complex)
    h.inter = (R@np.diag([1., 0.])@R.T).astype(complex)
    ht = heterostructures.build(h, h.copy())
    ht.delta = 1e-6
    assert abs(ht.didv(energy=0.3) - 1.) < 1e-6
    assert abs(ht.landauer(energy=0.3) - 1.) < 1e-6


@pytest.mark.parametrize("delta", [1e-9, 1e-12])
def test_a_tiny_broadening_next_to_an_end_state_is_right_or_refused(delta):
    """The central Green's function cancels a selfenergy of order 1/delta,
    so with a small enough delta no digit is left and there is no
    conductance to return"""
    h = geometry.honeycomb_armchair_ribbon(7).get_hamiltonian(has_spin=False)
    ht = heterostructures.build(h, h, central=[h])
    ht.delta = delta
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: g = ht.didv(energy=0.)
        except ValueError:
            assert delta < 1e-10 # refused only at the tiny ones
            return
    assert abs(g - 1.) < 1e-3
