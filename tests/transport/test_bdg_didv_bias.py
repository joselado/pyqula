"""The dI/dV of the scattering matrix is the derivative of the current of
the same junction, solved independently with the Keldysh formalism.

The current is carried by the electrons that come from the normal lead.
The electrons that go out of it give the same conductance only with a
symmetry that reverses the path, so the first junctions have an exchange
field. The Keldysh solver moves the bands of a lead with its voltage and
the scattering matrix does not, which is the residual of the comparison
with a superconducting tip."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk.smatrix import get_smatrix


def _chain(onsite, exchange=(0., 0., 0.), rashba=0., swave=0.):
    h = geometry.chain().get_hamiltonian()
    h.add_onsite(onsite)
    h.add_rashba(rashba)
    h.add_exchange(list(exchange))
    h.setup_nambu_spinor()
    if swave != 0.: h.add_swave(swave)
    return h


def test_the_conductance_counts_the_electrons_coming_in():
    """N - Ree + Rhe of the electrons coming from the normal lead, which
    unitarity makes equal to 2 Rhe + Te. At E=0.2 the electrons going out
    gave 2.591 instead of 1.946, and on the probe the jax route of kappa
    has to follow the same formula"""
    n = _chain(1., (0.8, 0., 0.), rashba=0.5)
    s = _chain(1.5, (0., 0.2, 0.4), rashba=0.5, swave=0.3)
    e = np.arange(4) < 2 # the electrons of the site
    for (ht, i) in ((heterostructures.build(n, s), 0),
                    (heterostructures.build(s, n), 1)):
        ht.delta = 1e-7
        r = np.asarray(get_smatrix(ht, energy=0.2)[i][i])
        ree, rhe = r[np.ix_(e, e)], r[np.ix_(~e, e)]
        G = 2. - np.sum(np.abs(ree)**2) + np.sum(np.abs(rhe)**2)
        assert np.isclose(ht.didv(energy=0.2), G, rtol=1e-5)
    pytest.importorskip("jax")
    from pyqula.transporttk.kappa_jax import get_kappa_ratio_jax
    from pyqula.transporttk.kappa import generate_HT
    lp = LocalProbe(s, lead=n, T=0.5, delta=1e-7)
    k = get_kappa_ratio_jax(generate_HT(lp, SC=True), generate_HT(lp, SC=False),
                            energy=0.5, T=0.5)
    secant = lp.get_kappa(energies=[0.5], T=0.5)[0]
    assert k is not None and np.isclose(k, secant, rtol=1e-3)


def test_a_superconducting_tip_on_a_normal_sample():
    """The dI/dV shows the gap of the tip, and at V and -V it follows the
    bands of the sample as the Keldysh current does, 0.0405 and 0.0590 far
    above the gap. It was the broadening at every energy, because the
    reflection was that of the tip at the centre of its gap"""
    lp = LocalProbe(_chain(1.), lead=_chain(0., swave=0.1), T=0.1, delta=1e-3)
    dv = 2e-3
    G = [lp.didv(energy=v) for v in (0.5, -0.5)]
    dI = [(lp.get_dc_current(v + dv) - lp.get_dc_current(v - dv))/(2*dv)
          for v in (0.5, -0.5)]
    assert np.allclose(G, dI, rtol=0.03)
    # Andreev tunnelling inside the gap, single electrons above it
    lp = LocalProbe(_chain(0.3), lead=_chain(0.2, swave=0.2), T=1e-2, delta=1e-9)
    assert abs(lp.get_kappa(energy=0.05) - 2.) < 1e-2
    assert abs(lp.get_kappa(energy=0.5) - 1.) < 1e-2


def test_kappa_is_one_when_the_pairing_of_the_tip_vanishes():
    """The two branches of kappa are the same junction then, also at a
    large coupling. A normal branch with the tip at zero energy, and the
    superconducting one with the tip at the energy, give 0.725"""
    from pyqula.embeddingtk.kappa import DualLocalProbe
    lp = LocalProbe(_chain(0.7), lead=_chain(0.3, swave=1e-4), T=0.8, delta=1e-6)
    for probe in (lp, DualLocalProbe(lp)):
        assert abs(probe.get_kappa(energy=0.8, T=0.8) - 1.) < 1e-3


def test_two_superconductors_have_no_normal_lead():
    """The scattering matrix gave 6e-6 above the two gaps"""
    s = _chain(0.3, swave=0.2)
    with pytest.raises(ValueError, match="normal"):
        LocalProbe(s, lead=s, T=0.2).didv(energy=0.45, method="smatrix")


def test_the_sample_is_written_in_the_basis_of_the_tip():
    """A sample without spin or without the Nambu basis is the same normal
    metal, and an embedded one, whose Green's function is not lifted,
    refuses the tip"""
    from pyqula import embedding
    s = _chain(0.3, swave=0.2)
    h = geometry.chain().get_hamiltonian(has_spin=False)
    h.add_onsite(0.3)
    kw = dict(energy=0.25, lead=s, T=0.2, delta=1e-3)
    ref = _chain(0.3).didv(**kw)
    assert ref > 0.1
    assert np.isclose(h.didv(**kw), ref, rtol=1e-10)
    with pytest.raises(ValueError, match="Nambu"):
        embedding.Embedding(h).get_didv(write=False, **kw)
    out = embedding.Embedding(_chain(0.3)).get_didv(write=False, **kw)
    assert np.isclose(out, ref, rtol=1e-6)
