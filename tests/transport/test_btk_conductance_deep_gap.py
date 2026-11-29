"""The BTK conductance deep in a gap. It was G = N - Ree + Reh, where
G ~ T^4 comes out of the cancellation of terms of order one, so that
below about 1e-13 it was roundoff and the kappa of a probe at small
broadening went to 4 instead of the Andreev value 2. It is now
G = 2 Reh + Te, two sums of squares
(future_development/bug_audit_10.md, finding 7)."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk.smatrix import get_smatrix
from pyqula.transporttk import kappa as kmod


def _swave(D):
    h = geometry.chain().get_hamiltonian()
    h.add_swave(D)
    return h


def _subtracted(ht, energy):
    """The conductance as N - Ree + Reh"""
    s = get_smatrix(ht, energy=energy, check=True)
    r = ht.get_reflection_normal_lead(s)
    ree = ht.get_eh_sector(r, i=0, j=0)
    reh = ht.get_eh_sector(r, i=0, j=1)
    return (ree.shape[0]-np.sum(np.abs(ree)**2)+np.sum(np.abs(reh)**2))


@pytest.mark.parametrize("left_is_normal", [True, False])
def test_the_two_forms_agree_where_the_subtraction_is_accurate(left_is_normal):
    hN, hS = _swave(0.), _swave(0.1)
    ht = heterostructures.build(hN, hS) if left_is_normal else heterostructures.build(hS, hN)
    ht.delta = 1e-5
    for c in [0.05, 0.3, 1.0]:
        ht.set_coupling(c)
        for e in [0., 0.05, 0.15, 0.5]:
            old = _subtracted(ht, e)
            if old > 1e-11:
                assert np.isclose(ht.didv(energy=e), old, rtol=1e-8), (c, e)


def test_kappa_deep_in_the_gap_is_the_andreev_value():
    lp = LocalProbe(_swave(0.3), delta=1e-12, T=1e-4)
    sc = kmod.generate_HT(lp, SC=True)
    assert sc.didv(energy=0.) < 1e-14 # far below the old roundoff
    assert abs(lp.get_kappa(energy=0.)-2.) < 1e-2
    # the jax path is taken there: its cross-check is relative now
    pytest.importorskip("jax")
    from pyqula.transporttk import kappa_jax
    k = kappa_jax.get_kappa_ratio_jax(kmod.generate_HT(lp, SC=True),
                                      kmod.generate_HT(lp, SC=False),
                                      energy=0., T=1e-4)
    assert k is not None and abs(k-2.) < 1e-2


def test_an_unknown_component_lists_the_accepted_ones():
    lp = LocalProbe(_swave(0.1), delta=1e-6, T=0.3)
    with pytest.raises(ValueError, match="'electron', 'hole', 'Andreev'"):
        lp.didv(energy=0., component="holes")
