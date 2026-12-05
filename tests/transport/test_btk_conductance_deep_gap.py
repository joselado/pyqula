"""The BTK conductance deep in a gap. It was G = N - Ree + Reh, where
G ~ T^4 comes out of the cancellation of terms of order one, so that
below about 1e-13 it was roundoff and the kappa of a probe at small
broadening went to 4 instead of the Andreev value 2. It is now
G = 2 Reh + Te, two sums of squares
(future_development/bug_audit_10.md, finding 7)."""
import pytest

from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk import kappa as kmod


def _swave(D):
    h = geometry.chain().get_hamiltonian()
    h.add_swave(D)
    return h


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
