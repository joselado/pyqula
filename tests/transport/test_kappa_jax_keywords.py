"""The jax path of kappa (transporttk.kappa_jax) must compute what the
secant path computes for the same keywords, or leave the call to it.

It used to receive only `energy` and `T`, so `delta=`, `component=`,
`method=` and `temp=` (which reaches get_kappa_ratio through
DualLocalProbe and Embedding.get_kappa) were dropped in silence
(future_development/bug_audit_10.md, finding 2)."""
import pytest

pytest.importorskip("jax")

from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk import kappa_jax
from pyqula.embeddingtk.kappa import DualLocalProbe

E = 0.05


def _sample():
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.1)
    return h


def test_the_andreev_component_is_not_the_full_kappa():
    """component="hole" has no power law on the normal branch, which has no
    Andreev reflection: it raises instead of returning the full kappa"""
    lp = LocalProbe(_sample(), delta=1e-3, T=0.2)
    with pytest.raises(ValueError):
        lp.get_kappa(energy=E, component="hole")
