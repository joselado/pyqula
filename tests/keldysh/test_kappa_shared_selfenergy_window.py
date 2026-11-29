"""The zero-temperature kappa of a junction between two superconductors,
with selfenergy_method="aaa", shares one self-energy fit between the two
couplings of the secant. Its window must cover the energies of the call:
with energies=[...] it was sized from `energy`, 0 by default, and the fit
was extrapolated far outside it, giving kappa 1.060 against 0.855
(future_development/bug_audit_10.md, finding 4)."""
import pytest

from pyqula import geometry, heterostructures
from pyqula.keldyshtk import current
from pyqula.transporttk import kappa as kmod


class _Stop(Exception): pass


def _junction():
    g = geometry.chain()
    h1 = g.get_hamiltonian(); h1.add_swave(0.3)
    h2 = g.get_hamiltonian(); h2.add_swave(0.3)
    return heterostructures.build(h1, h2)


@pytest.mark.parametrize("energies", [dict(energy=0.9), dict(energies=[0.9]),
                                      dict(energies=[0.2, -0.9, 0.5])])
def test_the_window_covers_the_energies(monkeypatch, energies):
    windows = []
    def spy(ht, vmax, **kwargs):
        windows.append(vmax)
        raise _Stop # the window is all this test needs
    monkeypatch.setattr(current, "build_shared_selfenergy", spy)
    with pytest.raises(_Stop):
        kmod.get_kappa_ratio(_junction(), T=0.3, selfenergy_method="aaa",
                             **energies)
    assert windows == [0.9]
