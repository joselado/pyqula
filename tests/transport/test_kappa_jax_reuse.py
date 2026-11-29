"""The jax path of kappa solves the Green's function of the sample once
per branch. Its cross-check against the scattering matrix seeds the
selfenergy cache of the probe, and the key of the sample selfenergy
missed the probed site self.i, so the lookup missed and the sample was
solved again (future_development/bug_audit_10.md, finding 6)."""
import pytest

pytest.importorskip("jax")

from pyqula import geometry
from pyqula.transporttk import localprobe as lpmodule
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk import kappa_jax


@pytest.mark.parametrize("i", [0, 1])
def test_one_sample_solve_per_branch(monkeypatch, i):
    g = geometry.chain().get_supercell(2)
    h = g.get_hamiltonian(); h.add_onsite(lambda r: 0.3*(r[0] > 0))
    h.add_swave(0.1)
    lp = LocalProbe(h, delta=1e-3, T=0.2, i=i)
    lp.get_kappa(energy=0.05) # compile the jax functions first
    solves = []
    original = lpmodule.generate_gf
    def counting(*args, **kwargs):
        solves.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(lpmodule, "generate_gf", counting)
    monkeypatch.setattr(kappa_jax, "kappa_branch", _counted(kappa_jax.kappa_branch))
    lp.get_kappa(energy=0.05)
    assert _counted.calls == 2 # the jax path was taken, one call per branch
    assert len(solves) == 2


def _counted(f):
    _counted.calls = 0
    def g(*args, **kwargs):
        _counted.calls += 1
        return f(*args, **kwargs)
    return g
