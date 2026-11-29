"""The normal branch of the kappa of a LocalProbe must not inherit the
Green's function the probe has cached. With reuse_gf=True and a warm
cache it reused the superconducting one, and kappa came out exactly 1
(future_development/bug_audit_10.md, finding 5)."""
import numpy as np

from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe
from pyqula.transporttk import kappa as kmod

E = 0.05


def _probe(reuse_gf):
    h = geometry.chain().get_hamiltonian()
    h.add_swave(0.1)
    lp = LocalProbe(h, delta=1e-4, T=0.3)
    lp.reuse_gf = reuse_gf
    return lp


def test_a_warm_probe_gives_the_kappa_of_a_cold_one():
    warm = _probe(True)
    warm.didv(energy=E) # fills the cache with the superconducting sample
    cold = _probe(False)
    for SC in [True, False]:
        assert np.isclose(kmod.generate_HT(warm, SC=SC).didv(energy=E),
                          kmod.generate_HT(cold, SC=SC).didv(energy=E),
                          rtol=1e-10)
    k_warm, k_cold = warm.get_kappa(energy=E), cold.get_kappa(energy=E)
    assert np.isclose(k_warm, k_cold, rtol=1e-10), (k_warm, k_cold)
    assert abs(k_cold-1.) > 0.5 # Andreev reflection, far from 1
