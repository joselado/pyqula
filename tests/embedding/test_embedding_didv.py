"""Embedding.get_didv puts a LocalProbe on the embedded system and lets it
reuse the Green's function of the embedded system. The reuse must not mix
energies: a sweep over energies answers what the single-energy calls
answer, and a finite temperature, which averages over a Fermi window of
energies, answers what a LocalProbe on the same pristine system answers."""
import numpy as np

from pyqula import geometry
from pyqula import embedding
from pyqula.transporttk.localprobe import LocalProbe


T, DELTA = 0.3, 1e-2 # probe transparency and broadening


def _chain():
    return geometry.chain().get_hamiltonian(has_spin=False)


def test_energy_sweep_matches_single_energies():
    eb = embedding.Embedding(_chain())
    es = [1.6, 1.8, 2.0]
    sweep = eb.get_didv(energies=es, T=T, delta=DELTA, write=False)
    single = [eb.get_didv(energy=e, T=T, delta=DELTA, write=False)
                  for e in es]
    assert np.allclose(sweep, single, rtol=1e-8, atol=1e-12)
    assert np.ptp(single) > 1e-2 # the energies are really different


def test_finite_temperature_matches_localprobe():
    """A pristine embedding is the pristine crystal, so the probe on it
    and a LocalProbe on the crystal give the same thermal dI/dV"""
    h = _chain()
    eb = embedding.Embedding(h)
    lp = LocalProbe(h, T=T, delta=DELTA)
    e, temp = 1.8, 0.1
    a = eb.get_didv(energy=e, T=T, delta=DELTA, temp=temp, write=False)
    b = lp.didv(energy=e, temp=temp, delta=DELTA)
    assert np.isclose(a, b, rtol=1e-6)
    # and the temperature does change the result
    c = lp.didv(energy=e, delta=DELTA)
    assert abs(b - c) > 1e-3


def test_the_kept_green_functions_stop_at_the_byte_limit(monkeypatch):
    """The probe with reuse_gf kept the Green's function of every energy
    it visited, without a limit (bug_audit_9.md #1). Past
    localprobe.gf_cache_bytes it keeps nothing new, and a Green's function
    that is not kept is computed again, so the answers do not move"""
    from pyqula.transporttk import localprobe
    h = _chain()
    es = [1.6, 1.8, 2.0, 2.2]
    lp = LocalProbe(h, T=T, delta=DELTA)
    lp.reuse_gf = True
    free = [lp.didv(energy=e) for e in es]
    assert len(lp.gf) >= len(es) # one entry per energy at least
    nbytes = next(iter(lp.gf.values())).nbytes
    monkeypatch.setattr(localprobe, "gf_cache_bytes", 2*nbytes)
    lp = LocalProbe(h, T=T, delta=DELTA)
    lp.reuse_gf = True
    capped = [lp.didv(energy=e) for e in es]
    assert len(lp.gf) == 2
    assert np.allclose(capped, free, rtol=1e-12, atol=0.)
