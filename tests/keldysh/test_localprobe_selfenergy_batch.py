"""LocalProbe.get_selfenergy_batch must answer exactly what a loop over
LocalProbe.get_selfenergy answers.

It exists purely so that keldyshtk.current's Floquet sideband sweep stops
solving Sancho-Rubio one energy at a time (tens of thousands of scalar
solves per dI/dV point); it routes both of a probe's selfenergies through
the numba prange-parallel decimation instead. That is a cost change and
nothing else, so every check here is an equality against the scalar path
rather than a tolerance on the physics.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe


def _sc_probe(delta=1e-3, i=0, spinful=False, nsuper=1):
    """Superconducting probe on a superconducting chain -- the case that
    routes through Floquet-Keldysh, see test_localprobe_keldysh.py."""
    g = geometry.chain()
    if nsuper > 1: g = g.supercell(nsuper)
    h = g.get_hamiltonian(has_spin=spinful)
    h.shift_fermi(1.); h.add_swave(0.1)
    tip = geometry.chain().get_hamiltonian(has_spin=spinful)
    tip.shift_fermi(1.); tip.add_swave(0.1)
    lp = LocalProbe(h, lead=tip, delta=delta, i=i)
    lp.T = 0.3
    return lp


def _scalar(lp, es, lead, delta):
    return np.array([np.asarray(lp.get_selfenergy(e, lead=lead, delta=delta,
                                    pristine=True, numba=True)) for e in es])


ENERGIES = np.array([-0.31, -0.05, 0.0, 0.017, 0.25, 0.4])


@pytest.mark.parametrize("lead", [0])
@pytest.mark.parametrize("frozen", [False])
def test_batched_selfenergy_matches_the_scalar_one(lead, frozen):
    """The first lead with `frozen_lead=False`, where the probe's own
    selfenergy is evaluated at its actual energy rather than pinned at zero
    (keldyshtk.current._prepare_bias_target sets it from whether the probe
    is superconducting)."""
    lp = _sc_probe()
    lp.frozen_lead = frozen
    ref = _scalar(lp, ENERGIES, lead, 1e-3)
    bat = np.asarray(lp.get_selfenergy_batch(ENERGIES, lead=lead, delta=1e-3,
                                              pristine=True))
    assert bat.shape == ref.shape
    assert np.max(np.abs(bat-ref)) == 0.
