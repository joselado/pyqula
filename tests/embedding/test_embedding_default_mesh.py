"""The default bulk Green's function of a 2d embedding is converged at a
small broadening. It used to sum over a fixed mesh of nk=100 points along
the first lattice vector, which on a square metal was 11% off at
delta=1e-2 and 59% at 1e-3 (bug_audit_9.md #78). The default gf_mode of a
2d crystal is the adaptive integral now, and a mode that sums over a mesh
takes by default nk = 8/delta points, at least 100. An nk given by the
caller is used as it is. The contour of the density matrix, at complex
energies, takes a mesh tied to the distance to the real axis, from 20 to
50 points, in the default mode."""
import functools

import numpy as np
import pytest

from pyqula import geometry
from pyqula import embedding
from pyqula.greentk.selfenergy import bloch_selfenergy

ENERGY = 1.0 # inside the band of the square lattice, away from E=0


def _metal():
    return geometry.square_lattice().get_hamiltonian(has_spin=False)


@functools.lru_cache(maxsize=None)
def _cached_reference(delta):
    return bloch_selfenergy(_metal(), energy=ENERGY, delta=delta,
                            mode="adaptive", error=1e-6)[0]


def _reference(h, delta):
    """The local Green's function of the square metal, integrated to 1e-6,
    a thousand times below the tolerance of the checks"""
    return _cached_reference(delta)


def _error(g, ref):
    return np.max(np.abs(g-ref))/np.max(np.abs(ref))


@pytest.mark.parametrize("delta", [1e-2])
def test_the_default_green_function_of_a_2d_metal_is_converged(delta):
    """The pristine embedding is the local Green's function of the crystal,
    so with the default settings it agrees with the converged integral to
    1e-3, where the old fixed mesh does not"""
    h = _metal()
    ref = _reference(h, delta)
    g = embedding.Embedding(h).get_gf(energy=ENERGY, delta=delta)
    assert _error(g, ref) < 1e-3
    old = bloch_selfenergy(h, energy=ENERGY, delta=delta,
                           mode="renormalization", nk=100)[0]
    assert _error(old, ref) > 1e-2 # the old default, so the check can fail
