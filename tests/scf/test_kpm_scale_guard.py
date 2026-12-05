import pytest

from pyqula import geometry
from pyqula.kpmtk.densitymatrix_kpm import get_dm_kpm

# The Chebyshev expansion is defined only for a spectrum inside
# [-scale,scale], and a scale given by the caller used to be taken on
# trust: too small, the recursion overflowed into a NaN that surfaced as a
# root-finder error (Vinteraction_kpm) or as a loop iterating a NaN residual
# up to maxite (VJinteraction). The guard is on the moments themselves,
# which are bounded by one exactly when the spectrum is inside, so it must
# refuse a scale below the spectral radius and accept one above it even
# where the Gershgorin bound is larger.


def _gapped_honeycomb():
    """Spinless honeycomb with a sublattice imbalance of 1: the spectrum
    reaches sqrt(1+3**2)=3.16, while the Gershgorin bound on H(k) is 1+3=4"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(1.0)
    return h


def test_a_scale_below_the_spectral_radius_is_refused():
    h = _gapped_honeycomb()
    v = h.geometry.get_hamiltonian(has_spin=False).get_hopping_dict()
    with pytest.raises(ValueError, match="does not cover the spectrum"):
        get_dm_kpm(h, v, nk=6, npol=300, scale=3.0)
