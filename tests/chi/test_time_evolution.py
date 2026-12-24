"""The spreading of a local excitation, timeevolution.evolve_local_state."""
import numpy as np
import pytest
from scipy.linalg import expm

from pyqula import geometry, timeevolution


@pytest.mark.parametrize("ts", [[0., 0.3], [0., 3., 40.]])
def test_charge_evolution_is_the_wick_correlator_of_the_exact_propagator(ts):
    """The connected density-density correlator of a finite system is the
    product of the propagators of an electron and of a hole,

    <n_j(t) n_i>_c = <c_j^dag(t) c_i> <c_j(t) c_i^dag>,

    built here from the matrix exponential and the projector on the occupied
    states. The ring carries a flux and different onsite energies, so that its
    states are complex. It cannot depend on the largest time asked."""
    n, i = 6, 1
    m = np.zeros((n, n), dtype=complex)
    for j in range(n): m[j, (j+1) % n] = np.exp(0.3j)
    m = m + m.conj().T + np.diag([0.1, 0.4, -0.2, 0., 0.3, -0.5])
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.intra = m
    (e, v) = np.linalg.eigh(m)
    occ = (v*(e < 0.)) @ v.conj().T  # projector on the occupied states
    t, out = timeevolution.evolve_local_state(h, i=i, ts=ts, write=False)
    for (ti, o) in zip(t, out):
        u = expm(1j*m*ti)
        hole = (u @ occ)[:, i]
        electron = np.conjugate((u @ (np.identity(n) - occ))[:, i])
        assert np.max(np.abs(o - np.abs(hole*electron))) < 1e-12
