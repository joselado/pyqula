import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pyqula import geometry, kpm, dos

# The KPM DOS routines take a scale (10 by default) and expand m/scale, which
# is only meaningful when the spectrum of m lies inside [-scale,scale]. A
# scale that is too small used to be taken on trust and gave a diverging,
# meaningless profile. The guard is on the moments themselves, bounded
# exactly when the spectrum is inside, so on a matrix whose spectrum is
# exactly [-2,2] a scale of 2 is accepted and 1.999 refused. Every KPM route
# shares these moments, so the total DOS checks the guard for all of them.


def _matrix_with_spectrum_minus2_to_2(n=40, seed=1):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.random((n, n)) + 1j*rng.random((n, n)))
    return csc_matrix(q @ np.diag(np.linspace(-2., 2., n)) @ q.conj().T)


def test_a_scale_below_the_spectral_radius_is_refused():
    m = _matrix_with_spectrum_minus2_to_2()
    with pytest.raises(ValueError, match="does not cover the spectrum"):
        kpm.tdos(m, scale=1.999, npol=200, ne=200)


# dos0d_sites, dos1d_sites and kdos1d_sites called kpm.local_dos, which does
# not exist, so they died with an AttributeError; and like dos0d_kpm they
# wrote a density per unit x=E/scale, integrating to scale times the number
# of states, where every other KPM DOS writes one per unit energy.


def test_dos1d_sites_counts_the_states_of_the_sites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = geometry.chain().get_hamiltonian(has_spin=False)
    dos.dos1d_sites(h, sites=[0], scale=3., nk=20, npol=200)
    d = np.loadtxt("DOS.OUT")
    assert abs(np.trapezoid(d[:, 1], d[:, 0]) - 1.) < 1e-3
