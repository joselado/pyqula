"""chi.chargechi and chi.chargechi_row took temp= and ignored it, with step
occupations whatever the temperature. They now use Fermi-Dirac
occupations at temp, and chargechi_reciprocal orders the sites along x
before its Fourier transform."""
import numpy as np
import pytest
from scipy.special import expit

from pyqula import geometry
from pyqula import chi

ES = np.linspace(-2., 2., 7)
DELTA = 0.05


def finite_chain(n=10):
    g = geometry.chain().get_supercell(n)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.2*np.sin(3.*r[0])) # no mirror symmetry
    return h


def lindhard(h, i, j, temp):
    """sum_nm conj(psi_n(i)) psi_m(i) conj(psi_m(j)) psi_n(j)
    (f_n - f_m)/(E_n - E_m - w + i delta), from the eigenstates"""
    e, w = np.linalg.eigh(h.get_hk_gen()(0))
    if temp == 0.: f = (e < 0.).astype(float)
    else: f = expit(-e/temp) # 1/(exp(e/T)+1)
    a = np.conj(w[i, :, None])*w[i, None, :]*np.conj(w[j, None, :])*w[j, :, None]
    fe = (f[:, None] - f[None, :])*a
    de = e[:, None] - e[None, :]
    return np.array([np.sum(fe/(de - om + 1j*DELTA)) for om in ES])


@pytest.mark.parametrize("temp", [0.1])
def test_a_finite_temperature_gives_the_fermi_dirac_sum(temp):
    h = finite_chain()
    ref = lindhard(h, 1, 4, temp)
    # the temperature matters at this scale
    assert np.max(np.abs(ref - lindhard(h, 1, 4, 0.))) > 1e-3
    (_, out) = chi.chargechi(h, i=1, j=4, es=ES, delta=DELTA, temp=temp)
    assert np.max(np.abs(np.array(out) - ref)) < 1e-10
    row = chi.chargechi_row(h, i=1, es=ES, delta=DELTA, temp=temp)
    for j in range(len(row)):
        assert np.max(np.abs(row[j] - lindhard(h, 1, j, temp))) < 1e-10
