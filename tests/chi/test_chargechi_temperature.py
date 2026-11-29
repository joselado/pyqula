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


def test_a_small_temperature_gives_the_zero_temperature_result():
    h = finite_chain()
    e = np.linalg.eigvalsh(h.get_hk_gen()(0))
    assert np.min(np.abs(e)) > 1e-2 # no state at the Fermi energy
    ref = lindhard(h, 1, 4, 0.)
    for temp in [0., 1e-7]:
        (_, out) = chi.chargechi(h, i=1, j=4, es=ES, delta=DELTA, temp=temp)
        assert np.max(np.abs(np.array(out) - ref)) < 1e-10


@pytest.mark.parametrize("temp", [0.1, 0.5])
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


@pytest.mark.parametrize("has_spin", [False, True])
def test_the_reciprocal_chi_does_not_depend_on_the_site_order(has_spin):
    """The same chain with its sites listed in another order gives the
    same |chi(q)|"""
    g = geometry.chain().get_supercell(12)
    g.dimensionality = 0
    order = np.random.RandomState(1).permutation(len(g.r))
    g2 = g.copy()
    g2.r = np.array(g.r)[order]
    g2.r2xyz()
    i = 6
    i2 = int(np.nonzero(order == i)[0][0]) # the same site in g2
    hs = [gi.get_hamiltonian(has_spin=has_spin) for gi in [g, g2]]
    kw = dict(es=ES, delta=DELTA, write=False, temp=0.2)
    (_, _, a) = chi.chargechi_reciprocal(hs[0], i=2*i if has_spin else i, **kw)
    (_, _, b) = chi.chargechi_reciprocal(hs[1], i=2*i2 if has_spin else i2,
                                         **kw)
    assert np.max(np.abs(a)) > 1e-3
    assert np.max(np.abs(a - b)) < 1e-10
