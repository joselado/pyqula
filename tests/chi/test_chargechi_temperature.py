"""chi.chargechi and chi.chargechi_row took temp= and ignored it, with step
occupations whatever the temperature. They now use Fermi-Dirac
occupations at temp, and chargechi_reciprocal orders the sites along x
before its Fourier transform. The static response is the derivative of the
density."""
import numpy as np
import pytest
from scipy.special import expit

from pyqula import geometry
from pyqula import chi

ES = np.linspace(-2., 2., 6) # finite frequencies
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


@pytest.mark.parametrize("delta", [1e-7, 0.])
def test_the_static_response_is_the_derivative_of_the_density(delta):
    """On a ring of four sites the level at the middle of the band is
    twofold. The static response at a fixed chemical potential is
    d n_i/d mu_j, which includes the term f'(e) of a state with itself and
    with the one degenerate with it"""
    g = geometry.chain().get_supercell(4)
    h = g.get_hamiltonian(has_spin=False)
    ring = np.array(h.get_hk_gen()([0., 0., 0.])) # levels -2,0,0,2
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.intra = ring + 0.05*np.eye(4)
    T, d = 0.1, 1e-5

    def density(j, mu):
        m = np.array(h.intra, dtype=complex)
        m[j, j] += mu
        e, w = np.linalg.eigh(m)
        return np.abs(w)**2@expit(-e/T)

    exact = np.array([(density(j, d) - density(j, -d))/(2.*d)
                      for j in range(4)]) # [j,i]
    row = chi.chargechi_row(h, i=0, es=np.array([0.]), delta=delta, temp=T)
    assert np.max(np.abs(row[:, 0] - exact[:, 0])) < 1e-6
    for j in range(4):
        out = chi.chargechi(h, i=0, j=j, es=np.array([0.]), delta=delta,
                            temp=T)[1]
        assert abs(out[0] - exact[j, 0]) < 1e-6


def test_the_dynamical_map_has_no_peak_at_zero_energy():
    """A chain of nine sites has a level at zero energy, whose term f'(e) of
    the static response is of size 1/T. The map |chi(q,E)| is the dynamical
    response, a smooth function of the energy at this broadening"""
    g = geometry.chain(9)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    es = np.array([-1e-4, 0., 1e-4])
    out = chi.chargechi_reciprocal(h, es=es, delta=0.05, write=False)[2]
    assert np.max(np.abs(out[1] - out[0])) < 1e-2*np.max(out[0])
