import numpy as np


from pyqula import geometry, chi
from pyqula.chitk import chiAB

ES = np.linspace(-1., 1., 12)


def _chain():
    g = geometry.chain().supercell(2)
    h = g.get_hamiltonian(has_spin=True)
    h.add_exchange([0., 0., 0.2])
    return h


def _chiAB(h, ij_mode, T, **kwargs):
    return np.array(chiAB.chiAB_q(h, energies=ES, nk=8, delta=0.1, T=T,
                                  ij_mode=ij_mode, **kwargs)[1])


def test_accelerated_path_uses_the_temperature_it_was_given():
    """chiAB_full_matrix_jit built its occupations as (1-tanh(beta*E))/2,
    which is Fermi-Dirac at T/2, while chiAB_jit/chiAB_matrix use
    1/(1+exp(beta*E)) at T -- so ij_mode="accelerated" silently answered
    at half the requested temperature. The two loop modes must agree, and
    must NOT agree when one of them is run at half the temperature."""
    h = _chain()
    for T in [0.1, 0.05]:
        same = _chiAB(h, "explicit", T)
        accel = _chiAB(h, "accelerated", T)
        halved = _chiAB(h, "explicit", T / 2.)
        assert np.max(np.abs(same - accel)) < 1e-10, T
        # the T/2 gap shrinks fast as T falls below delta (both occupation
        # functions become step functions), so this margin is deliberately
        # loose: 1e-3 at T=0.1, 3e-6 at T=0.05
        assert np.max(np.abs(halved - accel)) > 1e-7, T


def _gauge_transform(h, phi):
    h2 = h.copy()
    m = h.intra
    m = np.array(m.todense() if hasattr(m, "todense") else m)
    u = np.diag(np.exp(1j * phi))
    h2.intra = u @ m @ np.conjugate(u).T
    return h2


def test_chargechi_is_gauge_invariant():
    """A site-local phase change of the Hamiltonian leaves the physical
    density-density response untouched. With the wrong conjugation it
    moved by 0.014 on values of order 0.2."""
    g = geometry.chain().supercell(5)
    g.dimensionality = 0
    h = g.get_hamiltonian(has_spin=False)
    h.add_peierls(0.3)
    h2 = _gauge_transform(h, np.array([0., 0.7, 1.3, -0.4, 2.1]))
    a = np.array(chi.chargechi(h, i=0, j=3, es=ES, delta=0.05)[1])
    b = np.array(chi.chargechi(h2, i=0, j=3, es=ES, delta=0.05)[1])
    assert np.max(np.abs(a)) > 1e-3  # not a vacuous comparison of zeros
    assert np.max(np.abs(a - b)) < 1e-10
