"""The momentum of a collective mode where E(q) and E(-q) differ: the mode
of momentum q is a superposition of electron-hole pairs with the hole at k
and the electron at k+q, in every route that scans a q-path."""
import numpy as np
import pytest
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
from pyqula.multihopping import MultiHopping

NK = 12
FIELD = 0.7


@pytest.fixture(scope="module")
def twisted_ferromagnet():
    """Saturated Hubbard chain with hopping exp(+-i pi/6) for the two spins.

    A twist of the spin of 2pi/6 per site maps it to the chain with a real
    hopping, whose uniform magnon has the Larmor energy 2*FIELD for any U.
    The energy E_up(k+q)-E_dn(k) of a spin flip is the same at every k at
    the momentum q=-1/6 only, so the Larmor mode is there"""
    h = geometry.chain().get_hamiltonian()
    t = np.diag(np.exp(1j*np.pi/6*np.array([1., -1.])))
    h.set_multihopping(MultiHopping({(1, 0, 0): t, (-1, 0, 0): t.conj().T}))
    h.add_zeeman([0., 0., FIELD])
    return h.get_mean_field_hamiltonian(U=9., filling=0.5, mf="ferro",
                                        nk=NK, tol=1e-10)


def test_twisted_ferromagnet_larmor_mode(twisted_ferromagnet):
    h = twisted_ferromagnet
    hk = h.get_hk_gen()
    q = np.array([-1/6, 0., 0.])
    flip = [(hk(k+q)[0, 0] - hk(k)[1, 1]).real for k in h.geometry.get_kmesh(nk=NK)]
    assert np.ptp(flip) < 1e-8 # the pairs with the electron at k+q
    es = np.linspace(0.01, 3., 300)
    for s in [1, -1]:
        exact = h.get_magnon_energies(q=s*q, nk=NK, n=1).real[0]
        if s==1: assert abs(exact - 2*FIELD) < 1e-6
        else: assert abs(exact - 2*FIELD) > 0.5
        for method in ["rpa", "pair"]:
            ws = h.get_magnon_bands(method=method, qpath=[s*q], energies=es,
                                    delta=1e-3, nk=NK)[1]
            assert np.min(np.abs(ws - exact)) < 2e-3
            assert np.min(ws) > exact - 2e-3
        _, ws, chi = h.get_qdos_iets(qpath=[s*q], energies=es, delta=1e-2,
                                     nk=NK)
        assert abs(ws[np.argmax(np.abs(chi[0]))] - exact) < 1e-2


def test_plasmon_against_the_exchange_kernel():
    """The plasmon poles of a chain without inversion and time reversal are
    the electron-hole modes of the exchange kernel, which is the RPA"""
    (nk, V1) = (8, 1.2)
    h = geometry.bichain().get_hamiltonian(has_spin=False)
    m = np.array([[0.9, 1.0], [1.0, -0.9]], dtype=complex)
    t = np.array([[0.3j, 0.], [0.6, 0.1j]])
    h.set_multihopping(MultiHopping({(0, 0, 0): m, (1, 0, 0): t,
                                     (-1, 0, 0): t.conj().T}))
    es = np.linspace(0.01, 9., 6000)
    top = []
    for q in [1/8, -1/8]:
        exact = np.max(np.real(h.get_exciton_energies(
            V=density_interaction(h, V1=V1), nk=nk, kernel="exchange",
            Q=[q, 0., 0.])))
        _, ws, gammas = h.get_plasmon_bands(V1=V1, qpath=[[q, 0., 0.]],
                energies=es, delta=2e-4, nk=nk, T=1e-4)
        assert abs(np.max(ws[np.abs(gammas) < 0.1]) - exact) < 1e-2
        top.append(exact)
    assert abs(top[0] - top[1]) > 0.1 # the two momenta are different
