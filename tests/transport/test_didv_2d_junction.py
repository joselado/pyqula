"""The dI/dV of a 2D junction is the average over the transverse momentum
k of the dI/dV of the 1D junctions ht.generate(k). The k-integration modes
of ht.didv must agree with that average taken by hand. The last test is the
junction of a 1D lead and a 2D one."""
import numpy as np

from pyqula import geometry
from pyqula import heterostructures


E = 0.5


def _junction():
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    hr = h.copy()
    hr.add_onsite(0.4) # two different leads
    ht = heterostructures.build(h, hr)
    ht.set_coupling(0.7)
    return ht


def _mean_by_hand(ht, nk):
    ks = np.linspace(0., 1., nk, endpoint=False) # periodic mesh
    return np.mean([ht.generate(k).didv(energy=E) for k in ks])


def test_quad_agrees_with_a_dense_k_average():
    ht = _junction()
    a = ht.didv(energy=E, imode="quad")
    b = _mean_by_hand(ht, 200)
    assert np.isclose(a, b, rtol=3e-2)


def test_nk_selects_the_mesh():
    """nk used to have no effect, since the default average is adaptive"""
    ht = _junction()
    assert np.isclose(ht.didv(energy=E, nk=5), _mean_by_hand(ht, 5), rtol=1e-10)


def test_the_channels_of_a_dirac_point():
    """Close to the Dirac point the open channels of graphene fill two
    narrow windows of k. At fixed k the ribbon is a dimerized chain with
    hoppings 1 and |1+exp(2 pi i k)|, and the conductance is the fraction
    of k where it has a band at the energy. The adaptive average saw only
    closed channels at its first nodes, and returned 1e-23."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    ht = heterostructures.build(h, h)
    ht.delta = 1e-6
    e = 0.02
    t = np.abs(1. + np.exp(2j*np.pi*np.linspace(0., 1., 100001)))
    exact = np.mean(np.abs(t-1.) < e) # 0.0147
    assert np.isclose(ht.didv(energy=e), exact, rtol=2e-2)


def test_a_1d_lead_on_a_2d_lead_agrees_with_landauer():
    """For normal leads the scattering matrix and the Landauer formula
    give the same transmission, and twice the spinless one when the
    junction is written in the Nambu basis. The scattering matrix had one
    more site at the contact, at the onsite energy of the 2D slice at k=0,
    and gave 0.48 instead of 0.83. The broadening of didv is large enough
    to see a current lost in it, which took 5e-3 from the Nambu one."""
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    h2 = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h1.add_onsite(0.4)
    h2.add_onsite(-0.5)
    G = heterostructures.build(h1, h2).landauer(energy=0.7, delta=1e-5)
    assert 0.5 < G < 1.
    assert np.isclose(heterostructures.build(h1, h2).didv(energy=0.7,
                          delta=1e-3), G, atol=1e-3)
    for h in (h1, h2):
        h.turn_spinful()
        h.turn_nambu()
    assert np.isclose(heterostructures.build(h1, h2).didv(energy=0.7,
                          delta=1e-3), 2*G, atol=1e-3)


def test_the_coupling_of_a_1d_lead_on_a_2d_one():
    """set_coupling(c) makes the hopping between the two leads c. The
    Landauer transmission ignored it, and the scattering matrix had two
    weak links with one site in between, 0.83 and 0.81 instead of 0.14"""
    (e, c, delta) = (0.7, 0.3, 1e-4)
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    h2 = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h1.add_onsite(0.4)
    h2.add_onsite(-0.5)
    # Green's function of a site, the k-sum over the chains along one axis
    x = 2*np.pi*(np.arange(200000)+0.5)/200000
    w = e + 0.5 + 1j*delta - 2*np.cos(x)
    g2 = np.mean(1./(np.sqrt(w-2.)*np.sqrt(w+2.)))
    w = e - 0.4
    s1 = (w - 1j*np.sqrt(4.-w**2))/2.
    exact = 4*c**2*s1.imag*g2.imag/abs(w - s1 - c**2*g2)**2
    ht = heterostructures.build(h1, h2)
    ht.set_coupling(c)
    assert np.isclose(ht.landauer(energy=e, delta=delta), exact, rtol=2e-3)
    assert np.isclose(ht.didv(energy=e, delta=delta), exact, rtol=2e-3)
