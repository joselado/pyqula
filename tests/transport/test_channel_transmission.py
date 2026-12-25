"""The Landauer transmission between chosen channels of the two leads, of a
junction with no central region, and of a 2D junction, against
transmissions written by hand from the surface Green's function of a
chain."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import heterostructures

E = 0.3


def _surface(e):
    """Surface Green's function of a chain with hopping 1, at the energy e
    from the centre of its band"""
    return (e - 1j*np.sqrt(4.-e**2+0j))/2.


def _spin_junction(cells):
    """Two leads magnetized along z with different fields, and a central
    region with Rashba coupling and a tilted exchange, which mixes the
    two spins. It also returns the 2x2 transmissions, [right,left], from
    the inverse of E - H of the central region"""
    h = geometry.chain().get_hamiltonian()
    hl = h.copy(); hl.add_exchange([0., 0., 0.4])
    hr = h.copy(); hr.add_exchange([0., 0., -0.2]); hr.add_onsite(0.1)
    hc = h.copy(); hc.add_rashba(0.3); hc.add_exchange([0.2, 0.3, -0.1])
    hc = hc.get_dense()
    ht = heterostructures.build(hl, hr, central=[hc]*cells)
    ht.delta = 1e-9
    n = 2*cells
    m = E*np.identity(n, dtype=complex)
    for i in range(cells):
        m[2*i:2*i+2, 2*i:2*i+2] -= hc.intra
        if i<cells-1:
            m[2*i:2*i+2, 2*i+2:2*i+4] -= hc.inter
            m[2*i+2:2*i+4, 2*i:2*i+2] -= np.conjugate(hc.inter).T
    gl = np.array([_surface(E-0.4), _surface(E+0.4)]) # up and down
    gr = np.array([_surface(E-0.1+0.2), _surface(E-0.1-0.2)])
    m[:2, :2] -= np.diag(gl)
    m[-2:, -2:] -= np.diag(gr)
    g = np.linalg.inv(m)[-2:, :2] # from the first cell to the last one
    T = (-2.*gr.imag)[:, None]*np.abs(g)**2*(-2.*gl.imag)[None, :]
    return ht, T


@pytest.mark.parametrize("cells", [1, 3])
def test_spin_resolved_transmission(cells):
    ht, T = _spin_junction(cells)
    names = ["up", "dn"]
    out = np.array([[ht.landauer(energy=E, left_channel=l, right_channel=r)
                     for l in names] for r in names])
    assert np.min(np.abs(T-T.T)[0, 1])>1e-3 # the direction can be told
    assert np.allclose(out, T, atol=1e-6)
    assert np.isclose(np.sum(out), ht.landauer(energy=E), atol=1e-6)
    assert np.isclose(ht.didv(energy=E, opl="dn", opr="up"), T[0, 1],
                      atol=1e-6)


def test_channels_that_the_lead_mixes_are_refused():
    """With Rashba coupling in the lead, up and down are no channels of it"""
    h = geometry.chain().get_hamiltonian()
    h.add_rashba(0.3)
    ht = heterostructures.build(h, h)
    with pytest.raises(ValueError):
        ht.landauer(energy=E, left_channel="up")


def test_2d_junction_without_a_central_region():
    """At fixed k the square lattice is a chain with an onsite energy
    2 cos(k), and the contact is one hopping c between the two chains"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    hr = h.copy(); hr.add_onsite(0.4)
    ht = heterostructures.build(h, hr)
    c = 0.7
    ht.set_coupling(c)
    ht.delta = 1e-9
    def exact(nk):
        e = E - 2*np.cos(2*np.pi*np.linspace(0., 1., nk, endpoint=False))
        gl, gr = _surface(e), _surface(e-0.4)
        T = 4*c**2*gl.imag*gr.imag/np.abs(1.-c**2*gl*gr)**2
        return np.mean(np.where((np.abs(e)<2) & (np.abs(e-0.4)<2), T, 0.))
    assert np.isclose(ht.landauer(energy=E, nk=31), exact(31), atol=1e-5)
    assert np.isclose(ht.landauer(energy=E), exact(20000), rtol=2e-2)


def test_projectors_and_unknown_keywords_of_a_nambu_junction():
    """They were dropped, and the total conductance came back"""
    h = geometry.chain().get_hamiltonian()
    hs = h.copy(); hs.add_swave(0.1)
    ht = heterostructures.build(h, hs)
    with pytest.raises(NotImplementedError):
        ht.didv(energy=0.05, opl="up")
    with pytest.raises(TypeError):
        ht.didv(energy=0.05, tempp=0.1)


@pytest.mark.parametrize("v", [-0.5j, 0.5j])
def test_a_site_with_gain_or_loss(v):
    """One site with onsite energy v=-iV in a chain transmits
    T = |1/(1+iv/u)|^2, with u the velocity of the chain. The incoming
    current is not conserved, so the dI/dV of the unitary scattering matrix
    is refused, at one energy, on many and under a tip"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    hc = geometry.chain().get_hamiltonian(has_spin=False, non_hermitian=True)
    hc.intra = hc.intra + v*np.identity(1)
    ht = heterostructures.build(h, h, central=[hc])
    ht.delta = 1e-6
    ref = np.abs(1./(1.+1j*v/np.sqrt(4.-E**2)))**2
    every = np.identity(1) # the only channel of the lead
    assert abs(ht.landauer(energy=E, left_channel=every)-ref) < 1e-5
    assert abs(ht.landauer(energy=E)-ref) < 1e-5
    for f in (lambda: ht.didv(energy=E), lambda: ht.didv(energies=[E, 0.4]),
              lambda: hc.didv(energy=E, T=0.3)):
        with pytest.raises(NotImplementedError):
            f()
    hs = geometry.chain().get_hamiltonian(non_hermitian=True)
    hs.add_swave(0.2)
    hl = hs.copy()
    hl.add_onsite(v)  # a superconducting lead, on the Keldysh route
    with pytest.raises(NotImplementedError):
        heterostructures.build(hs, hl).didv(energy=0.5, delta=1e-2)
