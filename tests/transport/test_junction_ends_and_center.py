"""The ends of the leads and the central region of a junction, against a
finite chain and the exact selfenergy of a semi-infinite chain."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.multicell import Hopping


def _surface_green(z):
    """Surface Green's function of the chain with hopping 1"""
    s = np.sqrt(complex(z*z-4.))
    g = (z-s)/2.
    return g if g.imag < 0. else (z+s)/2.


@pytest.mark.parametrize("reach", [1, 2])
def test_the_surface_of_each_lead_is_the_end_at_the_junction(reach):
    """The dimerized chain with a staggered onsite energy has an end state
    at negative energy on one end and at positive energy on the other. The
    left lead ends at the junction with its last cell and the right one
    starts there with its first cell, as a long finite chain does. With
    hoppings to the second cell the junction is written in layers of two
    cells, and the surface is still one cell"""
    (v, w, m, n) = (.4, 1., .2, 300)
    h = geometry.bichain().get_hamiltonian(has_spin=False).get_multicell()
    h.intra = np.array([[m, v], [v, -m]], dtype=complex)
    ts = [np.array([[0., 0.], [w, 0.]], dtype=complex),
          np.array([[.1, .3j], [.2, -.2]])][:reach]
    h.hopping = [Hopping(d=(i+1, 0, 0), m=t) for (i, t) in enumerate(ts)]
    h.hopping += [Hopping(d=(-i-1, 0, 0), m=t.conj().T)
                  for (i, t) in enumerate(ts)]
    big = sum(np.kron(np.eye(n, k=i+1), t) for (i, t) in enumerate(ts))
    big = big + big.conj().T + np.kron(np.eye(n), h.intra)
    (es, delta) = (np.array([-.2, .2]), {1: 1e-2, 2: 5e-2}[reach])
    gs = [np.linalg.inv((e+1j*delta)*np.eye(2*n)-big) for e in es]
    first = [-np.trace(g[:2, :2]).imag for g in gs]
    last = [-np.trace(g[-2:, -2:]).imag for g in gs]
    ht = heterostructures.build(h, h)
    for (lead, ref) in (("l", last), ("r", first)):
        d = ht.surface_dos(lead=lead, energies=es, delta=delta)[1]
        assert np.allclose(d, ref, rtol=1e-5)


def test_the_extra_broadening_of_the_center():
    """With 0.1i on the central cells only, the transmission is
    Tr[Gamma_R G Gamma_L G^dagger] by the two routes of landauer, and the
    DOS of the center is -Im Tr G/pi, with G from the exact selfenergy"""
    c = geometry.chain().get_hamiltonian(has_spin=False)
    hc = c.copy()
    hc.add_onsite(1.)
    s = _surface_green(.5+1e-6j)
    for n in (1, 2):
        ht = heterostructures.build(c, c, central=[hc]*n)
        (ht.delta, ht.extra_delta_central) = (1e-6, .1)
        m = (.5+1e-6j+.1j-1.)*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        m[0, 0] -= s
        m[-1, -1] -= s
        g = np.linalg.inv(m)
        t = (2.*s.imag)**2*np.abs(g[-1, 0])**2
        assert abs(ht.landauer(energy=.5) - t) < 1e-5
        assert abs(ht.landauer(energy=.5, left_channel=np.eye(1)) - t) < 1e-5
        dos = ht.get_dos(energy=.5, ic=range(n))
        assert abs(dos + np.trace(g).imag/np.pi) < 1e-5


def test_the_levels_of_the_center_are_sharp_at_weak_coupling():
    """The eigenvalues of the central Hamiltonian with the selfenergies of
    the leads, -i c at zero energy, follow each change of the coupling c"""
    c = geometry.chain().get_hamiltonian(has_spin=False)
    hc = c.copy()
    hc.add_onsite(.5)
    ht = heterostructures.build(c, c, central=[hc]*4)
    for coupling in (1., .01):
        ht.set_coupling(coupling)
        m = .5*np.eye(4) + np.eye(4, k=1) + np.eye(4, k=-1) + 0j
        m[0, 0] -= 1j*coupling
        m[-1, -1] -= 1j*coupling
        ref = np.linalg.eigvals(m)
        ref = ref[np.argsort(np.abs(ref))][:2]
        out = ht.eigenvalues(numeig=2, effective=True)
        out = out[np.argsort(np.abs(out))]
        assert np.max(np.abs(out-ref)) < 1e-4


def test_the_levels_of_a_small_center_and_its_full_form():
    """The levels of a closed chain of four sites, 1/2 + 2 cos(pi n/5), and
    the conductance of the junction with its center as one sparse matrix"""
    c = geometry.chain().get_hamiltonian(has_spin=False)
    hc = c.copy()
    hc.add_onsite(.5)
    ht = heterostructures.build(c, c, central=[hc]*4)
    ref = .5 + 2.*np.cos(np.pi*np.arange(1, 5)/5.)
    assert np.allclose(np.sort(ht.eigenvalues()), np.sort(ref))
    full = ht.block2full(sparse=True)
    for energy in (.1, .7):
        G = ht.didv(energy=energy)
        assert abs(full.didv(energy=energy) - G) < 1e-8
        assert abs(full.landauer(energy=energy, delta=1e-8) - G) < 1e-6


def test_the_dos_of_the_center_is_the_sum_of_its_cells():
    c = geometry.chain().get_hamiltonian(has_spin=False)
    hc = c.copy()
    hc.add_onsite(.5)
    ht = heterostructures.build(c, c, central=[hc]*4)
    total = np.sum([ht.get_dos(energy=.3, ic=i) for i in range(4)])
    assert abs(ht.get_dos(energy=.3, ic=None) - total) < 1e-8
