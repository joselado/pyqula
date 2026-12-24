"""The dI/dV at many energies at once, which the thermal average uses, and
the thermal dI/dV of a 2D junction."""
import numpy as np

from pyqula import geometry
from pyqula import heterostructures
from pyqula.transporttk.didv import didv_batch
from pyqula.transporttk.fermidirac import fermidirac


def test_many_energies_at_once():
    """A normal lead with Rashba coupling and a tilted exchange, two central
    cells and a superconductor, below, at and above the gap edge, where the
    lead does not resolve one of the energies"""
    h = geometry.bichain().get_hamiltonian()
    h.add_onsite(0.3)
    h.add_exchange([0.1, 0.2, 0.15])
    h.add_rashba(0.2)
    hs = geometry.bichain().get_hamiltonian()
    hs.add_onsite(0.3)
    hs.add_swave(0.1)
    ht = heterostructures.build(h, hs, central=[h, h])
    ht.set_coupling(0.5)
    ht.delta = 1e-6
    es = np.array([-0.05, 0.02, 0.1, 0.1+1e-9, 0.17, 0.8])
    for component in (None, "Andreev"):
        ref = [ht.didv(energy=e, component=component) for e in es]
        assert np.allclose(didv_batch(ht, es, component=component), ref,
                           rtol=1e-8)


def test_thermal_conductance_of_a_metal():
    """The conductance of a pristine square lattice is the number of its
    open channels, so its thermal average is that of the two Fermi
    functions at the edges of the band of each transverse momentum"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    ht = heterostructures.build(h, h.copy())
    E, temp, nk = 0.3, 0.05, 11
    e0 = 2*np.cos(2*np.pi*np.linspace(0., 1., nk, endpoint=False)) - E
    exact = np.mean(fermidirac(e0-2, temp=temp) - fermidirac(e0+2, temp=temp))
    assert np.isclose(ht.didv(energy=E, delta=1e-6, temp=temp, nk=nk),
                      exact, rtol=1e-3)
