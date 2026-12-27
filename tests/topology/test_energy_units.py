"""The Berry curvature density and its derivative with the energy, at the
default energies and broadening, follow the unit of energy"""
import numpy as np

from pyqula import geometry, topology


def test_berry_density_follows_the_unit_of_energy():
    """The Chern number below an energy has no unit, and its derivative with
    the energy goes as the inverse of the energy"""
    out = []
    for s in [1., 1e3]:
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
        h.add_haldane(0.1)
        h = h*s
        es, cs, chern = topology.chern_density(h, nk=6)
        d = topology.dOmega_dE_kmap(h, nk=6, e=0.8*s, write=False)[2]
        out.append([es/s, cs*s, chern, np.ravel(d)*s])
    for a, b in zip(*out):
        assert np.max(np.abs(a)) > 0.
        assert np.allclose(a, b, rtol=0., atol=1e-4*np.max(np.abs(a)))
