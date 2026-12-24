import numpy as np

from pyqula import geometry, kdos

B = 0.4 # exchange field, along the direction (0.6,0,0.8)
KW = dict(energies=np.linspace(-1., 1., 5), delta=0.05, nk=5, write=False)


def _haldane(mass, spin=None):
    """A Chern insulator with a tilted exchange field, or with spin=+-1 one
    of its two spin species along the field, without spin"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=spin is None)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(mass)
    if spin is None: h.add_exchange([0.6*B, 0., 0.8*B])
    else: h.add_onsite(spin*B)
    return h


def test_the_surface_spin_density_by_operator_name():
    """The spin along the field is conserved, so the spectral function
    weighted with sx is 0.6 times the difference of the two species"""
    up, dn = [_haldane(0.3, s).get_surface_kdos(**KW) for s in (1, -1)]
    out = _haldane(0.3).get_surface_kdos(operator="sx", **KW)
    for i in (2, 3): # surface and bulk
        assert np.max(np.abs(out[i])) > 0.1
        assert np.allclose(out[i], 0.6*(up[i] - dn[i]), atol=1e-6)


def test_the_spin_density_of_an_interface():
    """The same between two crystals of different mass, for the name and for
    the Operator"""
    up, dn = [kdos.interface(_haldane(0.3, s), _haldane(-0.2, s), **KW)
              for s in (1, -1)]
    h1, h2 = _haldane(0.3), _haldane(-0.2)
    for op in ("sx", h1.get_operator("sx")):
        out = kdos.interface(h1, h2, operator=op, **KW)
        assert np.max(np.abs(out[:, 2:])) > 0.1
        assert np.allclose(out[:, 2:], 0.6*(up - dn)[:, 2:], atol=1e-5)
