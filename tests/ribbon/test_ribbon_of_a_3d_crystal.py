import numpy as np

from pyqula import algebra, geometry, ribbon


def test_the_ribbon_of_the_cubic_lattice_is_the_three_leg_ladder():
    """Three cells along a2 and one along a3 of the cubic lattice are a
    ladder of three chains, with levels 2cos(2 pi k) + (-sqrt2, 0, sqrt2),
    from its geometry and from its Hamiltonian"""
    g = geometry.cubic_lattice()
    hs = (ribbon.bulk2ribbon(g, n=3, clean=False).get_hamiltonian(
              has_spin=False),
          ribbon.bulk2ribbon(g.get_hamiltonian(has_spin=False), n=3))
    e0 = 2*np.cos(2*np.pi*0.1) + np.sqrt(2)*np.array([-1., 0., 1.])
    for h in hs:
        e = algebra.eigvalsh(h.get_hk_gen()([0.1, 0., 0.]))
        assert np.max(np.abs(e - e0)) < 1e-10
