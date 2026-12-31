"""A change of the phase of the electrons in a superconductor."""
import numpy as np

from pyqula import geometry, gauge


def test_the_pairing_turns_with_twice_the_phase_of_the_electron():
    """With c_i -> exp(2 pi i phi_i) c_i an onsite pairing gets the phase of
    a Cooper pair, exp(4 pi i phi_i), and no phase leaves it as it was. The
    spectrum does not change"""
    h = geometry.bichain().get_hamiltonian()
    h.add_onsite(0.3)
    h.add_swave(0.4)
    phis = np.array([0.1, 0.35])
    for p in (0.*phis, phis):
        hg = gauge.hamiltonian_gauge_transformation(h, p)
        assert np.max(np.abs(hg.extract("swave")
                             - 0.4*np.exp(4j*np.pi*p))) < 1e-10
        es = [np.linalg.eigvalsh(x.get_hk_gen()([0.2, 0., 0.]))
              for x in (h, hg)]
        assert np.max(np.abs(es[0] - es[1])) < 1e-10
