import numpy as np

from pyqula import specialhamiltonian


def test_labeled_path_goes_to_the_label_and_not_to_its_opposite():
    """The p-wave magnet has E_s(k) = -2 cos kx - 2 cos ky + s J sin kx,
    which is odd in k for each spin s. From Gamma, X = (1/2,0) and -X are
    at the same distance, so a path from Gamma to X has to follow this
    formula with kx growing from 0 to pi, and with the two spins exchanged
    it would be the path to -X."""
    J = 0.5
    h = specialhamiltonian.pwave_magnet(J=J)
    (k, e, s) = h.get_bands(kpath=["G", "X"], operator="sz", nk=20,
                            write=False)
    kx = np.pi*k/np.max(k)  # evenly spaced from Gamma to X
    assert np.allclose(np.abs(s), 1., rtol=0, atol=1e-8)
    assert np.allclose(e, -2*np.cos(kx) - 2. + s*J*np.sin(kx),
                       rtol=0, atol=1e-8)
