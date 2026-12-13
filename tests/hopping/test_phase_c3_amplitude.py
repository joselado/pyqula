"""The hopping amplitude t of phase_C3 scales the whole band structure.

phase_C3 multiplied by t only the three bond directions of its reference
set and returned the unit phase on the three opposite ones, so with t != 1
a bond and its reverse had different magnitudes. The Hermitian builder
keeps one direction of each bond, and valence_TMDC(t=2) had a bandwidth
of 16 instead of 2*9.
"""
import numpy as np

from pyqula import specialhamiltonian


def test_bands_scale_linearly_with_the_hopping():
    """H(t) = t*H(1) for the C3 phase hopping, at a generic phase and at
    generic k-points, so the eigenvalues are t times those at t=1"""
    t = 2.
    h1 = specialhamiltonian.valence_TMDC(soc=0.3,t=1.)
    ht = specialhamiltonian.valence_TMDC(soc=0.3,t=t)
    hk1,hkt = h1.get_hk_gen(),ht.get_hk_gen()
    for k in ([0.,0.,0.],[0.13,0.41,0.],[1./3.,1./3.,0.],[0.37,-0.22,0.]):
        e1 = np.linalg.eigvalsh(np.array(hk1(k)))
        et = np.linalg.eigvalsh(np.array(hkt(k)))
        assert np.max(np.abs(et-t*e1))<1e-12
