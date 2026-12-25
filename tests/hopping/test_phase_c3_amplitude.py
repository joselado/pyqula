"""The hopping amplitude t of phase_C3 scales the whole band structure.

phase_C3 multiplied by t only the three bond directions of its reference
set and returned the unit phase on the three opposite ones, so with t != 1
a bond and its reverse had different magnitudes. The Hermitian builder
keeps one direction of each bond, and valence_TMDC(t=2) had a bandwidth
of 16 instead of 2*9.
"""
import numpy as np

from pyqula import geometry,specialhamiltonian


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


def test_the_ising_coupling_does_not_depend_on_the_cell():
    """The same triangular lattice written with a1,a2 at 120 or at 60
    degrees has the same energy of the spin up at the same point K of space.
    With the opposite sign of the coupling it would be the one of K'"""
    K = np.array([4.*np.pi/3.,0.,0.])
    g = geometry.triangular_lattice()
    for model in (specialhamiltonian.SOC_TMDC,
            lambda g: specialhamiltonian.valence_TMDC(g=g,soc=0.2)):
        ups = []
        for gi in (g,g.get_supercell([[1,0],[1,1]])):
            h = model(g=gi)
            a1,a2 = h.geometry.a1,h.geometry.a2
            hk = np.array(h.get_hk_gen()([K@a1/(2*np.pi),K@a2/(2*np.pi),0.]))
            ups.append(hk[0,0].real)
            assert abs(hk[0,0]-hk[1,1])>1. # the two spins are split
        assert abs(ups[0]-ups[1])<1e-8
