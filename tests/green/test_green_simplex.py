# The bulk Green's function of the unit cell from the triangle integration
# (dostk/simplexdos.green_triangle), checked against the decimation plus
# adaptive k-integral of bloch_selfenergy(mode="adaptive"), an independent
# code path, and against the triangle DOS, which ties the two together.
import numpy as np

from pyqula import geometry
from pyqula.dostk import simplexdos
from pyqula.greentk.selfenergy import bloch_selfenergy


def _gapped_haldane():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.2)
    h.add_haldane(0.05)
    return h


def test_triangle_green_agrees_with_adaptive():
    """The full matrix, off-diagonal elements included, in the gap, in the
    band and near the van Hove energy of the M point"""
    h = _gapped_haldane()
    es = [0.1,0.5,1.0,2.0]
    gt = simplexdos.green_triangle(h,es,nk=201,delta=1e-2)
    for e,g in zip(es,gt):
        ga = bloch_selfenergy(h,energy=e,delta=1e-2,mode="adaptive",
                error=1e-6)[0]
        assert np.max(np.abs(g-ga)) < 2e-3*np.max(np.abs(ga))


def _diamond():
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3)
    return h


def test_triangle_selfenergy_in_3d_converges_to_a_direct_k_sum():
    """bloch_selfenergy(mode="triangle") of a two-site 3d crystal, the full
    matrix, against a plain sum of (z - H_k)^-1 over a uniform mesh at a
    broadening that the uniform mesh resolves (converged there to 1e-4).
    The tetrahedron result converges at roughly second order in 1/nk, so
    the error has to drop by more than 2.5 from nk=16 to nk=32"""
    h = _diamond()
    delta = 0.3
    hk = h.get_hk_gen()
    kk = np.linspace(0.,1.,30,endpoint=False)
    ks = np.array([[a,b,c] for a in kk for b in kk for c in kk])
    hc = np.array(h.intra.todense()) if hasattr(h.intra,"todense") \
            else np.array(h.intra)
    for e in [-2.,0.2,1.5]: # in the band, in the gap, in the band
        z = (e+1j*delta)*np.identity(2)
        gref = np.mean([np.linalg.inv(z-hk(k)) for k in ks],axis=0)
        sc = np.max(np.abs(gref))
        err = []
        for nk in (16,32):
            g,s = bloch_selfenergy(h,energy=e,delta=delta,mode="triangle",
                    nk=nk)
            err.append(np.max(np.abs(g-gref))/sc)
            # the selfenergy closes the Dyson equation of the unit cell
            assert np.allclose(np.linalg.inv(z-hc-s),g)
        assert err[1] < 2e-2
        assert err[0]/err[1] > 2.5


def test_the_3d_green_function_of_a_supercell_is_that_of_the_crystal():
    """The cubic lattice in a cell of 2x2x2 sites at E=0, where the folded
    bands cross on a surface. Between two sites at a distance (l,m,n) the
    exact element is -i int dt exp(-delta t) prod (-i)^l J_l(2t). With the
    bands ordered by energy the onsite element was 0.31 for 0.44"""
    from scipy.special import jv
    delta = 0.1
    h = geometry.cubic_lattice().get_supercell((2,2,2)).get_hamiltonian(
            has_spin=False)
    g = bloch_selfenergy(h,energy=0.,delta=delta,mode="triangle",nk=16)[0]
    r = np.array(h.geometry.r)
    t = np.linspace(0.,200.,100001)
    for j in range(len(r)):
        ls = np.rint(np.abs(r[j]-r[0])).astype(int)
        f = np.exp(-delta*t)*np.prod([(-1j)**l*jv(l,2.*t) for l in ls],axis=0)
        assert abs(g[0,j]+1j*np.trapezoid(f,t)) < 5e-3
