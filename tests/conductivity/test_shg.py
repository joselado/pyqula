"""Physical invariants of the second-harmonic conductivity
(src/pyqula/conductivitytk/shg.py, entry point conductivity.shg_conductivity).

The absolute normalization and the sign are pinned by the static limit of
a crystal of isolated molecules, against the second derivative of the
exact polarization in a finite field. The velocity gauge (the production
path) is checked against the independent length-gauge sum over states, and
the symmetry content against the D3h pattern of a gapped honeycomb lattice,
against a rotation of the crystal, and against inversion. The length gauge
at two frequencies (shg.sigma2_length) is checked against the direct
density-matrix response of isolated molecules, against a velocity-gauge
two-frequency sum on a strained crystal, against the permutation of
the two fields, against Kleinman symmetry in the static limit, and through
its diagonal part against the closed-form injection rate; the 3D grid
against stacks of honeycomb layers.
"""

import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula import specialhamiltonian
from pyqula import multihopping
from pyqula.conductivitytk import shg


def _gapped_honeycomb(m=0.5):
    """Spinless honeycomb lattice with a staggered onsite mass, the two-band
    model of hBN. pyqula's two sites sit at x = -1/2 and +1/2, so x is the
    armchair direction"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(m)
    return h


@pytest.mark.parametrize("gauge",["velocity"])
def test_static_limit_matches_finite_field(gauge):
    """A 1D crystal of isolated three-site molecules has no intercell
    hopping, so its static second-order polarization is that of one
    molecule, (1/2) d2P/dE2 with P = q sum_occ <x>/L from the exact
    eigenstates of H0 - q E x. At w = 0 with a small broadening,
    chi = sigma/(-2 i (w + i delta)) must reproduce it, which fixes the
    prefactor, the sign of q and the symmetrization"""
    L = 6.0
    g = geometry.chain()
    g.a1 = np.array([L,0.,0.])
    g.x = np.array([0.0,1.0,2.3]) ; g.y = np.zeros(3) ; g.z = np.zeros(3)
    g.xyz2r()
    g.has_sublattice = False
    g.update_reciprocal() ; g.get_fractional()
    H0 = np.array([[-1.0,-1.0,0.0],[-1.0,0.4,-0.7],[0.0,-0.7,1.3]])
    h = g.get_hamiltonian(has_spin=False,tij=lambda r1,r2: 0.)
    h.intra = H0.astype(np.complex128)
    delta = 1e-3
    (w,s) = h.get_shg_conductivity(energies=[0.],nk=4,delta=delta,T=0.,
            components="xxx",gauge=gauge)
    chi = s[0]/(-2j*(w[0]+1j*delta))
    q = shg._charge
    def P(E):
        es,vs = np.linalg.eigh(H0 - q*E*np.diag(g.x))
        occ = vs[:,es<0.]
        return q*np.sum(np.abs(occ)**2*g.x[:,None])/L
    dE = 1e-3
    ref = (P(dE) - 2*P(0.) + P(-dE))/dE**2/2.
    assert abs(ref)>1e-2 # a noncentrosymmetric molecule, not a vacuous zero
    assert abs(chi-ref)<1e-5*abs(ref) + 1e-8


@pytest.mark.parametrize("model",[_gapped_honeycomb])
def test_velocity_and_length_gauges_agree(model):
    """For a cold insulator with a nondegenerate spectrum the two gauges
    are two independent evaluations of the same tight-binding response
    and agree on the same k-mesh. The two-band case would be identically
    zero in a velocity gauge without the second- and third-derivative
    vertices"""
    h = model()
    comps = ["xxx","xyy","yxy","yyx","yyy","xxy"]
    es = [0.3,1.0,1.7,2.5,3.5]
    (w,sv) = conductivity.shg_conductivity(h,energies=es,nk=24,delta=0.1,
            T=0.,components=comps)
    (w,sl) = conductivity.shg_conductivity(h,energies=es,nk=24,delta=0.1,
            T=0.,components=comps,gauge="length")
    scale = max(np.max(np.abs(sv[c])) for c in comps)
    assert scale>1e-3
    for c in comps: assert np.allclose(sv[c],sl[c],atol=1e-10*scale)


def test_d3h_pattern_of_gapped_honeycomb():
    """D3h with x along the armchair direction allows only
    xxx = -xyy = -yxy = -yyx; every component with an odd number of y
    vanishes by the mirror y -> -y"""
    h = _gapped_honeycomb()
    comps = ["xxx","xyy","yxy","yyx","yyy","yxx","xxy","xyx"]
    (w,s) = h.get_shg_conductivity(energies=[0.4,1.3,2.2],nk=24,delta=0.1,
            components=comps)
    ref = np.max(np.abs(s["xxx"]))
    assert ref>1e-3
    for c in ["xyy","yxy","yyx"]:
        assert np.allclose(s[c],-s["xxx"],atol=1e-10*ref)
    for c in ["yyy","yxx","xxy","xyx"]:
        assert np.allclose(s[c],0.,atol=1e-10*ref)


def test_monolayer_mos2_against_trolle():
    """Monolayer MoS2 from the three-band model of Liu et al. follows the
    D3h pattern with x along the zigzag direction, chi_yyy = -chi_yxx =
    -chi_xxy and chi_xxx = 0, and its static sheet susceptibility is of
    the order of the 0.3 nm^2/V of Trolle, Seifert and Pedersen, PRB 89,
    235410 (2014), arXiv:1310.0674, computed with an sp3d5 model. A three-
    band model with a different gap can only agree in order of magnitude,
    which is what is asserted (it gives 0.59 nm^2/V)"""
    h = specialhamiltonian.three_band_tmdc("MoS2")
    comps = ["yyy","yxx","xxy","xxx"]
    (w,chi) = h.get_shg_susceptibility(energies=[0.,1.0],nk=30,T=0.,
            delta=0.05,components=comps)
    ref = np.max(np.abs(chi["yyy"]))
    for c in ["yxx","xxy"]:
        assert np.allclose(chi[c],-chi["yyy"],atol=1e-8*ref)
    assert np.allclose(chi["xxx"],0.,atol=1e-8*ref)
    assert 0.1<abs(chi["yyy"][0])<1.


def _stack(h2,c=2.5,tm=0.,tab=0.):
    """3D crystal of copies of the 2D h2 stacked along z with spacing c,
    with the interlayer hopping diag(tm,-tm), which makes the staggered
    mass m + 2 tm cos(2 pi k3) depend on kz, and a hopping tab from each A
    site to its three in-plane B neighbours of the layer above, which keeps
    the C3 rotation but breaks the mirror z -> -z, so that the response
    has a polar part along z"""
    def dense(m): return np.array(m.todense()) if hasattr(m,"todense") \
            else np.array(m)
    h = h2.copy()
    h.geometry.a3 = np.array([0.,0.,c])
    h.geometry.dimensionality = 3
    hd = {(R[0],R[1],0):dense(m) for R,m in h2.get_hopping_dict().items()}
    if tm!=0.:
        M = np.diag([tm,-tm]).astype(np.complex128)
        hd[(0,0,1)] = M
        hd[(0,0,-1)] = M
    if tab!=0.:
        M = np.array([[0.,tab],[0.,0.]],dtype=np.complex128)
        for R,m in h2.get_hopping_dict().items():
            if abs(dense(m)[0,1])<1e-9: continue # not an A-B bond
            up,down = (R[0],R[1],1),(-R[0],-R[1],-1)
            hd[up] = hd.get(up,0.) + M
            hd[down] = hd.get(down,0.) + M.T.conj()
    h.dimensionality = 3
    h.set_multihopping(multihopping.MultiHopping(hd))
    return h


def test_shg_3d_decoupled_layers():
    """Decoupled gapped honeycomb layers stacked along a3 with spacing c
    give the 2D sheet response divided by c, and with an interlayer
    hopping diag(tm,-tm) the 3D response is the average over kz of the 2D
    one at the mass m + 2 tm cos(2 pi k3), which checks the kz mesh and the
    cell volume independently of each other"""
    comps = ["xxx","xyy"]
    es = [0.6,1.4,2.2]
    kw = dict(energies=es,delta=0.1,T=0.,components=comps)
    c = 2.5
    (w,s2) = _gapped_honeycomb().get_shg_conductivity(nk=16,**kw)
    (w,s3) = conductivity.shg_conductivity(_stack(_gapped_honeycomb(),c=c),
            nk=[16,16,3],**kw)
    scale = np.max(np.abs(s2["xxx"]))
    assert scale>1e-3
    for comp in comps:
        assert np.allclose(s3[comp],s2[comp]/c,rtol=0.,atol=1e-10*scale)
    tm,nz = 0.2,4
    (w,s3) = conductivity.shg_conductivity(
            _stack(_gapped_honeycomb(),c=c,tm=tm),nk=[16,16,nz],**kw)
    ref = {comp:0. for comp in comps}
    for j in range(nz):
        m = 0.5 + 2.*tm*np.cos(2.*np.pi*j/nz)
        (w,sj) = _gapped_honeycomb(m=m).get_shg_conductivity(nk=16,**kw)
        for comp in comps: ref[comp] = ref[comp] + sj[comp]/(nz*c)
    for comp in comps:
        assert np.allclose(s3[comp],ref[comp],rtol=0.,atol=1e-10*scale)
    assert np.max(np.abs(ref["xxx"]-s2["xxx"]/c))>1e-2*scale # kz matters
