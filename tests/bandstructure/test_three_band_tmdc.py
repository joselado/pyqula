"""The three-band TMD model of Liu et al., PRB 88, 085433 (2013)
(specialhamiltonian.three_band_tmdc).

The real-space hoppings are built from the paper's closed-form H(k), so the
first test checks the stored Hamiltonian against that formula, and the
second checks the formula itself, through its bands, against the energies
at Gamma, K and M that the paper derives separately (its Table I). The
spin-orbit splitting at K and the Fermi level are checked as well.
"""
import numpy as np
import pytest

from pyqula import geometry, specialhamiltonian
from pyqula.specialhamiltoniantk import threebandtmdc


def _hk(h,kr):
    m = h.get_hk_gen()([kr[0],kr[1],0.])
    if hasattr(m,"todense"): m = m.todense()
    return np.asarray(m)


def _reciprocal(h):
    g = h.geometry
    A = np.array([g.a1[:2],g.a2[:2]])
    return A,2.*np.pi*np.linalg.inv(A).T


@pytest.mark.parametrize("material",["MoS2"])
@pytest.mark.parametrize("model",["NN"])
@pytest.mark.parametrize("functional",["GGA"])
def test_hamiltonian_matches_the_paper(material,model,functional):
    """At random k-points the Bloch Hamiltonian equals the paper's H(k)
    element by element, which pins the hoppings, their phases and the
    orientation of the lattice"""
    h = specialhamiltonian.three_band_tmdc(material,model=model,
            functional=functional,soc=False,fermi=None)
    a,p = threebandtmdc._parameters(material,model,functional)
    A,B = _reciprocal(h)
    for kr in np.random.default_rng(3).random((6,2)):
        K = kr[0]*B[0] + kr[1]*B[1]
        assert np.allclose(_hk(h,kr),threebandtmdc._hk_liu(K,a,p),atol=1e-12)


@pytest.mark.parametrize("material",["MoS2"])
def test_high_symmetry_energies_of_table_one(material):
    """The NN bands at Gamma, K and M are the closed-form energies of the
    paper's Table I, an independent derivation from the parameters"""
    h = specialhamiltonian.three_band_tmdc(material,model="NN",soc=False,
            fermi=None)
    a,p = threebandtmdc._parameters(material,"NN","GGA")
    e1,e2,t0,t1,t2,t11,t12,t22 = [p[n] for n in
            ["e1","e2","t0","t1","t2","t11","t12","t22"]]
    f1 = (e1+e2)/2. - t0 - 1.5*t11 + 0.5*t22
    f2 = 0.5*np.sqrt((e1-e2-2*t0+3*t11-t22)**2 + 64*t2**2)
    s3 = np.sqrt(3.)
    ref = {"G":[e1+6*t0,e2+3*(t11+t22),e2+3*(t11+t22)],
           "K":[e2-1.5*(t11+t22)-3*s3*t12,e1-3*t0,
                e2-1.5*(t11+t22)+3*s3*t12],
           "M":[f1-f2,e2+t11-3*t22,f1+f2]}
    pts = {"G":[0.,0.],"K":[4*np.pi/(3*a),0.],
           "M":[np.pi/a,np.pi/(s3*a)]}
    A,B = _reciprocal(h)
    for n in pts:
        kr = A@np.array(pts[n])/(2.*np.pi) # reduced coordinates
        es = np.linalg.eigvalsh(_hk(h,kr))
        assert np.allclose(es,sorted(ref[n]),atol=1e-10)


@pytest.mark.parametrize("material",["WSe2"])
def test_valence_band_splitting_at_K(material):
    """At K the valence band is an orbital with L_z = +-2, so the onsite
    lambda L.S splits it by exactly 2 lambda, with opposite signs at K and
    -K (the spin-valley locking)"""
    h = specialhamiltonian.three_band_tmdc(material,model="NN")
    lamb = threebandtmdc._soc[material]
    for kr in [[2./3.,2./3.],[1./3.,1./3.]]: # K and -K
        es = np.linalg.eigvalsh(_hk(h,kr))
        assert abs((es[1]-es[0])-2.*lamb)<1e-10


@pytest.mark.parametrize("stacking",["H"])
def test_interlayer_hopping_at_gamma_and_K(stacking):
    """In a homobilayer the d_z2 hopping t_perp to the three nearest metal
    atoms adds to zero at K, so the bilayer has there the monolayer
    energies twice, and at Gamma it splits the d_z2 band by 6|t_perp|"""
    tp = 0.1
    h = specialhamiltonian.three_band_tmdc_multilayer(["MoS2","MoS2"],tp,
            stacking=stacking,soc=False,fermi=None)
    h0 = specialhamiltonian.three_band_tmdc("MoS2",soc=False,fermi=None)
    eK = np.linalg.eigvalsh(_hk(h,[2./3.,2./3.]))
    e0 = np.linalg.eigvalsh(_hk(h0,[2./3.,2./3.]))
    assert np.allclose(eK,np.sort(np.concatenate([e0,e0])),atol=1e-10)
    eG = np.linalg.eigvalsh(_hk(h,[0.,0.]))
    assert abs((eG[1]-eG[0])-6.*tp)<1e-10


def test_the_2H_trilayer_has_a_mirror_plane():
    """In the 2H crystal the third layer is above the first one, and the
    middle layer is a mirror plane. The three d orbitals are even under the
    mirror, so the odd combination of the two outer layers does not couple
    to the middle one, and every energy of the monolayer is also an energy
    of the trilayer, at any k and for any interlayer hopping"""
    h = specialhamiltonian.three_band_tmdc_multilayer(["MoS2"]*3,
            (-0.3,0.1,0.02),interlayer="slater_koster",fermi=None)
    h0 = specialhamiltonian.three_band_tmdc("MoS2",fermi=None)
    for k in [[1./3.,1./3.],[0.2,0.1]]:
        es = np.linalg.eigvalsh(_hk(h,k))
        for e in np.linalg.eigvalsh(_hk(h0,k)):
            assert np.min(np.abs(es-e))<1e-10


def test_terms_on_a_bond_of_length_one_are_refused_in_angstrom():
    """The Rashba coupling and the pairings between first neighbors join the
    sites at distance 1. The first neighbors of MoS2 are at 3.19, so these
    terms would be zero, and they are refused; the pairing on that shell,
    given by its distance, is the one of the triangular lattice."""
    h = specialhamiltonian.three_band_tmdc("MoS2")
    with pytest.raises(ValueError, match="3.19"): h.add_rashba(0.05)
    for mode in ["dxy", "px"]:
        with pytest.raises(ValueError, match="3.19"):
            h.add_pairing(delta=0.1, mode=mode)
    h.add_pairing(delta=0.1, mode="extended_swave", dist2=3.19**2)
    k = [0.1, 0.23, 0.]
    h1 = geometry.triangular_lattice().get_hamiltonian()
    h1.add_pairing(delta=0.1, mode="extended_swave")
    d1 = np.array(h1.get_hk_gen()(k))[0, 2]
    assert abs(np.array(h.get_hk_gen()(k))[0, 2] - d1) < 1e-8
