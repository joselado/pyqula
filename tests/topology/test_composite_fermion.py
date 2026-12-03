"""Composite fermions by flux attachment, compositefermion.py

The invariants: the Chern number of the filled composite fermion bands
from the Berry curvature agrees with the Streda count of the same bands
under one more flux quantum, a mirror image of the model gives the opposite
Hall conductivity, the Fermi level of the returned Hamiltonian sits in the
gap at every k, and the principal Jain fractions of a nearly flat Chern band
give sigma_xy = nu.
"""
from fractions import Fraction

import numpy as np
import pytest

from pyqula import geometry
from pyqula import compositefermion as cf


def chern_band(chirality=1.):
    """Haldane-like honeycomb band of Lu and Santos (arXiv:2406.03530),
    t1/|t0|=-0.2, t2/|t0|=0.1, theta=-2pi/3; the lower band has C=+1 for
    chirality=1 and C=-1 for chirality=-1"""
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False,tij=[1.,-0.1,-0.1])
    h.add_haldane(chirality*0.2) # imaginary part 0.2*sin(2pi/3) on the honeycomb
    return h


def eigenvalues(h,k):
    m = h.get_hk_gen()(np.array(k))
    if hasattr(m,"toarray"): m = m.toarray()
    return np.linalg.eigvalsh(np.asarray(m))


def test_lower_band_chern():
    h = chern_band()
    gap,mid = cf._gap_above(h,1,nk=20)
    assert gap>1.
    h.add_onsite(-mid) # Fermi level in the middle of the gap
    assert abs(h.get_chern(nk=20)-1.)<1e-3


@pytest.mark.parametrize("nu",[Fraction(1,3),Fraction(2,5)])
def test_jain_fractions(nu):
    """sigma_xy = nu for the principal Jain sequence p/(2p+1)"""
    h = chern_band()
    assert abs(h.get_composite_fermion_hall(nu/2,nflux=2)-float(nu))<1e-10


@pytest.mark.parametrize("nu",[Fraction(1,3),Fraction(2,3),Fraction(1,5)])
def test_mirror_image(nu):
    """The mirror image of the band, with the flux attached the other way,
    has the opposite Hall conductivity"""
    s1 = chern_band(1.).get_composite_fermion_hall(nu/2,nflux=2)
    s2 = chern_band(-1.).get_composite_fermion_hall(nu/2,nflux=-2)
    assert np.isfinite(s1)
    assert abs(s1+s2)<1e-10


@pytest.mark.parametrize("nu",[Fraction(1,3),Fraction(2,3)])
def test_fermi_level_in_gap(nu):
    """n*q states below zero at every k of the composite fermion supercell"""
    h = chern_band()
    hcf = h.get_composite_fermion_hamiltonian(nu/2,nflux=2)
    q = nu.denominator
    assert hcf.intra.shape[0]==2*q
    rng = np.random.default_rng(1)
    for k in rng.random((10,2)):
        e = eigenvalues(hcf,[k[0],k[1],0.])
        assert np.sum(e<0.)==int(nu*q)


@pytest.mark.parametrize("nu",[Fraction(1,3),Fraction(2,3)])
def test_streda_agrees_with_berry(nu):
    """The Chern number of the filled composite fermion bands, from the
    Berry curvature, equals the number of states that one more flux quantum
    through a larger supercell moves below the gap (Streda). The supercell
    is large because the gap at 2/3 is 0.2 and the edges of the gap move
    with the extra field: on 6 cells an edge crosses zero energy"""
    h = chern_band()
    hcf = h.get_composite_fermion_hamiltonian(nu/2,nflux=2,nk=16)
    c = int(np.round(hcf.get_chern(nk=16)))
    hs = hcf.get_supercell((24,1)) # weak extra field, the gap stays open
    n0 = np.sum(eigenvalues(hs,[0.13,0.27,0.])<0.)
    for nphi in [1,-1]: # one more flux quantum, in either direction
        hp = hs.copy()
        hp.add_periodic_peierls(nphi)
        n1 = np.sum(eigenvalues(hp,[0.13,0.27,0.])<0.)
        assert n1-n0==nphi*c


def test_density_of_a_fraction_is_exact():
    """A Fraction is taken as given, whatever its denominator, and a float
    is read as the nearest fraction with a denominator up to 1000"""
    h = chern_band()
    assert cf.electron_density(h,Fraction(1,1001))==Fraction(2,1001)
    assert cf.electron_density(h,1/3)==Fraction(2,3)


def test_wrong_inputs():
    h = chern_band()
    with pytest.raises(ValueError,match="even"): cf.composite_fermion_hall(h,1/6,nflux=1)
    with pytest.raises(ValueError,match="even"): cf.composite_fermion_hall(h,1/6,nflux=0)
    with pytest.raises(TypeError,match="nflux"): cf.composite_fermion_hall(h,1/6,nflux="two")
    with pytest.raises(ValueError,match="Fraction"):
        cf.composite_fermion_hall(h,1/np.pi)
    with pytest.raises(ValueError,match="between 0 and 1"):
        cf.composite_fermion_hall(h,1.)
    h1 = geometry.chain().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError,match="two-dimensional"):
        cf.composite_fermion_hall(h1,1/3)
    hn = chern_band() ; hn.setup_nambu_spinor()
    with pytest.raises(NotImplementedError,match="Nambu"):
        cf.composite_fermion_hall(hn,1/6)
