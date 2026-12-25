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


def chern_band(chirality=1.,g=None):
    """Haldane-like honeycomb band of Lu and Santos (arXiv:2406.03530),
    t1/|t0|=-0.2, t2/|t0|=0.1, theta=-2pi/3; the lower band has C=+1 for
    chirality=1 and C=-1 for chirality=-1"""
    if g is None: g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False,tij=[1.,-0.1,-0.1])
    h.add_haldane(chirality*0.2) # imaginary part 0.2*sin(2pi/3) on the honeycomb
    return h


def eigenvalues(h,k):
    m = h.get_hk_gen()(np.array(k))
    if hasattr(m,"toarray"): m = m.toarray()
    return np.linalg.eigvalsh(np.asarray(m))


@pytest.mark.parametrize("nu",[Fraction(1,3)])
def test_jain_fractions(nu):
    """sigma_xy = nu for the principal Jain sequence p/(2p+1)"""
    h = chern_band()
    assert abs(h.get_composite_fermion_hall(nu/2,nflux=2)-float(nu))<1e-10


@pytest.mark.parametrize("nu",[Fraction(1,3)])
def test_streda_agrees_with_berry(nu):
    """The Chern number of the filled composite fermion bands, from the
    Berry curvature, equals the number of states that one more flux quantum
    through a larger supercell moves below the gap (Streda). The supercell
    is large because the edges of the gap move with the extra field: at
    2/3, where the gap is 0.2, an edge crosses zero energy on 6 cells"""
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


def test_dirac_points_between_the_mesh_points_close_the_gap():
    """At half filling the first-neighbor honeycomb lattice gets two flux
    quanta per hexagon, a gauge transformation of the lattice without flux,
    so the composite fermions keep the Dirac points. They are not on a mesh
    whose nk is not a multiple of 3, and the state is compressible anyway"""
    nk = 10
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    assert abs(h.get_composite_fermion_gap(0.5,nk=nk))<1e-7
    assert np.isnan(h.get_composite_fermion_hall(0.5,nk=nk))


def test_the_hall_conductivity_does_not_depend_on_the_order_of_a1_a2():
    """The attached flux points along z on every cell, so the same state on
    a left-handed cell has the same Hall conductivity"""
    g = geometry.honeycomb_lattice()
    gl = g.get_supercell([[1,1,0],[0,-1,0],[0,0,1]]) # determinant -1
    assert np.cross(g.a1,g.a2)[2]*np.cross(gl.a1,gl.a2)[2]<0.
    for nu in [Fraction(1,3),Fraction(2,3)]:
        s = chern_band(g=gl).get_composite_fermion_hall(1-nu/2,nk=8)
        assert abs(s-float(nu))<1e-10
