# Tests of the triangle (segment, tetrahedron) and qtci integrations of the
# local density of states of a crystal (dostk/simplexdos.py, reached from
# ldos.get_ldos, ldos.multi_ldos and ldos.ldosmap). Each one checks the
# simplex LDOS against an independent path -- the Lorentzian sum of
# mode="arpack" on a fine mesh, the triangle DOS of h.get_dos, the
# spinless copy of a spinful Hamiltonian -- never a recorded number.
import numpy as np
import pytest

from pyqula import geometry
from pyqula.dostk import simplexdos


def _graphene(has_spin=False):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(0.3) # the two sites differ
    return h


def _ldos(h,**kwargs):
    return np.array(h.get_ldos(nrep=1,write=False,**kwargs)[2])


def test_triangle_ldos_agrees_with_the_diagonalization_at_large_delta():
    """At a broadening a fine grid resolves, the triangle LDOS on a coarse
    mesh is the LDOS of mode='arpack' on a fine one, site by site, on a
    lattice with three inequivalent sites"""
    h = geometry.lieb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.2*np.cos(r[0])+0.1*np.sin(2*r[1]))
    for e in [-1.7,-0.4,0.15,1.2]:
        tri = _ldos(h,e=e,delta=0.1,nk=60,integration="triangle")
        ref = _ldos(h,e=e,delta=0.1,nk=150,mode="arpack")
        assert np.max(np.abs(tri-ref)) < 3e-3*np.max(ref)
        assert tri.shape==ref.shape


@pytest.mark.parametrize("delta",[1e-2])
@pytest.mark.parametrize("name",["diamond"])
def test_the_sites_add_up_to_the_triangle_dos(name,delta):
    """The weights of a band on the sites add up to one, so the sum of the
    simplex LDOS over the sites is the triangle DOS of h.get_dos on the
    same mesh, to rounding, here on the 3D diamond lattice"""
    h = geometry.diamond_lattice_minimal().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(0.3); nk = 10
    es = np.linspace(-3.5,3.5,23)+0.0037
    _,ld,_,_ = simplexdos.ldos_triangle_counted(h,es,nk=nk,delta=delta)
    _,d = h.get_dos(integration="triangle",energies=es,nk=nk,delta=delta,
            write=False)
    assert np.max(d) > 0.1
    assert np.max(np.abs(ld.sum(axis=1)-d)) < 1e-10*np.max(d)


def test_the_two_sublattices_differ_at_zero_delta():
    """With a sublattice imbalance m the weight of the band at energy E on
    the site at +m is (E+m)/(2E), so at delta=0 the LDOS of the two sites
    are in the ratio (E+m)/(E-m). The vertex average of the weights over a
    triangle makes it exact only up to the mesh, at second order"""
    h = _graphene()
    m = 0.3
    onsite = np.diag(h.intra).real
    ip = int(np.argmax(onsite)); im = 1-ip
    for e in [1.4,-1.6,-2.1]: # away from the band edges at +-m
        d = _ldos(h,e=e,delta=0.,nk=99,integration="triangle")
        ratio = (e+m)/(e-m)
        assert abs(d[ip]/d[im]-ratio) < 1e-3*ratio


def test_qtci_ldos_agrees_with_the_triangle_ldos():
    """The qtci LDOS reconstructs the band energies and the site weights on
    the 2^R mesh, so it is the triangle LDOS on that mesh to the tolerance
    of the interpolation"""
    h = _graphene()
    for e in [-1.3,0.5]:
        tri = _ldos(h,e=e,delta=1e-2,nk=64,integration="triangle")
        qt = _ldos(h,e=e,delta=1e-2,nk=64,integration="qtci",tolerance=1e-8)
        assert np.max(np.abs(tri-qt)) < 1e-4*np.max(tri)
