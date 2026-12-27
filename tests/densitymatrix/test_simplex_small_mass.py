# The response of a doped honeycomb lattice to a small sublattice imbalance
# with the simplex integration, on a mesh that holds the Dirac points
import numpy as np

from pyqula import densitymatrix, geometry
from pyqula.chitk.simplexchi import chi_triangle
from pyqula.dmtk import simplexdm
from pyqula.dostk.simplexdos import green_triangle, ldos_triangle_counted


def _massive(mass,mu):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(-mu)
    h.add_sublattice_imbalance(mass)
    return h


def test_the_charge_of_a_small_mass_is_linear_in_it():
    """n_A - n_B over the mass is one number from a mass of 1e-9 to 1e-2,
    the susceptibility of the metal, and the one of exact diagonalization on
    a fine mesh. The two states of K are fully polarized by any mass, but
    they stand for a region of size m/v and not for the triangles around K.
    With the chemical potential in the gap the mesh sum stays: the triangles
    give the density matrix of exact diagonalization, also for a gap that the
    mesh does not resolve"""
    def chi(mass,method,**kw):
        dm = method(_massive(mass,0.6),**kw)
        return (dm[0,0]-dm[1,1]).real/mass
    def triangle(h,**kw): return simplexdm.get_dm(h,[(0,0,0)],**kw)[(0,0,0)]
    ref = chi(1e-2,densitymatrix.full_dm,nk=120,T=0.1)
    out = [chi(m,triangle,nk=12,T=0.1) for m in (1e-9,1e-6,1e-4,1e-2)]
    assert np.max(np.abs(np.array(out)/out[0]-1.)) < 1e-2
    assert np.max(np.abs(np.array(out)/ref-1.)) < 3e-2
    h = _massive(0.05,0.)
    assert np.allclose(triangle(h,nk=12,T=0.),
            densitymatrix.full_dm(h,nk=12,T=1e-6),atol=1e-10)


def test_the_local_dos_of_a_small_mass_is_linear_in_it():
    """The same for the LDOS and the Green's function of the triangles,
    which are also equal to each other"""
    e,delta,nk = 0.3,0.2,24
    def ldos(mass,nk):
        l = ldos_triangle_counted(_massive(mass,0.),np.array([e]),nk=nk,
                delta=delta)[1][0]
        return (l[0]-l[1])/mass
    def green(mass):
        g = green_triangle(_massive(mass,0.),[e],nk=nk,delta=delta)[0]
        return -(g[0,0]-g[1,1]).imag/np.pi/mass
    ref = ldos(1e-2,151) # K is not a point of this mesh
    out = np.array([ldos(m,nk) for m in (1e-9,1e-6,1e-2)])
    assert np.max(np.abs(out/ref-1.)) < 3e-2
    assert abs(green(1e-6)/out[1]-1.) < 1e-6


def test_the_response_of_a_small_mass_is_linear_in_it():
    """chi_AA - chi_BB over the mass is one number, also at q=K, that takes one
    Dirac point to the other. At q=0 the total charge connects no two bands,
    so without a mass and with the Fermi level at the Dirac point its static
    response is minus the density of states, zero"""
    P = [np.diag([1.,0.]),np.diag([0.,1.])]
    for q in ([0.,0.,0.],[1./3.,1./3.,0.]):
        out = []
        for m in (1e-6,1e-4,1e-2):
            c = chi_triangle(_massive(m,0.6),q=q,energies=[0.],nk=12,
                    delta=0.05,T=0.,pAs=P,pBs=P)[1][0]
            out.append((c[0,0]-c[1,1]).real/m)
        assert abs(out[0]) > 0.1
        assert np.max(np.abs(np.array(out)/out[0]-1.)) < 0.1
    c = chi_triangle(_massive(0.,0.),energies=[0.],nk=12,delta=0.05,T=0.,
            pAs=[np.eye(2)],pBs=[np.eye(2)])[1]
    assert abs(c[0,0,0]) < 1e-10


def test_a_small_potential_between_two_layers_with_a_third_level_near():
    """Two honeycomb layers, the spin being the layer, with a hopping between
    the B sites of one and the A sites of the other. At K two levels touch, and
    the other two are 0.2 away, less than the splittings of the triangles around
    K. The touching levels keep equal weights, so the polarization of the layers
    is linear in their potential from 1e-9 on"""
    V = np.kron(np.eye(2),np.diag([1.,-1.]))
    def slope(m):
        h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
        t = np.zeros((4,4)); t[1,2] = t[2,1] = 0.2
        h.add_onsite(-0.6)
        h.intra = h.intra+t+m*V
        dm = simplexdm.get_dm(h,[(0,0,0)],nk=12,T=0.)[(0,0,0)]
        return np.sum(np.array(dm)*V).real/m
    ref = slope(1e-2)
    assert abs(ref) > 0.1
    assert abs(slope(1e-9)/ref-1.) < 1e-2
