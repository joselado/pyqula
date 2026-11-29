import numpy as np

from pyqula import dos
from pyqula import geometry


# For a chain with onsite eps and hopping tau, inside the band
# (s = sqrt(4 tau^2 - (E-eps)^2) real), the retarded Green's functions are
#   bulk:     G_00 = -i/s
#   surface:  G_00 = (E-eps - i s)/(2 tau^2)
#   bulk, first neighbor: G_01 = G_00 zeta, zeta = (E-eps - i s)/(2 tau)


def test_bulkandsurface_returns_bulk_then_surface():
    """dos.bulkandsurface returns (energies, bulk, surface), and the file
    DOS_BULK_SURFACE.OUT has its columns in the same order. It used to
    return the surface DOS first, the opposite of its name and file"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    eps = 0.35
    h.add_onsite(eps)
    tau = abs(h.inter[0,0])
    E = np.array([eps+0.3])
    s = np.sqrt(4*tau**2-(E-eps)**2)
    (es,dbulk,dsurf) = dos.bulkandsurface(h,energies=E,nk=1,delta=1e-6,
            write=True)
    assert np.allclose(dbulk,1./s,rtol=1e-4)
    assert np.allclose(dsurf,s/(2*tau**2),rtol=1e-4)
    data = np.genfromtxt("DOS_BULK_SURFACE.OUT").reshape(-1,3)
    assert np.allclose(data[:,0],es)
    assert np.allclose(data[:,1],dbulk)
    assert np.allclose(data[:,2],dsurf)


def test_bulkandsurface_matrix_operator_is_a_matrix_product():
    """A matrix operator A gives -Im Tr(G A). It used to be the elementwise
    product, so that an off-diagonal A gave exactly zero"""
    h = geometry.chain().get_supercell(2).get_hamiltonian(has_spin=False)
    tau = h.intra[0,1].real # hopping between the two sites of the cell
    E = np.array([0.4])
    s = np.sqrt(4*tau**2-E**2)
    sx = np.array([[0.,1.],[1.,0.]]) # G_01 + G_10 = 2 G_01
    (_,dbulk,_) = dos.bulkandsurface(h,energies=E,nk=1,delta=1e-6,
            operator=sx,write=False)
    assert np.allclose(dbulk,E/(tau*s),rtol=1e-4) # -Im 2 G_01
