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


def test_the_default_momenta_resolve_the_broadening():
    """The square lattice is a chain with the onsite energy 2 cos(2 pi k) at
    each momentum along the edge, with the bulk and the surface functions
    above. Their average over 20000 momenta is what the two routines give
    with their own momenta. With 30 random ones the error was about 20 percent"""
    from pyqula import embedding
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    delta = 0.05
    E = np.array([-0.4,0.3,0.7])
    x = E[:,None]+1j*delta-2.*np.cos(2.*np.pi*np.arange(20000)/20000)
    s = np.sqrt(x-2.)*np.sqrt(x+2.) # the branch that goes as x far away
    bulk = np.mean(-(1./s).imag,axis=1)
    surface = np.mean(-((x-s)/2.).imag,axis=1)
    for out in (dos.bulkandsurface(h,energies=E,write=False),
            dos.bulkandsurface(h,energies=E,delta=delta,write=False),
            embedding.bulk_and_surface(h,energies=E,write=False)):
        assert np.allclose(out[1],bulk,rtol=2e-3)
        assert np.allclose(out[2],surface,rtol=2e-3)
