import numpy as np
from .. import geometry

def square_altermagnet(am=0.):
    g = geometry.square_lattice() # get the geometry
    return nwave_altermagnet(g,n=2,am=am)


def nwave_altermagnet(g,n=None,am=0.):
    """Create a Hamiltonian with n-wave altermagnetism on the geometry g.
    Only the d-wave, n=2, is implemented: the hopping of the two spins is
    different for the bonds along x and along y, so the first-neighbor bonds
    of g have to be the same after a rotation of 90 degrees. Without it the
    two spins have different bands and there is a net magnetization.
    A ribbon or an island of such a lattice is accepted, and a ribbon can
    have a magnetization of its own, since its two directions differ.
    specialhamiltonian.xwave_magnet has the g and i waves"""
    if n is None: # this must be provided
        raise ValueError("nwave_altermagnet needs the order of the "
                "altermagnetic harmonic, pass it as n")
    if n!=2:
        raise NotImplementedError("nwave_altermagnet only has the d-wave, "
                "n=2, and got n="+repr(n)+"; use specialhamiltonian."
                "xwave_magnet, with wave=\"g\" for n=4 and wave=\"i\" for n=6")
    if not _has_c4_bonds(g):
        raise ValueError("the d-wave altermagnet needs a lattice whose "
                "first-neighbor bonds are the same after a rotation of 90 "
                "degrees, as the square lattice; on this one the two spins "
                "would have a net magnetization. The models of "
                "specialhamiltonian.xwave_magnet have none")
    def ft(r1,r2):
        dr = r1-r2 # distance
        if _is_bond(dr.dot(dr)): # nearest neighbor
            # the same for a bond and its reverse, so the hopping is
            # reciprocal: it used to be 1+am*dx, and the Hamiltonian only
            # came out Hermitian because the builder keeps one direction of
            # each bond between cells, the one with dx<=0, and takes the
            # other as its adjoint
            tu = 1. - am*np.abs(dr[0]) # up hopping
            td = 1. - am*np.abs(dr[1]) # down hopping
            return np.array([[tu,0.],[0.,td]]) # hopping matrix
        else: return np.zeros((2,2))
    h = g.get_hamiltonian(tij=ft,is_multicell=False,
            has_spin=True,
            spinful_generator=True) # create the Hamiltonian
    h = h.get_multicell() # multicell Hamiltonian
    return h


def _is_bond(d2):
    """Whether the squared distance d2 is the one of a first neighbor"""
    return (0.2<d2) & (d2<1.1)


def _has_c4_bonds(g):
    """Whether the set of the directions of the first-neighbor bonds of g is
    the same after a rotation of 90 degrees about z"""
    from ..specialhopping import cells_within
    r = np.array(g.r)
    dr = np.concatenate([(g.replicas(d=d)[None,:,:] - r[:,None,:]).reshape(-1,3)
            for d in cells_within(g,1.1)])
    dr = dr[_is_bond(np.sum(dr**2,axis=1))]
    for (x,y,z) in np.unique(np.round(dr,6),axis=0): # rotate each of them
        d2 = np.sum((dr-np.array([-y,x,z]))**2,axis=1)
        if np.min(d2)>1e-8: return False
    return True
