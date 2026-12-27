import numpy as np

def boundary_embedding_gf(EB,selfenergy=1.,energy=0.,delta=None,
        nsuper=1,nk=None):
    """Green's function of EB.H with a selfenergy at the boundaries of
    the system, -1j*selfenergy on the edge sites.

    That selfenergy is retarded, so it belongs to delta>0. For delta<0
    (the lower contour of embeddingtk.embedded.get_dm) the advanced
    Green's function is returned, G(z) = [G(z^*)]^dagger, whose poles
    stay in the upper half plane; keeping -1j*selfenergy there instead
    would put them inside the lower contour.

    A callable selfenergy that names delta is called as
    selfenergy(z, delta=delta) and has to return its value at z + i delta.
    Any other callable is called as selfenergy(z + i delta), the same
    contract as embeddingtk.embedded.object2selfenergy (boundary_selfenergy).

    delta is 1e-4 times the largest hopping by default. nsuper and nk belong
    to the embedding in a crystal and are not read: the system is finite."""
    if delta is None:
        from ..topologytk.green import scaled_energy
        delta = scaled_energy(EB.H,1e-4)
    if delta<0.: # advanced branch, the continuation below the real axis
        gv = boundary_embedding_gf(EB,selfenergy=selfenergy,
                energy=np.conjugate(energy),delta=-delta)
        return np.conjugate(gv).T
    SE = boundary_selfenergy_matrix(EB,selfenergy,energy,delta)
    from .. import algebra
    iden = np.identity(SE.shape[0],dtype=np.complex128) # identity
    emat = iden*(energy + delta*1j) # energy matrix
    gv = algebra.inv(emat - EB.m - SE) # m is the cell of H, with its mean field
    return gv


def boundary_selfenergy(f):
    """The callable boundary selfenergy f as a function of (z, delta>=0),
    returning its retarded value at z + i delta. Whether f names delta is
    read once here; Embedding wraps its selfenergy at construction, and a
    selfenergy already wrapped, or not callable, comes back as it is"""
    if not callable(f) or getattr(f,"boundary_wrapped",False): return f
    from .selfenergies import names_delta
    if names_delta(f): # it adds i delta itself
        g = lambda z,d: f(z,delta=d)
    else: # it is handed the complex energy z + i delta
        g = lambda z,d: f(z+1j*d if d!=0. else z)
    g.analytic = getattr(f,"analytic",True) # read by get_dm
    g.boundary_wrapped = True
    return g


def shift_selfenergy(f,mu):
    """The wrapped boundary selfenergy f (boundary_selfenergy) of levels
    that were all moved up by mu, f(z - mu)"""
    g = lambda z,d: f(z-mu,d)
    g.analytic = getattr(f,"analytic",True)
    g.boundary_wrapped = True
    return g


def boundary_selfenergy_matrix(EB,selfenergy,energy,delta):
    """The retarded selfenergy of the boundary embedding EB at
    energy + i delta, delta>=0: -1j*selfenergy on the edge sites for the
    electrons. The holes of a Nambu Hamiltonian have the particle-hole
    partner Sigma_h(z) = -conj(Sigma_e(-conj(z))), which for a real
    constant is the same damping, so that the selfenergy takes weight out
    of the electrons and of the holes alike"""
    if EB.boundary_embedding_generator is None:
        EB.boundary_embedding_generator = selfe_generator(EB.H) # create
    gen = EB.boundary_embedding_generator
    if callable(selfenergy): f = boundary_selfenergy(selfenergy)
    else: f = lambda z,d: selfenergy
    se = f(energy,delta)
    if not EB.H.has_eh: return se*gen
    sh = np.conjugate(f(-np.conjugate(energy),delta)) # of the holes
    # the Nambu spinor of a site is two electrons and then two holes
    return gen*np.tile([se,se,sh,sh],gen.shape[0]//4)[:,None]


def edge_sites(g):
    """Which sites of the geometry g the boundary selfenergy sits on, one
    boolean per site.

    For a periodic g the system is one cell cut out of the crystal, and its
    edge sites are the ones with a bond to another cell, that is, with fewer
    first neighbors inside the cell than in the crystal.

    A finite g does not say which bonds were cut, so the edge sites are
    the ones with fewer first neighbors than the site with the most. This is
    right for a piece of a lattice where every site has the same number of
    neighbors. In a lattice where it is different from site to site, as the
    Lieb lattice, it takes sites of the bulk too, and the periodic supercell
    has to be given instead."""
    inside = np.array([len(c) for c in g.get_connections()])
    if g.dimensionality==0: return inside<np.max(inside)
    from ..neighbor import connections
    from ..specialhopping import cells_within
    # every site of the crystal that can be a first neighbor of the cell
    images = np.concatenate([g.replicas(d=d) for d in cells_within(g,1.1)])
    return inside<np.array([len(c) for c in connections(g.r,images)])


def selfe_generator(H):
    """Return the matrix with the selfenergy, -1j on every spin and
    electron-hole component of the edge sites (edge_sites)"""
    from ..operators import _site_diagonal
    return -1j*_site_diagonal(H,edge_sites(H.geometry)).toarray()
