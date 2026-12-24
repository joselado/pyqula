import numpy as np
from scipy.sparse import csc_matrix


def hartree(h,v=0.0,**kwargs):
    """Add a crystal field to a Hamiltonian. v is its strength, a number:
    the profile over the sites comes from the geometry itself, from the
    neighbours each site has within rcut"""
    if callable(v) or np.ndim(v)!=0:
        raise TypeError("add_crystal_field takes the strength v of the "
                "crystal field, a number, and got "+type(v).__name__+"; the "
                "profile over the sites is computed from the geometry. For "
                "an onsite energy that is a function of position, use "
                "h.add_onsite(f)")
    if v==0.0: return
    from .check import require_real_strength
    v = require_real_strength(h,v,"the crystal field")
    m = cf_potential(h.geometry,vc=1.0,**kwargs) # get array
    m = normalized_profile(m) # between 0 and 1
    if m is None: return # equivalent sites, no crystal field
    m = m - np.mean(m) # remove average
    nat = len(h.geometry.r) # number of atoms
    ind = range(nat) # indexes
    mat = v*csc_matrix((m,(ind,ind)),shape=(nat,nat),dtype=np.complex128)
    h.intra = h.intra + h.spinless2full(mat) # add contribution


def normalized_profile(m,tol=1e-8):
    """The profile m over the sites shifted and scaled to go from 0 to 1,
    or None when every site has the same value. The spread is compared with
    the size of the profile: the rounding of a sum over many neighbors
    grows with it, and scaled to 1 it would look like a difference between
    equivalent sites"""
    spread = np.max(m) - np.min(m)
    if spread<=tol*np.max(np.abs(m)): return None
    return (m - np.min(m))/spread


def hartree_onsite(g,**kwargs):
    return cf_potential(g,**kwargs,mode="full")



def cf_potential(g,rcut=6.0,vc=0.0,mode="full",tol=1e-6):
    """Return an array with the Hartree terms, one per site, the sum over
    the neighbors up to rcut. A shell of neighbors that sits on rcut within
    tol is counted for every site: rcut=6 is a shell of the honeycomb and
    of the triangular lattice"""
# create fucntions to compute effective distance
    if mode=="full": # full mode
        def getd(dr,dx,dy,dz): return dr
    elif mode=="stacking": # stacking mode
        def getd(dr,dx,dy,dz):
            dr = dx**2 + dy**2 + 0.1*dz**2
            return dr
    else:
        raise ValueError("unknown mode; the crystal field accepts 'full' and "
                "'stacking'")
    g = g.copy() # copy geometry
    interactions = [] # empty list
    nat = len(g.r) # number of atoms
    mout = np.zeros(nat) # initialize array
    # every cell holding a site within rcut, with a range per direction.
    # The box of int(2*rcut/|a1|)+2 cells used before only looked at a1,
    # so a cell long along a1 and short along a2 lost the sites along a2.
    # In the stacking mode the cut is on dx^2+dy^2+0.1*dz^2, which keeps
    # pairs up to a distance sqrt(10*rcut)
    if mode=="stacking": rmax = max(rcut,np.sqrt(10.*rcut))
    else: rmax = rcut
    from .specialhopping import cells_within
    ri = g.r # positions
    for d in cells_within(g,rmax): # loop
        rj = np.array(g.replicas(d=d)) # positions
        for i in range(nat):
            dx = rj[:,0] - ri[i,0]
            dy = rj[:,1] - ri[i,1]
            dz = rj[:,2] - ri[i,2]
            dr = dx*dx + dy*dy + dz*dz
            dr = np.sqrt(dr) # square root
            dr = getd(dr,dx,dy,dz) # effective distance
            dr[dr<1e-4] = 1e10
#            v = vc/dr # Coulomb interaction
            v = vc*np.exp(-dr/rcut) # quench interaction
            #v = v*1./(dr/rcut) # quench interaction
            v[dr<1e-4] = 0.0
            v[dr>rcut+tol] = 0.0
            mout[i] += np.sum(v) # store contribution
    return mout # return



def bulkedge_function(g,vbulk=0.0,vedge=1.0,rcut=20.0,sharpness=None,
        ebcut=.5):
    """Return a function that distinguishes between bulk and edge. When
    every site has the same surroundings, as in a pristine periodic cell,
    all of them are bulk"""
    m = normalized_profile(hartree_onsite(g,vc=1.0,rcut=rcut))
    if m is None: m = np.ones(len(g.r)) # no edge
    if not sharpness is None:  
        m = (np.tanh(sharpness*(m-ebcut)) + 1.)/2.
    m = vedge + (vbulk-vedge)*m # scale
    from .geometry import array2function
    f = array2function(g,m) 
    return f # return function




