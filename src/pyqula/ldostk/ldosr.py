import numpy as np
from ..dos import calculate_dos


# specialized routines to compute the LDOS in continuum space

def closest_sites(g,nn):
    """A function that returns, for a position r, the nn sites of the crystal
    closest to r, as their index in the unit cell and their distance. In 0d
    there are at most len(g.r) of them"""
    from ..specialhopping import cells_within
    A = np.array([g.a1,g.a2,g.a3][:g.dimensionality],dtype=float).reshape(-1,3)
    r0 = np.mean(g.r,axis=0) # center of the unit cell
    if len(A)==0: cells = np.zeros((1,0))
    else:
        lengths = np.linalg.norm(A,axis=1)
        # a point of the unit cell is closer than this to every site of it
        size = np.sum(lengths)/2. + np.max(np.linalg.norm(g.r-r0,axis=1))
        # the cells up to m in each direction hold nn sites, so the nn
        # closest ones are not farther than any of these
        m = 0
        while (2*m+1)**len(A)*len(g.r)<nn: m += 1
        # the point is up to half a cell away from the center
        rcut = size + m*np.sum(lengths) + np.max(lengths)/2.
        cells = np.array(cells_within(g,rcut))[:,:len(A)]
    centers = (g.r[None,:,:] + (cells@A)[:,None,:]).reshape(-1,3)
    sites = np.tile(np.arange(len(g.r)),len(cells))
    Ai = np.linalg.pinv(A)
    def closest(r):
        r = np.array(r) - np.floor((r-r0)@Ai+0.5)@A # the same point, home cell
        dr = np.linalg.norm(centers-r,axis=1)
        inds = np.argsort(dr,kind="stable")[:nn]
        return sites[inds],dr[inds]
    return closest


def ldosr_generator(h,rs=0.2,es=np.linspace(-1.,1.,100),
        delta=None,nn=20,sector="electron",**kwargs):
    """Return a function that computes the LDOS as a function of the
    position, averaged over the k-mesh. It is the average of the LDOS of
    the nn sites of the crystal closest to the position, with the
    weights exp(-d/rs) of their distances d. delta is the broadening, by
    default 0.03 times the largest hopping"""
    from ..topologytk.green import scaled_energy
    if delta is None: delta = scaled_energy(h,3e-2)
    (evals,vs,ks) = h.get_eigenvectors(**kwargs,kpoints=True)
    nk = len(np.unique(ks,axis=0)) # number of k-points of the mesh
    ds = np.array([(np.conjugate(v)*v).real for v in vs]) # densities
    del vs # remove vectors
    closest = closest_sites(h.geometry,nn)
    def fun(r):
        """Function to compute the DOS at position r"""
        inds,dr = closest(r) # indexes in the unit cell and distances
        ws = np.exp(-dr/rs) # relative weight
        ws = ws/np.sum(ws) # normalize
        yout = 0. # initialize
        for i in range(len(inds)):
            ii = inds[i] # get this index
            if h.check_mode("spinless"):
              # this used to assign rather than accumulate, so the LDOS at
              # a point was only the last neighbour's contribution instead
              # of the weighted sum over the nn closest sites -- and since
              # sculpt.get_closest's ordering is an implementation detail,
              # the map was not even a smooth function of position
              yout = yout + calculate_dos(evals,es,delta,w=ds[:,ii])*ws[i]
            elif h.check_mode("spinful"):
              yout = yout + calculate_dos(evals,es,delta,w=ds[:,2*ii])*ws[i]
              yout = yout+ calculate_dos(evals,es,delta,w=ds[:,2*ii+1])*ws[i]
            elif h.check_mode("spinful_nambu"):
              yout = yout + calculate_dos(evals,es,delta,w=ds[:,4*ii])*ws[i]
              yout = yout+ calculate_dos(evals,es,delta,w=ds[:,4*ii+1])*ws[i]
              if sector=="all":
                yout = yout + calculate_dos(evals,es,delta,w=ds[:,4*ii+2])*ws[i]
                yout = yout+ calculate_dos(evals,es,delta,w=ds[:,4*ii+3])*ws[i]
        # calculate_dos returns pi times a sum of unit-normalized
        # Lorentzians (see dostk/eigtodos.py), so the 1/pi that makes this
        # a density of states is the caller's, exactly as in dos.dos_kmesh
        # and ldos.multi_ldos_tb. Without it the energy integral of this
        # LDOS came out pi instead of 1
        return (es,yout/(np.pi*nk))
    return fun







