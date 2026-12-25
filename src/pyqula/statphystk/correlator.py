import numpy as np
from numba import jit
from ..neighbor import shell_reach,shell_windows

def get_nnc(g,den,n=20,normalized=False,**kwargs): 
    """Compute the correlators of the first n shells, the n shortest
    distances between two sites of the cell, or all of them when the cell
    has fewer"""
    g0 = g.copy() ; g0.dimensionality = 0 # zero dimensional
    ds = g0.neighbor_distances(n=n) # neighbor distances
    r = g0.r # locations
    ri = r.copy() # copy locations
    deni = den.copy()
    if g.dimensionality>0: # periodic boundaries
        # replicas of the locations, every pair up to the last shell
        rj = g.multireplicas(_replicas_within(g,shell_reach(ds)))
        den0 = den.copy() # copy
        denj = den0.copy() # start
        for i in range(1,len(rj)//len(den0)): denj = np.concatenate([denj,den0])
    else:
        rj = ri
        denj = deni
    cs = shell_correlators(ri,rj,deni,denj,ds)
    if normalized: # normalize using Cauchy-Swartz inequality
        var = np.mean((den - np.mean(den))**2)
        # ignore replica effect due to periodic BC
        cs = cs/var # normalize by variance
    return ds,cs # distance and correlators


def _replicas_within(g,d):
    """Number of cells to take in each direction so that every site at a
    distance d or shorter from one of the cell is in a replica, at least
    one"""
    a = np.array([g.a1,g.a2,g.a3])[0:g.dimensionality]
    b = np.linalg.pinv(a) # fractional coordinates are r@b
    x = np.array(g.r)@b
    spread = np.max(x,axis=0)-np.min(x,axis=0) # extent of the cell
    # sites c cells apart along one direction are at least
    # (c - spread)/|b| away from each other
    n = np.floor(d*np.linalg.norm(b,axis=0) + spread + 1e-6)
    return max(1,int(np.max(n)))


def shell_correlators(ri,rj,deni,denj,ds):
    """The correlator of the fluctuations of the density, averaged over
    the pairs (i,j) of each shell of ds, those of neighbor.shell_windows.
    One KD-tree search finds every pair up to the last shell, so the cost
    is linear in the number of sites, rather than one double loop over
    every pair of sites per shell, as get_nnci_jit does"""
    from scipy.spatial import cKDTree
    deni = deni - np.mean(deni) # fluctuations, zero average
    denj = denj - np.mean(denj) # fluctuations, zero average
    dmin,dmax = shell_windows(ds) # distances of the pairs of each shell
    if len(dmin)==0: return np.zeros(0)
    rmax = np.max(dmax) + 1e-6 # beyond the last shell
    pairs = cKDTree(ri).sparse_distance_matrix(cKDTree(rj),rmax,
                                               output_type="ndarray")
    ii,jj = pairs["i"],pairs["j"]
    dr = ri[ii] - rj[jj]
    d = np.sqrt(np.sum(dr*dr,axis=1)) # distance
    prod = deni[ii]*denj[jj]
    cs = np.zeros(len(dmin))
    for s in range(len(dmin)):
        mask = (dmin[s]<=d) & (d<=dmax[s]) # the pairs of this shell
        if np.any(mask): cs[s] = np.mean(prod[mask])
    return cs


@jit(nopython=True,cache=True)
def get_nnci_jit_v1(ri,rj,deni,denj,di,delta):
    """Compute a single correlator"""
    out = 0. # output value
    no = 0. # counter
    outi,outj,noi,noj = 0.,0.,0.,0.
    for i1 in range(len(ri)):
        for i2 in range(len(rj)):
            r1 = ri[i1]
            r2 = rj[i2]
            dr = r1-r2
            dr2 = np.sum(dr*dr)
            if np.abs(dr2 - di**2)<delta:
                out += deni[i1]*denj[i2]
                no += 1.
                outi += deni[i1]
                outj += denj[i2]
                noi += 1
                noj += 1
    if no==0: return 0.
    return out/no  - outi/noi*outj/noj # return correlator








@jit(nopython=True,cache=True)
def get_nnci_jit(ri,rj,deni,denj,di,delta):
    """Compute a single correlator"""
    out = 0. # output value
    no = 0. # counter
    deni = deni - np.mean(deni) # redefine so that it has zero average
    denj = denj - np.mean(denj) # redefine so that it has zero average
    for i1 in range(len(ri)):
        for i2 in range(len(rj)):
            r1 = ri[i1]
            r2 = rj[i2]
            dr = r1-r2
            dr2 = np.sum(dr*dr)
            if np.abs(dr2 - di**2)<delta:
                out += deni[i1]*denj[i2]
                no += 1.
    if no==0: return 0. # no neighbor found
    return out/no  #- np.mean(deni)*np.mean(denj) # return correlator



def get_structure_factor(g,den,qpath=None,nq=60,qmax=None):
    """Static structure factor S(q)=|sum_i (den_i-mean(den)) e^{-iq.r_i}|^2/N
    of the current occupation snapshot, evaluated directly on the
    real-space positions g.r (no periodic replicas, unlike get_nnc):
    the reciprocal-space companion to get_nnc() -- where the
    neighbor-shell correlator G(r) tells you the ordering length
    scale, S(q) tells you the ordering wavevector. Subtracting the
    mean makes S(q=0)=0 identically, so a peak elsewhere in q is what
    signals order

    qpath: explicit array of q vectors to evaluate; if None, a default
    square grid of `nq`x`nq` points spanning +-qmax is used, with qmax
    set from the nearest-neighbor spacing (2*pi/d) unless given"""
    r = g.r
    n = len(den)
    if qpath is None:
        if qmax is None:
            ds = g.neighbor_distances() # shell distances
            qmax = 2.*np.pi/ds[0] # set by the nearest-neighbor spacing
        qs = np.linspace(-qmax,qmax,nq)
        qpath = np.array([[qx,qy,0.] for qx in qs for qy in qs])
    else:
        qpath = np.array(qpath)
    den0 = den - np.mean(den) # q=0 removed, so S(q=0)=0 identically
    sq = _structure_factor_jit(r[:,0],r[:,1],r[:,2],den0,
            qpath[:,0],qpath[:,1],qpath[:,2])
    return qpath,sq


@jit(nopython=True,cache=True)
def _structure_factor_jit(rx,ry,rz,den0,qx,qy,qz):
    """Core double loop for get_structure_factor: |sum_i den0_i e^{-iq.r_i}|^2/N"""
    n = len(den0)
    nq = len(qx)
    out = np.zeros(nq)
    for iq in range(nq):
        sr = 0. ; si = 0. # real/imaginary parts of sum_i den0_i e^{-iq.r_i}
        for i in range(n):
            phase = rx[i]*qx[iq]+ry[i]*qy[iq]+rz[i]*qz[iq]
            sr += den0[i]*np.cos(phase)
            si -= den0[i]*np.sin(phase)
        out[iq] = (sr*sr+si*si)/n
    return out
