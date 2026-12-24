# batched, numba-parallel evaluation of the Wilson-loop Berry curvature.
#
# topology.berry_curvature diagonalizes four Hamiltonians per kpoint (the
# corners of a small plaquette around that kpoint) -- for a kmesh of nk*nk
# points that's 4*nk*nk independent diagonalizations, previously dispatched
# one kpoint at a time through parallel.pcall (process-based, the same shape
# of workload densitymatrix.full_dm_accumulate had). Batch-diagonalize the
# corners in parallel across numba threads instead: no interprocess
# communication, and it composes with the rest of the corner/overlap math,
# which stays in plain numpy since it's comparatively cheap (matrices of
# size n_occ x n_occ, not norb x norb).

import numpy as np
import scipy.linalg as lg

from ..check import require_hermitian
from ..htk.eigenvectors import peigh_bloch
from .overlap import uij


def use_berry_curvature_mesh(h,mode="Wilson",window=None,max_waves=None):
    """Whether the batched path below reproduces topology.berry_curvature
    for this Hamiltonian and these options. It only covers the plain
    Wilson-loop case with a full diagonalization: an energy window or a
    truncated (ARPACK) diagonalization changes which states count as
    occupied, and a Hamiltonian carrying its own occupied-states generator
    (h.os_gen, set by topologytk.topologicalsector) changes it as well."""
    if mode!="Wilson": return False
    if window is not None or max_waves is not None: return False
    if getattr(h,"os_gen",None): return False # custom occupied states
    return True


def berry_curvature_mesh(h,ks,dk=0.01,batch_size=64):
    """Compute the Wilson-loop Berry curvature at every kpoint in ks.

    ks: array of kpoints (2 or 3 components; only the first two are used,
        matching topology.berry_curvature's 2D-only convention).
    Returns an array of Berry curvatures, one per kpoint, in the same
    order as ks. At any kpoint where the four plaquette corners don't
    have a consistent number of occupied states (a closing gap), or where
    there is no occupied state at all, the curvature is set to 0.0 -- the
    same fallbacks topology.berry_curvature itself uses.
    """
    require_hermitian(h,"the Wilson-loop curvature (mode='Wilson')")
    if h.dimensionality!=2: # only for 2d
        raise NotImplementedError("the Berry curvature mesh is only "
                "implemented for 2d Hamiltonians")
    hkgen = h.get_hk_gen()
    ks = np.array(ks)
    nk = len(ks)
    from ..topology import plaquette_sides
    (dk1,dk2) = plaquette_sides(dk) # one number, or one per direction
    dx = np.array([dk1,0.])
    dy = np.array([0.,dk2])
    offsets = (-dx-dy,dx-dy,dx+dy,-dx+dy) # the four plaquette corners
    bs = np.zeros(nk)
    for i0 in range(0,nk,batch_size): # loop over batches of kpoints
        kb = ks[i0:i0+batch_size]
        nb = len(kb)
        corners = [kb[j][0:2]+off for j in range(nb) for off in offsets]
        # (4*nb,norb,norb): the four plaquette corners of every kpoint
        es_all,vs_all = peigh_bloch(hkgen,corners) # diagonalize the batch in parallel
        for j in range(nb): # cheap post-processing: plain, serial
            wfs = []
            for c in range(4):
                idx = 4*j+c
                es = es_all[idx]
                vs = np.conjugate(vs_all[idx].T) # rows are conjugated eigenvectors,
                                                 # matching topologytk.occstates.occupied_states
                wfs.append(vs[es<0.]) # occupied states (negative energy)
            dims = [len(w) for w in wfs]
            if max(dims)!=min(dims): continue # inconsistent occupied count, leave as 0.0
            if max(dims)==0: continue # nothing occupied at this kpoint
            wf1,wf2,wf3,wf4 = wfs
            m = uij(wf1,wf2)@uij(wf2,wf3)@uij(wf3,wf4)@uij(wf4,wf1)
            d = lg.det(m)
            bs[i0+j] = np.arctan2(d.imag,d.real)/(4.*dk1*dk2)
    return bs


def berry_curvature_shared_corners(h,nk):
    """The Berry curvature of berry_curvature_mesh on the default mesh of
    mesh_chern, klist.kmesh(2,nk=nk), with its automatic plaquette, half
    the mesh spacing in each direction.

    nk: [n1,n2], the number of points along each direction.
    Returns an array of n1*n2 Berry curvatures in the order of the mesh
    (k1 slowest, k2 fastest).

    The corners k +- 1/(2n) of a plaquette are then shared by its
    neighbours, so the (n1+1) x (n2+1) corners are diagonalized once each,
    instead of four times. The corner mesh does not wrap around the zone,
    so nothing assumes H(k+G) = H(k). The corners are swept one row of k1
    at a time, so only two rows of occupied states are kept. The
    determinant of the closed product of overlaps does not depend on the
    basis of the occupied states at each corner, so the curvature is the
    one of berry_curvature_mesh, with the same two fallbacks: zero when the
    four corners have different numbers of occupied states, or none."""
    require_hermitian(h,"the Wilson-loop curvature (mode='Wilson')")
    if h.dimensionality!=2: # only for 2d
        raise NotImplementedError("the Berry curvature mesh is only "
                "implemented for 2d Hamiltonians")
    (n1,n2) = (int(nk[0]),int(nk[1]))
    (dk1,dk2) = (1./(2*n1),1./(2*n2))
    # the corners: every point of the mesh minus the half spacing, plus the
    # last point plus the half spacing (the same floats as k +- dk)
    k1s = np.linspace(0.,1.,n1,endpoint=False)
    k2s = np.linspace(0.,1.,n2,endpoint=False)
    c1 = np.append(k1s-dk1,k1s[-1]+dk1)
    c2 = np.append(k2s-dk2,k2s[-1]+dk2)
    hkgen = h.get_hk_gen()
    def occupied_row(a): # occupied states at the corners (c1[a],c2[b])
        es_all,vs_all = peigh_bloch(hkgen,[np.array([c1[a],k2]) for k2 in c2])
        # rows are conjugated eigenvectors, as in berry_curvature_mesh
        return [np.conjugate(vs.T)[es<0.] for (es,vs) in zip(es_all,vs_all)]
    bs = np.zeros(n1*n2)
    lower = occupied_row(0)
    for i in range(n1):
        upper = occupied_row(i+1)
        for j in range(n2):
            wf1,wf2,wf3,wf4 = lower[j],upper[j],upper[j+1],lower[j+1]
            dims = [len(wf1),len(wf2),len(wf3),len(wf4)]
            if max(dims)!=min(dims): continue # inconsistent occupied count, leave as 0.0
            if max(dims)==0: continue # nothing occupied at this kpoint
            m = uij(wf1,wf2)@uij(wf2,wf3)@uij(wf3,wf4)@uij(wf4,wf1)
            d = lg.det(m)
            bs[i*n2+j] = np.arctan2(d.imag,d.real)/(4.*dk1*dk2)
        lower = upper # the upper corners are the lower ones of the next row
    return bs


def berry_curvature_distinct_corners(h,ks,dk=0.01,batch_size=256,tol=1e-10):
    """The Berry curvature of berry_curvature_mesh at the reduced momenta
    ks, with every distinct plaquette corner diagonalized once.

    On the default map of get_berry_curvature_master the corners k +- dk
    of neighbouring plaquettes coincide: four plaquettes share a corner on
    a square window, two on the windows of the hexagonal lattices, whose
    mesh is not along the reduced axes. The corners are then found on the
    grid of spacing dk, and each one is diagonalized once. Nothing wraps
    around the zone, so nothing assumes H(k+G) = H(k).

    The plaquettes are taken in the order of ks, batch_size at a time,
    and the occupied states of a corner are dropped after the last
    plaquette that needs it, so on a mesh swept row by row only the corners
    of a few rows are kept, not the whole map (616 of the 20200 distinct
    corners at nk=100 on the honeycomb window).

    When the momenta are not on the grid of dk (a custom dk, a k-path), or
    when the distinct corners are more than three quarters of the four per
    plaquette, this is berry_curvature_mesh itself. The determinant of the closed product of
    overlaps does not depend on the basis of the occupied states at each
    corner, so the curvature is the one of berry_curvature_mesh to
    rounding, with the same two fallbacks: zero when the four corners have
    different numbers of occupied states, or none."""
    require_hermitian(h,"the Wilson-loop curvature (mode='Wilson')")
    if h.dimensionality!=2: # berry_curvature_mesh refuses it
        return berry_curvature_mesh(h,ks,dk=dk)
    from ..topology import plaquette_sides
    (dk1,dk2) = plaquette_sides(dk) # one number, or one per direction
    ks = np.array(ks)
    steps = ks[:,0:2]/np.array([dk1,dk2]) # momenta in units of dk
    centers = np.round(steps)
    if len(ks)==0 or np.max(np.abs(steps-centers))>tol: # not on the grid
        return berry_curvature_mesh(h,ks,dk=dk)
    # the four corners of every plaquette, as integer points of the grid,
    # in the order of berry_curvature_mesh
    offsets = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    keys = centers.astype(np.int64)[:,None,:] + offsets[None,:,:]
    (corners,index) = np.unique(keys.reshape(-1,2),axis=0,
                                  return_inverse=True)
    index = index.reshape(len(ks),4) # which distinct corner, per plaquette
    if len(corners)>3*len(ks): # too few shared to be worth it
        return berry_curvature_mesh(h,ks,dk=dk)
    uses = np.bincount(index.ravel(),minlength=len(corners)) # plaquettes left
    hkgen = h.get_hk_gen()
    occupied = dict() # occupied states of the corners still needed
    bs = np.zeros(len(ks))
    for i0 in range(0,len(ks),batch_size): # loop over batches of plaquettes
        batch = index[i0:i0+batch_size]
        new = [c for c in np.unique(batch) if c not in occupied]
        if len(new)>0: # diagonalize the corners met for the first time
            kc = [corners[c]*np.array([dk1,dk2]) for c in new]
            es_all,vs_all = peigh_bloch(hkgen,kc)
            for (c,es,vs) in zip(new,es_all,vs_all):
                # rows are conjugated eigenvectors, as in berry_curvature_mesh
                occupied[c] = np.conjugate(vs.T)[es<0.]
        for (j,cs) in enumerate(batch):
            wf1,wf2,wf3,wf4 = [occupied[c] for c in cs]
            dims = [len(wf1),len(wf2),len(wf3),len(wf4)]
            if max(dims)!=min(dims): continue # inconsistent occupied count, leave as 0.0
            if max(dims)==0: continue # nothing occupied at this kpoint
            m = uij(wf1,wf2)@uij(wf2,wf3)@uij(wf3,wf4)@uij(wf4,wf1)
            d = lg.det(m)
            bs[i0+j] = np.arctan2(d.imag,d.real)/(4.*dk1*dk2)
        for c in batch.ravel(): # drop the corners no plaquette needs any more
            uses[c] -= 1
            if uses[c]==0: del occupied[c]
    return bs


def whole_zone_window(g,maxint=10,tol=1e-8):
    """Window of the Berry curvature map of a 2d geometry, in the Cartesian
    momenta of the map (ki, with reduced momenta k = get_k2K() @ ki).

    Returns (vx,vy,nzones). The window is the cell spanned by the two
    vectors vx and vy, centered at Gamma, and it holds exactly nzones
    Brillouin zones, so that the mean of a periodic quantity over a uniform
    mesh of it is its mean over one zone.

    When the reciprocal lattice has a vector along x and one along y, vx and
    vy are the shortest of them (integer combinations m*B1+n*B2 with |m|,|n|
    up to maxint), and the window is an axis-aligned rectangle: one zone for
    a square or rectangular lattice, two for a hexagonal one. Otherwise (an
    oblique lattice, or a lattice rotated with respect to the axes) vx and
    vy are the two reciprocal lattice vectors themselves, and the window is
    the parallelogram of one zone."""
    if g.dimensionality!=2:
        raise ValueError("the whole-zone window of the Berry curvature map "
                "is only defined for 2d geometries, got dimensionality "
                +str(g.dimensionality))
    R = np.array(g.get_k2K())[:2,:2] # reduced momenta from Cartesian ones
    B = np.linalg.inv(R) # columns: reciprocal lattice vectors, Cartesian
    scale = np.max(np.abs(B))
    vx,vy = None,None
    for m in range(-maxint,maxint+1):
        for n in range(-maxint,maxint+1):
            v = m*B[:,0] + n*B[:,1]
            if np.max(np.abs(v))<tol*scale: continue # zero vector
            if abs(v[1])<tol*scale and v[0]>0: # along +x
                if vx is None or v[0]<vx[0]: vx = np.array([v[0],0.])
            if abs(v[0])<tol*scale and v[1]>0: # along +y
                if vy is None or v[1]<vy[1]: vy = np.array([0.,v[1]])
    if vx is None or vy is None: # no rectangle, take one zone
        return B[:,0].copy(),B[:,1].copy(),1
    nzones = int(round(abs(np.linalg.det(R@np.array([vx,vy]).T))))
    return vx,vy,nzones


def whole_zone_kmesh(g,nk=100,nsuper=1):
    """Uniform mesh of the window of whole_zone_window, repeated nsuper
    times along each of its sides, as an array of Cartesian momenta
    [kx,ky,0] (the first index runs along vx, the second along vy). nk is
    the number of points of a side, one number or one per side"""
    from ..kpointstk.kmesh import nk_per_direction
    vx,vy,nzones = whole_zone_window(g)
    t1s,t2s = [np.linspace(-nsuper/2.,nsuper/2.,n,endpoint=False)
            for n in nk_per_direction(nk,2)]
    ks = [t1*vx + t2*vy for t1 in t1s for t2 in t2s]
    return np.array([[k[0],k[1],0.] for k in ks])
