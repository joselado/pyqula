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

from ..check import require_hermitian
from ..htk.eigenvectors import peigh_bloch
from ..kpointstk.kmesh import nk_per_direction
from ..multihopping import MultiHopping
from ..parallel import pcall
from .directgap import Regions
from .overlap import LARGEST_PHASE,plaquette_fluxes,unresolved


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


def occupied_states_batch(h):
    """The function that gives the occupied states at each of a list of
    reduced momenta, one conjugated state per row, and the energies there, one
    row per momentum. They are the states below zero energy, or the ones of
    the generator h.os_gen, a sector of them, which comes with no energies"""
    if getattr(h,"os_gen",None):
        def f(ks): return [np.array(w) for w in pcall(h.os_gen,ks)],None
        return f
    hkgen = h.get_hk_gen()
    def f(ks):
        (es,vs) = peigh_bloch(hkgen,ks) # diagonalized in parallel
        # rows are conjugated eigenvectors, as in occstates.occupied_states
        return [np.conjugate(v.T)[e<0.] for (e,v) in zip(es,vs)],es
    return f


def berry_curvature_mesh(h,ks,dk=0.01,batch_size=64,nocc=None,minima=None,
        occupations=None):
    """Compute the Wilson-loop Berry curvature at every kpoint in ks.

    ks: array of kpoints (2 or 3 components; only the first two are used,
        matching topology.berry_curvature's 2D-only convention).
    nocc: with a number, a plaquette with this number of occupied states at
        its corners is divided when its flux is not resolved or when it holds
        one of minima, the directgap.Regions of these states, see
        refined_fluxes
    occupations: the directgap.Occupations that collect the number of
        occupied states at the corners, if they are asked for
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
    occupied = occupied_states_batch(h)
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
        (ws,es) = occupied([k[0:2]+off for k in kb for off in offsets])
        if occupations is not None: _count_occupied(occupations,ws,es)
        corners = [ws[4*j:4*j+4] for j in range(nb)]
        (fluxes,phases,overlaps) = plaquette_fluxes(corners,checks=True)
        if nocc is not None:
            divide = unresolved(phases,overlaps)
            divide |= holds_minimum(kb,(dk1,dk2),minima)
            divide &= [all(len(w)==nocc for w in four) for four in corners]
            fluxes[divide] = refined_fluxes(lowest_states(h,nocc),
                    kb[divide],(dk1,dk2),minima=minima)
        bs[i0:i0+nb] = fluxes/(4.*dk1*dk2)
    return bs


def _count_occupied(occupations,ws,es):
    """Add to the directgap.Occupations the points with the occupied states ws
    and the energies es of occupied_states_batch"""
    if es is None: occupations.add_numbers([len(w) for w in ws])
    else: occupations.add(es)


def berry_curvature_shared_corners(h,k1s,k2s,occupations):
    """The Berry curvature of berry_curvature_mesh on the mesh of the momenta
    (k1,k2), with k1 in k1s and k2 in k2s, evenly spaced, and a plaquette of
    half the spacing in each direction, so that the plaquettes close on the
    mesh.

    occupations: a topologytk.directgap.Occupations, which collects the
        number of occupied states at the corners
    Returns an array of n1*n2 Berry curvatures in the order of the mesh
    (k1 slowest, k2 fastest), the energies at the corners k - dk, one
    row per plaquette in the same order, None for a sector of the states, and
    whether each plaquette is too large to resolve its flux, see
    overlap.unresolved.

    The corners k +- dk of a plaquette are then shared by its
    neighbours, so the (n1+1) x (n2+1) corners are diagonalized once each,
    instead of four times. The corner mesh does not wrap around the zone,
    so nothing assumes H(k+G) = H(k). The corners are swept one row of k1
    at a time, so only two rows of occupied states are kept. The
    flux of the closed product of overlaps does not depend on the
    basis of the occupied states at each corner, so the curvature is the
    one of berry_curvature_mesh, with the same two fallbacks: zero when the
    four corners have different numbers of occupied states, or none."""
    require_hermitian(h,"the Wilson-loop curvature (mode='Wilson')")
    if h.dimensionality!=2: # only for 2d
        raise NotImplementedError("the Berry curvature mesh is only "
                "implemented for 2d Hamiltonians")
    (n1,n2) = (len(k1s),len(k2s))
    (dk1,dk2) = [half_spacing(k) for k in (k1s,k2s)]
    # the corners: every point of the mesh minus the half spacing, plus the
    # last point plus the half spacing (the same floats as k +- dk)
    c1 = np.append(k1s-dk1,k1s[-1]+dk1)
    c2 = np.append(k2s-dk2,k2s[-1]+dk2)
    occupied = occupied_states_batch(h)
    energies = [] # one row of corners after the other
    def occupied_row(a): # occupied states at the corners (c1[a],c2[b])
        (ws,es) = occupied([np.array([c1[a],k2]) for k2 in c2])
        _count_occupied(occupations,ws,es)
        energies.append(es)
        return ws
    bs,divide = np.zeros(n1*n2),np.zeros(n1*n2,dtype=bool)
    lower = occupied_row(0)
    for i in range(n1):
        upper = occupied_row(i+1)
        row = slice(i*n2,(i+1)*n2)
        (fluxes,phases,overlaps) = plaquette_fluxes([(lower[j],upper[j],
            upper[j+1],lower[j+1]) for j in range(n2)],checks=True)
        bs[row] = fluxes/(4.*dk1*dk2)
        divide[row] = unresolved(phases,overlaps)
        lower = upper # the upper corners are the lower ones of the next row
    if energies[0] is None: return bs,None,divide
    # without the last corner of every direction, which repeats the first
    return bs,np.concatenate([es[:n2] for es in energies[:n1]]),divide


def half_spacing(ks):
    """Half the spacing of the evenly spaced momenta ks along one direction
    of a mesh, which is the whole zone when there is only one"""
    if len(ks)==1: return 0.5
    return (ks[-1]-ks[0])/(2*(len(ks)-1))


def lowest_states(h,nocc):
    """The function that gives the lowest nocc states at each of a list of
    reduced momenta, one conjugated state per row"""
    hkgen = h.get_hk_gen()
    def states(ks):
        vs = peigh_bloch(hkgen,ks)[1] # in increasing energy
        return [np.conjugate(v.T)[:nocc] for v in vs]
    return states


# divisions in a row that leave the flux as it is and end refined_fluxes
QUIET_DIVISIONS = 2


def holds_minimum(ks,dk,minima,axes=(0,1)):
    """Whether each of the plaquettes of half sides dk around the reduced
    momenta ks is larger than one of the regions where the states rotate, around
    a small minimum of a gap, and has this minimum inside or closer than a
    quarter of its side. minima are the directgap.Regions, or None"""
    if minima is None or len(ks)==0: return np.zeros(len(ks),dtype=bool)
    axes = list(axes)
    (dk,radii) = (np.array(dk)*np.ones(2),minima.radii[None,:,None])
    d = np.array(ks)[:,None,axes] - minima.ks[None,:,axes]
    d = np.abs((d+0.5)%1.-0.5) # up to a reciprocal lattice vector
    near = np.all(d<=1.5*dk+radii,axis=2)
    return np.any(near & (np.max(dk)>minima.radii),axis=1)


def refined_fluxes(states,ks,dk,axes=(0,1),minima=None):
    """Berry flux through each of the plaquettes of half sides dk around the
    reduced momenta ks, divided until it is resolved.

    states: the function that gives the states at each of a list of reduced
        momenta, one conjugated state per row, such as lowest_states
    axes: the two reduced directions of the plaquettes, in the order that
        fixes their orientation
    minima: the Regions of holds_minimum, if they are known

    The flux of a state above pi comes back folded by 2 pi, and this changes a
    Chern number by an integer. It happens when a small gap, or several ones,
    are inside one plaquette. Two signs of it are a large phase of a
    state, and a side whose two ends have almost orthogonal states
    (overlap.unresolved). They do not see everything: with the minimum of the
    gap at the center of a plaquette, and corners related by a rotation around
    it, both can be small. So a plaquette with one of the minima is divided
    too, until it is not larger than the region where the states rotate.

    A plaquette is divided in four. Between a side and its two halves there is
    a triangle of states, whose flux is added too, so the boundary is still
    the one of the original plaquette. The result then differs from the
    flux of its four corners by a multiple of 2 pi, and the sum over a mesh
    stays an integer. The triangle belongs to the side, and the plaquettes on
    its two sides take it with opposite signs. It is therefore always followed
    along +k and subtracted on the upper and left sides. Its flux can be
    exactly pi, when the states have two real components, and with each
    plaquette following it in its own direction the rounding gives them the
    same sign.

    Orthogonal states at the ends of a side can also be right, as across the
    Fermi line of a superconductor with a small gap. So when no phase is
    large and two divisions in a row leave the flux as it is, the plaquette is
    not divided further. Without this rule the number of diagonalizations grows
    as one over the pairing. With one division instead of two, two peaks of the
    curvature that stay in the same quarter are missed"""
    directions = axes
    axes = np.identity(3)[list(axes)] # the directions of the two sides
    dk = np.array(dk,dtype=float)*np.ones(2)
    # points of the 3 x 3 grid of a plaquette, counterclockwise: the
    # plaquette, its four pieces, and the triangles of a side and the point in
    # its middle, each side along +k
    whole = [[(0,0),(2,0),(2,2),(0,2)]]
    pieces = [[(a,b),(a+1,b),(a+1,b+1),(a,b+1)] for a in (0,1) for b in (0,1)]
    triangles = [[(0,0),(2,0),(1,0),(1,0)],[(2,0),(2,2),(2,1),(2,1)],
                 [(0,2),(2,2),(1,2),(1,2)],[(0,0),(0,2),(0,1),(0,1)]]
    signs = np.array([1]*7+[-1]*2)
    shapes = np.array(whole+pieces+triangles) # (9,4,2)
    out = np.zeros(len(ks))
    same = np.zeros(len(ks),dtype=int) # divisions in a row with no change
    inside = np.arange(len(ks)) # the plaquette that each piece belongs to
    ks = np.array(ks,dtype=float)
    while len(inside)>0:
        # the corners of the nine shapes of every plaquette, in reduced
        # momenta, each point diagonalized once
        points = ks[:,None,None] + (dk*(shapes-1.))@axes
        (qs,index) = np.unique(np.round(points.reshape(-1,3),14),axis=0,
                return_inverse=True)
        ws = states(qs)
        corners = [[ws[i] for i in four] for four in index.reshape(-1,4)]
        checks = plaquette_fluxes(corners,checks=True)
        (fluxes,phases,overlaps) = [x.reshape(len(ks),9) for x in checks]
        fluxes = fluxes*signs
        divided = np.sum(fluxes[:,1:],axis=1)
        # a change is a multiple of 2 pi
        quiet = np.abs(divided-fluxes[:,0])<1.
        quiet &= np.max(phases[:,:5],axis=1)<=LARGEST_PHASE
        quiet &= ~holds_minimum(ks,dk,minima,directions)
        same = np.where(quiet,same+1,0)
        done = same>=QUIET_DIVISIONS
        centers = ks[:,None] + (dk*(shapes[1:5,0]-0.5))@axes
        small = holds_minimum(centers.reshape(-1,3),dk/2.,minima,
                directions).reshape(-1,4)
        again = unresolved(phases[:,1:5],overlaps[:,1:5]) & ~done[:,None]
        again |= small
        if np.max(dk)<1e-10: again[:] = False # two bands that touch
        fluxes[:,1:5][again] = 0. # they come in the next round
        np.add.at(out,inside,np.sum(fluxes[:,1:],axis=1))
        (i,j) = np.nonzero(again)
        ks = centers[i,j]
        (inside,same,dk) = (inside[i],same[i],dk/2.)
    return out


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


def window_sides(g):
    """The sides of the window of whole_zone_window in reduced momenta, one
    per row, two integer combinations of the reciprocal lattice vectors"""
    R = np.array(g.get_k2K())[:2,:2] # reduced momenta from Cartesian ones
    return np.rint(np.array(whole_zone_window(g)[:2])@R.T).astype(int)


def along_sides(h,sides):
    """The Hamiltonian h, on the lattice whose reciprocal lattice vectors are
    sides, two integer combinations of the ones of h, one per row. At the
    reduced momenta t it is H(k) at k = t@sides, so a mesh along its axes
    covers the cell of the two sides, which holds |det(sides)| zones of h.
    H(k) has the phases k.R = t.(sides@R), so the matrix of the cell R of h
    goes to the cell sides@R of a coarser lattice"""
    out = h.copy()
    cells = np.linalg.inv(sides).T@np.array([h.geometry.a1,h.geometry.a2])
    (out.geometry.a1,out.geometry.a2) = cells
    out.set_multihopping(MultiHopping({(*(sides@np.array(R[:2])).tolist(),0):m
        for (R,m) in h.get_multihopping().get_dict().items()}))
    if h.os_gen: # the same sector of the states
        out.os_gen = lambda t: h.os_gen(np.array([*(np.array(t)[:2]@sides),0.]))
        out.os_minima = None # they are at the momenta of h
    return out


def window_regions(regions,sides):
    """The directgap.Regions of a Hamiltonian at the reduced momenta t of
    along_sides, each one repeated in every zone of the window, or None"""
    if regions is None: return None
    inverse = np.linalg.inv(sides)
    n = int(np.rint(np.abs(np.linalg.det(sides)))) # zones in the window
    # the zones in units of 1/n of the window, which are integers
    zones = np.array([[i,j] for i in range(n) for j in range(n)])
    zones = zones@np.rint(n*inverse).astype(int)
    zones = np.unique(zones%n,axis=0)/n # n different ones
    ts = regions.ks[:,None,:2]@inverse + zones
    # a component of k moves by at most this number times the ones of t
    stretch = np.max(np.sum(np.abs(sides),axis=0))
    return Regions(np.pad(ts.reshape(-1,2),((0,0),(0,1))),
            np.repeat(regions.radii,n)/stretch)


def whole_zone_kmesh(g,nk=100,nsuper=1):
    """Uniform mesh of the window of whole_zone_window, repeated nsuper
    times along each of its sides, as an array of Cartesian momenta
    [kx,ky,0] (the first index runs along vx, the second along vy). nk is
    the number of points of a side, one number or one per side"""
    vx,vy,nzones = whole_zone_window(g)
    t1s,t2s = [np.linspace(-nsuper/2.,nsuper/2.,n,endpoint=False)
            for n in nk_per_direction(nk,2)]
    ks = [t1*vx + t2*vy for t1 in t1s for t2 in t2s]
    return np.array([[k[0],k[1],0.] for k in ks])
