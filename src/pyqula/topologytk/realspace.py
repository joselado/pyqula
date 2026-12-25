"""Local Chern marker of a finite system (Bianco-Resta)

R. Bianco and R. Resta, Mapping topological order in coordinate space,
Phys. Rev. B 84, 241106(R) (2011), arXiv:1111.5697

The marker of a site is 2*pi*Im<i|[PXP,PYP]|i>, summed over the orbitals of
the site, divided by the area the site occupies. Bianco and Resta divide by
the area of the unit cell and sum over the orbitals of the cell; a sample
with no lattice has no unit cell, and here each site takes the area of its
Voronoi cell instead, the region of the plane closer to it than to any other
site. The average over a cell weighted with these areas is the marker of
Bianco and Resta. For a crystal of equivalent sites the area is the one of the unit cell
divided by the number of sites in it, and for an amorphous sample it is
the natural generalization (it is also what Q. Marsal, D. Varjas and A. G.
Grushin use to normalize the marker on amorphous networks, arXiv:2003.13701,
code at zenodo.3741829).
"""
from .. import keywords
from .. import filewrite
import numpy as np
from .. import densitymatrix
from ..check import require_hermitian


def real_space_chern(h,operator=None,write=None,mode="dense",**kwargs):
    """Local Chern marker of a finite (0d) Hamiltonian, one value per site.

    The occupied states are those below zero energy, so a Hamiltonian whose
    gap is not at zero has to be shifted first (h.set_filling(0.5)).
    Each value is the marker of the site divided by the area of the site
    (see site_areas), which makes it dimensionless: deep inside a crystal
    of equivalent sites (honeycomb, square, triangular, kagome) it equals
    the Chern number of the occupied bands. When the sites do not all occupy
    the same area, as in the Lieb lattice or in an amorphous sample, the
    Chern number of a region is the area-weighted average of the marker,
    sum_i c_i A_i / sum_i A_i, with A_i = site_areas(h.geometry).

    - operator: restrict the marker to a subspace, as for h.get_chern();
      it has to commute with the Hamiltonian, and one that does not is
      refused (see require_commuting)
    - mode: "dense" diagonalizes the Hamiltonian, a cost that grows as the
      cube of the number of sites; "kpm" builds the marker of each site from
      the KPM projector around it, at a cost linear in the number of sites,
      and takes the keywords radius, npol, kpm_radius, scale and kpm_prec
      of kpmchern.kpm_chern_marker (see there)

    Returns the positions and the marker, and writes REAL_SPACE_CHERN.OUT
    unless write=False
    """
    mode = keywords.canonical(mode,_MODES) # any case
    if mode not in _MODES:
        raise ValueError("mode must be one of %s, got %r"
                % (", ".join(repr(m) for m in get_modes()), mode))
    require_hermitian(h,"the local Chern marker")
    write = filewrite.resolve(write,True) # the call, else the global switch
    (r,C) = _MODES[mode](h,operator=operator,**kwargs)
    if write: h.geometry.write_profile(C,name="REAL_SPACE_CHERN.OUT")
    return r,C


def _kpm_chern(h,operator=None,**kwargs):
    """The marker of each site from the KPM projector around it"""
    from .kpmchern import kpm_chern_marker
    return kpm_chern_marker(h,operator=operator,**kwargs)


def _dense_chern(h,operator=None,**kwargs):
    """The marker of each site from the dense projector"""
    if len(kwargs)>0:
        raise TypeError("real_space_chern with mode=\"dense\" got the "
                "unexpected keywords %s, which only mode=\"kpm\" takes"
                % sorted(kwargs))
    if h.dimensionality!=0:
        raise ValueError("the real-space Chern number is only defined for 0d "
                "Hamiltonians")
    X = h.get_operator("xposition").get_matrix()
    Y = h.get_operator("yposition").get_matrix()
    m = h.get_hk_gen()([0.,0.,0.]) # get the matrix
    P = densitymatrix.occupied_projector(m).T # projector on occupied states
    A,B = P@X@P,P@Y@P # define the two operators
    if operator is None: # only the diagonal of the commutator is needed
        C = _diagonal_of_product(A,B) - _diagonal_of_product(B,A)
    elif hasattr(operator,"get_matrix"): # restricted to a subspace
        op = operator.get_matrix()
        require_commuting(m,op)
        C1 = A@op@B - B@A@op # compute the commutator
        C2 = A@B@op - B@op@A # compute the commutator
        C = np.diagonal((C1+C2)/2.) # average
    else:
        raise TypeError("the projector must be an operator with a matrix "
                "representation, or None")
    C = 2*np.pi*np.ravel(np.array(C)).imag # marker of each orbital, times an area
    C = h.full2profile(C) # sum over the orbitals of each site
    C = C/site_areas(h.geometry) # divide by the area of each site
    return h.geometry.r,C # return result


# the ways real_space_chern computes the marker, selected by mode=
_MODES = {"dense": _dense_chern, "kpm": _kpm_chern}


def get_modes():
    """Names accepted as the mode of real_space_chern"""
    return list(_MODES)


# The largest ||[H,O]||_F/(||H||_F ||O||_inf) accepted for the operator O of
# the marker. An operator that commutes with H exactly gives zero, and one
# built from H with roundoff, as tanh(H) from its eigenvectors, about 1e-15
# on a flake of a few hundred orbitals, so it passes by six orders. A
# Rashba coupling lambda_R breaks sz by about 2 lambda_R/t, and is refused
# down to about 5e-9 t.
COMMUTATOR_TOL = 1e-8


def require_commuting(H,op,tol=COMMUTATOR_TOL):
    """Raise ValueError if the operator op does not commute with the
    matrix H of a flake, beyond tol.

    The marker restricted to an operator is the Chern number of the
    sectors of the operator, weighted by its eigenvalues, only when the
    operator is conserved, so that the occupied states of H are eigenstates
    of it. When it is not, as sz with a Rashba coupling, the marker depends
    on the origin of the positions and is the Chern number of nothing.
    The measure is ||[H,O]||_F/(||H||_F ||O||_inf), which does not grow
    with the size of the flake and is at most 2 for a Hermitian O."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import norm
    H,O = csr_matrix(H),csr_matrix(op)
    scale = norm(H)*abs(O).sum(axis=1).max() # ||O||_inf, the largest row
    if scale==0.: return # a zero operator or a zero Hamiltonian
    ratio = norm(H@O - O@H)/scale
    if ratio>tol:
        raise ValueError("the operator of the Chern marker does not commute "
            "with the Hamiltonian: ||[H,O]|| is %.1e of ||H|| ||O||, above "
            "%.0e. The marker restricted to an operator is a Chern number "
            "only when the operator is conserved; use one that commutes "
            "with H, such as sz without in-plane spin terms (Rashba "
            "coupling, an in-plane exchange), and on a Nambu Hamiltonian "
            "sz for a singlet pairing or sigma_z tau_z for a helical "
            "one"%(ratio,tol))


def _diagonal_of_product(A,B):
    """Diagonal of the matrix product A@B, without computing the product"""
    return np.sum(np.asarray(A)*np.asarray(B).T,axis=1)


def site_areas(g):
    """Area of the plane that each site of a finite geometry occupies.

    The area of a site is the area of its Voronoi cell, the region of the
    xy plane closer to it than to any other site. The sites at the boundary
    of the sample have cells that are open, or that reach outside the
    sample (outside the convex hull of the sites); those take the mean area
    of the cells of the other sites. Sites stacked on top of each other
    (the same x and y) share their cell equally, so that the areas always
    add up to the area of the sample.

    For a crystal of equivalent sites this is the area of the unit cell
    divided by the number of sites in it. In the Lieb lattice it is 1 for the
    corner sites and 1.5 for the others, and in an amorphous sample it is
    different on every site. This area is what turns the marker of
    real_space_chern into a density. Returns one area per site.
    """
    from scipy.spatial import Voronoi, ConvexHull
    xy = np.array(g.r)[:,0:2] # the marker only uses x and y
    # sites stacked along z project onto the same point and share its cell
    (_,first,index,count) = np.unique(np.round(xy,decimals=6),axis=0,
            return_index=True,return_inverse=True,return_counts=True)
    points = xy[first] # one site of each stack
    index = np.reshape(index,-1) # the stack each site belongs to
    centered = points - np.mean(points,axis=0)
    if len(points)<3 or np.linalg.matrix_rank(centered,tol=1e-6)<2:
        raise ValueError("the area of each site needs sites spread over the "
                "xy plane, but the "+str(len(xy))+" sites of this geometry "
                "lie on a line or on a point")
    hull = ConvexHull(points) # the region the sample covers
    voronoi = Voronoi(points)
    area = np.full(len(points),np.nan) # area of each projected point
    for (i,region) in enumerate(voronoi.point_region):
        vertices = voronoi.regions[region]
        if len(vertices)==0 or -1 in vertices: continue # open cell
        corners = voronoi.vertices[vertices] # corners of the cell
        distance = hull.equations[:,0:2]@corners.T + hull.equations[:,2:3]
        if np.any(distance>1e-8): continue # the cell reaches outside
        area[i] = ConvexHull(corners).volume # in 2d the volume is the area
    inside = np.logical_not(np.isnan(area)) # cells inside the sample
    if np.any(inside): mean_area = np.mean(area[inside])
    else: mean_area = hull.volume/len(points) # a sample with no inner site
    area[np.logical_not(inside)] = mean_area # boundary cells
    return area[index]/count[index] # stacked sites share the cell
