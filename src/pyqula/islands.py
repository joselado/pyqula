from __future__ import print_function
import numpy as np
from scipy.spatial import cKDTree
from . import geometry
from . import sculpt
from .geometrytk.images import image_shifts



def get_geometry(shape="polygon",**kwargs):
    if shape=="polygon":
        return get_polygon_island(**kwargs)
    elif shape=="flower":
        return get_flower_island(**kwargs)
    else:
        raise ValueError("unknown island shape; the accepted ones are "
                "'polygon' and 'flower'")



def default_geometry_edges(name="square",nedges=None,geo=None):
    lattice_name = name
    if lattice_name=="honeycomb":
      geometry_builder = geometry.honeycomb_lattice
      if nedges==None: nedges = 6
    elif lattice_name=="square":
      geometry_builder = geometry.square_lattice
      if nedges==None: nedges = 4
    elif lattice_name=="kagome":
      geometry_builder = geometry.kagome_lattice
      if nedges==None: nedges = 3
    elif lattice_name=="lieb":
      geometry_builder = geometry.lieb_lattice
      if nedges==None: nedges = 4
    elif lattice_name=="triangular":
      geometry_builder = geometry.triangular_lattice
      if nedges==None: nedges = 3
    else:
        raise ValueError("unknown lattice name; the accepted ones are "
                "'honeycomb', 'square', 'kagome', 'lieb' and 'triangular'")
    # first create a raw unit cell
    if geo is not None: 
      print("Geometry generator taken from input")
      g = geo # builder is input geometry
    else:
      g = geometry_builder()  # build a 2d unit cell
    return g,nedges # get the geometry



def get_polygon_island(n=5,rot=0.,clean=True,shift=[0.,0.,0.],**kwargs):
    """Create a 0d polygon island, the sites of the lattice inside a polygon
    with nedges sides at the distance 1.5*n from its center. A site on a
    side is outside.

    The island has the rotations of the polygon that the lattice has around
    some point, so a hexagonal flake of the honeycomb lattice has a hexagon
    at its center (see carve_island). A shift moves the lattice by that
    vector with respect to the polygon, from the center of mass of a block
    of cells, at least int(7*n) along each lattice vector and as many as the
    polygon needs, and is taken as it is."""
    lattice,nedges = default_geometry_edges(**kwargs)
    nf = float(n)   # get the desired size, in float
    shift = np.array(shift,dtype=float)
    def polygon(g):
        g = sculpt.rotate(g,rot) # initial rotation
        # now shift the lattice
        g.x += shift[0]
        g.y += shift[1]
        g.z += shift[2]
        g.xyz2r()
        def f(r): # function to use as cut, a site on the edge is outside
            return r[0]>-nf*(np.cos(np.pi/3)+1.) + EDGE_TOL
        for i in range(nedges): # loop over the edges
            g = sculpt.intersec(g,f) # retain certain atoms
            g = sculpt.rotate(g,2.*np.pi/nedges) # to the next edge
        return g # return geometry
    if nedges>2: # the distance of the corners, seen from the lattice
        radius = 1.5*nf/np.cos(np.pi/nedges) + np.linalg.norm(shift[:2])
    else: radius = None # one or two sides do not close a polygon
    return carve_island(lattice,int(7*n),polygon,nedges,clean=clean,
            recenter=np.max(np.abs(shift))<EDGE_TOL,radius=radius)



def get_flower_island(r=5.,dr=1.,clean=True,**kwargs):
    """Create a 0d flower-shaped island, the sites of the lattice closer to
    its center in the plane than r + dr*cos(nedges*phi), with phi the angle
    of the site. Every layer of the lattice has the same cut.

    The center is a site of the lattice, or the closest point around which
    the lattice has the rotations of the flower when it does not have them
    around the site (see carve_island)."""
    lattice,nedges = default_geometry_edges(**kwargs)
    def flower(g):
        def f(ri): # function to use as cut, a site on the edge is outside
            phi = np.arctan2(ri[1],ri[0]) # angle
            rmax = r + dr*np.cos(nedges*phi) # maximum radius
            return np.hypot(ri[0],ri[1])<rmax - EDGE_TOL # if it is inside
        return sculpt.intersec(g,f) # retain certain atoms
    return carve_island(lattice,int(5*r),flower,nedges,clean=clean,
            on_site=True,radius=r+abs(dr))



# the position of a site is known up to rounding, and the sites on the edge
# of an island are kept or dropped together
EDGE_TOL = 1e-6



def carve_island(lattice,ncells,cut,nedges,clean=True,on_site=False,
        recenter=True,radius=None):
    """Return the 0d island cut(g), with g a block of ncells x ncells cells
    of the lattice centered at its center of mass, or at the site closest to
    it with on_site.

    The shape has a rotation of order nedges around the origin, and the
    lattice may have it, or a part of it, around another point only. When
    the island misses it, it is cut again around the closest such point,
    unless recenter is False.

    radius is the distance from the center that the shape reaches, and the
    block takes more cells when ncells do not hold it, as in a skewed cell.
    Without it the block has ncells cells."""
    if radius is not None and lattice.dimensionality==2:
        # the center of the shape is moved by up to one cell
        far = radius + np.linalg.norm(lattice.a1) + np.linalg.norm(lattice.a2)
        missing = sculpt.cells_to_cover(lattice,far,far) - ncells
        # an even number of cells more leaves the center of the block
        # at the same point of the lattice
        if missing>0: ncells = ncells + 2*((missing+1)//2)
    block = lattice.supercell(ncells) # create supercell
    block.set_finite() # set as finite system
    if on_site: block.set_origin() # at the site closest to the center
    else: block.center() # center the geometry
    def carve(d): # with the point d of the block at the center
        g = block.copy()
        g.r = g.r - d ; g.r2xyz()
        g = cut(g)
        if clean: # if it is cleaned
          g = sculpt.remove_unibonded(g,iterative=True) # single bonded
        g.center() # center the geometry
        return g
    g = carve(np.zeros(3))
    if recenter and lattice.dimensionality==2:
        # the largest rotation that the shape and the lattice share
        rot,centers,translations = rotation_centers(lattice,nedges)
        if len(centers)>0 and not has_rotation(g,rot):
            # the first site of the block is the first one of the lattice
            centers = centers + block.r[0] - lattice.r[0]
            g = carve(closest_image(centers,translations))
    return g



def rotation_centers(lattice,nedges):
    """Return the rotation of largest order that divides nedges among those
    of a 2d lattice, a 3x3 matrix, the points it has it around, one row per
    point, up to primitive translations, and the two primitive translations,
    one per row. Without any rotation there are no points.

    A rotation in the plane can go with z -> -z, which exchanges the two
    faces of the layer. A buckled honeycomb lattice has the sixfold rotation
    of the flat one around the center of a hexagon only in this way, since
    its two sublattices are at different heights.

    The rotations are the ones of the crystal, whatever cell of it is
    given."""
    r = np.array(lattice.r)
    a = np.array([lattice.a1,lattice.a2]) # one vector per row
    toreduced = np.linalg.pinv(a) # r = c@a, so c = r@toreduced
    lengths = np.linalg.norm(a,axis=1)
    def fold(r): # positions in a periodic box, along a1, a2 and z
        c = (r@toreduced)%1.
        c[c>1.-1e-9] = 0. # the other end of the box
        return np.column_stack([c*lengths,r[:,2]])
    tree = cKDTree(fold(r),boxsize=[lengths[0],lengths[1],0.])
    def are_sites(r): # which positions are sites of the lattice
        d = tree.query(fold(r),distance_upper_bound=1e-4)[0]
        return np.isfinite(d)
    def shifts_to_sites(moved): # every t for which all moved + t are sites,
        # up to the lattice vectors of the cell
        ts = r - moved[0] # it takes the first site to another one
        few = moved[::max(1,len(r)//8)] # a few sites tell most of the
        # wrong ones apart, taken all over the cell
        good = are_sites((few[None]+ts[:,None]).reshape(-1,3))
        good = np.all(good.reshape(len(ts),-1),axis=1)
        return [t for t in ts[good] if np.all(are_sites(moved + t))]
    a = primitive_translations(a,np.array(shifts_to_sites(r))@toreduced)
    toreduced_primitive = np.linalg.pinv(a)
    for order in (6,4,3,2): # the rotations that a 2d crystal can have
        if nedges%order!=0: continue
        c,s = np.cos(2*np.pi/order),np.sin(2*np.pi/order)
        for z in (1.,-1.): # the two faces of the layer stay, or exchange
            rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,z]])
            ar = a@rot.T # it has to map the translations to translations
            if np.max(np.abs(ar - np.round(ar@toreduced_primitive)@a))>1e-4:
                continue
            ts = shifts_to_sites(r@rot.T) # the rotation is r -> rot@r + t
            if len(ts)>0: break
        else: continue # the lattice does not have this order
        # all the t differ by translations, so one of them is enough. A
        # rotation around x has t = (1-rot)@x, and the translations give at
        # most four different points
        ts = np.array([ts[0] + n1*a[0] + n2*a[1]
                for n1 in range(4) for n2 in range(4)])
        centers = np.zeros((len(ts),3))
        centers[:,:2] = np.linalg.solve(np.identity(2)-rot[:2,:2],
                ts[:,:2].T).T
        return rot,centers,a
    return np.identity(3),np.zeros((0,3)),a



def primitive_translations(a,ts):
    """Return two primitive translations of a crystal, one per row. a has
    the vectors of a cell, one per row, and ts all the translations of the
    crystal up to those vectors, in units of them"""
    n = len(ts) # primitive cells in the cell, n*ts are integers
    ts = np.round(ts*n).astype(int)%n
    # the shortest one along the first vector, and one in the closest row
    v1,v2 = [n,0],[0,n]
    for t in ts:
        if t[1]==0 and 0<t[0]<v1[0]: v1 = t
        if 0<t[1]<v2[1]: v2 = t
    return np.array([v1,v2])/n@a



def closest_image(points,a):
    """Return the point closest to the origin among the given ones and their
    translations by the lattice vectors, the rows of a. Of several at the
    same distance it takes the first one in x, and then in y"""
    images = (points + image_shifts(points,a)@a).reshape(-1,3)
    d = np.round(np.linalg.norm(images[:,:2],axis=1),6) # up to rounding
    x,y = np.round(images[:,0],6),np.round(images[:,1],6)
    return images[np.lexsort((y,x,d))[0]]



def has_rotation(g,rot):
    """Check that a 0d geometry maps to itself under the rotation given by
    the 3x3 matrix rot around its center of mass"""
    if len(g.r)==0: return False
    r = g.r - np.mean(g.r,axis=0)
    d = cKDTree(r).query(r@rot.T)[0] # distance to the closest site
    return np.max(d)<1e-4
