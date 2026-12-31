from __future__ import print_function,division
import numpy as np
from . import geometry
from . import sculpt
from .geometrytk.sublattice import join_sublattices

def twisted_bilayer(m0,**kwargs):
    """Geomtry of a twisted bilayer
    - m0 determines the supercell and twist
    """
    return twisted_multilayer(m0=m0,rot=[1,0],**kwargs)


tbg = twisted_bilayer

def tdbg(m0,dl=3.0,**kwargs):
    """Geomtry of a twisted double bilayer
    - m0 determines the supercell and twist
    - dl is the distance between neighboring layers, the same inside a
      bilayer and across the twist
    """
    g = multilayer_graphene(l=[0,1],dz=dl) # AB bilayer
    kwargs.setdefault("dz",2.*dl) # between the centers of the two bilayers
    return twisted_multilayer(m0=m0,g=g,rot=[1,0],**kwargs)




#def twisted_bilayer(m0=3,rotate=True,shift=[0.,0.],center="AB/BA",
#  sublattice=True,r=1,g=None,dz=1.5):
#  """Return the geometry for twisted bilayer graphene"""
#  if g is None: g = geometry.honeycomb_lattice()
#  g.has_sublattice = False
#  if sublattice: # trace the sublattice using a dirty trick
#    g.z[0] += 0.001
#    g.z[1] -= 0.001
#    g.xyz2r()
#  else: pass
#  g = geometry.non_orthogonal_supercell(g,m=[[-1,0,0],[0,1,0],[0,0,1]])
##  m0 = 3
##  r = 1
#  theta = np.arccos((3.*m0**2+3*m0*r+r**2/2.)/(3.*m0**2+3*m0*r+r**2))
#  print("Theta",theta*180.0/np.pi)
#  g.angle = theta # terrible workaround
#  g.data["angle"] = theta # store the angle of the geometry
#  nsuper = [[m0,m0+r,0],[-m0-r,2*m0+r,0],[0,0,1]]
#  g = geometry.non_orthogonal_supercell(g,m=nsuper)
#  g1 = g.copy()
#  g1.shift([1.,0.,0.]) 
#  g.z -= dz
#  g.xyz2r() # update
#  if rotate: # rotate one of the layers
#    g1 = g1.rotate(theta*180/np.pi)
#    g1s = g1.supercell(2) # supercell
#    g1s.z += dz
#    g1s.x += shift[0] # shift upper layer
#    g1s.y += shift[1] # shift upper layer
#    g1s.xyz2r() # update
#    g1.a1 = g.a1
#    g1.a2 = g.a2
#    rs = sculpt.retain_unit_cell(g1s.r,g.a1,g.a2,g.a3,dim=2) # get positions
#  else: # do not rotate
#    rs = np.array(g1.r) # same coordinates
#    rs[:,2] = 1.0 # set as one
#  g1.r = np.concatenate([rs,g.r])
# 
#  g1.r2xyz() # update
#  g1.real2fractional() # update fractional coordinates 
#  if center=="AB/BA": pass # do nothing 
#  elif center=="AA": 
#    g1.frac_x = (g1.frac_x)%1 # to the unit cell
#    g1.fractional2real()
#  elif center=="AB": 
#    g1.frac_x = (g1.frac_x)%1 # to the unit cell
#    g1.frac_y = (g1.frac_y)%1 # to the unit cell
#    g1.frac_y += 0.5  # to the unit cell
#    g1.frac_x = (g1.frac_x)%1 # to the unit cell
#    g1.frac_y = (g1.frac_y)%1 # to the unit cell
#    g1.frac_x -= 1./3.
#    g1.frac_y -= 1./3.
#    g1.frac_x = (g1.frac_x)%1 # to the unit cell
#    g1.frac_y = (g1.frac_y)%1 # to the unit cell
#    g1.fractional2real()
#  else: raise
#  if sublattice: # recover the sublattice
#    g1.has_sublattice = True # say that it has
#    sl = []
#    for r in g1.r: # loop over positions
#      if np.abs(r[2]-1.5)<0.01: # upper layer
#        if r[2]-1.5>0.0: sl.append(-1.) # A sublattice
#        else: sl.append(1.) # B sublattice
#      elif np.abs(r[2]+1.5)<0.01: # lower layer
#        if r[2]+1.5>0.0: sl.append(-1.) # A sublattice
#        else: sl.append(1.) # B sublattice
#    g1.z = np.round(g1.z,2) # delete the small shift
#    g1.xyz2r() # update coordinates
#    g1.sublattice = np.array(sl) # store sublattice
#  g1 = sculpt.rotate_a2b(g1,g1.a1,np.array([1.,0.,0.])) # rotate
#  g1.get_fractional() # get fractional coordinates 
#  return g1


def twisted_layer_cell(g):
  """The unit cell of one layer on which a twisted multilayer is built:
  the cell of the hexagonal lattice g with its two lattice vectors of
  equal length, a1 along x and a2 at -60 degrees, so that a1 x a2 is along
  -z. The commensurate supercell of the builders,

      A1 = m0 a1 + (m0+r) a2        A2 = -(m0+r) a1 + (2 m0+r) a2

  goes with this pair and with the clockwise rotation of rotate_layer: A1
  is theta/2 beyond the bisector of a1 and a2, with theta the twist angle,
  and (m0+r) a1 + m0 a2 is theta/2 before it, so the rotation by theta
  brings the second vector onto the first and the rotated layer has the
  same cell. On the pair with a1 x a2 along +z the same supercell and
  rotation give a layer that is not periodic. The builders give the
  finished cell right-handed lattice vectors at the end
  (right_handed_twisted_cell)."""
  from . import supercell as supercelltk
  # the orientation is relative to the pair of g, right-handed or not
  s = 1 if np.cross(g.a1,g.a2)[2]>0. else -1
  return supercelltk.target_angle_volume(g,angle=1./3.,volume=1,
          orientation=-s)


def right_handed_twisted_cell(g):
  """Give the finished twisted cell g right-handed lattice vectors, in
  place, and return it. The builders end with a1 along x and a2 at -60
  degrees, and a1 - a2 is at +60 degrees with the same length. So the
  lattice vectors become a1 and a1 - a2, with a1 x a2 along +z. The
  crystal and the order of the sites stay as they are: each site is only
  moved by a lattice vector into the new cell, with the window of
  rotate_layer, so that every first neighbor is again in a neighboring
  cell. h.get_chern() then has on the twisted cell the sign that it has
  on the primitive cell of a layer."""
  if np.cross(g.a1,g.a2)[2]<0.:
      g.a2 = g.a1 - g.a2
      g.get_fractional() # in the new cell
      d0 = 0.00234231421 - 0.5 # the window of sculpt.sites_in_unit_cell
      f1 = g.frac_x - np.floor(g.frac_x - d0) # between d0 and d0+1
      f2 = g.frac_y - np.floor(g.frac_y - d0)
      g.x = f1*g.a1[0] + f2*g.a2[0]
      g.y = f1*g.a1[1] + f2*g.a2[1]
      g.xyz2r() # update, z stays
      g.get_fractional() # of the positions as they are now
  return g


def sixty_degree_layer_cell(g):
  """The unit cell of the hexagonal layer g with its two lattice vectors at
  60 degrees and a1 x a2 along -z, the pair that the commensurate supercell
  of the twisted multilayers is written for (see twisted_layer_cell).
  Unlike twisted_layer_cell it does not rotate the layer. A layer whose
  lattice vectors do not have equal length and 60 or 120 degrees between
  them is refused, up to the rounding of vectors read from a file"""
  l1,l2 = np.linalg.norm(g.a1),np.linalg.norm(g.a2)
  cos = g.a1.dot(g.a2)/(l1*l2)
  if abs(l1/l2-1.)>1e-3 or abs(abs(cos)-0.5)>1e-3:
      raise ValueError("a twisted multilayer needs hexagonal layers, with "
              "lattice vectors of equal length at 60 or 120 degrees, and "
              "this layer has lengths "+str(np.round(l1,6))+" and "
              +str(np.round(l2,6))+" at "
              +str(np.round(np.degrees(np.arccos(cos)),4))+" degrees")
  # first a right-handed pair at 120 degrees, as rows on a1 and a2
  m = np.identity(3,dtype=int)
  if cos>0.: m[0] = m[0] - m[1] # a1 - a2 is at 120 degrees from a2
  if np.cross(g.a1,g.a2)[2]<0.: m[[0,1]] = m[[1,0]] # left-handed
  m[0] = -m[0] # and then the pair at 60 degrees
  return geometry.non_orthogonal_supercell(g,m=m)


def require_one_lattice(gs):
  """Raise unless the layers gs of a twisted multilayer have the same
  lattice, in any choice of its unit cell and up to the rounding of vectors
  read from a file. The commensurate cell is made of the lattice vectors of
  the layers, so layers of two lattices have no common one"""
  cells = [np.array([g.a1,g.a2])[:,:2] for g in gs]
  for (i,a) in enumerate(cells):
    m = a@np.linalg.inv(cells[0]) # in units of the vectors of the first layer
    if np.max(np.abs(m-np.round(m)))>1e-3 or abs(abs(np.linalg.det(m))-1.)>1e-3:
      raise ValueError("a twisted multilayer needs layers with the same "
              "lattice before the twist, and the lattice vectors of the "
              "layer "+str(i)+" are a1="+str(np.round(a[0],4).tolist())
              +" and a2="+str(np.round(a[1],4).tolist())+", while the ones "
              "of the layer 0 are a1="+str(np.round(cells[0][0],4).tolist())
              +" and a2="+str(np.round(cells[0][1],4).tolist()))


def twisted_supercell(g,m0=3,r=1):
  """Return the supercell for a twisted system"""
  g = g.copy() # the geometry of the caller keeps its sublattice
  g.has_sublattice = False # no sublattice
  g = sixty_degree_layer_cell(g)
  theta = np.arccos((3.*m0**2+3*m0*r+r**2/2.)/(3.*m0**2+3*m0*r+r**2))
  print("Theta",theta*180.0/np.pi)
  nsuper = [[m0,m0+r,0],[-m0-r,2*m0+r,0],[0,0,1]]
  g = geometry.non_orthogonal_supercell(g,m=nsuper)
  return g




def twisted_multilayer(m0=3,rotate=True,shift=None,
  sublattice=True,r=1,rot=[1,1,0,0],g=None,dz=None):
  """Return the geometry for twisted multilayer graphene. The layers
  with rot=1 are rotated clockwise by the twist angle. The cell has two
  lattice vectors of equal length, a1 along x and a2 at +60 degrees, so
  it is right-handed. shift is one pair per layer, in units of the
  lattice vectors of the layer cell (twisted_layer_cell)"""
  if g is None: g = geometry.honeycomb_lattice() # default is honeycomb
  if dz is None: # width + an (arbitrary) distance of 3
      dz = np.max(g.r[:,2]) - np.min(g.r[:,2]) + 3. # distance
  else: g = geometry.get_geometry(g) # get the geometry
#  g.has_sublattice = False # no sublattice
  g = twisted_layer_cell(g) # the layer cell the supercell is written for
  g0 = g.copy() # copy geometry
  theta = np.arccos((3.*m0**2+3*m0*r+r**2/2.)/(3.*m0**2+3*m0*r+r**2))
  if shift is None:
      shift = [[0.,0.] for r in rot] # initialize
  print("Theta",theta*180.0/np.pi)
  nsuper = [[m0,m0+r,0],[-m0-r,2*m0+r,0],[0,0,1]]
  g = geometry.non_orthogonal_supercell(g,m=nsuper)
  if rotate: # rotate one of the layers
    gs = [] # empty list with geometries
    ii = 0
    for i in rot: # loop
        if i!=0 and i!=1: # nope
            raise ValueError("the rotation list can only contain 0 for an "
                    "unrotated layer and 1 for a rotated one")
        dr = shift[ii][0]*g0.a1 + shift[ii][1]*g0.a2 # shift geometry
        dr = dr + np.array([0.,0.,dz*(ii-len(rot)/2.+.5)]) # shift layer
        gs.append(rotate_layer(g,i*theta,dr=dr))
      #  gs.append(g.copy())
        ii += 1 # increase counter
  else:
      raise NotImplementedError("twisted_multilayer is only implemented with "
              "rotate=True")
#  g.r = np.concatenate([g1.r,g.r,g2.r]).copy()
  g.r = np.concatenate([gi.r for gi in gs]).copy() # all the positions
  sculpt.join_atoms_names(g,gs)
  if g.has_sublattice:
    g.sublattice = np.concatenate([gi.sublattice for gi in gs]).copy() 
#  g.r = np.concatenate([g2.r,g.r]).copy()
 # g.r = g1.r
  g.r2xyz() # update
  g.real2fractional() # update fractional coordinates 
  g = sculpt.rotate_a2b(g,g.a1,np.array([1.,0.,0.])) # rotate
  g.get_fractional() # get fractional coordinates
  g = right_handed_twisted_cell(g) # a1 x a2 along +z, the same crystal
  return g









def twisted_trilayer(m0=3,**kwargs):
  """Geometry of a twisted trilayer, with the middle layer rotated
  - m0 determines the supercell and twist, as in twisted_bilayer
  """
  return twisted_multilayer(m0=m0,rot=[0,1,0],**kwargs)


def generalized_twisted_multilayer(m0=3,rotate=True,shift=[0.,0.],
  sublattice=True,r=1,rot=[1,1,0,0],gf=None,dz=3.0):
  """Return the geometry of a twisted multilayer with a different
  geometry in every layer
  - gf is the list of the unit cells of the layers, one per entry of rot,
    the honeycomb lattice in every layer by default. All of them have the
    same lattice, in any choice of its unit cell
  - rot is 1 for a rotated layer and 0 for an unrotated one
  """
  if gf is None: # graphene in every layer
      gf = [geometry.honeycomb_lattice() for i in rot]
  if len(gf)!=len(rot):
      raise ValueError("gf has "+str(len(gf))+" geometries and rot "
              +str(len(rot))+" layers; give one geometry per layer")
  require_one_lattice([sixty_degree_layer_cell(g) for g in gf])
  theta = np.arccos((3.*m0**2+3*m0*r+r**2/2.)/(3.*m0**2+3*m0*r+r**2))
  if rotate: # rotate one of the layers
    gs = [] # empty list with geometries
    ii = 0
    for i in rot: # loop
        g = gf[ii] # get the geometry
        g = twisted_supercell(g,m0=m0,r=r) # get the twisted supercell
        if i!=0 and i!=1: # nope
            raise ValueError("the rotation list can only contain 0 for an "
                    "unrotated layer and 1 for a rotated one")
        gs.append(rotate_layer(g,i*theta,dr=[0.,0.,dz*(ii-len(rot)/2.+.5)]))
        ii += 1 # increase counter
  else:
      raise NotImplementedError("generalized_twisted_multilayer is only "
              "implemented with rotate=True")
#  g.r = np.concatenate([g1.r,g.r,g2.r]).copy()
  g.r = np.concatenate([gi.r for gi in gs]).copy() # all the positions
  sculpt.join_atoms_names(g,gs)
#  g.r = np.concatenate([g2.r,g.r]).copy()
 # g.r = g1.r
  g.r2xyz() # update
  g.real2fractional() # update fractional coordinates 
  g = sculpt.rotate_a2b(g,g.a1,np.array([1.,0.,0.])) # rotate
  g.get_fractional() # get fractional coordinates
  g = right_handed_twisted_cell(g) # a1 x a2 along +z, the same crystal
  return g






def rotate_layer(g,theta,dr=[0.,0.,0.]):
    """Rotate a layer clockwise by theta (in radians) about the origin,
    keeping the unit cell of g. The rotated layer is periodic in that
    cell when g is the supercell of twisted_layer_cell"""
    g1 = g.copy() # copy geometry
    g1 = g1.rotate(theta*180/np.pi)
    g1s = g1.supercell(2) # supercell
#    g1.a1 = g.a1.copy()
#    g1.a2 = g.a2.copy()
    inuc = sculpt.sites_in_unit_cell(g1s.r,g.a1,g.a2,g.a3,dim=2)
    g1.r = g1s.r[inuc==1.]
    if g1.has_sublattice:
        g1.sublattice = g1s.sublattice[inuc==1.]
    sculpt.keep_atoms_names(g1s,g1,np.flatnonzero(inuc==1.))
#    g1.r = sculpt.retain_unit_cell(g1s.r,g.a1,g.a2,g.a3,dim=2) # get positions
    g1.r2xyz() # update
    g1.x += dr[0] # shift upper layer
    g1.y += dr[1] # shift upper layer
    g1.z += dr[2] # shift upper layer
    g1.xyz2r() # update
    return g1 # return the geometry

def multilayer_graphene(l=[0],dz=3.0):
    """Return a multilayer graphene geometry with the stacking l, as [0,1]
    or "AB", and the layers at a distance dz. The sublattice labels are the
    ones of multilayer(), so two atoms on top of each other in neighboring
    layers have opposite labels in every stacking"""
    g = geometry.honeycomb_lattice() # get a honeycomb lattice
    dr = g.r[0] - g.r[1] # distance
    return multilayer(g,l=l,dr=dr,dz=[0.,0.,dz])


def multilayer(g,l=[0],dr=[1.,0.,0.],dz=[0.,0.,1.]):
    """Return a multilayer geometry, with the layer i at l[i]*dr + i*dz.

    The first layer has the sublattice labels of g. A layer has the labels
    of the one below, or the opposite ones when its atoms are right above
    atoms of the same sublattice, so that a vertical hopping always joins
    opposite sublattices. With three sublattices or more, labeled by an
    index, every layer has the labels of g"""
    if type(l)==str: # if it is a string, make the replacement
        l = l.replace("A","0")
        l = l.replace("B","1")
        l = l.replace("C","2")
        l = [int(il) for il in l] # transform to numbers
    dr = np.array(dr) # to array
    dz = np.array(dz) # to array
    ss = [] # list for the sublattice
    rs = [] # list for the positions
    ii = 0 # start
    sign = 1 # of the sublattice labels of the layer
    for il in l: # loop over layers
        if g.has_sublattice:
            # the index 0,1,2,... of three sublattices or more has no sign
            if ii>0 and g.sublattice_number==2 and \
                    repeats_sublattice(g,(il-l[ii-1])*dr): sign = -sign
            for (ri,si) in zip(g.r,g.sublattice): # loop over positions
                rs.append(ri + dr*il + ii*dz) # add position
                ss.append(si*sign) # add sublattice
        else:
            for ri in g.r: # loop over positions
                rs.append(ri + dr*il + ii*dz) # add position
        ii += 1
    go = g.copy()
    go.r = np.array(rs)
    if g.has_sublattice: go.sublattice = np.array(ss)
    sculpt.join_atoms_names(go,[g]*len(l))
    go.r2xyz()
    sculpt.drop_fractional(go) # the ones of a single layer
    go.center()
    go = sculpt.rotate_a2b(go,go.a1,np.array([1.,0.,0.]))
    return go



def repeats_sublattice(g,d,tol=1e-4):
    """Whether the in-plane part of the shift d takes every site of g on top
    of a site of the same sublattice, in any unit cell"""
    a = np.array([g.a1,g.a2,g.a3][:g.dimensionality]) # lattice vectors
    d = np.array([d[0],d[1],0.])
    dr = (np.array(g.r) + d)[:,None,:] - np.array(g.r)[None,:,:]
    if len(a)>0: dr = dr - np.round(dr@np.linalg.pinv(a))@a # closest image
    s = np.array(g.sublattice)
    same = (np.linalg.norm(dr,axis=2)<tol) & (s[:,None]==s[None,:])
    return bool(np.all(np.any(same,axis=1)))



def mismatched_lattice(n1=5,n2=4,g=None):
    if g is None: g = geometry.honeycomb_lattice()
    g1 = g.supercell(n1) # graphene
    g2 = g.supercell(n2) # BN
    g1.z += 1.5 # shift
    g2.z -= 1.5 # shift
    g1.xyz2r() # update
    g2.xyz2r() # update
    
    gn = g1.copy() # new geometry
    if g.has_sublattice: 
        gn.sublattice = np.concatenate([g1.sublattice,g2.sublattice])
    scale = n1/n2 # scale
    g2.x *= scale # scale
    g2.y *= scale # scale
    g2.xyz2r() # update
    gn.r = np.concatenate([g1.r,g2.r]) # concatenate
    sculpt.join_atoms_names(gn,[g1,g2])
    gn.r2xyz() # update
    gn.get_fractional() # update fractional coordinates
    return gn # get geometry



def twisted_multimultilayer(m0=3,
  r=1,rot=[1,0],
  g=None,dz=3.0):
  """Return the geometry for twisted multimultilayer graphene. g is the list
  of the unit cells of the layers, or multilayers, one per entry of rot,
  all with the same lattice, in any choice of its unit cell"""
  if g is None: # nothing provided, assume twisted bilayer
    g = [] # empty list
    for i in rot:
      gi = geometry.honeycomb_lattice() # default is honeycomb
      g.append(gi) # store geometry
  g = [sixty_degree_layer_cell(gi) for gi in g]
  require_one_lattice(g)
  # define the rotation angle
  theta = np.arccos((3.*m0**2+3*m0*r+r**2/2.)/(3.*m0**2+3*m0*r+r**2))
  print("Theta",theta*180.0/np.pi)
  # supercell used
  nsuper = [[m0,m0+r,0],[-m0-r,2*m0+r,0],[0,0,1]]
  gs = [] # empty list
  if len(rot)!=len(g): # inconsistency
      raise ValueError("the rotation list and the list of geometries must "
              "have the same length, one rotation per layer")
  zshift= 0.0 # initial shift
  for (irot,gi) in zip(rot,g): # loop
    dzi = np.max(gi.z)-np.min(gi.z) # width of this layer
    gi = geometry.non_orthogonal_supercell(gi,m=nsuper)
    gi.r[:,2] -= np.min(gi.r[:,2]) # lowest layer in zero
    gi.r2xyz() # update
    gcell = gi # unrotated supercell, its lattice vectors are the cell
    if irot!=0 and irot!=1: # nope
        raise ValueError("the rotation list can only contain 0 for an "
                "unrotated layer and 1 for a rotated one")
    gs.append(rotate_layer(gi,irot*theta,dr=[0.,0.,zshift]))
    zshift = zshift + dzi + dz
  # now create the final geometry object
  del g # remove that list
  g = gs[0].copy() # overwrite g
  # rotate_layer turns the lattice vectors of a rotated layer too, while
  # its sites are folded back into the unrotated cell, so the cell is
  # taken from an unrotated supercell
  g.a1,g.a2,g.a3 = gcell.a1.copy(),gcell.a2.copy(),gcell.a3.copy()
  g.r = np.concatenate([gi.r for gi in gs]).copy() # all the positions
  sculpt.join_atoms_names(g,gs)
  join_sublattices(g,gs)
  g.r2xyz() # update
  g.real2fractional() # update fractional coordinates 
  g = sculpt.rotate_a2b(g,g.a1,np.array([1.,0.,0.])) # rotate
  g.get_fractional() # get fractional coordinates
  g = right_handed_twisted_cell(g) # a1 x a2 along +z, the same crystal
  g.data["angle_degrees"] = theta*180.0/np.pi # store the angle of the geometry
  return g



def parse_twisted_multimultilayer(name,n=3):
    """Given a name for a multilayer, return the geometry"""
    # name is two element list
    # second element is the list with aligned stacking
    # thirs element determines whether if they are rotated
    gs = [] # empty list
    for ni in name[0]: # loop over names of the layers
            if ni in ["","A"]: gi = multilayer_graphene(l=[0]) # normal honeycomb
            elif ni=="AA": gi = multilayer_graphene(l=[0,0]) 
            elif ni=="AB": gi = multilayer_graphene(l=[0,1]) 
            elif ni=="BA": gi = multilayer_graphene(l=[1,0]) 
            elif ni=="ABC": gi = multilayer_graphene(l=[0,1,2]) 
            elif ni=="ABAB": gi = multilayer_graphene(l=[0,1,0,1]) 
            elif ni=="ABBA": gi = multilayer_graphene(l=[0,1,1,0]) 
            else:
                raise ValueError("unknown stacking name; the accepted ones "
                        "are '', 'A', 'AA', 'AB', 'BA', 'ABC', 'ABAB' and "
                        "'ABBA'")
            gs.append(gi) # store
    rot = name[1] # rotations
    return twisted_multimultilayer(rot=rot,g=gs,m0=n)



def multilayer_codes(n=3):
    """Return all the codes for aligned multilayers
    up to n layers"""
    out = []
    import itertools 
    for i in range(n): # loop over layer numbers
        o = list(itertools.product('ABC', repeat=i))
        o = ["A"+"".join(io) for io in o]
        out += o
    return out





