# generates diffeent types of klist

from . import filewrite
import numpy as np
import scipy.linalg as lg
from . import geometry
from numba import jit

def get_klist(g,ns,nk=100,write=None):
    """Return a klist from a list of names"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    # generate dictionary
    kdict = dict()
    kdict["G"] = [0.,0.,0.]
    if np.abs(g.a1.dot(g.a2))<0.001: # square lattice
      kdict["X"] = [0.5,0.,0.]
      kdict["Y"] = [0.,0.5,0.]
      kdict["M"] = [0.5,0.5,0.]
    else: # triangular lattice
      angle = py_ang(g.a1,g.a2) # angle between vectors
      kdict["M1"] = [1./2.,1./2.,0.]
      kdict["M2"] = [0.,1./2.,0.]
      kdict["M3"] = [1./2.,0.,0.]
      if np.abs(angle - np.pi*2./3.)<0.001: # first type
        kdict["K"] = [1./3.,1./3.,0.]
        kdict["K'"] = [2./3.,2./3.,0.]
        kdict["M"] = [1./2.,0.,0.]
      else: # second type
        kdict["K"] = [1./3.,-1./3.,0.]
        kdict["K'"] = [2./3.,-2./3.,0.]
        kdict["M"] = [1./2.,0.,0.]
    # create the different vertex
    kv = np.array([kdict[n] for n in ns]) # get the different ones
    # create the different k-points
    ks = [] # empty list
    kinds = [0] # initial one
    for i in range(len(ns)-1): # loop over vertex
        kn = kv[i+1]-kv[i] # vector linking the two
        k0 = kv[i] # first vector
        knorm = np.sqrt(kn.dot(kn)) # norm
        nki = int(nk*knorm) # number of points
        kinds.append(kinds[-1]+nki) # index of the next vertex
        dk = np.linspace(0.,1.,nki,endpoint=False) # create increment
        for ik in dk:
            ks.append(k0 + ik*kn) # new vector
    ks.append(kv[len(ns)-1]) # last one
    if write:
        fbl = open("BANDLINES.OUT","w")
        for i in range(len(ns)):
            fbl.write(str(kinds[i])+" "+ns[i]+"\n")
        fbl.close()
    return ks # return vector





def py_ang(v1, v2):
  """ Returns the angle in radians between vectors 'v1' and 'v2'    """
  v1,v2 = v1.real,v2.real
  cosang = np.dot(v1, v2)
  sinang = lg.norm(np.cross(v1, v2))
  return np.arctan2(sinang, cosang)







def _path_through(nodes,labels,nk=400,write=None):
  """Return a k-path visiting a list of high symmetry points, in reduced
  coordinates, with roughly nk points in total distributed proportionally
  to the length of each segment. Also writes KPOINTS_BANDS.OUT and
  BANDLINES.OUT, like the other branches of default_kpath do, unless
  write=False."""
  write = filewrite.resolve(write,True) # the call, else the global switch
  nodes = [np.array(n,dtype=np.float64) for n in nodes]
  ds = [np.linalg.norm(nodes[i+1]-nodes[i]) for i in range(len(nodes)-1)]
  dtot = sum(ds)
  ns = [max(int(round(nk*d/dtot)),1) for d in ds] # points per segment
  kout = [] ; marks = [] # k-points and the index of each high symmetry point
  for i in range(len(ds)): # loop over segments
      marks.append(len(kout)) # this node starts here
      for j in range(ns[i]): # points of this segment, excluding the end
          kout.append(nodes[i] + (nodes[i+1]-nodes[i])*j/ns[i])
  marks.append(len(kout)) # the last node
  kout.append(nodes[-1].copy()) # close the path
  if not write: return kout
  fk = open("KPOINTS_BANDS.OUT","w")
  for k in kout: fk.write(str(k[0])+"   "+str(k[1])+"   "+str(k[2])+"\n")
  fk.close()
  fbl = open("BANDLINES.OUT","w")
  for (m,l) in zip(marks,labels): fbl.write(str(m)+"   "+l+"\n")
  fbl.close()
  return kout


def default_kpath(g,nk=400,write=None):
  """Default k-path of a geometry. In 2d and 3d it also writes
  KPOINTS_BANDS.OUT and BANDLINES.OUT, unless write=False"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if g.dimensionality==0: return [0.] # return gamma point
  elif g.dimensionality==1: 
    return [np.array([k,0,0]) for k in np.linspace(0,1,nk)] # normal path
  elif g.dimensionality==3:
    # the 2d branch below builds its path out of b1/b2 only, so it stays in
    # the k3=0 plane; used for a 3d lattice it silently reports a planar
    # cut instead of the band structure (a simple cubic lattice came out
    # with a band minimum of -2t instead of -6t). Walk the standard
    # simple-cubic path instead, in reduced coordinates:
    # Gamma - X - M - Gamma - R
    nodes = [np.array([0.,0.,0.]),np.array([.5,0.,0.]),
             np.array([.5,.5,0.]),np.array([0.,0.,0.]),
             np.array([.5,.5,.5])]
    labels = ["\\Gamma","X","M","\\Gamma","R"]
    return _path_through(nodes,labels,nk=nk,write=write)
  elif g.dimensionality > 1:
    b1 = np.array([1.,0.,0.])
    b2 = np.array([0.,1.,0.])
    (G1,G2) = geometry.get_reciprocal2d(g.a1,g.a2)
    bm = b1 + b2 # wave-vector along M
    angle = py_ang(g.a1,g.a2) # angle between vectors
    if np.abs(angle - np.pi*2./3.)<0.001:  
      bm = np.array([1.,1.,0.]) # temporal fix
#    else np.abs(angle - np.pi*2./6.):  
    else:
      bm = np.array([1.,-1.,0.]) # temporal fix
#    print("Path along",bm)
#    b2 = np.array([.5,np.sqrt(3)/2])
#    b2 = np.array([0.,-1.])
    k = np.array([0.,0.,0.]) # old kpoint
    kout= []
    for i in range(nk):
      k += bm /(nk) # move kpoint 
      kout.append(k.copy()) # store in array
    if not write: return kout
    fk = open("KPOINTS_BANDS.OUT","w")
    for k in kout: fk.write(str(k[0])+"   "+str(k[1])+"\n    ")
    fk.close()
    # write bandlines
    fbl = open("BANDLINES.OUT","w")
    if np.abs(g.a1.dot(g.a2))<0.001: # square lattice
      fbl.write("0   \\Gamma\n")
      fbl.write(str(nk/2)+"   M\n")
      fbl.write(str(nk)+"   \\Gamma\n")

    else: # triangular lattice
      fbl.write("0   \\Gamma\n")
      fbl.write(str(nk/3)+"   K\n")
      fbl.write(str(nk/2)+"   M\n")
      fbl.write(str(2*nk/3)+"   K'\n")
      fbl.write(str(nk)+"   \\Gamma\n")
    fbl.close()
    return kout


default = default_kpath # for compatibility

# def full_bz(g)


# def gmxg(nk=100):



def gen_default(k):
  """ Return a function which generates the path"""
  b1 = np.array([1.,0.])
  b2 = np.array([0.,1.])
  return k*(b1+b2) # return kpoint 


def path_GKMKG(g,nk):
  """Generate a path G-K-M-K'-G"""
  a1 = g.a1 # vector
  a2 = g.a2 # vector
  raise NotImplementedError("path_GKMKG is not implemented; use the labelled "
          "k-path machinery in kpointstk instead")



def write_klist(kl,output_file="klist.in"):
  """ Writes a set of 2D kpoints in a file"""
  fk = open(output_file,"w")  
  fk.write(str(len(kl))+"\n") # number of kpoints
  for k in kl:
    fk.write(str(k[0])+"   "+str(k[1])+"\n    ")
  fk.close()


def custom_klist(kp = None,nk=100,write=None,scale=True):
  write = filewrite.resolve(write,True) # the call, else the global switch
  if kp==None:
    kp = [[0.,0.,0.],[.5,.0,0.],[.5,.5,0.],[.0,.0,0.]]  # define points
  kp = [np.array(k) for k in kp] # convert to arrays
  ks = [] # empty list of kpoints
  for i in range(len(kp)-1): # loop over pairs
    dk = kp[i+1] - kp[i]
    kk = np.sqrt(dk.dot(dk)) # norm of the vector
    if scale:
      steps = np.linspace(0.,1.,int(nk*kk),endpoint=False) # number of points
    else:
      steps = np.linspace(0.,1.,nk,endpoint=False) # number of points
    for s in steps:
      ks += [kp[i] + dk*s] # add kpoint
  if write:
    write_klist(ks)
  return ks

custom = custom_klist # same function


def kx(g,nk=400,write=None):
  """ Input is geometry"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if g.dimensionality == 2:
    b1 = np.array([1.,0.])
    b2 = np.array([0.,1.])
    k = -b1/2 # old kpoint
    kout= []
    for i in range(nk):
      k += (b1) /(nk) # move kpoint 
      kout.append(k.copy()) # store in array
    if write:
      fk = open("klist.in","w")
      fk.write(str(nk)+"\n") # number of kpoints
      for k in kout: fk.write(str(k[0])+"   "+str(k[1])+"\n    ")
      fk.close()
      # write bandlines
      fbl = open("BANDLINES.OUT","w")
      fbl.write("0   X_1\n")
      fbl.write(str(nk/2)+"   \\Gamma\n")
      fbl.write(str(nk)+"   X_1\n")
      fbl.close()
  return kout # return klist



def tr_path(nk=100,d=20,write=None):
  """ Creates the special path to calculate the Z2 invariant"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  # d is the number of divisions
  w = 1.0/8 # heigh of the path
  ks = [] # initialice list
  dk = 1./nk 
  # full path
  ks += [[il,.5/d] for il in np.arange(-.5-dk,.5/d,dk)] 
  ks += [[.5/d,il] for il in np.arange(.5/d,0-dk,-dk)] 
  ks += [[il,0.-dk] for il in np.arange(.5/d,(d-1)*.5/d,dk)] 
  ks += [[(d-1)*.5/d,il] for il in np.arange(0.-dk,.5/d,dk)] 
  ks += [[il,.5/d] for il in np.arange((d-1)*.5/d,.5+dk,dk)] 
  ks += [[.5+dk,il] for il in np.arange(.5/d,(d-1)*.5/d,dk)] 
  ks2 = [[-k[0],.5-k[1]] for k in ks]
  ks = ks + ks2 # sum the two lists
  if write:
    f = open("klist.in","w")
    f.write(str(len(ks))+"\n") # number of kpoints
    for k in ks:
      f.write(str(k[0]) + "  ")
      f.write(str(k[1]) + "\n")
    f.close()



def tr_klist(nk=100,d=20):
  """ Creates the special path to calculate the Z2 invariant"""
  # d is the number of divisions
  w = 1.0/8 # heigh of the path
  lks = [] # initialice list
  dk = 1./nk 
  # full path
  class ks_class: pass
  ks = ks_class() # create object
  lks += [[il,.5/d] for il in np.arange(-.5-dk,.5/d,dk)] 
  lks += [[.5/d,il] for il in np.arange(.5/d,0-dk,-dk)] 
  lks += [[il,0.-dk] for il in np.arange(.5/d,(d-1)*.5/d,dk)] 
  lks += [[(d-1)*.5/d,il] for il in np.arange(0.-dk,.5/d,dk)] 
  lks += [[il,.5/d] for il in np.arange((d-1)*.5/d,.5+dk,dk)] 
  ks.common = [[.5+dk,il] for il in np.arange(.5/d,(d-1)*.5/d,dk)] 
  lks2 = [[-k[0],.5-k[1]] for k in lks]
  ks.path1 = lks  # first path
  ks.path2 = lks2  # second path
  return ks




def default_v2(g,nk=400,write=None):
  """ Input is geometry"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  if g.dimensionality == 2:
    b1 = np.array([1.,0.])
    b2 = np.array([0.,1.])
    k = np.array([0.,0.]) # old kpoint
    kout= []
    for i in range(nk):
      k += (b1-b2) /(nk) # move kpoint 
      kout.append(k.copy()) # store in array
    if write:
      fk = open("klist.in","w")
      fk.write(str(nk)+"\n") # number of kpoints
      for k in kout: fk.write(str(k[0])+"   "+str(k[1])+"\n    ")
      fk.close()
      # write bandlines
      fbl = open("BANDLINES.OUT","w")
      fbl.write("0   \\Gamma\n")
      fbl.write(str(nk/3)+"   K\n")
      fbl.write(str(nk/2)+"   M\n")
      fbl.write(str(2*nk/3)+"   K'\n")
      fbl.write(str(nk)+"   \\Gamma\n")
      fbl.close()
    return kout # it used to compute the path and return None
  else:
    raise NotImplementedError("default_v2 only knows the honeycomb-like "
            "k-path; use the labelled k-path machinery in kpointstk instead")




def partial_kmesh(d,nk=10,k0=[0.,0.,0.],f=1.0):
    """Return a partial kmesh, centerer around a certain point"""
    ks = kmesh(d,nk=nk) # initial kmesh
    ks = np.array(ks) # convert to array
    kc = [np.mean(ks[:,i]) for i in range(3)] # center
    k0 = np.array(k0) # convert to array
    ks = [k - kc for k in ks] # center in 0,0,0
    ks = np.array(ks)*f # scale
    ks = [k + k0 for k in ks] # redefine
    return np.array(ks) # return kmesh



def kmesh_spacings(kmesh,d=2):
    """The spacing of a kmesh along each of its first d reduced directions.
    The kmesh must be an evenly spaced product grid, n1 x n2 points in any
    order, with at least two distinct values in each direction, as
    kmesh(2,nk=[n1,n2]) or partial_kmesh give; any other set of points has
    no single plaquette, and is refused"""
    ks = np.array(kmesh,dtype=float) # convert to array
    if ks.ndim!=2 or ks.shape[1]<d:
        raise ValueError("a kmesh is an array of kpoints, one row of at "
                "least "+str(d)+" reduced coordinates each, got shape "
                +str(ks.shape))
    remedy = ("; build it with klist.kmesh("+str(d)+",nk=[n1,n2]) or pass "
            "nk= instead")
    idx = [] # index of each point along each direction
    ss = [] # spacing along each direction
    for i in range(d):
        x = ks[:,i]
        tol = 1e-7*(1.+np.max(np.abs(x))) # rounding of the coordinates
        xs = np.sort(x)
        jumps = np.diff(xs)>tol # a new distinct value
        u = xs[np.concatenate([[True],jumps])] # distinct values
        if len(u)<2:
            raise ValueError("this kmesh has a single value of the reduced "
                    "coordinate "+str(i+1)+", so it has no spacing along it"
                    +remedy)
        du = np.diff(u)
        s = (u[-1]-u[0])/(len(u)-1) # spacing
        if not np.allclose(du,s,rtol=1e-6,atol=tol):
            raise ValueError("this kmesh is not evenly spaced along the "
                    "reduced coordinate "+str(i+1)+", with spacings from "
                    +str(np.min(du))+" to "+str(np.max(du))+remedy)
        idx.append(np.round((x-u[0])/s).astype(int))
        ss.append(s)
    n = [int(np.max(j))+1 for j in idx] # points along each direction
    pairs = set(zip(*[j.tolist() for j in idx]))
    if len(pairs)!=len(ks) or len(ks)!=int(np.prod(n)):
        raise ValueError("this kmesh is not a product grid: it has "
                +str(len(ks))+" points, with "+str(len(pairs))+" distinct "
                "ones, on a "+" x ".join(str(m) for m in n)+" grid"+remedy)
    return ss


def infer_kmesh_dk(ks,d=2):
    """Half the spacing of the kmesh along each direction, the step of a
    plaquette that closes on the mesh"""
    return [s/2. for s in kmesh_spacings(ks,d=d)]


def infer_kmesh_density(kmesh,d=2):
    """Given a certain kmesh, the volume per kpoint in reduced
    coordinates, the product of the spacings along each direction"""
    return float(np.prod(kmesh_spacings(kmesh,d=d)))








from .kpointstk.labels import label2k
from .kpointstk.kmesh import kmesh



def get_kpath_labels(g,ks,write=None,**kwargs):
    """Return the k-path through a list of high-symmetry labels.

    The labels resolve to reduced coordinates that need not be neighbours
    in the Brillouin zone (on the honeycomb lattice K = (-1/3,-1/3) and
    M = (1/2,0)), so every point after the first is replaced by its
    periodic replica closest to the one before it, and only then are the
    segments drawn (kpointstk/locate.py, closest_path). A path built by
    hand from the same coordinates skips that step. Also writes
    BANDLINES.OUT, unless write=False."""
    write = filewrite.resolve(write,True) # the call, else the global switch
    kps = [label2k(g,k) for k in ks] # get the kpoints
    from .kpointstk.locate import k2path
    out = k2path(g,kps,**kwargs) # closest path
    if write: 
        from .kpointstk.bandlines import write_bandlines
        write_bandlines(g,out,ks) # write the lines in a file
    return out


def get_kpath(g,kpath=None,**kwargs):
    """Return a kpath"""
    if kpath is None: 
        return np.array(default(g,**kwargs))
    elif type(kpath[0])==str: 
        return np.array(get_kpath_labels(g,kpath,**kwargs))
    else: return np.array(kpath) # assume is a valid list of vectors


def get_qpath(g,qpath=None,nq=None,nq_default=20,write=None):
    """Return the q-path of a routine that scans the momentum of a
    collective mode (magnons, plasmons, excitons).

    qpath is None (the default path), a list of high-symmetry labels, or a
    list of vectors in reduced coordinates. A list of vectors is the
    literal list of q-points when nq is not given, and the vertices of a
    path filled with nq points when it is, so qpath=[[0,0,0],[0.5,0,0]]
    with nq=26 gives 26 points from 0 to 1/2; with nq equal to the number
    of vectors, the vectors are the points. For a default or a labeled
    path, nq is the density of points as in get_kpath, nq_default when
    not given. A default or a labeled path also writes KPOINTS_BANDS.OUT
    and BANDLINES.OUT, as get_kpath does, unless write=False."""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if qpath is not None and type(qpath[0])!=str and nq is not None:
        return interpolate_path(g,qpath,nq)
    if nq is None: nq = nq_default
    return get_kpath(g,qpath,nk=nq,write=write)


def interpolate_path(g,vertices,n):
    """n points along the path through the vertices (reduced coordinates),
    both ends included, spread over the segments in proportion to their
    length in Cartesian momentum, and every vertex on the path"""
    vs = np.array([np.array(v,dtype=float) for v in vertices])
    if n==len(vs): return vs # the vertices are the points
    if len(vs)<2 or n<len(vs):
        raise ValueError("a q-path filled with nq points needs at least two "
                "vertices and nq at least the number of vertices, got "
                +str(len(vs))+" vertices and nq="+str(n))
    bs = [g.b1,g.b2,g.b3] # reciprocal vectors
    def cart(dk): return sum(dk[i]*np.array(bs[i]) for i in range(len(dk)))
    ls = np.array([np.linalg.norm(cart(vs[i+1]-vs[i])) for i in range(len(vs)-1)])
    x = np.concatenate([[0.],np.cumsum(ls)]) # distance of each vertex
    if x[-1]==0.: return np.array([vs[0] for i in range(n)])
    t = np.linspace(0.,x[-1],n) # equally spaced in Cartesian length
    t[np.argmin(np.abs(t[:,None]-x[None,:]),axis=0)] = x # vertices on the path
    out = [] # the points
    for ti in t:
        i = min(np.searchsorted(x,ti,side="right")-1,len(vs)-2) # segment
        s = (ti-x[i])/ls[i] if ls[i]>0. else 0.
        out.append(vs[i] + s*(vs[i+1]-vs[i]))
    return np.array(out)


@jit(nopython=True,cache=True)
def kgrid2d(kxs,kys):
    """Return a list of kvector that create a grid over the inputs"""
    nx = len(kxs)
    ny = len(kys)
    out = np.zeros((nx*ny,3),dtype=float) # create array
    iz = 0 # initialize
    for ix in range(nx):
        x = kxs[ix] # x coordinate
        for iy in range(ny):
            y = kys[iy] # x coordinate
            out[iz,0] = x # store
            out[iz,1] = y # store
            iz += 1 # increase counter
    return out


def int2dims(nsuper):
    """Given a integer or array, return array for all the dimensions"""
    from .algebra import isnumber
    from .checkclass import is_iterable
    if is_iterable(nsuper): return nsuper 
    elif isnumber(nsuper): return [nsuper,nsuper,nsuper]
    else:
      raise TypeError("nsuper must be a number or an iterable of numbers")
