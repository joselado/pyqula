import itertools
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order


def get_sublattice(rs,tol=1e-1,vectors=None):
  """Two-color the sites rs, returning a list of +1 and -1

  Two sites are bonded when their squared distance lies between 1-tol and
  1+tol. vectors are the lattice vectors of the periodic directions (none
  for a finite geometry). Every connected part of the cell is colored
  first, its lowest-index site on +1, as the lattice builders do. The
  bonds to the neighboring cells then fix the relative sign of parts that
  no bond inside the cell joins, so that the coloring is the one of the
  infinite lattice; the part with the lowest site keeps its sign. When
  those bonds cannot all join opposite colors (a supercell of odd period
  along a periodic direction, which does not fit the two-coloring), the
  parts they join keep their own sign. A ValueError is raised for a site
  with no bond (in a cell of more than one site) and for a part that is
  not bipartite."""
  rs = np.array(rs,dtype=float)
  n = len(rs)
  if n==1: return [1] # a single site, nothing to color
  if vectors is None: vectors = np.zeros((0,3))
  vectors = np.array(vectors,dtype=float).reshape(-1,3)
  pairs = cKDTree(rs).query_pairs(np.sqrt(1.+tol),output_type="ndarray")
  pairs = pairs.reshape(-1,2)
  d2 = np.sum((rs[pairs[:,0]]-rs[pairs[:,1]])**2,axis=1)
  pairs = pairs[(d2>1.-tol)&(d2<1.+tol)] # first neighbors
  ib = np.ones(len(pairs))
  A = coo_matrix((ib,(pairs[:,0],pairs[:,1])),shape=(n,n)).tocsr()
  A = A + A.T # symmetric adjacency matrix
  ncomp,label = connected_components(A,directed=False)
  if ncomp>1: across = boundary_bonds(rs,vectors,tol) # to the other cells
  else: across = np.zeros((0,2),dtype=int) # one part, nothing to fix
  nb = np.diff(A.indptr) + np.bincount(across[:,0],minlength=n)
  if np.any(nb==0):
      i = int(np.nonzero(nb==0)[0][0])
      where = "of the cell" if len(vectors)==0 else "of the lattice"
      raise ValueError("get_sublattice needs every site bonded to another "
        +"one "+where+" at distance 1 (squared distance within tol="
        +str(tol)+" of 1), and site "+str(i)+" has no such neighbor. "
        +"Rescale the geometry to unit bond length or give the "
        +"sublattice explicitly")
  roots = [int(np.nonzero(label==c)[0][0]) for c in range(ncomp)]
  order = np.argsort(roots) # the parts by their lowest site
  label = np.argsort(order)[label] # part 0 holds site 0, and so on
  roots = [roots[c] for c in order]
  sub = np.zeros(n,dtype=int)
  for c in range(ncomp): # color each connected part
      root = roots[c] # lowest-index site
      bfs,pred = breadth_first_order(A,root,directed=False)
      sub[root] = 1
      for i in bfs[1:]: sub[i] = -sub[pred[i]] # opposite to its parent
  bad = sub[pairs[:,0]]==sub[pairs[:,1]]
  if np.any(bad):
      (i,j) = pairs[np.nonzero(bad)[0][0]]
      raise ValueError("get_sublattice needs a bipartite lattice, and "
        +"sites "+str(int(i))+" and "+str(int(j))+" are first neighbors "
        +"on the same sublattice, so the bonds of the cell close an odd "
        +"loop. Give the sublattice explicitly")
  if len(across)>0:
      sub = sub*part_signs(sub,label,ncomp,across)[label]
  return [int(s) for s in sub]


def boundary_bonds(rs,vectors,tol):
  """The pairs (i,j) of sites at unit distance once site j is moved to
  another cell, R = n1*a1 + n2*a2 + ..., with R not zero"""
  if len(vectors)==0: return np.zeros((0,2),dtype=int)
  dmax = np.sqrt(1.+tol) # the longest bond
  P = np.linalg.pinv(vectors) # r @ P are the coordinates along the vectors
  f = rs@P
  # the farthest cell a bond can reach along each vector, for sites that
  # need not lie inside the cell
  reach = np.ceil(np.ptp(f,axis=0) + dmax*np.linalg.norm(P,axis=0))
  ranges = [range(-int(m),int(m)+1) for m in reach]
  tree = cKDTree(rs)
  out = []
  for ns in itertools.product(*ranges):
      if not any(ns): continue # the cell itself
      R = np.array(ns)@vectors
      d = tree.sparse_distance_matrix(cKDTree(rs+R),dmax,
                                      output_type="ndarray")
      d = d[d["v"]**2>1.-tol] # first neighbors
      out.append(np.array([d["i"],d["j"]]).T)
  if len(out)==0: return np.zeros((0,2),dtype=int)
  return np.concatenate(out).reshape(-1,2).astype(int)


def part_signs(sub,label,ncomp,across):
  """The sign of each connected part of the cell that makes every bond
  (i,j) to a neighboring cell join opposite colors. Parts that these
  bonds join form a group; the part of the group with the lowest site
  keeps its sign. A group whose bonds cannot all join opposite colors
  keeps the sign of every part"""
  links = [[] for c in range(ncomp)] # (other part, relative sign)
  for (i,j) in across:
      # the bond joins opposite colors when s_ci*s_cj = -sub[i]*sub[j]
      links[label[i]].append((label[j],-sub[i]*sub[j]))
  s = np.zeros(ncomp,dtype=int)
  for c0 in range(ncomp): # parts in the order of their lowest site
      if s[c0]!=0: continue # already in a group
      s[c0] = 1
      group = [c0]
      queue = [c0]
      while queue: # breadth-first search over the parts
          c = queue.pop(0)
          for (d,p) in links[c]:
              if s[d]==0:
                  s[d] = p*s[c]
                  group.append(d)
                  queue.append(d)
      fits = all(s[d]==p*s[c] for c in group for (d,p) in links[c])
      if not fits: s[group] = 1 # frustrated, keep the in-cell signs
  return s


def join_sublattices(go,gs):
  """Give the sites of go, those of the geometries gs one after the other,
  their sublattice labels. go has no sublattice if a geometry has no label
  per site, or if the numbers of sublattices differ, since the labels are
  the signs +1 and -1 of two sublattices and the index 0,1,2,... of three
  or more"""
  labels = [getattr(g,"sublattice",[]) if g.has_sublattice else [] for g in gs]
  labeled = all([len(s)==len(g.r) for (s,g) in zip(labels,gs)])
  numbers = set([g.sublattice_number for g in gs])
  go.has_sublattice = labeled and len(numbers)==1
  if go.has_sublattice:
      go.sublattice = np.concatenate(labels)
      go.sublattice_number = numbers.pop()
  else: # not the labels of the first geometry only
      if hasattr(go,"sublattice"): del go.sublattice
      go.sublattice_number = 2 # that of a new geometry
