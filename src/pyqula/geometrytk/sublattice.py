import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order


def get_sublattice(rs,tol=1e-1):
  """Two-color the sites rs, returning a list of +1 and -1

  Two sites are bonded when their squared distance lies between 1-tol and
  1+tol, counting only the pairs inside the cell. Every connected part of
  the cell is colored separately, its lowest-index site on +1, as the
  lattice builders do; the relative sign of two parts that no bond joins
  is therefore a convention. A ValueError is raised for a site with no
  bond (in a cell of more than one site) and for a part that is not
  bipartite."""
  rs = np.array(rs,dtype=float)
  n = len(rs)
  if n==1: return [1] # a single site, nothing to color
  pairs = cKDTree(rs).query_pairs(np.sqrt(1.+tol),output_type="ndarray")
  pairs = pairs.reshape(-1,2)
  d2 = np.sum((rs[pairs[:,0]]-rs[pairs[:,1]])**2,axis=1)
  pairs = pairs[(d2>1.-tol)&(d2<1.+tol)] # first neighbors
  ib = np.ones(len(pairs))
  A = coo_matrix((ib,(pairs[:,0],pairs[:,1])),shape=(n,n)).tocsr()
  A = A + A.T # symmetric adjacency matrix
  nb = np.diff(A.indptr) # number of bonds of each site
  if np.any(nb==0):
      i = int(np.nonzero(nb==0)[0][0])
      raise ValueError("get_sublattice needs every site bonded to another "
        +"one of the cell at distance 1 (squared distance within tol="
        +str(tol)+" of 1), and site "+str(i)+" has no such neighbor. "
        +"Rescale the geometry to unit bond length or give the "
        +"sublattice explicitly")
  ncomp,label = connected_components(A,directed=False)
  sub = np.zeros(n,dtype=int)
  for c in range(ncomp): # color each connected part
      root = int(np.nonzero(label==c)[0][0]) # lowest-index site
      order,pred = breadth_first_order(A,root,directed=False)
      sub[root] = 1
      for i in order[1:]: sub[i] = -sub[pred[i]] # opposite to its parent
  bad = sub[pairs[:,0]]==sub[pairs[:,1]]
  if np.any(bad):
      (i,j) = pairs[np.nonzero(bad)[0][0]]
      raise ValueError("get_sublattice needs a bipartite lattice, and "
        +"sites "+str(int(i))+" and "+str(int(j))+" are first neighbors "
        +"on the same sublattice, so the bonds of the cell close an odd "
        +"loop. Give the sublattice explicitly")
  return [int(s) for s in sub]
