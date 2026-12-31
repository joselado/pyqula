"""Cut a central region given as supercells into slices of the lead cell.

A junction whose central region is one big supercell, central=[hs] with hs
L lead cells long, is a single dense block of dimension L*n, and inverting
it costs (L*n)^3. Cut into L blocks of the lead dimension n, the central
region is block tridiagonal, and the recursive sweep of
algebratk.gaussinv gives the corner blocks of its Green's function at a
cost L*n^3. The slicing only reorganizes the same matrix, so the
conductance does not change; it needs the sites of the supercell ordered
cell by cell, as get_supercell orders them, and hoppings that reach only
the next cell."""
import numpy as np
from scipy.sparse import coo_matrix,issparse,kron
from ..algebra import dagger
from ..multihopping import _max_abs

# a matrix element above this, times the largest one, is a real hopping
tol_slicing = 1e-10


def needs_slicing(h_right,h_left,list_h_central):
    """Whether a central Hamiltonian is bigger than the lead cell, so that
    it has to be cut into slices of the lead cell"""
    n = h_right.intra.shape[0]
    return any(h.intra.shape[0]!=n for h in list_h_central)


def _rows(m):
    """A matrix whose blocks can be cut cheaply: CSR for a sparse one, so
    that only the n x n blocks become dense and a long sparse supercell
    never does, a plain ndarray for a dense one"""
    if issparse(m): return m.tocsr()
    return np.asarray(m)


def _block(m,a,b,n):
    """The dense n x n block (a,b) of a matrix prepared by _rows"""
    out = m[a*n:(a+1)*n,b*n:(b+1)*n]
    if issparse(out): return out.toarray()
    return np.array(out) # a copy, not a view of the whole matrix


def _tridiagonal_blocks(m,n):
    """The blocks (a,a), (a,a+1) and (a+1,a) of the slices of dimension n
    of a square matrix, as three arrays of shape (slices,n,n),
    (slices-1,n,n) and (slices-1,n,n). A sparse matrix is read once, entry
    by entry, instead of being cut block by block, which cost a sparse
    slice per block (190 of them for a 64-cell supercell, at every k of a
    2D junction). The blocks hold the same numbers as _block."""
    ns = m.shape[0]//n
    if issparse(m):
        c = m.tocsr().tocoo() # canonical: no duplicated entries
        bi,bj = c.row//n,c.col//n # the slice of each entry
        li,lj = c.row%n,c.col%n # its place in the block
        out = []
        for (sel,a,size) in [(bi==bj,bi,ns),(bj==bi+1,bi,ns-1),
                             (bi==bj+1,bj,ns-1)]:
            b = np.zeros((size,n,n),dtype=c.dtype)
            b[a[sel],li[sel],lj[sel]] = c.data[sel]
            out.append(b)
        return tuple(out)
    m4 = np.asarray(m).reshape(ns,n,ns,n)
    i = np.arange(ns)
    return (m4[i,:,i,:],m4[i[:-1],:,i[1:],:],m4[i[1:],:,i[:-1],:])


def _check_band(m,n,maxdiff,what,h):
    """Raise if the matrix m couples slices of dimension n that are more
    than maxdiff slices apart (maxdiff=None checks the block (last,first)
    of an inter-cell hopping instead). An element counts when it is above
    tol_slicing times the largest one of the central Hamiltonian h"""
    c = coo_matrix(m)
    size = max(_max_abs(h.intra),_max_abs(h.inter))
    big = np.abs(c.data)>tol_slicing*size
    bi,bj = c.row[big]//n,c.col[big]//n # the slice of each element
    if maxdiff is not None: bad = np.abs(bi-bj)>maxdiff
    else: bad = (bi!=m.shape[0]//n-1) | (bj!=0)
    if np.any(bad):
        raise ValueError(what+" couples slices of the lead cell (dimension "
          +str(n)+") that are not first neighbors, so the central region "
          +"cannot be cut into slices of the lead cell. The slicing needs "
          +"the sites of the supercell ordered cell by cell, as "
          +"h.get_supercell(L) orders them, and hoppings that reach no "
          +"further than those of the leads; for a longer range in the "
          +"central region give the leads as h.get_supercell(R) too")


def slice_central(h_right,h_left,list_h_central,coupling=lambda i,j: 1.0):
    """The block-tridiagonal central Hamiltonian, as a list of lists of
    blocks, with every central Hamiltonian cut into slices of the lead
    cell. Two neighboring central Hamiltonians are joined, as for cells of
    the lead size, by the mean of their two inter-cell hoppings times
    coupling(i,i+1)."""
    n = h_right.intra.shape[0] # dimension of a slice
    if h_left.intra.shape[0]!=n:
        raise ValueError("a central region bigger than the lead cell is cut "
          +"into slices of the lead cell, which needs both leads of the same "
          +"dimension, and they are "+str(h_left.intra.shape[0])+" and "
          +str(n))
    for (i,h) in enumerate(list_h_central):
        d = h.intra.shape[0]
        if d%n!=0:
            raise ValueError("the central Hamiltonian "+str(i)+" has "
              +"dimension "+str(d)+", which is not a multiple of the "
              +"dimension "+str(n)+" of the lead cell, so it cannot be cut "
              +"into slices of the lead cell")
        _check_band(h.intra,n,1,"the onsite matrix of the central "
                    +"Hamiltonian "+str(i),h)
    diag,upper,lower = [],[],[] # the blocks (a,a), (a,a+1) and (a+1,a)
    nc = len(list_h_central)
    for (i,h) in enumerate(list_h_central):
        m = h.intra.shape[0]//n # number of slices of this cell
        # both off-diagonal blocks, so a non-Hermitian region stays exact
        (d,u,l) = _tridiagonal_blocks(h.intra,n)
        diag += list(d)
        upper += list(u)
        lower += list(l)
        if i<nc-1: # hopping to the next central Hamiltonian
            h2 = list_h_central[i+1]
            if h.inter.shape!=h2.inter.shape:
                raise ValueError("the central Hamiltonians "+str(i)+" and "
                  +str(i+1)+" have dimensions "+str(h.intra.shape[0])
                  +" and "+str(h2.intra.shape[0])+", and two neighboring "
                  +"central Hamiltonians are joined by the mean of their "
                  +"inter-cell hoppings, which needs the same dimension")
            tr = (h.inter + h2.inter)/2.*coupling(i,i+1)
            _check_band(tr,n,None,"the hopping between the central "
                        +"Hamiltonians "+str(i)+" and "+str(i+1),h)
            t = _block(_rows(tr),m-1,0,n) # last slice to first
            upper.append(t)
            lower.append(dagger(t)) # as for central cells of the lead size
    ns = len(diag) # total number of slices
    hc = [[None]*ns for j in range(ns)]
    for a in range(ns): hc[a][a] = diag[a]
    for a in range(ns-1):
        hc[a][a+1] = upper[a]
        hc[a+1][a] = lower[a]
    return hc


def lead_coupling(coupling,inter,h_central,side):
    """The coupling between the central Hamiltonian h_central and the lead on
    a side, a matrix with one row per orbital of the central region and one
    column per orbital of the lead cell. coupling is the one that was asked
    for, and None is the hopping of the lead, inter, on the lead cell of the
    central region that touches the lead, the first cell for the left lead
    and the last one for the right lead"""
    n = inter.shape[0] # dimension of the lead cell
    d = h_central.intra.shape[0]
    if coupling is not None:
        if np.shape(coupling)!=(d,n):
            raise ValueError(side+"_coupling needs one row per orbital of "
              +"the central region and one column per orbital of the lead, "
              +"the shape "+str((d,n))+", and it has the shape "
              +str(np.shape(coupling)))
        return coupling
    if d==n: return inter
    if d%n!=0:
        raise ValueError("the central region has dimension "+str(d)+", which "
          +"is not a multiple of the dimension "+str(n)+" of the lead cell, "
          +"so the hopping of the lead does not give the coupling between "
          +"the two; give "+side+"_coupling, a matrix of shape "+str((d,n)))
    _check_band(h_central.intra,n,1,"the onsite matrix of the central "
                +"Hamiltonian",h_central)
    cells = np.zeros((d//n,1)) # one row per lead cell of the region
    cells[0 if side=="left" else -1] = 1.
    if issparse(inter): return kron(cells,inter,format="csc")
    return np.kron(cells,inter)
