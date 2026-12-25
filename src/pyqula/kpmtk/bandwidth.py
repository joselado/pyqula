import numpy as np
from scipy.sparse import coo_matrix, issparse
from numba import jit

@jit(nopython=True,cache=True)
def sum_column(data,row,col,out):
    for i in range(len(data)): # loop over data
        r,c = row[i],col[i]
        out[r] = out[r] + data[i]
    return out

def estimate_bandwidth(H):
    """Return an upper bound to the bandwidth of a matrix"""
    mi = coo_matrix(H)
    row = mi.row
    col = mi.col
    data = np.abs(mi.data) # absolute value
    out = np.zeros(mi.shape[0]) # output
    out = np.max(sum_column(data,row,col,out))
    return out


def spectral_bounds(H):
    """Lowest and highest eigenvalue of a Hermitian matrix, from Lanczos
    for a large one and from a dense diagonalization for a small one"""
    from scipy.sparse.linalg import eigsh
    if H.shape[0]<=400:
        es = np.linalg.eigvalsh(H.toarray() if issparse(H) else H)
        return es[0],es[-1]
    try:
        hi = eigsh(H,k=1,which="LA",tol=1e-5,return_eigenvectors=False)[0]
        lo = eigsh(H,k=1,which="SA",tol=1e-5,return_eigenvectors=False)[0]
    except Exception: # ARPACK did not converge, take a strict bound
        hi = estimate_bandwidth(H); lo = -hi
    return lo,hi
