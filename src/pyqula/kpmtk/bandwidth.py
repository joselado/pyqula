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


def spectrum_bound(h):
    """A bound of the energies of the Hamiltonian h in modulus, at every
    k-point: the largest sum of the absolute values of a row over every
    cell"""
    rows = 0.
    for m in h.get_multihopping().get_dict().values():
        m = coo_matrix(m)
        rows = rows + np.bincount(m.row,weights=np.abs(m.data),
                minlength=m.shape[0])
    return np.max(rows)


def default_scale(h):
    """The default half width of the window of a Chebyshev expansion of the
    Hamiltonian h: 10 times its largest hopping, or 1.1 times the bound of its
    spectrum (spectrum_bound) when that is larger, so that the window holds
    the spectrum in any unit of energy"""
    from ..topologytk.green import scaled_energy
    return max(scaled_energy(h,10.),1.1*spectrum_bound(h))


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
