import numpy as np
import scipy.sparse as sp


def crop_matrix(m,store):
    """The matrix with the rows and columns where store is 1 (or True),
    sparse for a sparse matrix and a dense array otherwise"""
    if len(store)!=m.shape[0]:
        raise ValueError("the list of sites to keep must have one entry per "
                "row of the matrix")
    keep = np.where(np.array(store,dtype=int)==1)[0]
    if sp.issparse(m): # crop by slicing and stay sparse
        return sp.csc_matrix(m)[keep,:][:,keep].asformat(m.format)
    return np.asarray(m,dtype=np.complex128)[np.ix_(keep,keep)]
