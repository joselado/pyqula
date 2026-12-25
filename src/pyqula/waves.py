import numpy as np
from . import algebra

def get_waves(m,non_hermitian=False,**kwargs):
    """Return the eigenenergies and eigenwaves"""
    if not non_hermitian: 
        return get_waves_hermitian(m,**kwargs)
    else:
        return get_waves_non_hermitian(m,**kwargs)




def get_waves_hermitian(intra,num_bands=None,e0=0.,solver=None):
    """Return eigenvalues and eigenvectors, every one or the num_bands
    nearest e0, from the given solver of algebra.partial_eigh"""
    if num_bands is None:
        eig,eigvec = algebra.eigh(intra)
        eigvec = eigvec.T # transpose
    else:
        eig,eigvec = algebra.smalleig(intra,numw=num_bands,e0=e0,evecs=True,
                solver=solver)
    return eig,eigvec



def get_waves_non_hermitian(intra,num_bands=None,e0=0.,eigmode="complex",
        return_levels=False,scale=1.):
    """Return eigenvalues and eigenvectors, every one also with num_bands.
    eigmode is the part of the eigenvalue returned, "complex" for all of it.
    The vectors of a degenerate level, one complex energy, are orthonormal
    (nonhermitiantk.bandstructure.orthonormal_levels), and return_levels
    returns the indices of the states of those levels too. scale is the
    energy scale of the Hamiltonian"""
    from .nonhermitiantk.bandstructure import orthonormal_levels
    eig,eigvec = algebra.eig(intra)
    eigvec,levels = orthonormal_levels(algebra.todense(intra),eig,eigvec,
            return_levels=True,scale=scale)
    eigvec = eigvec.T # transpose
    if eigmode=="complex": pass
    elif eigmode=="real": eig = eig.real
    elif eigmode=="imag": eig = eig.imag
    else:
        raise ValueError("unknown eigmode; the accepted ones are 'complex', "
                "'real' and 'imag'")
    if return_levels: return eig,eigvec,levels
    return eig,eigvec

