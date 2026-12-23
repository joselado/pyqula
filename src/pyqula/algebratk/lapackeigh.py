"""The dense Hermitian eigensolver of LAPACK, with orthogonal eigenvectors."""

import scipy.linalg as lg


def lapack_eigh(m,**kwargs):
    """Eigenvalues and eigenvectors of a dense Hermitian matrix, as
    scipy.linalg.eigh gives them, always with the divide and conquer driver.

    The default driver of scipy ("evr") and the two that take a part of the
    spectrum ("evr" and "evx") can return the same state twice inside a level
    with many copies, and miss another one. The residuals stay at 1e-15, so
    nothing signals it. On the spinful 16x16 supercell of the honeycomb
    lattice at Gamma, with MKL 2025.0, |U^dagger U - 1| was 1.0. The driver
    "evd" stays at 1e-14 there, and it is not slower. To get a part
    of the spectrum, slice the full result."""
    return lg.eigh(m,driver="evd",**kwargs)
