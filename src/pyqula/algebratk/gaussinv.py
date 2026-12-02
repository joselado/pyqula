import numpy as np
from scipy.linalg import lu_factor, lu_solve


def gauss_inverse(m,i=0,j=0,test=False):
    """ Calculates the inverse of a block diagonal
        matrix. This uses brute force inversion,
        so very demanding for large matrices."""
#    i,j =0,0
    nb = len(m) # number of blocks
    ca = [None for ii in range(nb)]
    ua = [None for ii in range(nb-1)]
    da = [None for ii in range(nb-1)]
    for ii in range(nb): # diagonal part
      ca[ii] = m[ii][ii] 
    for ii in range(nb-1): 
      ua[ii] = m[ii][ii+1]
      da[ii] = m[ii+1][ii] 
    # in case you use the -1 notation of python
    if i<0: i += nb
    if j<0: j += nb
    mout = inv_block(ca,da,ua,i,j)
    mout = np.array(mout)
    test = False # test if the inversion worked
    if test: # check whether the inversion worked
        from ..green import block_inverse
        m2 = block_inverse(m,i=i,j=j)
        error = np.round(np.max(np.abs(mout - m2)),4)
        print("Error",error)
    return mout






def _split_blocks(m):
    """The diagonal, upper and lower blocks of a block-tridiagonal matrix
    given as a list of lists of blocks"""
    nb = len(m)
    ca = [m[ii][ii] for ii in range(nb)] # diagonal
    ua = [m[ii][ii+1] for ii in range(nb-1)] # upper, m[i][i+1]
    da = [m[ii+1][ii] for ii in range(nb-1)] # lower, m[i+1][i]
    return ca,ua,da


def diagonal_blocks(m):
    """Every diagonal block of the inverse of a block-tridiagonal matrix,
    as a list, from one sweep from the left and one from the right. With
    gl_i the inverse of the blocks 0..i alone and gr_i the one of the
    blocks i..n-1 alone, both at their block i,

        G_ii = (m_ii - m_{i,i-1} gl_{i-1} m_{i-1,i}
                     - m_{i,i+1} gr_{i+1} m_{i+1,i})^-1.

    It costs about three block inversions per block, where calling
    gauss_inverse once per block costs a whole sweep per block"""
    ca,ua,da = _split_blocks(m)
    nb = len(ca)
    sl = [np.zeros(ca[ii].shape,dtype=np.complex128) for ii in range(nb)]
    sr = [np.zeros(ca[ii].shape,dtype=np.complex128) for ii in range(nb)]
    for ii in range(1,nb): # selfenergy of the blocks on the left
        gl = inverse(ca[ii-1] - sl[ii-1])
        sl[ii] = da[ii-1]@gl@ua[ii-1]
    for ii in range(nb-2,-1,-1): # selfenergy of the blocks on the right
        gr = inverse(ca[ii+1] - sr[ii+1])
        sr[ii] = ua[ii]@gr@da[ii]
    return [inverse(ca[ii] - sl[ii] - sr[ii]) for ii in range(nb)]


def _left_sweep(ca,ua,da):
    """G_NN and G_N0 of the inverse, adding one block at a time from the
    left. Adding the block k to the blocks 0..k-1, whose inverse is G,

        G_kk = (m_kk - m_{k,k-1} G_{k-1,k-1} m_{k-1,k})^-1,
        G_k0 = -G_kk m_{k,k-1} G_{k-1,0}."""
    gkk = inverse(ca[0]) # the block 0 alone
    gk0 = gkk
    for k in range(1,len(ca)): # add the block k
        gkk = inverse(ca[k] - da[k-1]@gkk@ua[k-1])
        gk0 = -gkk@da[k-1]@gk0
    return gkk,gk0


def corner_blocks(m):
    """The four corner blocks (G_00, G_0N, G_N0, G_NN) of the inverse of a
    block-tridiagonal matrix of blocks 0..N, from one sweep from the left
    (G_NN, G_N0) and one from the right (G_00, G_0N). It is two block
    inversions per block, where the four calls of gauss_inverse that it
    replaces make eight. Each corner is the end of a plain Schur
    recursion: on an ill-conditioned junction (a lead state at the energy,
    a tiny broadening) a G_00 accumulated along the sweep from the left
    came out wrong by 1e-7 on a conductance of 7e-10"""
    ca,ua,da = _split_blocks(m)
    gNN,gN0 = _left_sweep(ca,ua,da)
    g00,g0N = _left_sweep(ca[::-1],da[::-1],ua[::-1]) # the mirror sweep
    return g00,g0N,gN0,gNN


def inv_block(ca, da, ua, i, j):
    """Gauss inversion, adapted from the fortran function"""
    nm = len(ca)
    # The blocks need not all have the same size (landauer.py and
    # smatrix.py both advertise that, and transporttk/central.py builds
    # junctions whose central region is bigger than the lead cell), so
    # each accumulator is sized by the block it starts on rather than by
    # a single global n. dl sweeps up from block 0 and dr down from the
    # last block, so they start as the zero selfenergy of those blocks;
    # cl/cr start as the identity on block j, which is where their
    # recursions below are first entered.
    dl = np.zeros((ca[0].shape[0],)*2, dtype=np.complex128)
    dr = np.zeros((ca[nm-1].shape[0],)*2, dtype=np.complex128)
    cl = np.identity(ca[j].shape[0], dtype=np.complex128)
    cr = np.identity(ca[j].shape[0], dtype=np.complex128)

    # Calculate dl[i]
    for i1 in range(i+1):
        if i1 != 0:
            a = da[i1-1].copy()
            hm1 = multiply(a, dl)
            a = ua[i1-1].copy()
            dl = multiply(hm1, a)
        a = ca[i1].copy()
        dl = a - dl
        dl = inverse(dl)

        if (i > j) and (i1 <= (i-1)) and (i1 >= j):
            a = da[i1].copy()
            hm1 = multiply(a, dl)
            hm2 = multiply(hm1, cl)
            cl = -hm2.copy()

    for i4 in range(i, nm):
        i1 = (nm -1) + i - i4 
        if i1 != (nm-1):
            a = ua[i1].copy()
            hm1 = multiply(a, dr)
            a = da[i1].copy()
            dr = multiply(hm1, a)
        a = ca[i1].copy()
        dr = a - dr
        dr = inverse(dr)

        if i < j and i1 >= (i+1) and i1 <= j:
            a = ua[i1-1].copy()
            hm1 = multiply(a, dr)
            hm2 = multiply(hm1, cr)
            cr = -hm2.copy()

    dr = inverse(dr)
    dl = inverse(dl)

    a = ca[i].copy() # assign
    hm1=-a+dl+dr
    hm1 = inverse(hm1)
    if i==j: g = hm1.copy()
    elif i<j: g = multiply(hm1,cr)
    elif j<i: g = multiply(hm1,cl)
    return g



def multiply(a, b):
    return a@b

def inverse(a):
    # numpy's inverse (LU with the identity as right-hand side) and not
    # scipy.linalg.inv (LU and getri, plus the finiteness scan of its
    # input): the sweep of a junction with blocks of dimension 64 to 128
    # went 19 to 30% faster at four threads, and as fast at one thread.
    # The two differ in the last digits, 1e-17 on blocks of order one.
    return np.linalg.inv(a)
