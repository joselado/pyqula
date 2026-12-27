import numpy as np

from .. import gpu # before jax, see pyqula/gpu.py
import jax
import jax.numpy as jnp
from jax import jit
from jax import grad
from jax.scipy.special import xlogy
gpu.apply() # follow the package-wide CPU/GPU switch, see pyqula/gpu.py


def generate_permutation(H,nk=20,error=1e-5,only_permutation=True):
    """Return a symmetry of the Hamiltonian H, a real matrix U that commutes
    with H(k) at nk random momenta, found from a random start, or the
    identity when the search finds none. With only_permutation=True it is a
    permutation of the sites. The error of the commutator is measured in
    units of the largest hopping of H"""
    ks = np.random.random((nk,3)) # generate random kpoints
    hk = H.get_hk_gen() # get the function generator
    from ..multicell import energy_unit
    from ..algebra import todense
    unit = energy_unit(H) # so that error does not depend on the unit
    ms = [np.array(todense(hk(k)))/unit for k in ks] # generate all the matrices
    n = ms[0].shape[0] # size of the matrix
    U = np.random.random((n,n)) - 0.5 # random matrix
    Ua = U.reshape(n*n) # make square
    # now define function and gradient
    if only_permutation:
        error_master = error_commute_and_permutation
    else:
        error_master = error_commute
    error_jax = jit(error_master) # jit jax function for error
    jac_error_jax = jit(grad(error_master,argnums=0)) # jit jax gradient
    #####
    def fun(Ua):
        return error_jax(Ua,ms) # return function
    def jac_fun(Ua):
        return jac_error_jax(Ua,ms) # return jacobian
    from scipy.optimize import minimize
    tol = error/100
    result = minimize(fun,Ua,tol=tol,jac=jac_fun,method="CG")
    Ua = result.x
    U = Ua.reshape((n,n))
    # the error is even in each row of U, so the search can return a matrix
    # with entries -1. The permutation is its modulus, checked below
    if only_permutation: U = np.round(np.abs(U),2)
    err = max(fun(Ua),fun(U.reshape(n*n)))
    if not err<=error:
        U = np.identity(n) # overwrite
        print("Error",err,", returning identity")
#    print(np.round(U,2),fun(Ua))
    return U # return the matrix



def all_permutations(H,n=10,**kwargs):
    """Return all permutations that commute with a Hamiltonian"""
    Us = [generate_permutation(H,**kwargs) for i in range(n)] # generate several cases
    Us = [np.identity(Us[0].shape[0])] + Us # add identity
    Us = retain_independent(Us) # linearly independent permutations
    Us = [Us[i] for i in range(1,len(Us))] # all except identity
    return Us





def error_commute_and_permutation(Ua,ms):
    """Compute the error of how much a potential unitary U
    commutes with the matrices ms, how unitary it is,
    and how far from a permutation it is"""
    n = ms[0].shape[0] # dimension
    U = Ua.reshape((n,n)) # make square
    iden = jnp.identity(n,dtype=jnp.complex64) # identity
    err = 0. # initialize
    for m in ms: # loop over matrices
        dm = m@U - U@m # difference in the commutation
        dmd = jnp.conjugate(dm.T) # dagger
        err = err + jnp.trace(dm@dmd) # trace of the matrix
    # now error in the unitarity
    dU = iden - U@jnp.conjugate(U.T) 
    err = err + jnp.trace(dU@dU).real # trace of the matrix
    # now error from not being a permutation
    for iu in U:
        iu2 = iu*iu
        erri = jnp.sum(xlogy(iu2,iu2)) # zero for an entry 0 or 1
        err = err + erri*erri
    return err.real




def error_commute(Ua,ms):
    """Compute the error of how much a potential unitary U
    commutes with the matrices ms, and how unitary it is"""
    n = ms[0].shape[0] # dimension
    U = Ua.reshape((n,n)) # make square
    iden = jnp.identity(n) # identity
    err = 0. # initialize
    for m in ms: # loop over matrices
        dm = m@U - U@m # difference in the commutation
        dmd = jnp.conjugate(dm.T) # dagger
        err = err + jnp.trace(dm@dmd) # trace of the matrix
    # now error in the unitarity
    dU = iden - U@jnp.conjugate(U.T)
    err = err + jnp.trace(dU@dU) # trace of the matrix
    return err.real









def retain_independent(Ms,tol=1e-4):
    """Return linearly independent matrices. The parameter tol
    gives the threshold for linear independence"""
    from numpy.linalg import matrix_rank
    n = Ms[0].shape[0] # input are matrices, get their dimension
    M = [m.reshape(n*n) for m in Ms] # reshape as vectors
    dim = len(M) # number of matrices
    LI=[] # output matrices
    for i in range(dim):
        tmp=[]
        for r in LI:
            tmp.append(r)
        tmp.append(M[i])
        if matrix_rank(tmp,tol=tol)>len(LI):
            LI.append(M[i])
    LIo = [m.reshape((n,n)) for m in LI] # reshape as matrices
    return LIo



