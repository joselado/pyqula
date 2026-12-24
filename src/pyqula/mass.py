import numpy as np
from . import algebra
from .check import require_hermitian

# functions to compute the effective mass


def mass_operator(h):
    """The operator whose expectation value in a band is the trace of its
    inverse mass tensor, the Laplacian of its energy with respect to the
    Cartesian momentum, sum_a d^2E/dk_a^2"""
    from .operators import Operator
    require_hermitian(h,"the effective mass")
    h = h.copy() # the operator of this Hamiltonian, also if h changes later
    last = [None] # the matrix of the last k-point, one per k and not per state
    def mop(v,k=None):
        if k is None: 
            raise ValueError("the mass operator has to be evaluated at a "
                    "k-point, and none was given")
        key = tuple(np.asarray(k,dtype=float).ravel())
        if last[0] is None or last[0][0]!=key:
            es,ws,m = inverse_mass_tensor(h,k)
            last[0] = (key,ws@np.einsum("aanm->nm",m)@algebra.dagger(ws))
        return last[0][1]@v
    out = Operator(mop)
    out.columns = True # a matrix product, it acts on each column
    return out


def inverse_mass_tensor(h,k):
    """The bands at the k-point k and their inverse mass tensors, in 1d, 2d
    and 3d, as (es,ws,m): the energies, the eigenvectors as columns, and
    m[a,b,n,n'] with a,b the Cartesian directions. The diagonal m[a,b,n,n]
    is the curvature of the band n,

      d^2E_n/dk_a dk_b = <n|d_a d_b H|n>
                 + 2 sum_m Re <n|d_a H|m><m|d_b H|n>/(E_n - E_m)

    with m out of the degenerate level of n. Inside a level m is a matrix,
    and it is zero between two levels"""
    d = h.dimensionality
    if d not in (1,2,3):
        raise ValueError("the inverse mass is the curvature of a band, so it "
                "needs a periodic Hamiltonian (1d, 2d or 3d), and this one is "
                +str(d)+"d")
    require_hermitian(h,"the inverse mass tensor")
    from .current import derivative
    from .conductivitytk.nonlineardc import _band_blocks
    es,ws = algebra.eigh(algebra.todense(h.get_hk_gen()(k)))
    A = np.array([h.geometry.a1,h.geometry.a2,h.geometry.a3])[0:d]
    def dH(axes):
        """The derivative along the lattice directions axes in the
        eigenbasis. derivative leaves out one 2 pi per order, which is the
        one of the reduced momentum, k_i = a_i.K/(2 pi)"""
        order = [axes.count(i) for i in range(3)]
        m = np.asarray(algebra.todense(derivative(h,k,order=order)))
        return algebra.dagger(ws)@m@ws
    h1 = np.array([dH([i]) for i in range(d)])
    h2 = np.array([[dH([i,j]) for j in range(d)] for i in range(d)])
    h1 = np.einsum("ia,inm->anm",A,h1) # Cartesian directions
    h2 = np.einsum("ia,jb,ijnm->abnm",A,A,h2)
    tol = 1e-6*max(np.max(np.abs(es)),1e-12) # one degenerate level
    m = _band_blocks(es[None],h1[None],h2[None],tol,blocks=("ubc",))["ubc"]
    return es,ws,m[0]


def effective_mass(h,k,dk=1e-2,**kwargs):
    """Minus the curvature of the bands of a 1d Hamiltonian at the k-point k,
    -d^2E/dk^2 with k the Cartesian momentum, from finite differences of the
    energies. inverse_mass_tensor has the curvature in any dimension"""
    from .algebra import eigvalsh # function to diagonalize
    require_hermitian(h,"the effective mass")
    if h.dimensionality==1:
        k = np.array(k)
        hk = h.get_hk_gen() # get generator
        e0 = np.sort(eigvalsh(hk(k)))
        ep = np.sort(eigvalsh(hk(k+dk)))
        em = np.sort(eigvalsh(hk(k-dk)))
        m = ((e0 - em) - (ep - e0))/(dk*dk) # in the reduced momentum
        a1 = h.geometry.a1
        return a1.dot(a1)*m/((2.*np.pi)**2) # reduced to Cartesian momentum
    else:
        raise NotImplementedError("the effective mass from finite differences "
                "is only implemented for 1d Hamiltonians; "
                "mass.inverse_mass_tensor gives the curvature of the bands in "
                "1d, 2d and 3d")
