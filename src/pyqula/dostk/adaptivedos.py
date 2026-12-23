import numpy as np
#from ..algebra import eigvalsh
from scipy.linalg import eigvalsh
from .eigtodos import calculate_dos

# routines to compute DOS using adaptive integration

# the largest number of intervals of an integral over one momentum, far
# above what a broadening needs (234 for 2001 energies on the chain at
# delta=1e-2), and of the outer integral of a 2d Hamiltonian, each point of
# which costs one integral of the first kind
max_intervals = 10000
max_intervals_outer = 32


def adaptive_dos(h,energies=np.linspace(-1.,1.,200),
                 error=1e-1,nk=None,
                 **kwargs):
    """Compute DOS using adaptive integration

    error: the target error, relative to the DOS of all the energies
        together (the norm over energies, and with an operator over the
        weighted and the total DOS). The k-points are refined until the
        estimate of the quadrature is below it, which is pessimistic: the
        error of the chain is 1e-8 at the default. When the target is not
        reached a ValueError is raised.
    nk: not used, there is no k-mesh here; h.get_dos hands it to every mode.

    The cost grows as the broadening delta drops. A 1d Hamiltonian takes
    about 900 diagonalizations at one energy at the default delta=1e-2.
    In 2d the integral is nested and the cost depends on the bands and on the
    energies. At delta=0.1, over the whole band, a honeycomb takes 1.4e5
    diagonalizations (about 20 s) and a square lattice 6e5 (over one minute).
    At delta=0.03 the honeycomb takes 2.6e5 (about 40 s) for energies in
    [-0.5,0.5] and over three minutes for the whole band. A larger error
    saves little, since the estimate drops by orders of magnitude with each
    subdivision. For a smaller delta use mode="Green" or "ED"."""
    if h.is_sparse: # only for dense Hamiltonians
        raise ValueError("the adaptive DOS is only implemented for dense "
                "Hamiltonians; call h.get_dense() first")
    f = generate_function(h,energies=energies,**kwargs) # function to integrate
    dim = h.dimensionality # dimensionality
    if dim==0: # zero dimensional
        out = f([0.,0.,0.])
    elif dim==1: # one dimensional, panels so that no narrow peak is missed
        out = integrate(f,error,points=np.arange(1,32)/32.)
    elif dim==2: # two dimensional, kx inside and ky outside
        def fy(ky): return integrate(lambda kx: f([kx,ky]),error)
        out = integrate(fy,error,limit=max_intervals_outer)
    else:
        raise NotImplementedError("the adaptive DOS is only implemented for "
                "Hamiltonians up to 2d")
    return energies,out[0:len(energies)] # without the total DOS, see f


def integrate(func,error,limit=max_intervals,points=None):
    """Adaptive integral of a function of one momentum over [0,1], to the
    relative error error, refused when at most limit intervals do not
    reach it"""
    from scipy.integrate import quad_vec
    out,err,info = quad_vec(func,0.,1.,quadrature="gk21",limit=limit,
            points=points,epsabs=0.,epsrel=error,full_output=True)
    if info.status==1: # target not reached, 2 is the rounding error
        raise ValueError("the adaptive DOS did not reach the target error="
                "%g with %d intervals per direction (estimate %.1e); use a "
                "larger broadening delta=, or mode=\"Green\" or mode=\"ED\" "
                "with a converged nk="%(error,limit,
                    err/np.linalg.norm(out)))
    return out


def generate_function(h,operator=None,energies=np.linspace(-1.,1.,200),
                 delta=1e-2,**kwargs):
    """Generate function to compute DOS using adaptive integration

    The returned function is what the adaptive integrator averages over
    the Brillouin zone, so it is the place where the 1/pi of the
    Lorentzian belongs: calculate_dos returns pi times a normalized
    Lorentzian (see dostk/eigtodos.py) and dos.dos_kmesh divides by pi
    after calling it. The 0d branch of adaptive_dos returns this
    function's value directly, with no integration at all, so applying
    the factor here covers every dimensionality at once.

    With an operator the array holds the weighted DOS at every energy and
    then the total one, so that the error of the quadrature is measured
    against the total DOS: a weighted DOS that vanishes by symmetry (sz
    without magnetism) has no scale of its own."""
    if h.is_sparse: # only for dense Hamiltonians
        raise ValueError("the adaptive DOS is only implemented for dense "
                "Hamiltonians; call h.get_dense() first")
    dim = h.dimensionality # dimensionality
    if operator is not None: # use a workaround (not too efficient)
        def f(k):
            if dim==0: k = [0.,0.,0.]
            elif dim==1: k = np.array([k,0.,0.])
            elif dim==2: k = np.array([k[0],k[1],0.])
            else:
                raise NotImplementedError("the adaptive DOS is only "
                        "implemented for Hamiltonians up to 2d")
            out = h.get_bands(kpath=[k],operator=operator,
                              write=False,**kwargs)
            w = out[2] # use weight of the bands
            ys = [calculate_dos(out[1],energies,delta,w=wi,
                               parallel=False) for wi in (w,None)]
            return np.concatenate(ys)/np.pi # normalization of the Lorentzian
    else:
        hk = h.get_hk_gen() # get Bloch Hamiltonian generator
        def f(k): 
            """Function to integrate"""
            if dim==0: k = [k,0.,0.]
            elif dim==1: k = np.array([k,0.,0.])
            elif dim==2: k = np.array([k[0],k[1],0.])
            else:
                raise NotImplementedError("the adaptive DOS is only "
                        "implemented for Hamiltonians up to 2d")
            m = hk(k) # compute Bloch Hamiltonian
            es = eigvalsh(m) # eigenvalues
            ys = calculate_dos(es,energies,delta,parallel=False)
            return ys/np.pi # normalization of the Lorentzian
    return f # return the function


