from .. import keywords
import numpy as np
import numba
from numba import jit,prange
from .. import algebra
from .. import parallel
from .. import gpu
from ..temperaturetk.defaults import kubo_temperature



def chiAB(h,q=None,nk=60,**kwargs):
    """Return the generalized response at q, or for q=None the local one,
    the mean over the q of the k-mesh"""
    if q is not None: # q point is provided
        return chiAB_q(h,q=q,nk=nk,**kwargs)
    else:
        qs = h.geometry.get_kmesh(nk=nk) # get the kmesh
        # every q of the mesh takes its bands at k+q from the same
        # diagonalization of the k-mesh, done once on first use
        kwargs = share_mesh_eigen(h,nk,kwargs)
        out = [chiAB_q(h,q=q,nk=nk,
                       **kwargs) for q in qs] # get all the k kpoints
        return out[0][0],np.mean([o[1] for o in out],axis=0)


def takes_mesh_eigen(h,nk,kwargs):
    """Whether chiAB_q with these keyword arguments takes eigen, a
    chitk.simplexchi.MeshEigen of h and nk: integration="triangle", or the
    grid sum on the CPU (imode="mesh", ij_mode="explicit", the Lorentzian
    or the Mermin broadening), with nk one number"""
    from .gridchi import scalar_nk
    if scalar_nk(nk) is None: return False
    if keywords.canonical(kwargs.get("integration","grid"),
            _integrations)=="triangle": return True
    if gpu.get_gpu(): return False
    if kwargs.get("imode","mesh")!="mesh": return False
    explicit = kwargs.get("pAs",None) is not None or \
            kwargs.get("pBs",None) is not None or \
            kwargs.get("projs",None) is not None or \
            kwargs.get("ij_mode","explicit")=="explicit"
    return explicit


def share_mesh_eigen(h,nk,kwargs):
    """kwargs with eigen, one MeshEigen of h and nk for every call that
    shares it, when chiAB_q takes one (takes_mesh_eigen) and kwargs has
    none yet; kwargs unchanged otherwise"""
    if kwargs.get("eigen",None) is not None: return kwargs
    if not takes_mesh_eigen(h,nk,kwargs): return kwargs
    from .simplexchi import MeshEigen
    from .gridchi import scalar_nk, cache_fits
    triangle = keywords.canonical(kwargs.get("integration","grid"),
            _integrations)=="triangle"
    # the grid sum streams the mesh batch by batch when the cache of the
    # whole mesh does not fit the memory budget (gridchi.cache_fits)
    if not triangle and not cache_fits(h,nk): return kwargs
    return dict(kwargs,eigen=MeshEigen(h,scalar_nk(nk)))


def chiAB_q(h,energies=np.linspace(-3.0,3.0,100),q=[0.,0.,0.],nk=60,
               pAs = None, pBs=None, # projectors for chi
               delta=0.1,T=None,A=None,B=None,projs=None,
               imode="mesh", # integration mode in momentum space
               ij_mode = "explicit", # loop over elements mode
               mode="matrix", # return object
               chi_prec=None, # precision of the Lindhard kernel
               integration="grid", # how the k-sum is done
               eigen=None, # shared diagonalization of the mesh (triangle)
               broadening="lorentzian", # how delta enters, see below
               _fdeg=1.0, # weight of a degenerate pair, 0 for Mermin
               occupations=None, # the occupations of a mean-field loop
               ):
    """Compute AB response function
       - energies: energies of the dynamical response
       - q: q-vector of the response
       - nk: number of k-points for the integration
       - delta: imaginary part
       - T: temperature of the occupations, equal to delta when None
         (the Kubo family of temperaturetk/defaults.py). T=0 takes step
         occupations, so a degenerate pair has f'=0 and a metal at q=0
         loses its Pauli term
       - A: first operator
       - B: second operator. A=B=None is the density: the identity, or
         tau_z for a Nambu Hamiltonian
       - projs: local projection operators

       For a Nambu Hamiltonian (h.has_eh) every operator, A and B, a name
       or pAs and pBs, is its form on the whole Nambu space (as
       h.get_operator gives "sz" or "tauz", not projected on the
       electrons), and the response is half the Lindhard sum over every
       BdG state, see _nambu_factor. That is the physical response: on a
       gapped s-wave chain the static q=0 charge response is the
       compressibility dn/dmu, and the spin response the Yosida value
       - imode: integration mode
       - ij_mode: loop ove elements mode
       - mode: output to return
       - integration: how the k-sum is done, one of
         get_integration_names(). "grid" sums the Lindhard terms over the
         uniform mesh. "triangle" interpolates the bands at k and k+q and
         the matrix elements linearly inside the segments, triangles or
         tetrahedra of the same mesh (1D, 2D, 3D) and integrates the two
         Fermi steps and the resonance exactly (chitk/simplexchi.py), so
         that the mesh only resolves the bands: it converges at second
         order in 1/nk at any T and delta, T=0 and delta=0 included. It
         takes imode="mesh" in double precision on the CPU, for
         mode="matrix", "trace" and "diagonal". At a commensurate
         nesting vector, (1/2,1/2) of the square lattice, an even nk puts
         the line E(k) = E(k+q) on mesh edges and converges irregularly;
         an odd nk converges at second order. Where T is above the
         energy spacing of the mesh, nk of order v/T, the grid converges
         exponentially and is the better choice
       - chi_prec: "single" or "double", the precision of the Lindhard
         contraction (mode="matrix"; both backends take both). Defaults
         to "single" under pyqula.gpu.set_gpu(True), where a consumer
         card's double precision is an order of magnitude slower, and to
         "double" on the CPU. The eigendecompositions stay in double
         either way, and the result is complex128 either way
       - eigen: a chitk.simplexchi.MeshEigen of h and nk, the
         diagonalization of the k-mesh shared by several q, which chiAB
         and the local RPA response (chitk.rpa._local_rpa_response) pass
         to every q of the local response (q=None), and the scans over a
         q-path to every q of the path. The bands at k come from it, and
         for a q on the mesh those at k+q too. integration="triangle"
         takes it, and so does the grid sum on the CPU (imode="mesh",
         ij_mode="explicit", nk one number); only a MeshEigen of this same
         h object, unchanged since it diagonalized the mesh
       - occupations: None, or the temperaturetk.occupations.LoopOccupations
         of the mean-field loop that produced h, at T (the dressed spin
         responses of chitk.spinchi pass it). The eigenvalues at k and k+q
         go through its energies() before the kernels, so that a level the
         loop filled in part keeps the occupation of the loop, snapped to
         its multiplet, instead of one recomputed from energies that
         carry the rounding of H, which moves it by 1e-15/T. One object
         serves every q. integration="triangle" ignores it

       Each pair of states a (at k) and b (at k+q) contributes
       (f_a-f_b)<a|A|b><b|B|a>/(e_a-e_b-omega+i*delta). A degenerate pair,
       e_a=e_b, stands on the k-mesh for the intraband continuum around it
       and contributes f'(e_a)*i*delta/(i*delta-omega) instead of zero:
       the static limit f' at omega=0 (the isothermal compressibility, or
       the Pauli term for a spin operator), and zero for |omega| >> delta,
       as charge conservation requires at q=0 exactly. That is the
       delta -> 0 static limit; when delta resolves the mesh in energy
       differences the degenerate pair overcounts by O(f'/nk), so a
       converged finite-delta dynamic calculation wants an odd nk, a
       mesh without the nesting points (see lindhard_pair), or
       broadening="mermin" below.

       - broadening: how delta enters, one of get_broadening_names().
         "lorentzian" (default) puts omega - i*delta in every Lindhard
         denominator. Its static limit depends on delta, and a mesh through
         the nesting points mixes it with the delta -> 0 weight of the
         degenerate pairs (see lindhard_pair). "mermin" is the conserving
         relaxation-time form of N. D. Mermin, Phys. Rev. B 1, 2362 (1970),
         on the sites of the lattice: the electrons relax at rate delta
         toward the local equilibrium that has the same density on every
         site,

           chi_M(w) = z chi_s [w chi_s + (z - w) chi(z)]^-1 chi(z),
           z = w - i*delta,

         with chi(z) the Lorentzian response, its degenerate pairs at their
         finite-delta limit (zero), and chi_s the exact static response
         (delta -> 0, degenerate pairs at f'). It is chi_s at w=0 for any
         delta, and chi(z) for |w| >> delta. It takes A = B, a density
         conserved by h (None, the charge, or "sz" without spin-orbit
         coupling), mode "matrix", "trace" or "diagonal", integration="grid",
         imode="mesh" and the CPU.

       Whether the Lindhard kernel runs on the CPU (numba) or on the GPU
       (jax) is the package-wide switch of pyqula.gpu. The device path
       implements the mode="matrix", imode="mesh", ij_mode="explicit"
       combination only, and raises otherwise rather than silently
       computing on the CPU."""
    # the numba kernels read energies.shape and subtract the array from a
    # float, so a Python list (h.get_chi(energies=[0.])) failed to compile;
    # atleast_1d also takes a single frequency given as a number
    energies = np.atleast_1d(np.asarray(energies,dtype=np.float64))
    # q as a vector of three components, the missing ones zero, as
    # integration="triangle" reads it: the mesh points are 3-vectors, so a
    # q of two components failed to broadcast in k+q, and a single number
    # was added to every component of k
    q = _q_vector(q)
    integration = keywords.canonical(integration,_integrations) # any case
    broadening = keywords.canonical(broadening,_broadenings)
    mode = keywords.canonical(mode,_modes)
    if mode not in _modes:
        raise ValueError("unknown mode '"+str(mode)+"' of the response "
                "function; it must be one of "+str(get_mode_names()))
    if T is not None and not T>=0.:
        raise ValueError("the temperature T of the response function must "
                "be zero (step occupations) or positive, got T="+str(T))
    if broadening not in _broadenings:
        raise ValueError("unknown broadening '"+str(broadening)+"' of the "
                "response function; it must be one of "
                +str(get_broadening_names()))
    if broadening=="mermin":
        return _broadenings["mermin"](h,energies=energies,q=q,nk=nk,
                pAs=pAs,pBs=pBs,delta=delta,T=T,A=A,B=B,projs=projs,
                imode=imode,ij_mode=ij_mode,mode=mode,chi_prec=chi_prec,
                integration=integration,eigen=eigen,occupations=occupations)
    use_gpu = gpu.get_gpu() # the package-wide CPU/GPU switch
    if chi_prec is None: # the fast option where one exists
        chi_prec = "single" if use_gpu else "double"
    if chi_prec not in ["single","double"]:
        raise ValueError("chi_prec must be 'single' or 'double', got "+repr(chi_prec))
    cdtype = np.complex64 if chi_prec=="single" else np.complex128
    temp = kubo_temperature(T,delta) # T=None is T=delta
    if ij_mode=="accelerated" and mode!="matrix" and pAs is None and \
            pBs is None and projs is None:
        raise NotImplementedError("ij_mode='accelerated' gives the full "
                "matrix of the 2x2 site blocks only, mode='matrix', got "
                "mode='"+str(mode)+"'")
    hk = h.get_hk_gen() # get generator
    site_orbitals = None # the default site projectors, as orbital lists
    if pAs is None and pBs is None: # assume in put is A,B,projs
        if (A is None)!=(B is None): # the identity silently replaced it
            raise ValueError("chiAB_q needs both operators A and B, or "
                    "neither (the density response); got A=%r and B=%r"
                    %(A,B))
        if A is None and h.has_eh: # the density of a Nambu Hamiltonian
            A,B = "tauz","tauz" # (see the Nambu basis below)
        if A is None:
            A = np.identity(h.intra.shape[0],dtype=np.complex128)
            B = A # initial operator
        else: # generate the operators to be evaluated in the lattice points
            A = h.get_operator(A)
            B = h.get_operator(B)
            # cast to complex: the numba kernels multiply these against
            # complex wavefunctions, and numba's @ refuses a mixed-dtype
            # product, so a real operator (sz, a density projector) used
            # to make ij_mode="accelerated" fail to compile
            A = np.array(algebra.todense(A.get_matrix()),dtype=np.complex128)
            B = np.array(algebra.todense(B.get_matrix()),dtype=np.complex128)
        # generate the projectors
        if projs is None:
            from .. import operators
            projs = [operators.index(h,n=[i]) for i in range(len(h.geometry.r))]
            site_orbitals = _site_orbitals(projs) # their orbitals, or None
        else:
            ij_mode = "explicit" # do the loop explicitly
        pAs = np.array([pi@A for pi in projs]) # compute these projectors
        pBs = np.array([pi@B for pi in projs]) # compute these projectors
    else: # pAs and pBs provided on input
        ij_mode = "explicit" # do the loop explicitly
        pass
    if integration not in _integrations:
        raise ValueError("unknown integration '"+str(integration)+"' of the "
                "response function; it must be one of "
                +str(get_integration_names()))
    if integration!="grid":
        if imode!="mesh":
            raise NotImplementedError("integration='"+integration+"' sums "
                    "on the uniform mesh, imode='mesh', got imode='"
                    +str(imode)+"'")
        if use_gpu or chi_prec!="double":
            raise NotImplementedError("integration='"+integration+"' runs "
                    "in double precision on the CPU only; call "
                    "pyqula.gpu.set_gpu(False) and leave chi_prec unset")
        (es,out) = _integrations[integration](h,q=q,energies=energies,
                nk=nk,pAs=pAs,pBs=pBs,delta=delta,T=temp,mode=mode,
                eigen=eigen)
        return es,_nambu_factor(h)*out
    if eigen is not None and (use_gpu or imode!="mesh" or
            ij_mode!="explicit"):
        raise NotImplementedError("eigen, the shared diagonalization of "
                "the mesh, is taken by integration='triangle' and by the "
                "grid sum on the CPU with imode='mesh' and "
                "ij_mode='explicit', got imode='"+str(imode)+"', ij_mode='"
                +str(ij_mode)+"'"+(" on the GPU" if use_gpu else ""))
    if chi_prec=="single" and not use_gpu and (mode!="matrix"
            or ij_mode!="explicit"): # (the GPU path has its own guard)
        raise NotImplementedError("chi_prec='single' is only implemented "
                "for mode='matrix' with ij_mode='explicit', got mode='"
                +str(mode)+"', ij_mode='"+str(ij_mode)+"'")
    if mode=="matrix": # the operators in the precision of the contraction
        pAs_c = np.array(pAs,dtype=cdtype)
        pBs_c = np.array(pBs,dtype=cdtype)
    ### now define the function to integrate
    def getk(k):
        m1 = hk(k) # get Hamiltonian
        es1,ws1 = algebra.eigh(m1)
        ws1 = np.array(ws1.T,dtype=np.complex128)
        m2 = hk(k+q) # get Hamiltonian
        es2,ws2 = algebra.eigh(m2)
        ws2 = np.array(ws2.T,dtype=np.complex128)
        if occupations is not None: # the levels of the loop
            es1 = occupations.energies(es1,temp)
            es2 = occupations.energies(es2,temp)
        def getAB(Ai,Bj): # compute for a single operator
            return chiAB_jit(ws1,es1,ws2,es2,energies,Ai,Bj,temp,delta,_fdeg)
        if mode=="matrix": # return a matrix
            # simplest implementation, not optimal
#            out = np.array([[getAB(pA,pB) for pA in pAs] for pB in pBs])
            # parallelized (over matrix elements) implementation
            parallel.set_num_threads() # set the number of threads
            out = chiAB_matrix(ws1.astype(cdtype),es1,ws2.astype(cdtype),
                               es2,energies,pAs_c,pBs_c,temp,delta,_fdeg)
            return np.array(out,dtype=np.complex128) # array of matrices
        elif mode=="trace": # return the trace
            if site_orbitals is not None: # default projectors, see below
                S = _site_average(ws1,ws2,A,B,site_orbitals)
                return chiAB_weights_jit(es1,es2,energies,S,temp,delta,
                        _fdeg)
            out = np.array([getAB(pi@A,pi@B) for pi in projs])
            return np.mean(out,axis=0) # sum over the first axis
        elif mode=="diagonal": # return the diagonal elements
            out = np.array([getAB(pi@A,pi@B) for pi in projs])
            return np.transpose(out,(1,0)) # return, first energy, then i
        else:
            raise ValueError("unknown mode '"+str(mode)+"' of the response "
                    "function; it must be one of "+str(get_mode_names()))
    # call in parallel
    if imode=="mesh": # do a mesh
        if use_gpu: # device path, whole kmesh at once
            if mode!="matrix" or ij_mode!="explicit":
                raise ValueError("the GPU backend only implements "
                        "mode='matrix' with ij_mode='explicit', got mode='"
                        +str(mode)+"', ij_mode='"+str(ij_mode)+"'; call "
                        "pyqula.gpu.set_gpu(False) for the other modes")
            # imported here, never at module scope: chijax prints a banner
            # and flips process-global jax configuration at import time,
            # and the CPU path runs under parallel.pcall's fork-based pool
            from .chijax import chi_matrix_kmesh_gpu
            qv = np.array(q) # the q shift of the second Hamiltonian
            # hk(k) is sparse for an is_sparse Hamiltonian, and np.array
            # of those gives a dtype=object array that jax rejects, so
            # densify -- the same thing hk_matrix_batch does for the
            # numba paths
            ks = h.geometry.get_kmesh(nk=nk) # get the kmesh
            hks1 = np.array([algebra.todense(hk(k)) for k in ks],
                    dtype=np.complex128) # H(k) over the mesh
            hks2 = np.array([algebra.todense(hk(np.array(k)+qv)) for k in ks],
                    dtype=np.complex128) # H(k+q)
            out = chi_matrix_kmesh_gpu(hks1,hks2,energies,np.array(pAs),
                                       np.array(pBs),temp,delta,
                                       chi_prec=chi_prec,
                                       occupations=occupations)
        elif ij_mode=="accelerated": # (maybe?) accelerated function
            parallel.set_num_threads() # set the number of threads
            ks = h.geometry.get_kmesh(nk=nk) # get the kmesh
            out = chiAB_matrix_ksum(h,ks,q,energies,A,B,temp,delta,
                    occupations=occupations)
        elif ij_mode=="explicit": # explicit function, this is preferred
            # the batched sum of chitk/gridchi.py, its bands from one
            # diagonalization of the mesh (eigen, shared between calls)
            from .gridchi import chi_grid
            _,out = chi_grid(h,q,energies,nk,pAs,pBs,temp,delta,mode=mode,
                    fdeg=_fdeg,cdtype=cdtype,occupations=occupations,
                    eigen=eigen)
        else:
            raise ValueError("unknown ij_mode; the accepted ones are "
                    "'accelerated' and 'explicit'")
    elif imode=="adaptive": # do a mesh
        if use_gpu: # the adaptive integrator calls back per point
            raise ValueError("the GPU backend is not implemented for "
                    "imode='adaptive'; call pyqula.gpu.set_gpu(False)")
        from . import integration
        if h.dimensionality==0: out = getk([0.]) # single point
        elif h.dimensionality==1:
            out = integration.integrate_matrix(lambda k: getk([k]),xlim=[0.,1.])
        elif h.dimensionality==2: # not implemented
            out = integration.integrate_matrix_2D(getk,
                    xlim=[0.,1.],ylim=[0.,1.])
        else:
            raise NotImplementedError("the adaptive integration of the "
                    "response function is only implemented up to 2d")
    else:
        raise ValueError("unknown imode; the accepted ones are 'mesh' and "
                "'adaptive'")
    return energies,_nambu_factor(h)*out


def _nambu_factor(h):
    """1/2 for a Nambu Hamiltonian, 1 otherwise. In the Nambu basis
    (c_up, c_dn, c^dag_dn, -c^dag_up) an electron operator is
    (1/2) Psi^dag O Psi plus a constant, with O its form on the whole
    Nambu space, and the Lindhard sum over every BdG state counts each
    transition twice, once as a particle and once as a hole"""
    return 0.5 if h.has_eh else 1.0




def _q_vector(q):
    """q in units of the reciprocal lattice vectors as an array of three
    components, the components not given set to zero; None is q=0"""
    qv = np.zeros(3)
    if q is not None:
        qa = np.array(q,dtype=np.float64).ravel()
        if len(qa)>3:
            raise ValueError("q must have at most three components, got "
                    +str(len(qa)))
        qv[:len(qa)] = qa
    return qv


def _chi_triangle(h,**kwargs):
    from .simplexchi import chi_triangle
    return chi_triangle(h,**kwargs)


_integrations = {"grid":None, # the Lindhard sum of chiAB_q itself
                 "triangle":_chi_triangle}


def _mermin(h,energies,q,nk,pAs,pBs,delta,T,A,B,projs,imode,ij_mode,
        mode,chi_prec,integration,eigen,occupations=None):
    """The Mermin response of chiAB_q(broadening="mermin"), see there"""
    from .. import gpu
    if integration!="grid" or imode!="mesh" or ij_mode!="explicit" or \
            gpu.get_gpu() or chi_prec not in [None,"double"]:
        raise NotImplementedError("broadening='mermin' is built for "
                "integration='grid', imode='mesh', ij_mode='explicit' in "
                "double precision on the CPU, got integration='"
                +str(integration)+"', imode='"+str(imode)+"', ij_mode='"
                +str(ij_mode)+"'")
    if pAs is not None or pBs is not None or projs is not None:
        raise NotImplementedError("broadening='mermin' takes the local "
                "densities of the sites; pAs, pBs and projs are not "
                "implemented with it")
    if not delta>0.:
        raise ValueError("broadening='mermin' needs a relaxation rate "
                "delta>0, got delta="+str(delta))
    _require_conserved_density(h,A,B)
    T = kubo_temperature(T,delta) # as the Lorentzian response
    kw = dict(q=q,nk=nk,T=T,A=A,B=B,mode="matrix",chi_prec="double",
            occupations=occupations,eigen=eigen) # one mesh for both
    # the Lorentzian response at z = w - i*delta, degenerate pairs at zero
    (_,chiz) = chiAB_q(h,energies=energies,delta=delta,_fdeg=0.,**kw)
    # the exact static response: a delta far below every energy difference
    # of the mesh, with the degenerate pairs at f'
    (_,chis) = chiAB_q(h,energies=np.array([0.]),delta=1e-10,**kw)
    chis = chis[0]
    out = []
    for (w,cz) in zip(energies,chiz):
        if w==0.: # the static limit, exact for any delta
            out.append(chis.copy()) ; continue
        z = w - 1j*delta
        mat = w*chis + (z - w)*cz
        # a density that does not respond at all, the total charge of a
        # gapped cell at q=0 or of one band, is a null vector of chi_s and
        # of chi(z) alike, so of mat too, and it gives zero response: a
        # least-squares solve with a relative cut drops it
        scale = max(np.max(np.abs(mat)),1e-300)
        x = np.linalg.lstsq(mat/scale,cz/scale,rcond=1e-10)[0]
        out.append(z*chis@x)
    out = np.array(out)
    if mode=="matrix": return energies,out
    d = np.array([np.diag(m) for m in out]) # first energy, then i
    if mode=="diagonal": return energies,d
    return energies,np.mean(d,axis=1) # trace, the mean over the sites


def _require_conserved_density(h,A,B):
    """Mermin's form relaxes toward a local equilibrium of the density that
    A=B measures, so that density must be conserved by h. The charge of a
    Nambu Hamiltonian is tau_z, which the pairing does not conserve"""
    if A is None and B is None and h.has_eh: A,B = "tauz","tauz"
    def matrix(X):
        if X is None: return None
        return np.array(algebra.todense(h.get_operator(X).get_matrix()),
                dtype=np.complex128)
    a,b = matrix(A),matrix(B)
    if (a is None) != (b is None) or (a is not None and
            not np.allclose(a,b)):
        raise ValueError("broadening='mermin' takes the response of a "
                "density to itself, A = B, got A="+str(A)+" and B="+str(B))
    if a is None: return # the charge, always conserved
    for (d,m) in h.get_multihopping().get_dict().items():
        m = np.array(algebra.todense(m),dtype=np.complex128)
        if not np.allclose(a@m,m@a,atol=1e-10):
            raise ValueError("broadening='mermin' needs a density that the "
                    "Hamiltonian conserves; A="+str(A)+" does not commute "
                    "with the hopping of the cell "+str(d)+" (spin-orbit "
                    "coupling, or an in-plane field, mixes the spins; "
                    "pairing mixes electrons and holes, so the charge of "
                    "a superconductor, tau_z, is not conserved)")


_broadenings = {"lorentzian":None, # the Lindhard sum of chiAB_q itself
                "mermin":_mermin}


_modes = ("matrix","trace","diagonal") # what chiAB_q returns


def get_mode_names():
    """Accepted values of mode= of the response functions"""
    return list(_modes)


def get_broadening_names():
    """Accepted values of broadening= of the response functions"""
    return list(_broadenings)


def get_integration_names():
    """Accepted values of integration= of the response functions"""
    return list(_integrations)


DEGENERATE_TOL = 1e-8 # |e_a-e_b| below which a pair counts as degenerate
PAIR_TOL = 1e-14 # a pair is skipped when |fac| < PAIR_TOL*delta, see below

# The kernels skip a pair (a,b) when |fac| < PAIR_TOL*delta, fac as
# lindhard_pair returns it. That is a bound on what the pair contributes:
# |fac/(de - omega + i*delta)| <= |fac|/delta at every omega, for a
# degenerate pair (fac = i*delta*f', de = 0) as for any other, so a skipped
# pair changes the response by less than PAIR_TOL times its matrix
# elements. At low T this still drops the occupied-occupied and
# empty-empty pairs more than some 35 to 40 T from the Fermi level: a
# filled occupation rounds to exactly 1 there, and an empty one,
# exp(-e/T), falls below PAIR_TOL*delta. The previous cutoff, |fac| < delta/100, was not relative to
# the contribution: it dropped every degenerate pair with |f'| < 1e-2 at
# any delta, and at delta = 0.1 every pair with |f_a - f_b| < 1e-3, which
# biased the response of metals at T = 0.05 to 0.1 by up to 2e-3.


@jit(nopython=True,cache=True)
def fermi_jit(es,T):
    """Fermi-Dirac occupations at temperature T in the tanh form, which
    does not overflow at low temperature, and a step at zero energy for
    T=0, the occupations of chitk/gridchi.py"""
    out = np.zeros(es.shape[0])
    for i in range(es.shape[0]):
        if T<=0.:
            if es[i]<0.: out[i] = 1.0
        else: out[i] = 0.5*(1. - np.tanh(0.5*es[i]/T))
    return out


@jit(nopython=True,cache=True)
def inverse_temperature(T):
    """1/T, and zero for T=0: with step occupations every f(1-f) of
    lindhard_pair is zero, so f' = 0 there"""
    if T<=0.: return 0.
    return 1./T


@jit(nopython=True,cache=True)
def lindhard_pair(ea,eb,oa,ob,beta,delta,fdeg=1.0):
    """Return (fac,de) for the Lindhard term fac/(de - omega + i*delta) of
    the pair of states a (energy ea, occupation oa) and b (eb, ob).

    For a pair that is not degenerate this is (oa-ob, ea-eb). A degenerate
    pair, ea=eb, would give zero, since oa=ob, but on a k-mesh it stands
    for the intraband continuum around it, where (oa-ob)/(ea-eb) tends to
    the derivative of the Fermi function f'. Dropping it made the static
    response depend on whether a mesh point sits on a nesting point: for
    the half-filled chain at q=pi and T=0.1, a mesh with nk a multiple of
    4 has a pair at the Fermi level with ea=eb, and nk=200 gave -1.1635
    against the -1.2135 of odd nk and of the band integral. A degenerate
    pair gets instead fac = i*delta*f' with de = 0, the term
    f'*i*delta/(i*delta - omega): the static limit f' at omega=0 (the
    isothermal compressibility, or the Pauli term for a spin operator,
    what a q->0 Stoner criterion needs), and zero for |omega| >> delta, as
    charge conservation requires at q=0 exactly, with delta setting the
    crossover. chitk/chijax.py's pair_plan does the same, and so do the
    pair-basis kernels (chitk/pairchi.py's _accumulate and
    chitk/pairchijax.py's band_pair_plan).

    This is the delta -> 0 static limit, the one a converged static
    calculation wants. When delta is instead large enough to resolve the
    mesh in energy differences, the broadened term at that delta has a dip
    of width delta around ea=eb that the neighboring mesh points already
    sample, and the degenerate pair then overcounts by O(f'/nk): for a
    converged finite-delta dynamic calculation use an odd nk, or any mesh
    that does not contain the nesting points. The conserving way of
    broadening the Lindhard function, which keeps the static limit at any
    delta, is Mermin's relaxation-time form, N. D. Mermin, Phys. Rev. B 1,
    2362 (1970), doi:10.1103/PhysRevB.1.2362, which chiAB_q gives with
    broadening="mermin". That path passes fdeg=0, the finite-delta limit of
    a degenerate pair, f'*de/(de - omega + i*delta) -> 0, and takes the
    static limit f' from a separate static response instead."""
    de = ea - eb
    if np.abs(de)<DEGENERATE_TOL: # degenerate pair
        fp = -beta*oa*(1.-oa) # derivative of the Fermi function
        return 1j*delta*fp*fdeg,0.
    return (oa - ob) + 0j,de


@jit(nopython=True,cache=True)
def chiAB_jit(ws1,es1,ws2,es2,omegas,A,B,T,delta,fdeg=1.0):
    """Compute the response function for a single (A,B) operator pair.
    A and B are expected to be local operators, like Sz in site 0"""
    cutoff = PAIR_TOL*delta # below it the pair contributes nothing
    beta = inverse_temperature(T) # thermal broadening
    out  = np.zeros(omegas.shape[0],dtype=np.complex128) # initialize
    n = len(ws1) # number of wavefunctions
    Aws2 = (A@ws2.T).T #[A@w for w in ws2] # compute all matrix elements
    Bws1 = (B@ws1.T).T #[B@w for w in ws1] # compute all matrix elements
    occs1 = fermi_jit(es1,T) # occupations
    occs2 = fermi_jit(es2,T) # occupations
    for i in range(n): # loop over wavefunctions
        oi = occs1[i] # first occupation
        for j in range(n): # loop over wavefunctions
            oj = occs2[j] # second occupation
            fac,de = lindhard_pair(es1[i],es2[j],oi,oj,beta,delta,fdeg) # occupation factor
            if np.abs(fac)<cutoff: continue # skip contribution if too small
            fac *= np.sum(np.conjugate(ws1[i])*Aws2[j]) # add the factor
            fac *= np.sum(np.conjugate(ws2[j])*Bws1[i]) # add the factor
            out = out + fac*(1./(de - omegas + 1j*delta))
    return out


def _site_orbitals(projs):
    """The orbitals of every projector, when each one is a diagonal of
    zeros and ones, as the site projectors of operators.index are; None
    otherwise"""
    out = []
    for p in projs:
        m = p.get_matrix() if hasattr(p,"get_matrix") else p
        m = np.array(algebra.todense(m))
        d = np.diag(m)
        if np.any(m-np.diag(d)!=0.) or np.any((d!=0.)&(d!=1.)): return None
        out.append(np.where(d==1.)[0])
    return out


def _site_average(ws1,ws2,A,B,orbitals):
    """S[a,b] = mean_i <a|P_i A|b><b|P_i B|a>, P_i the projector on the
    orbitals o_i, with a the states ws1 (at k) and b the states ws2 (at
    k+q). The Lindhard sum is linear in the product of the two matrix
    elements, and its factor does not depend on the projector, so the
    trace mode contracts this average once instead of once per
    projector: the transforms A@ws2.T and B@ws1.T are made once, and the
    projected matrix elements are slices of them."""
    Aw2 = A@ws2.T # (orbital, b)
    Bw1 = B@ws1.T # (orbital, a)
    cw1,cw2 = np.conj(ws1),np.conj(ws2)
    S = np.zeros((ws1.shape[0],ws2.shape[0]),dtype=np.complex128)
    for o in orbitals:
        MA = cw1[:,o]@Aw2[o,:] # <a|P_i A|b>
        MB = cw2[:,o]@Bw1[o,:] # <b|P_i B|a>
        S += MA*MB.T
    return S/len(orbitals)


@jit(nopython=True,cache=True)
def chiAB_weights_jit(es1,es2,omegas,S,T,delta,fdeg=1.0):
    """The Lindhard sum of chiAB_jit with the product of the two matrix
    elements of the pair (i,j) given as S[i,j]"""
    cutoff = PAIR_TOL*delta # below it the pair contributes nothing
    beta = inverse_temperature(T) # thermal broadening
    out  = np.zeros(omegas.shape[0],dtype=np.complex128) # initialize
    occs1 = fermi_jit(es1,T) # occupations
    occs2 = fermi_jit(es2,T) # occupations
    for i in range(len(es1)): # loop over wavefunctions
        oi = occs1[i] # first occupation
        for j in range(len(es2)): # loop over wavefunctions
            oj = occs2[j] # second occupation
            fac,de = lindhard_pair(es1[i],es2[j],oi,oj,beta,delta,fdeg)
            if np.abs(fac)<cutoff: continue # skip contribution if too small
            fac *= S[i,j]
            out = out + fac*(1./(de - omegas + 1j*delta))
    return out


def chiAB_matrix(ws1,es1,ws2,es2,energies,Ais,Bjs,temp,delta,fdeg=1.0):
    """The full chiAB matrix at one k-point, (nomega,ni,nj): the Lindhard
    sum of the states ws1 (at k, as rows, energies es1) and ws2 (at k+q)
    for the operators Ais[i] and Bjs[j]. The batched sum of
    chitk/gridchi.py over a single k-point, which chiAB_q runs over the
    whole mesh at once. The precision of the contraction follows ws1
    (complex64 or complex128); the energy denominators are formed in double
    precision and only then rounded, since es1-es2-omega is a
    near-cancellation right where the response is large"""
    from . import gridchi
    cdtype = np.complex64 if np.asarray(ws1).dtype==np.complex64 \
            else np.complex128
    U1 = np.asarray(ws1,dtype=np.complex128).T[None] # columns
    U2 = np.asarray(ws2,dtype=np.complex128).T[None]
    E1 = np.asarray(es1,dtype=np.float64)[None]
    E2 = np.asarray(es2,dtype=np.float64)[None]
    out = gridchi.kernel(U1,E1,U2,E2,np.asarray(energies,dtype=np.float64),
            gridchi.operator_rows(Ais),gridchi.operator_rows(Bjs),
            temp,delta,fdeg=fdeg,cdtype=cdtype)
    return out.astype(cdtype)


@jit(nopython=True,cache=True)
def chiAB_full_matrix_jit(ws1,es1,ws2,es2,omegas,A,B,T,delta):
    """Compute the full matrix of the response function.
    A and B are full operators, for example the full Sz operator"""
    ### WARNING ###
    # this function assumes that the Hamiltonian is spinful and non-Nambu
    ### WARNING ###
    # initialize the result
    ni = ws1.shape[0]//2 # number of operators, dimension of matrix/2
    nj = ni # number of operators
    outm = np.zeros((ni,nj,len(omegas)),dtype=np.complex128) # initialize
    # now do the loop over wavefunctions
    cutoff = PAIR_TOL*delta # below it the pair contributes nothing
    beta = inverse_temperature(T) # thermal broadening
    n = len(ws1) # number of wavefunctions
    Aws2 = (A@ws2.T).T # compute all the applied wavefunctions
    Bws1 = (B@ws1.T).T # compute all the applied wavefunctions 
    # (1 - tanh(beta*E/2))/2 is Fermi-Dirac at T; without the half in the
    # argument it is Fermi-Dirac at T/2, so this path silently answered at
    # half the temperature the caller asked for. The tanh form (rather
    # than 1/(1+exp(beta*E)), which chiAB_jit uses) is kept because it does
    # not overflow at low temperature -- chitk/chijax._occupations writes
    # the same expression.
    occs1 = fermi_jit(es1,T) # occupations, a step at T=0
    occs2 = fermi_jit(es2,T) # occupations
    for i in range(n): # loop over wavefunctions
        oi = occs1[i] # first occupation
        for j in range(n): # loop over wavefunctions
            oj = occs2[j] # second occupation
            fac0,de = lindhard_pair(es1[i],es2[j],oi,oj,beta,delta,1.0) # occupation factor
            if np.abs(fac0)<cutoff: continue # skip contribution if too small
            wci = np.conjugate(ws1[i]) # get this wavefunction
            wcj = np.conjugate(ws2[j]) # get this wavefunction
            Awj = Aws2[j] # get this one
            Bwi = Bws1[i] # get this one
            for ii in range(ni): # loop over rows of the correlator
                for jj in range(nj): # loop over columns of the correlator
                    fac  = np.sum(wci[2*ii:2*ii+2]*Awj[2*ii:2*ii+2]) # add the factor
                    fac *= np.sum(wcj[2*jj:2*jj+2]*Bwi[2*jj:2*jj+2]) # add the factor
                    outm[ii,jj,:] += fac0*fac*(1./(de - omegas + 1j*delta)) # add contribution
    return outm # return result


@jit(nopython=True,parallel=True,cache=True)
def chiAB_full_matrix_jit_kmesh(ws1k,es1k,ws2k,es2k,omegas,A,B,T,delta):
    """Parallelize over kpoints"""
    nk = es1k[:,0].shape[0] # number of kpoints
    ni = es1k[0,:].shape[0]//2 # number of operators, dimension of matrix/2
    nj = ni # number of operators
    out = np.zeros((nk,ni,nj,len(omegas)),dtype=np.complex128) # initialize
    for ik in prange(nk): # parallel loop over kpoints
        ws1 = ws1k[ik,:,:].copy()
        ws2 = ws2k[ik,:,:].copy()
        es1 = es1k[ik,:].copy()
        es2 = es2k[ik,:].copy()
        out[ik,:,:,:] = chiAB_full_matrix_jit(ws1,es1,ws2,es2,omegas,A,B,T,delta)
    return out

import scipy.linalg as lg

def chiAB_matrix_ksum(h,ks,q,omegas,A,B,T,delta,occupations=None):
    """Perform the integral over k, using parallelization
    over kpoints. occupations, see chiAB_q"""
    # this function is currently only implemented for spinful
    # a spinless and Nmabu implementation needs to be done
    if h.has_eh: raise NotImplementedError("the full-matrix response "
            "chiAB_matrix_ksum is not implemented for a Nambu Hamiltonian "
            "(h.has_eh)")
    from .. import check
    check.require_spin(h,"the full-matrix response chiAB_matrix_ksum")
    hk = h.get_hk_gen() # get generator
    n = h.intra.shape[0] # shape
    nk = len(ks) # number of kpoints
    # storages for all kpoints
    es1k = np.zeros((nk,n),dtype=np.float64) # storage
    es2k = np.zeros((nk,n),dtype=np.float64) # storage
    ws1k = np.zeros((nk,n,n),dtype=np.complex128) # storage
    ws2k = np.zeros((nk,n,n),dtype=np.complex128) # storage
    ik = 0 # counter
    for k in ks: # loop over kpoints
        # densify: hk(k) is sparse for an is_sparse Hamiltonian, which
        # scipy.linalg.eigh does not take
        m1 = algebra.todense(hk(k)) # get Hamiltonian
        es1,ws1 = lg.eigh(m1)
        ws1 = np.array(ws1.T,dtype=np.complex128)
        m2 = algebra.todense(hk(k+q)) # get Hamiltonian
        es2,ws2 = lg.eigh(m2)
        ws2 = np.array(ws2.T,dtype=np.complex128)
        # now store all
        es1k[ik,:] = es1[:]
        es2k[ik,:] = es2[:]
        ws1k[ik,:,:] = ws1[:,:]
        ws2k[ik,:,:] = ws2[:,:]
        ik += 1
    if occupations is not None: # the levels of the loop, see chiAB_q
        es1k = occupations.energies(es1k,T)
        es2k = occupations.energies(es2k,T)
    # and now perform the calculation in parallel
    out = chiAB_full_matrix_jit_kmesh(ws1k,es1k,ws2k,es2k,omegas,A,B,T,delta)
    out = np.transpose(out,(0,3,1,2)) # switch the indexes
    return np.mean(out,axis=0) # average over kpoints








