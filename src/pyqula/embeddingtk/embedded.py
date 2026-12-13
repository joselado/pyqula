import numpy as np
from .. import filewrite

from .. import algebra

# define an embedded object based on a Hamiltonian

class Embedded_Hamiltonian():
    def __init__(self,H,delta=1e-4,selfenergy=None):
        self.H = H.copy() # copy Hamiltonian
        # delta is the default height of the selfenergy wherever a routine
        # has no G0 height of its own
        self.selfenergy = object2selfenergy(selfenergy,H,delta=delta)
        self.delta = delta
    def get_density_matrix(self,delta=None,**kwargs):
        """Return the density matrix, in the index convention of
        Hamiltonian.get_density_matrix (see get_dm). It needs a selfenergy
        analytic in the upper half plane, see get_dm"""
        if delta is None: delta = self.delta # default broadening
        return get_dm(self,delta=delta,**kwargs)
    def get_gf(self,**kwargs):
        """Green's function with the selfenergy. The selfenergy is taken
        at the height delta of G0, the default of Hamiltonian.get_gf when
        delta= is not given"""
        from ..htk.green import get_gf as h_get_gf
        delta = kwargs.pop("delta",_default_delta(h_get_gf)) # height of G0
        gf0 = self.H.get_gf(delta=delta,**kwargs)
        selfe = self.selfenergy(delta=delta,**kwargs) # at the same height
        gf = algebra.inv(algebra.inv(gf0) - selfe) # full Green's function
        return gf # return full Green's function
    def set_multihopping(self,*args):
        self.H.set_multihopping(*args)
    def copy(self):
        from copy import deepcopy
        return deepcopy(self)
    def get_ldos(self,write=None,**kwargs):
        """LDOS of the embedded cell, returned as (positions, LDOS) and
        written to LDOS.OUT unless write=False"""
        write = filewrite.resolve(write,True) # the call, else the global switch
        A = get_A(self,**kwargs) # spectral function
        r = np.diag(A).real
        r = self.H.full2profile(r) # resum components
        if write: self.H.geometry.write_profile(r,name="LDOS.OUT")
        return self.H.geometry.r,r # return LDOS
    def get_kdos(self,**kwargs): return get_kdos(self,**kwargs)



def _default_delta(f):
    """The default delta of the routine f that builds a G0, so that the
    selfenergy is added at the same height without a second copy of it"""
    import inspect
    return inspect.signature(f).parameters["delta"].default


def _dagger(s):
    """Hermitian conjugate of a matrix, sparse or dense, or of a number"""
    if np.isscalar(s): return np.conjugate(s)
    return s.conj().T


def object2selfenergy(self,H,delta=1e-4,**kwargs):
    """The selfenergy as a function of energy= and delta=. A matrix or a
    callable is the retarded selfenergy, and for delta<0 the advanced one
    is returned, its continuation Sigma(z) = Sigma(z^*)^dagger, the same
    contract as the boundary embedding (embeddingtk/boundaryembedding.py):
    the Hermitian conjugate, not the element-wise one, whatever the
    symmetries of the Hamiltonian. A callable is evaluated at complex
    energies by the density matrix, so it has to be analytic in the upper
    half plane, as a causal selfenergy is; one that is not carries
    analytic=False (embeddingtk.selfenergies.semimetal) and get_dm refuses
    it (bug_audit_6.md #13).

    A callable that names delta in its signature is handed energy=z and
    delta=, and has to return Sigma(z + i delta) itself. Any other callable
    is handed energy=z+i delta and no delta, so a function of the energy
    alone gives the Sigma that goes with G(z + i delta)
    (embeddingtk.selfenergies.names_delta)."""
    if self is None: # no selfenergy provided
        return lambda **kwargs: 0.
    elif algebra.ismatrix(self): # matrix provided
      if H.intra.shape[0]==self.shape[0]:
        def f(delta=delta,**kwargs):
            if delta<0.: return _dagger(self) # advanced selfenergy
            return self # retarded selfenergy
        return f
      else: # unrecognized
          raise ValueError("the selfenergy matrix does not have the same "
                  "dimension as the Hamiltonian")
    elif callable(self): # the retarded selfenergy as a function of energy
        from .selfenergies import names_delta
        if names_delta(self): # it adds i delta itself
            retarded = lambda z,d,**kw: self(energy=z,delta=d,**kw)
        else: # it is handed the complex energy z + i delta
            retarded = lambda z,d,**kw: self(energy=z+1j*d if d!=0. else z,
                                             **kw)
        def f(energy=0.,delta=delta,**kwargs):
            if delta<0.: # advanced, the continuation below the real axis
                return _dagger(retarded(np.conjugate(energy),-delta,**kwargs))
            return retarded(energy,delta,**kwargs)
        f.analytic = getattr(self,"analytic",True)
        return f
    else: 
        raise TypeError("the selfenergy must be a matrix of the same "
                "dimension as the Hamiltonian, or a callable returning one")


def embed_hamiltonian(self,**kwargs):
   EB = Embedded_Hamiltonian(self,**kwargs)
   return EB



# The highest start of the contour of get_dm. It was the fixed emin of
# every density matrix, and it is kept as the start whenever the spectrum
# lies above it, so that the result of a system with a dissipative
# selfenergy, whose spectral function has tails Gamma/(pi E^2) and so
# depends on emin, does not move (bug_audit_12.md #13)
emin_highest = -10.


def _row_sums(m):
    """sum_j |m_ij| of a dense or sparse matrix, as a flat array"""
    return np.asarray(abs(m).sum(axis=1)).ravel()


def _gershgorin(onsite,hoppings):
    """(lower, upper) Gershgorin bounds of the real part of the spectrum
    from the rows of the matrix onsite, with the hoppings of those rows
    to other cells, a dict {d: matrix} without d=(0,0,0). A hopping whose
    -d is not stored enters with its Hermitian conjugate too"""
    d = np.asarray(onsite.diagonal())
    r = _row_sums(onsite) - np.abs(d) # off-diagonal part of the row
    for key in hoppings:
        r = r + _row_sums(hoppings[key])
        if tuple(-np.array(key)) not in hoppings: # its conjugate is implied
            r = r + _row_sums(hoppings[key].T)
    return np.min(d.real - r),np.max(d.real + r)


def _hermitian_lower_bound(s):
    """A lower bound of the spectrum of the Hermitian part of the
    selfenergy s, a matrix or a number, from its Gershgorin discs; by
    Weyl's inequality it adds to the bound of the Hamiltonian, and the
    real part of every pole lies above the sum"""
    if np.isscalar(s): return float(np.real(s))
    a = (s + s.conj().T)/2. # Hermitian part, dense or sparse
    return _gershgorin(a,{})[0]


def _bound_source(self):
    """The Hamiltonian rows, the hoppings to other cells and the
    selfenergy, as a function of the energy, that set the spectrum of
    the system whose density matrix get_dm integrates"""
    if hasattr(self,"embedding"): self = self.embedding # a ContourGreen
    if hasattr(self,"m"): # an Embedding
        from ..embedding import _embedded_cell
        hc = _embedded_cell(self) # the cell the defect m lives in
        hops = hc.get_dict()
        rows = [self.m,hops.pop((0,0,0))] # the defect and the pristine cells
        if self.selfenergy is None: sigma = None
        else: # the boundary selfenergy, s(z) times the edge matrix
            from .boundaryembedding import selfe_generator
            if self.boundary_embedding_generator is None:
                self.boundary_embedding_generator = selfe_generator(self.H)
            gen = self.boundary_embedding_generator
            s = self.selfenergy
            sigma = lambda e,d: (s(e,d) if callable(s) else s)*gen
        return rows,hops,sigma
    hops = self.H.get_dict() # an Embedded_Hamiltonian
    rows = [hops.pop((0,0,0))]
    sigma = lambda e,d: self.selfenergy(energy=e,delta=d)
    return rows,hops,sigma


def spectral_bounds(self,delta=1e-2):
    """(lower, upper) bounds of the real part of the spectrum of the
    system whose density matrix get_dm integrates: the Gershgorin bounds
    of the onsite rows (the defect m and the pristine cell of an
    Embedding) with the hoppings to the other cells, and the lower one
    shifted down by the Gershgorin bound of the Hermitian part of the
    selfenergy, when it is negative. A selfenergy that depends on the
    energy has no bound of this kind, so it is taken at the lower bound
    of the Hamiltonian, at the height delta: exact for a constant one,
    and an estimate for a callable"""
    rows,hops,sigma = _bound_source(self)
    bs = [_gershgorin(r,hops) for r in rows]
    lower,upper = min(b[0] for b in bs),max(b[1] for b in bs)
    if sigma is not None:
        lower = lower + min(0.,_hermitian_lower_bound(sigma(lower,delta)))
    return lower,upper


def contour_start(self,emin=None,delta=1e-2):
    """The start emin of the contour of get_dm, below the spectrum. By
    default the lower spectral bound minus a margin of a quarter of the
    width of the bounds, at least 1, and never above emin_highest. An
    explicit emin above the lower bound would leave the states below it
    out of the density matrix, and is refused"""
    lower,upper = spectral_bounds(self,delta=delta)
    if emin is None:
        margin = max(1.,(upper-lower)/4.)
        return min(emin_highest,lower-margin)
    if emin>lower:
        raise ValueError("the density matrix integrates from emin=%g, "
                "which is above %g, a lower bound of the spectrum of the "
                "embedded system, so the states below emin would be left "
                "out; leave emin=None, which starts below the spectrum, or "
                "pass an emin below %g"%(emin,lower,lower))
    return emin


def get_dm(self,delta=1e-2,emin=None,eps=1e-4,**kwargs):
    """Get the density matrix

    It is returned in the index convention of densitymatrix.full_dm,
    dm[i,j] = sum_occ conj(psi_i) psi_j, the transpose of the usual rho,
    so that sum(dm*A) = Tr(dm.T@A) gives <A> here as it does for
    Hamiltonian.get_density_matrix. The resolvent integral below gives
    rho itself, hence the final transpose.

    emin: the start of the contour, below every occupied state. By
        default (None) it is the Gershgorin lower bound of the spectrum of
        the embedded system minus a margin, and -10 when that is lower
        (contour_start). An explicit emin above the bound is refused. A
        fixed emin=-10 used to leave out a band wider than 20 and a deep
        impurity level: an impurity -15 on a chain gave the occupation
        0.0044 instead of 0.9956 (bug_audit_12.md #13). With a
        dissipative selfenergy the spectral function has tails
        Gamma/(pi E^2), so the result depends on emin by construction
    eps: absolute tolerance of the adaptive contour integral, kept apart
        from the keywords that go to get_gf
    delta: a regulator, the height of the contour above (and below) the
        real axis, and no longer the Lorentzian broadening of the levels.
        The two semicircles run from emin to the Fermi energy at a height
        delta, and the two vertical segments that close them are added by
        the midpoint rule, delta/2pi [G(i delta/2) + G(-i delta/2)
        - G(emin + i delta/2) - G(emin - i delta/2)], whose error goes as
        delta^3. Without the segments the occupations were a Lorentzian
        step with tails delta/E, 2e-3 off at delta=1e-2 next to a gap or a
        Fermi surface. At the default delta=1e-2 and eps the error
        measured against exact density matrices was 1.6e-7 to 2.6e-7 on
        chains with a selfenergy and about 4e-7 on two 1d crystals
        (future_development/bug_audit_6.md, the embedding entry); the
        ends to first order, at the height delta, gave 2e-5 to 3e-5 with
        a selfenergy and 2.5e-6 to 3.7e-6 on the 1d crystals. In 2d
        the ends do not set the error, the k-meshes of the contour
        points do (embedding.contour_mesh). On the spinless square metal
        at the default delta and eps, against the exact density, the
        onsite energies -1.3, -0.6, 0.37, 0.9 and 2.1 give 5.6e-4,
        1.6e-5, 5.8e-5, 3.0e-4 and 1.7e-4, so a 2d metal at the default
        is good to about 1e-4 to 6e-4 and not to 1e-6. The cost scatters
        too: 2 s at 0.37 and about 270 s at -1.3 and 2.1, where the
        adaptive contour takes 10^4 points instead of about 100; the
        likely reason, not checked yet, is that the mesh 8/eta changes by
        one point at a time and the integrand jumps there
        (bug_audit_6.md, the embedding entry). The mesh of
        the points close to the real axis is the module setting
        embedding.nk_contour_cap (50); raising it lowers the error, on
        the honeycomb lattice to 4e-6 at cap 100 and 1.6e-7 with no cap
        (embedding.nk_contour_cap = 10**9) at about three times the time
        (bug_audit_9.md #78), and on the square metal this was not
        measured yet. A gapped 2d crystal is good to about 3e-6 at the
        default. The ends cost four Green's functions

    The integral runs on a contour of complex energies, which needs a
    selfenergy analytic in the upper half plane. A constant matrix is, and
    so is a causal callable; one marked analytic=False, such as the
    semimetal selfenergy -i Gamma |E|, gave entries off by 0.3 against the
    real-axis integral, and is refused (bug_audit_6.md #13). This holds for
    Embedded_Hamiltonian and for the boundary embedding of Embedding.
    A callable that names delta is handed energy=z and delta= and has to
    return Sigma(z + i delta), and any other callable is handed the
    energy z + i delta, so that the selfenergy and G(z + i delta) are one
    analytic function, in both embeddings (object2selfenergy). Before, a
    callable of the energy alone got z without the i delta, and the error went
    as delta, 7e-4 at delta=1e-2 on a chain with Sigma = 0.8/(E - 0.5 +
    0.6i) on its two ends (bug_audit_6.md, the embedding entry).

    An Embedding in a 3d crystal takes gf_mode="triangle" by default, since
    the tetrahedra are the only bulk Green's function there. They take the complex
    energy of each contour point as a real energy with a broadening. The
    contour took 60 and 76 points at the default eps on
    the two diamond crystals that were measured. The nk^3 mesh is
    diagonalized once for the whole contour and the lower half reuses the
    points of the upper half (dostk.simplexdos.keep_green_mesh), but each
    point still pays a sum over the simplices of the mesh, so pass an nk
    that resolves the bands, not the default of the real-axis sweeps
    (future_development/qtci_dos_green.md). In 2d, in the default
    gf_mode "adaptive", Embedding.get_density_matrix integrates
    embedding.ContourGreen instead: the contour points take a mesh tied to
    their distance to the real axis (embedding.contour_mesh), since the
    integrand over k is smooth there, and no nk of the caller is read.
    With gf_mode="renormalization" the nk of the caller is used, and by
    default it is tied to that distance too (embedding.resolve_nk).
    """
    if getattr(getattr(self,"selfenergy",None),"analytic",True) is False:
        raise NotImplementedError("the density matrix of an embedded "
                "system is a contour integral over complex energies, which "
                "needs a selfenergy analytic in the upper half plane, and "
                "this one is marked analytic=False (the semimetal "
                "selfenergy -i Gamma |E| has no analytic continuation). "
                "Use get_ldos and get_gf, which work at real energies, or "
                "a selfenergy analytic in the upper half plane")
    emin = contour_start(self,emin=emin,delta=delta) # below the spectrum
    fa = lambda e: self.get_gf(energy=e,delta=delta,**kwargs) # advanced
    fr = lambda e: self.get_gf(energy=e,delta=-delta,**kwargs) # retarded
    from ..integration import complex128contour
    from ..dostk.simplexdos import keep_green_mesh
    with keep_green_mesh(): # one mesh of the tetrahedra for the contour
        Ra = complex128contour(fa,xmin=emin,xmax=0.,eps=eps,mode="upper")
        Rr = complex128contour(fr,xmin=emin,xmax=0.,eps=eps,mode="lower")
        # the two vertical ends that close the contour, at the Fermi energy
        # and at emin, int_0^delta dy [G(E+iy) + G(E-iy)], by the midpoint
        # rule, delta [G(E+i delta/2) + G(E-i delta/2)]
        f = lambda e: (self.get_gf(energy=e,delta=delta/2.,**kwargs)
                       + self.get_gf(energy=e,delta=-delta/2.,**kwargs))
        ends = f(0.) - f(emin)
    rho = 1j*(Ra-Rr)/(2.*np.pi) # usual density matrix
    rho = rho + delta/(2.*np.pi)*ends
    return np.transpose(rho) # full_dm convention



def get_A(self,delta=1e-3,**kwargs):
    Ra = self.get_gf(delta=delta,**kwargs) # advanced
    Rr = self.get_gf(delta=-delta,**kwargs) # retarded
    return 1j*(Ra-Rr)/(2.*np.pi) # return the spectral fucntion



def get_kdos(self,energies=None,kpath=None,write=None,**kwargs):
    """Compute k-resolved DOS. Returns the k index, the energy and the
    k-resolved DOS as three columns, and writes them to KDOS.OUT unless
    write=False. The selfenergy is taken at the height delta of G0, the
    default of Hamiltonian.get_gk_gen when delta= is not given"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    # the selfenergy at the height of G0, the default of get_gk_gen
    delta = kwargs.pop("delta",_default_delta(self.H.get_gk_gen))
    def f(e,k): # function to evaluate
        gf0 = self.H.get_gk_gen(delta=delta,**kwargs)(e=e,k=k) # G0
        selfe = self.selfenergy(energy=e,delta=delta,**kwargs) # selfenergy
        gf = algebra.inv(algebra.inv(gf0) - selfe) # full Green's function
        return -np.trace(gf).imag # return full Green's function
    if energies is None: energies = np.linspace(-1.0,1.0,100)
    kpath = self.H.geometry.get_kpath(kpath=kpath,write=write) # get the kpath
    out = [] # rows of k index, energy, kdos
    for ik in range(len(kpath)):
        print("Doing",ik)
        for ie in energies:
            out.append([ik,ie,f(ie,kpath[ik])])
    out = np.array(out).T # three columns
    if write:
        fo = open("KDOS.OUT","w")
        for (ik,ie,d) in out.T:
            fo.write(str(int(ik))+" ")
            fo.write(str(ie)+" ")
            fo.write(str(d)+"\n")
        fo.close()
    return out[0],out[1],out[2]







