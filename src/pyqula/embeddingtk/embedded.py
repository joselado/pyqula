import numpy as np
from .. import filewrite

from .. import algebra

# define an embedded object based on a Hamiltonian

class Embedded_Hamiltonian():
    """A Hamiltonian H with a retarded selfenergy added to its unit cell, a
    matrix or a callable of the energy (object2selfenergy). For a periodic H
    every cell of the crystal has the selfenergy, which is what keeps the
    momentum defined, so the average of get_kdos over the Brillouin zone is
    the DOS of get_ldos, and the result does not depend on the size of the
    cell the crystal is written in"""
    def __init__(self,H,delta=1e-4,selfenergy=None):
        self.H = H.copy() # copy Hamiltonian
        # delta is the default height of the selfenergy wherever a routine
        # has no G0 height of its own
        self.selfenergy = object2selfenergy(selfenergy,H,delta=delta)
        self.delta = delta
        self.has_selfenergy = selfenergy is not None
    def get_density_matrix(self,delta=None,**kwargs):
        """Return the density matrix, in the index convention of
        Hamiltonian.get_density_matrix (see get_dm). It needs a selfenergy
        analytic in the upper half plane, see get_dm"""
        if delta is None: delta = self.delta # default broadening
        return get_dm(self,delta=delta,**kwargs)
    def get_gf(self,mode=None,chain_error=None,**kwargs):
        """Green's function of the unit cell with the selfenergy, on every
        cell of a periodic H. The selfenergy is taken at the height delta of
        G0, the default of Hamiltonian.get_gf when delta= is not given. mode
        and chain_error are the k-sum and the threshold of the decimations of
        Hamiltonian.get_gf, which the selfenergy does not take"""
        from ..htk.green import gf_delta,scaled_energy
        delta = kwargs.pop("delta",None) # height of G0
        if delta is None: delta = scaled_energy(self.H,gf_delta)
        ksum = dict(chain_error=chain_error)
        if mode is not None: ksum["mode"] = mode # None, the default one
        if self.H.dimensionality>0 and self.has_selfenergy:
            if self.H.dimensionality==3:
                raise NotImplementedError("the k-sum of the Green's function "
                        "in 3d goes over the bands of a Hermitian "
                        "Hamiltonian, and with a selfenergy in every cell the "
                        "Hamiltonian is not Hermitian; in 3d only get_kdos "
                        "is available with a selfenergy")
            selfe = self.selfenergy(delta=delta,**kwargs) # at that height
            h = self.H.get_dense() # the crystal with it in every cell
            h.intra = algebra.todense(h.intra) + algebra.todense(selfe)
            return h.get_gf(delta=delta,**ksum,**kwargs)
        gf0 = self.H.get_gf(delta=delta,**ksum,**kwargs)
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
        else: # the boundary selfenergy
            from .boundaryembedding import boundary_selfenergy_matrix
            sigma = lambda e,d: boundary_selfenergy_matrix(self,
                    self.selfenergy,e,d)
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
    width of the bounds, at least 1, and never above emin_highest. The width
    counts the empty states only up to as far above the Fermi energy as the
    lower bound is below it: a vacancy, a site at 1e6, is not integrated, and
    a contour that grows with it needs far more points. In a superconductor
    the hole copy of that site is an occupied level at -1e6, so the contour
    has to start below it, and a density matrix there takes much longer. An
    explicit emin above the lower bound would leave the states below it out
    of the density matrix, and is refused"""
    lower,upper = spectral_bounds(self,delta=delta)
    if emin is None:
        margin = max(1.,(min(upper,abs(lower))-lower)/4.)
        return min(emin_highest,lower-margin)
    if emin>lower:
        raise ValueError("the density matrix integrates from emin=%g, "
                "which is above %g, a lower bound of the spectrum of the "
                "embedded system, so the states below emin would be left "
                "out; leave emin=None, which starts below the spectrum, or "
                "pass an emin below %g"%(emin,lower,lower))
    return emin


def _energy_unit(self):
    """The largest hopping of the crystal whose density matrix get_dm
    integrates (htk.kchain.energy_scale)"""
    from ..htk.kchain import energy_scale
    if hasattr(self,"embedding"): self = self.embedding # a ContourGreen
    return energy_scale(self.H)


def contour_green(self):
    """The Green's function of self as get_dm reads it, a function of the
    energy and of delta. The threshold of its decimations is a hundredth of
    the distance y to the real axis, or the usual 1e-3 of the hopping when
    that is smaller. What a decimation leaves out moves a level at the Fermi
    energy by about its square over y, so with a fixed threshold a flat band
    or a bound state there is lost close to the axis"""
    from ..htk.kchain import chain_scale
    source = getattr(self,"embedding",self) # of a ContourGreen
    if source.H.dimensionality not in (1,2): return self.get_gf # no chain
    if hasattr(source,"gf_mode") and source.selfenergy is not None:
        return self.get_gf # a finite system with a boundary selfenergy
    tc = chain_scale(source.H)
    def g(energy=0.,delta=1e-2,**kwargs):
        y = abs(np.imag(energy)+delta)
        return self.get_gf(energy=energy,delta=delta,
                chain_error=min(1e-3,1e-2*y/tc),**kwargs)
    return g


def axis_green(self,scale,**kwargs):
    """The Green's function G(iy) that fermi_segment integrates, a function
    of y, with scale the largest hopping. At the height y the k-sum needs a
    mesh of about 8/y points, or an adaptive integral that resolves nearly
    bare poles, so its cost would diverge at the real axis. The weight of
    those points in the segment goes as y, so the k-sum stops improving
    there: the mesh is the one of the height 1e-2 scale, and nk_floor points
    below 5e-4 scale, where an adaptive integral is replaced by that mesh too
    ("renormalization", exact in 1d). A mode that reads the nk of the caller
    takes it at every y"""
    from copy import copy
    from .. import embedding,keywords
    def adaptive(mode): # whether the k-sum of this mode is adaptive
        modes = ("adaptive","adaptative","full_adaptive")
        return keywords.canonical(mode,modes) in modes
    def g(y):
        low = abs(y)<5e-4*scale # close to the real axis
        nk = embedding.nk_floor if low else embedding.k_mesh(1e-2)
        kw = dict(kwargs,energy=0.,delta=y)
        if hasattr(self,"embedding"): # a ContourGreen, it reads no nk
            kw["nk"] = min(nk,embedding.nk_contour_cap)
            return contour_green(self.embedding)(**kw)
        if self.H.dimensionality not in (1,2): return self.get_gf(**kw)
        if hasattr(self,"gf_mode"): # an Embedding, its mode is an attribute
            if kw.get("nk") is None: kw["nk"] = nk
            eb = copy(self) # shallow, only the mode differs
            if low and adaptive(eb.gf_mode): eb.gf_mode = "renormalization"
            return contour_green(eb)(**kw)
        if low and adaptive(kw.get("mode","adaptive")):
            kw["mode"] = "renormalization"
        return contour_green(self)(**kw) # an Embedded_Hamiltonian
    return g


def fermi_segment(g,delta,scale):
    """int_0^delta [G(iy) + G(-iy)] dy, the vertical end of the contour of
    get_dm at the Fermi energy, with g(y) = G(iy). A level at E0 gives
    -2 E0/(y^2 + E0^2), sharp in y when E0 is much smaller than delta. In
    s = log(y) the integrand is smooth on a scale of order one for any
    system, since G is analytic off the real axis, which is |Im s| < pi/2.
    So a fixed rule is enough, 10 Gauss points on each interval of s of
    length 3 or so, good to about 1e-7, and it does not follow the noise of
    a decimation at a flat band. It stops at y = 1e-6 scale, with scale the
    largest hopping, and the rest is one midpoint"""
    f = lambda y: g(y) + g(-y)
    ymin = min(delta,1e-6*scale)
    out = ymin*f(ymin/2.)
    length = np.log(delta/ymin)
    n = int(np.ceil(length/3.1)) # three intervals from 1e-6 to 1e-2
    xs,ws = np.polynomial.legendre.leggauss(10)
    for i in range(n):
        for (x,w) in zip(xs,ws):
            y = ymin*np.exp(length/n*(i+(1.+x)/2.))
            out = out + w*length/(2.*n)*y*f(y) # dy = y ds
    return out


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
        real axis, and not a broadening of the levels. The two semicircles
        run from emin to the Fermi energy at a height delta, and two
        vertical segments close them, int_0^delta dy [G(E+iy)+G(E-iy)]
        at the Fermi energy (fermi_segment) and at emin, where there is no
        level and one midpoint is enough. The segment at the Fermi energy is
        a fixed Gauss rule in log(y), down to 1e-6 of the largest hopping,
        62 Green's functions at the default delta and a hopping of one, so
        a level at a distance E0 from the Fermi energy much smaller than
        delta, as a bound state or a Yu-Shiba-Rusinov state, is counted
        as occupied or empty, also when the hopping is smaller than delta.
        A level closer than about 1e-6 of the hopping counts as half
        filled. eps bounds the error, and in 1d with hoppings of order
        one it is typically 1e-6 or below. In 2d the k-meshes of the
        contour points set the error (embedding.contour_mesh). On the
        spinless square metal at the default delta and eps, against the exact
        density, the onsite energies -1.3, -0.6, 0.37, 0.9 and 2.1 give 5.6e-4,
        1.6e-5, 6.6e-5, 3.0e-4 and 1.7e-4, so a 2d metal at the default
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
        (bug_audit_9.md #78), and on the square metal to 3e-6 to 1.3e-5 at
        0.37, -0.6 and 0.9. A gapped 2d crystal is good to about 3e-6 at the
        default. The occupations next to a strong impurity in a 2d semimetal
        are the worst case: with V=1000 on one site of the honeycomb
        lattice the neighbor gives 0.531, and the exact value is 0.520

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
    default it is tied to that distance too (embedding.resolve_nk). The
    segment at the Fermi energy goes down to the real axis, so there the
    meshes stop at a finite size (axis_green).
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
    scale = _energy_unit(self) # the largest hopping
    gf = contour_green(self)
    fa = lambda e: gf(energy=e,delta=delta,**kwargs) # advanced
    fr = lambda e: gf(energy=e,delta=-delta,**kwargs) # retarded
    from ..integration import complex128contour
    from ..dostk.simplexdos import keep_green_mesh
    with keep_green_mesh(): # one mesh of the tetrahedra for the contour
        Ra = complex128contour(fa,xmin=emin,xmax=0.,eps=eps,mode="upper")
        Rr = complex128contour(fr,xmin=emin,xmax=0.,eps=eps,mode="lower")
        # the two vertical ends that close the contour, at the Fermi energy
        # and at emin, int_0^delta dy [G(E+iy) + G(E-iy)]. There is no level
        # at emin, so there the midpoint rule is enough
        Gf = fermi_segment(axis_green(self,scale,**kwargs),delta,scale)
        Ge = delta*(gf(energy=emin,delta=delta/2.,**kwargs)
                    + gf(energy=emin,delta=-delta/2.,**kwargs))
    rho = 1j*(Ra-Rr)/(2.*np.pi) # usual density matrix
    rho = rho + (Gf-Ge)/(2.*np.pi)
    return np.transpose(rho) # full_dm convention



def get_A(self,delta=None,**kwargs):
    if delta is None: # 1e-3 times the largest hopping
        from ..topologytk.green import scaled_energy
        delta = scaled_energy(self.H,1e-3)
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
    from ..htk.green import gk_delta,scaled_energy
    delta = kwargs.pop("delta",None)
    if delta is None: delta = scaled_energy(self.H,gk_delta)
    def f(e,k): # function to evaluate
        gf0 = self.H.get_gk_gen(delta=delta,**kwargs)(e=e,k=k) # G0
        selfe = self.selfenergy(energy=e,delta=delta,**kwargs) # selfenergy
        gf = algebra.inv(algebra.inv(gf0) - selfe) # full Green's function
        return -np.trace(gf).imag/np.pi # k-resolved DOS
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







