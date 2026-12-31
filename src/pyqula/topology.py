# library to calculate topological properties
from . import keywords

from . import filewrite
import numpy as np
from scipy.sparse import bmat, csc_matrix
import scipy.linalg as lg
import scipy.sparse.linalg as slg
from . import multicell
from . import klist
from . import operators
from . import inout
from . import timing
from . import algebra
from . import parallel
from .kpointstk.kmesh import nk_per_direction,filling_nk
from .kpointstk.broadening import mesh_delta
from .check import require_hermitian
from .htk.eigenvectors import peigh_bloch
from numba import jit

# the formalisms of the Berry curvature, selected by mode=
_BERRY_MODES = ("Wilson","Green")


def berry_mode(mode):
    """The formalism mode= of the Berry curvature as _BERRY_MODES spells it,
    in any case; an unknown one raises ValueError"""
    mode = keywords.canonical(mode,_BERRY_MODES)
    if mode not in _BERRY_MODES:
        raise ValueError("unknown mode "+repr(mode)+" for the Berry "
                "curvature; the accepted ones are "
                +", ".join(repr(m) for m in _BERRY_MODES))
    return mode


def check_green_states(h,window=None,max_waves=None):
    """Refuse a choice of the states with the Green's function curvature,
    which is always the one of all the states below zero energy: a window,
    max_waves, or a sector, which h carries as its own generator of the
    occupied states, h.os_gen"""
    if h.non_hermitian: remedy = (" The other formalism, mode='Wilson', "
            "needs a Hermitian Hamiltonian, so for this one the choice is "
            "not available")
    else: remedy = " Use mode='Wilson' without an operator"
    what = "the curvature of mode='Green', which operator= switches to, " \
           "takes all the states below zero energy, "
    if window is not None or max_waves is not None:
        raise ValueError(what+"and window= or max_waves= was given."+remedy)
    if getattr(h,"os_gen",None) is not None:
        raise ValueError(what+"and this Hamiltonian is restricted to a "
            "sector of them (h.os_gen)."+remedy)



@keywords.renamed_keywords(silent=keywords.silent_alias)
def get_berry_curvature_path(h,kpath=None,dk=0.01,
      window=None,max_waves=None,nk=600,
      mode="Wilson",delta=None,reciprocal=False,operator=None,
      verbose=False,write=None):
    """Berry curvature along a k-path. Returns the index of each kpoint
    and the curvature there, and writes the kpoint and curvature to
    BERRY_CURVATURE.OUT (and the path to the k-path files) unless
    write=False.

    delta, for mode="Green", which operator= switches to, smooths the
    curvature where the direct gap is below 10*delta, see mesh_chern. It is
    1e-3 times the largest hopping of H by default. window and
    max_waves need mode="Wilson" without an operator. With an operator
    the derivatives in k are taken at fixed positions of the sites, and
    without one every orbital is at the origin of its cell, so the
    curvature at each k-point depends on the cell each site is folded into,
    see get_berry_curvature_master"""
    silent = not verbose # print the progress if verbose
    mode = berry_mode(mode)
    write = filewrite.resolve(write,True) # the call, else the global switch
    operator = get_operator(h,operator)
    kpath = klist.get_kpath(h.geometry,kpath=kpath,nk=nk,write=write) # take default kpath
    tr = timing.Testimator("BERRY CURVATURE",silent=silent)
    ik = 0
    if operator is not None: mode="Green" # Green function mode
    if mode=="Green": # build the k -> curvature function once
        check_green_states(h,window=window,max_waves=max_waves)
        if delta is None: delta = scaled_energy(h,1e-3)
        fgreen = berry_green_function(h,delta=delta,operator=operator)
    def getb(k):
      if reciprocal:  k = h.geometry.get_k2K_generator()(k) # convert
      if mode=="Wilson":
        b = berry_curvature(h,k,dk=dk,window=window,max_waves=max_waves)
      else: b = fgreen(k)
      return b
    if parallel.cores==1: # serial execution
      bs = []
      for k in kpath:
        tr.remaining(ik,len(kpath))
        ik += 1
        bs.append(getb(k))
    else: # parallel execution
        bs = parallel.pcall(getb,kpath)
    bs = np.array(bs,dtype=float)
    if write:
        fo = open("BERRY_CURVATURE.OUT","w") # open file
        for (k,b) in zip(kpath,bs):
            fo.write(str(k[0])+"   "+str(k[1])+"   "+str(b)+"\n")
        fo.close() # close file
    return np.arange(len(bs)),bs


# alias for compatibility
write_berry = get_berry_curvature_path






def berry_phase(h,nk=60,kpath=None,write=None):
    """ Calculates the Berry phase of the states below zero energy, along the
    Brillouin zone in one dimension, or along the closed path kpath

    nk: k-points of the one-dimensional zone. The error falls as 1/nk^2 and
      it is larger for a smaller gap: with the default it is 1e-3 pi for a
      dimerized chain with a gap of 0.2 of the hopping, and 2.5e-3 pi with a
      gap of 0.09. A phase fixed to 0 or pi by a symmetry has no such error

    The occupied and the empty bands must not touch in the one-dimensional
    zone, and this raises when they do.

    SIGN CONVENTION. This returns +gamma in the standard discrete
    convention gamma = -Im log prod_j <u_j|u_{j+1}> (King-Smith &
    Vanderbilt, PRB 47, 1651(R) (1993)), i.e. the Berry phase of the
    connection A = i<u|grad_k u>. The negation that formula carries is
    supplied by uij, not by the arctan2 below -- see berry_curvature's
    SIGN CONVENTION docstring for the derivation. Checked against a direct
    King-Smith-Vanderbilt evaluation on closed k-loops (six digits).
    """
    write = filewrite.resolve(write,True) # the call, else the global switch
    require_hermitian(h,"the Berry phase")
    if h.dimensionality==0:
        raise ValueError("a 0-dimensional Hamiltonian has no Brillouin "
          +"zone, so it has no Berry phase")
    elif h.dimensionality == 1:
      ks = np.array(klist.kmesh(1,nk=nk)) # the periodic mesh
    elif h.dimensionality > 1: # you must provide a kpath
        if kpath is None:
            raise ValueError("in more than one dimension the Berry phase "
              +"depends on the path, so you must provide kpath=")
        ks = kpath # continue
        nk = len(kpath) # redefine
    else: # otherwise
      raise ValueError("the Berry phase needs a Hamiltonian with a "
              "non-negative dimensionality")
    hkgen = h.get_hk_gen() # get Hamiltonian generator
    (es,vs) = peigh_bloch(hkgen,ks) # all the k-points together
    # occupied states, one conjugated state per row
    wfs = [np.conjugate(v.T)[e<0.] for (e,v) in zip(es,vs)]
    wf0 = wfs[0] # of the first k-point
    if len(wf0)==0:
        raise ValueError("there is no occupied state (no eigenvalue below "
          +"zero) at the first k-point, so the Berry phase of the occupied "
          +"manifold is not defined; shift the Fermi energy into the gap "
          +"with h.shift_fermi / h.set_filling first")
    wfold = wf0.copy() # copy
    m = np.array(np.identity(len(wf0))) # initialize as the identity matrix
    for ik in range(1,len(ks)): # loop over k-points, except first one
      wf = wfs[ik]
      if len(wf)!=len(wf0):
        # the manifold must be the same size all along the path, otherwise
        # the link variables are not square and this used to die with an
        # opaque matmul shape error
        raise ValueError("the number of occupied states changes along the "
          +"k-path ("+str(len(wf0))+" at the first k-point, "+str(len(wf))
          +" at k="+str(ks[ik])+"), so the occupied manifold is not "
          +"separated by a gap and its Berry phase is not defined. Shift "
          +"the Fermi energy into a gap, or pass an energy window")
      m = m@uij(wfold,wf)   # get the uij   and multiply
      wfold = wf.copy() # this is the new old
    m = m@uij(wfold,wf0)   # last one
    if h.dimensionality==1: # the whole zone, also between the k-points
        require_direct_gap(h,"the Berry phase",nk=len(ks),energies=es)
    d = lg.det(m) # calculate determinant
    phi = np.arctan2(d.imag,d.real)
    if write: open("BERRY_PHASE.OUT","w").write(str(phi/np.pi)+"\n")
    return phi # return Berry phase








def _chiral_operator(h,chiral):
    """Dense matrix of the chiral operator S of a one-dimensional
    Hamiltonian, checked to be one: S^2=1 and S H(k) S = -H(k)

    chiral=None takes sigma_y tau_y on every site of a Nambu Hamiltonian,
    the chiral symmetry of a BdG Hamiltonian that is real in real space
    (class BDI, a Kitaev chain), and the sublattice operator otherwise"""
    n = h.intra.shape[0]
    if chiral is None:
        if h.has_eh:
            sy = np.array([[0.,-1j],[1j,0.]])
            S = np.kron(np.identity(n//4),np.kron(sy,sy)) # tau_y sigma_y
        elif h.geometry.has_sublattice:
            S = h.get_operator("sublattice").get_matrix()
        else:
            raise ValueError("the winding number needs a chiral operator, "
              +"and this Hamiltonian is not a Nambu one and has no "
              +"sublattice to take it from; pass chiral=, a name, a "
              +"matrix or an Operator, or label the sublattice with "
              +"g.get_sublattice()")
    else: S = get_operator(h,chiral).get_matrix()
    S = np.array(algebra.todense(S),dtype=complex)
    if np.max(np.abs(S@S-np.identity(n)))>1e-6:
        raise ValueError("the chiral operator has to square to the identity")
    hkgen = h.get_hk_gen()
    ks = [0.,0.5,0.1234,0.3791]
    hks = [np.array(algebra.todense(hkgen([k,0.,0.])),dtype=complex)
            for k in ks]
    res = [np.max(np.abs(S@hk+hk@S)) for hk in hks] # S H(k) S = -H(k)
    # relative to the largest H(k), since H(k) can vanish at one k-point
    if np.max(res)>1e-6*np.max(np.abs(hks)):
        raise ValueError("the chiral operator does not anticommute with "
          +"the Hamiltonian, the residual of S H(k) + H(k) S is "
          +str(np.max(res))+" at k="+str(ks[np.argmax(res)])+", so this "
          +"Hamiltonian has no such chiral symmetry and no winding number")
    return S


def winding_number(h,chiral=None,nk=200):
    """Winding number of a one-dimensional Hamiltonian with a chiral
    symmetry (classes AIII and BDI)

    In the eigenbasis of the chiral operator S, H(k) is off-diagonal, with
    a block q(k) = P_+^dagger H(k) P_- between the states of S=+1 and S=-1,
    and the winding number is that of det q(k) around the Brillouin zone,
    W = (1/2 pi i) int dk d log det q(k) (Ryu-Schnyder-Furusaki-Ludwig,
    arXiv:0912.2157). It counts the zero modes at each end of an open
    chain, on one sublattice, an integer where the Zak phase gives only its
    parity. No eigenvector of H enters, so there is no gauge to fix.

    H has to be Hermitian. With a non-reciprocal hopping the two
    off-diagonal blocks of H(k) can have different windings, and neither of
    them counts the zero modes of the open chain.

    chiral: None (see _chiral_operator), or a name, a matrix or an Operator
    nk: k-points around the zone. Between two consecutive ones the phase of
        each channel, an eigenvalue of U(k+dk) U(k)^dagger with U the unitary
        part of q, has to move by less than pi, so a smaller gap needs a
        larger nk

    The sign of W follows the sign of S. A gap that closes in the zone, also
    between the k-points, raises."""
    if h.dimensionality!=1:
        raise ValueError("the winding number needs a one-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality))
    require_hermitian(h,"the winding number")
    S = _chiral_operator(h,chiral)
    (s,v) = np.linalg.eigh(S)
    pp,pm = v[:,s>0],v[:,s<0] # the S=+1 and S=-1 subspaces
    if pp.shape[1]!=pm.shape[1]:
        raise ValueError("the chiral operator has "+str(pp.shape[1])
          +" eigenvalues +1 and "+str(pm.shape[1])+" eigenvalues -1, and "
          +"the winding number needs as many of each")
    hkgen = h.get_hk_gen()
    (nk,) = nk_per_direction(nk,1)
    ks = np.linspace(0.,1.,nk,endpoint=False)
    us,sv = [],[] # unitary part and singular values of q(k)
    for k in ks:
        q = pp.conj().T@np.array(algebra.todense(hkgen([k,0.,0.])))@pm
        (a,s,b) = np.linalg.svd(q)
        us.append(a@b)
        sv.append(s) # in descending order
    sv = np.array(sv)
    smin = sv[:,-1]
    if np.min(smin)<=1e-8*np.max(sv): # also when q vanishes everywhere
        raise ValueError("the gap closes at k="+str(ks[np.argmin(smin)])
          +", so the winding number is not defined")
    require_direct_gap(h,"the winding number",nocc=len(S)//2)
    us = np.array(us)
    # every channel turns by its own phase in each step of the closed loop
    dphi = loop_flux(np.roll(us,-1,axis=0)@dagger(us))
    return int(np.round(np.sum(dphi)/(2.*np.pi)))


def z2_invariant_1d(h,nk=200):
    """Z2 invariant of a one-dimensional time-reversal-symmetric
    superconductor (class DIII): +1 trivial, -1 with a Kramers pair of
    Majorana zero modes at each end

    It is the Kramers polarization of Budich-Ardonne (arXiv:1308.1256,
    built on cond-mat/0606336),

        nu = det(U) Pf theta(0) / Pf theta(1/2),

    where U is the product of the overlaps of the negative-energy states
    from k=0 to k=1/2 (the Kato propagator, each link replaced by its
    unitary part so that nu converges faster in nk) and theta is the time
    reversal T = i sigma_y K restricted to those states at the two
    time-reversal-invariant momenta, where it is antisymmetric. Any basis
    of the negative-energy states is allowed at every k-point, so there is
    no gauge to fix. A global phase of the pairing is removed first, as in
    has_time_reversal_symmetry, since T is exact only without it.

    nk: k-points from 0 to 1/2

    nu is +-1 up to the discretization of the product, and a value far
    from both raises, asking for a larger nk, and so does a gap that closes in
    the zone."""
    from .htk.symmetry import _remove_pairing_phase
    from .topologytk.pfaffian import pfaffian
    if h.dimensionality!=1:
        raise ValueError("this Z2 invariant needs a one-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality))
    from .check import require_nambu
    require_nambu(h,"the Z2 invariant of a class DIII superconductor")
    if not h.has_time_reversal_symmetry():
        raise ValueError("the Z2 invariant of a class DIII superconductor "
          +"needs a time-reversal-symmetric Hamiltonian, and this one "
          +"breaks time reversal")
    h1 = _remove_pairing_phase(h) # T = i sigma_y K is exact on this copy
    n = h1.intra.shape[0]
    UT = np.kron(np.identity(n//2),np.array([[0.,1.],[-1.,0.]])) # i sigma_y
    hkgen = h1.get_hk_gen()
    def occ(k): # negative-energy states, as columns
        (e,v) = np.linalg.eigh(np.array(algebra.todense(hkgen([k,0.,0.]))))
        return v[:,e<0.]
    (nk,) = nk_per_direction(nk,1)
    ks = np.linspace(0.,0.5,nk+1) # from k=0 to k=1/2, both included
    vs = [occ(k) for k in ks]
    require_direct_gap(h1,"the Z2 invariant",nocc=n//2)
    U = np.identity(vs[0].shape[1],dtype=complex)
    for j in range(nk): # ordered from right to left with increasing k
        (a,sv,b) = np.linalg.svd(vs[j+1].conj().T@vs[j])
        U = (a@b)@U # unitary part of the link
    def theta(v): # time reversal on the states v, antisymmetric at a TRIM
        t = v.conj().T@UT@v.conj()
        return (t-t.T)/2.
    nu = np.linalg.det(U)*pfaffian(theta(vs[0]))/pfaffian(theta(vs[-1]))
    if abs(nu-np.sign(nu.real))>0.2:
        raise ValueError("the Z2 invariant came out as "+str(nu)+", not "
          +"close to +1 or -1, so the product over the k-points is not "
          +"converged or the gap closes; raise nk")
    return int(np.sign(nu.real))


def berry_curvature(h,k,dk=0.01,window=None,max_waves=None):
  """ Calculates the Berry curvature of a 2d hamiltonian

  SIGN CONVENTION. This returns +Omega in the convention A = i<u|grad_k u>,
  Omega = curl A of Xiao, Chang & Niu, RMP 82, 1959 (2010) -- the same sign
  as the textbook Kubo formula

      Omega_n = -2 Im sum_m <n|dH/dkx|m><m|dH/dky|n>/(E_n-E_m)^2

  -- and every Chern number built on it (precise_chern, mesh_chern,
  chern_qtci, berry_map, ...) inherits that sign. Note that this is the
  sum of the phases of the eigenvalues of the closed link-variable product
  (the argument of its determinant, up to 2 pi) taken directly, with no
  explicit minus sign anywhere below, even though the standard discrete
  Berry phase is gamma = -Im log prod_j <u_j|u_{j+1}> (King-Smith &
  Vanderbilt, PRB 47, 1651(R) (1993)). The negation is already in uij:
  occstates.occupied_states hands back ALREADY-CONJUGATED wavefunctions and
  overlap.uij conjugates its first argument a second time, so
  uij(a,b)[i,j] = <b_j|a_i> = conj(<a_i|b_j>). The closed product built
  from it is therefore the complex conjugate of prod_j <u_j|u_{j+1}> =
  exp(-i*gamma), and its phase is +gamma.

  Measured, not assumed: the ratio of this function to an independent
  finite-difference Kubo evaluation of the formula above is 1.000000 at
  every k tested on a gapped Haldane model, the Kubo reference itself
  having been calibrated on the Provost-Vallee spin-1/2 example (upper band
  integrating to -2*pi over the sphere), and berry_phase reproduces the
  King-Smith-Vanderbilt gamma to six digits on closed k-loops. pyqula's
  Bloch convention is H(k) = sum_R t(R) exp(2*pi*i*k.R) with k in reduced
  coordinates, so the returned curvature is per unit area of the reduced
  k-plane; for a right-handed lattice basis (the usual case) that carries
  the same sign as the Cartesian one.

  GAUGE. The occupied states are the ones of h.get_hk_gen(), with every
  orbital at the origin of its cell. So the curvature at one k-point
  depends on the cell each site is folded into, and only its integral over
  the zone does not, for an insulator. The curvature with the orbitals at
  their positions is the one of h.get_quantum_geometric_tensor() and, over
  2 pi, of the operator "berry" (topologytk.green.berry_operator).

  A code that adopts the opposite convention, A = -i<u|grad_k u>, reports
  the opposite curvature and Chern signs; check the convention before
  comparing pyqula's output with another package's.
  """
  if h.dimensionality != 2: # only for 2d
    raise ValueError("the Berry curvature is only defined for 2d Hamiltonians")
  k = np.array([k[0],k[1]])
  require_hermitian(h,"the Wilson-loop curvature (mode='Wilson')")
  (dk1,dk2) = plaquette_sides(dk) # one number, or one per direction
  dx = np.array([dk1,0.])
  dy = np.array([0.,dk2])
# get the function that returns the occ states
  occf = occ_states_generator(h,k,window=window,max_waves=max_waves)  
  # get the waves
#  print("Doing k-point",k)
  wf1 = occf(k-dx-dy) 
  wf2 = occf(k+dx-dy) 
  wf3 = occf(k+dx+dy) 
  wf4 = occf(k-dx+dy) 
  # the flux is zero where the number of occupied states changes, or is zero
  return plaquette_fluxes([(wf1,wf2,wf3,wf4)])[0]/(4.*dk1*dk2)


def plaquette_sides(dk):
  """The half sides (dk1,dk2) of the Wilson plaquette, from one number or
  one per direction"""
  if np.ndim(dk)==0: return (float(dk),float(dk))
  dk = np.ravel(dk)
  if len(dk)!=2:
      raise ValueError("dk is one number or one per direction of the 2d "
        +"zone, got "+str(dk.tolist()))
  return (float(dk[0]),float(dk[1]))


from .topologytk.occstates import occ_states_generator
from .topologytk.occstates import occupied_states
from .topologytk.occstates import occ_states2d


from .topologytk.overlap import uij,dagger,loop_flux,loop_phases
from .topologytk.overlap import unitary_links,unresolved
from .topologytk.berry import berry_curvature_mesh
from .topologytk.berry import berry_curvature_shared_corners,half_spacing
from .topologytk.berry import lowest_states,occupied_states_batch
from .topologytk.berry import refined_fluxes,holds_minimum
from .topologytk.overlap import plaquette_fluxes
from .topologytk.directgap import Occupations,require_direct_gap
from .topologytk.directgap import require_gap_regions,gap_regions
from .topologytk.directgap import GapClosedError,require_green_gap
from .topologytk.directgap import rotation_maxima,SEARCH_MESH,mesh_energies


def precise_chern(h,dk=0.01, mode="Wilson",delta=None,operator=None,
        nk=None,write=None):
    """ Calculates the chern number of a 2d system, and writes it to
    CHERN.OUT unless write=False.

    operator= needs mode="Green". It is not checked to commute with H: one
    that commutes gives the Chern number of each of its sectors, weighted
    by its eigenvalue. One that does not, or whose eigenvalue changes with
    k (the valley operator of examples/2d/valley_chern), gives the integral
    of the operator-weighted Berry curvature, well defined but not
    quantized, see chern.

    delta, for mode="Green", is the one of mesh_chern"""
    mode = berry_mode(mode)
    write = filewrite.resolve(write,True) # the call, else the global switch
    from scipy import integrate
    if nk is not None: # every sibling Chern path takes one; this one cannot
        raise ValueError("precise_chern integrates the Brillouin zone "
            "adaptively (scipy.integrate.dblquad), so it has no k-mesh and "
            "nk is meaningless here; got nk="+str(nk)+". Use dk to set the "
            "finite-difference step, or h.get_chern(nk=...) for the "
            "fixed-mesh Chern number")
    operator = get_operator(h,operator) # accept a name, matrix or callable
    if operator is not None and mode=="Wilson":
        # the Wilson branch below calls berry_curvature without the
        # operator, so an operator-projected Chern number asked for in this
        # mode used to come back as the unprojected one
        raise ValueError("precise_chern only honours operator= in "
            "mode='Green'; got mode='Wilson', whose Wilson-loop curvature "
            "has no projected form here. Pass mode='Green' (slower, it "
            "integrates a Green's function adaptively) or use "
            "h.get_chern(operator=...), which switches for you")
    err = {"epsabs" : 1.0, "epsrel": 1.0,"limit" : 10}
    if mode=="Wilson":
        # a sector is checked where it is built
        if not h.os_gen: require_green_gap(h)
    else: # build the k -> curvature function once
        check_green_states(h)
        require_green_gap(h,operator=operator)
        if delta is None: delta = scaled_energy(h,1e-4)
        fgreen = berry_green_function(h,delta=delta,operator=operator)
    def f(x,y): # function to integrate
      if mode=="Wilson":
        return berry_curvature(h,np.array([x,y]),dk=dk)
      return fgreen([x,y,0.])
    c = integrate.dblquad(f,0.,1.,lambda x : 0., lambda x: 1.,epsabs=0.01,
                            epsrel=0.01)
    chern = c[0]/(2.*np.pi)
    if write: open("CHERN.OUT","w").write(str(chern)+"\n")
    return chern


def mesh_chern(h,dk=-1,nk=None,delta=None,mode="Wilson",
        operator=None,kmesh=None,write=None):
    """ Calculates the chern number of a 2d system on a mesh of nk points
    per direction, one number or [n1,n2]. Unless write=False it
    also writes the Berry curvature on the mesh to BERRY_CURVATURE.OUT and
    the Chern number to CHERN.OUT.

    Without an operator and with the occupied bands separated from the ones
    above the result is an integer on any mesh with the automatic dk. A
    plaquette whose corners do not resolve its flux, and one with a small
    minimum of a gap inside, are divided (overlap.unresolved,
    berry.refined_fluxes and directgap.gap_search in topologytk). This
    corrects most of the coarse meshes and it is not a proof, so compare two
    values of nk for a new model. When the bands touch at a point, as in a
    semimetal, a nodal superconductor or at a transition, there is no such
    integer and this raises (topologytk.directgap). With an operator it
    raises when the operator has weight on the states that touch
    (directgap.require_green_gap), so two sectors can cross, and a sector
    where the operator is zero can be gapless. In a metal, where the
    number of states below zero changes over the mesh, the result is the sum
    of the curvature of the occupied states and it is not quantized.

    nk is 10 by default. In a metal without an operator it is the mesh of a
    count of electrons (kpointstk.kmesh.filling_nk), 150 for a cell of two
    sites, since each point is there inside or outside of the Fermi line and
    the sum converges slowly. With this mesh the value of a Haldane model and
    of a Rashba ferromagnet is 1 to 10 percent too small in the primitive
    cell, and the error goes slowly down with nk. A supercell gets fewer
    k-points and a larger error, 40 percent in a 3x3 cell and 70 percent in a
    5x5 cell of the Haldane model, where mode="Green" on the same mesh is
    within 1 percent. The curvature has every orbital at the origin of its
    cell. For a filled band this changes nothing, but in a metal with several
    sites per cell and a low symmetry the converged number depends on
    the cell each site is in, and it is not the Hall conductivity.
    h.get_anomalous_hall_conductivity() is the method for a metal.

    kmesh=, instead of nk, is an evenly spaced product grid of n1 x n2
    kpoints in reduced coordinates, in any order, such as
    klist.kmesh(2,nk=[n1,n2]) or klist.partial_kmesh; the volume per
    kpoint and the default plaquette, half the spacing in each direction,
    are taken from it, and a dk given in the call is kept.

    mode="Green" takes the curvature of topologytk.green.berry_green_mesh:
    delta, 1e-4 times the largest hopping of H by default, enters only
    where the direct gap at a k-point is below 10*delta, and keeps the
    curvature finite where the gap closes. A non-Hermitian H does not use
    it, and raises a ValueError at a k-point where the gap closes.

    operator= switches to mode="Green". It is not checked to commute with
    H: one that commutes gives the Chern number of each of its sectors,
    weighted by its eigenvalue. One that does not, or whose eigenvalue
    changes with k (the valley operator of examples/2d/valley_chern), gives
    the integral of the operator-weighted Berry curvature, well defined but
    not quantized, see chern"""
    mode = berry_mode(mode)
    write = filewrite.resolve(write,True) # the call, else the global switch
    c = 0.0
    ks = [] # array for kpoints
    bs = [] # array for berrys
    operator = get_operator(h,operator) # accept a name, matrix or callable
    default_nk = nk is None and kmesh is None
    given = dict(dk=dk,delta=delta,mode=mode,write=write)
    nks = nk_per_direction(10 if nk is None else nk,2) # one per direction
    # automatic dk, half the mesh spacing in each direction: the plaquettes
    # then close on the mesh and the sum is an integer (Fukui-Hatsugai-
    # Suzuki); a square plaquette on a rectangular mesh is not
    automatic_dk = np.ndim(dk)==0 and dk<0
    if automatic_dk:
        if nks[0]==nks[1]: dk = 1./float(2*nks[0])
        else: dk = [1./float(2*nks[0]),1./float(2*nks[1])]
    if kmesh is not None: # an evenly spaced product grid, else it raises
        den = klist.infer_kmesh_density(kmesh,d=2) # volume per kpoint
        if automatic_dk: dk = klist.infer_kmesh_dk(kmesh,d=2) # half spacing
    if operator is not None and mode=="Wilson":
      print("Switching to Green mode in topology")
      mode="Green"
    ##################
    if kmesh is None: # no kmesh provided
        ks = klist.kmesh(h.dimensionality,nk=nks) # get the mesh
    else: ks = kmesh # use the provided kmesh
    whole = kmesh is None or abs(den*len(ks)-1.)<1e-6 # the whole zone
    occupations = Occupations(h)
    if mode=="Wilson":
        if automatic_dk: # the plaquettes close on the mesh
            if kmesh is None:
                lines = [np.linspace(0.,1.,n,endpoint=False) for n in nks]
                order = slice(None)
            else: (lines,order) = klist.kmesh_lines(kmesh)
            bs = _closed_mesh_curvature(h,*lines,whole,
                    occupations=occupations)[order]
        else:
            # a sector of the states has no energies, and it is checked where
            # it is built
            if whole and not h.os_gen:
                require_direct_gap(h,"the Chern number",metal=True)
            bs = berry_curvature_mesh(h,ks,dk=dk)
    else: # mode="Green", one diagonalization per kpoint
        check_green_states(h)
        if whole: require_green_gap(h,operator=operator)
        if delta is None: delta = scaled_energy(h,1e-4)
        bs = berry_green_mesh(h,ks,delta=delta,operator=operator)
    if default_nk and operator is None:
        if (mode=="Green" or not automatic_dk) and not (h.os_gen
                or h.non_hermitian):
            # at the corners of the plaquettes, as in the Wilson mode
            occupations.add(mesh_energies(h,nk=nks,shift=0.5/np.array(nks)))
        if not occupations.constant: # a metal, on the mesh of its filling
            nk = filling_nk(h)
            if nk!=nks: return mesh_chern(h,nk=nk,**given)
    if write: # write in file
      fo = open("BERRY_CURVATURE.OUT","w") # open file
      for (k,b) in zip(ks,bs):
        fo.write(str(k[0])+"   ")
        fo.write(str(k[1])+"   ")
        fo.write(str(b)+"\n")
      fo.close() # close file
    ################
    c = np.sum(bs) # sum berry curvatures
    if kmesh is None: # no kmesh provided
        c = c/(2.*np.pi*nks[0]*nks[1]) # normalize
    else: # kmesh is given
        c = den*c/(2.*np.pi) # normalize
    if write: open("CHERN.OUT","w").write(str(c)+"\n")
    return c


def _fast_regions(h):
    """The number of occupied bands and the directgap.Regions of gap_regions,
    or, for a sector of the states, None and the Regions where they rotate
    fast"""
    if not h.os_gen: return gap_regions(h)
    if h.os_minima: return None,h.os_minima()
    return None,rotation_maxima(lambda ks: occupied_states_batch(h)(ks)[0])


def _closed_mesh_curvature(h,k1s,k2s,whole,regions=_fast_regions,
        occupations=None):
    """The Berry curvature on the mesh of the momenta (k1,k2), k1 slowest,
    from plaquettes that close on the mesh, divided where the flux is not
    resolved or a gap has a small minimum. With whole=True the mesh is the
    whole zone, and occupied bands that touch the ones above them raise.
    With whole=False a touching does not raise, and no plaquette is divided.
    regions is the function that
    gives _fast_regions at the reduced momenta of h. The numbers of occupied
    states of the mesh are added to occupations, if given"""
    if occupations is None: occupations = Occupations(h)
    (bs,es,divide) = berry_curvature_shared_corners(h,k1s,k2s,occupations)
    if es is None: states = lambda ks: occupied_states_batch(h)(ks)[0]
    else: states = lowest_states(h,occupations.low)
    dk = [half_spacing(k) for k in (k1s,k2s)]
    if whole and es is not None: # a sector is checked where it is built
        search = dict(energies=es,nk=[len(k1s),len(k2s)],
                shift=[k1s[0]-dk[0],k2s[0]-dk[1]])
        # the corners can miss Gamma or (1/2,1/2) by half a spacing
        if min(search["nk"])<2*SEARCH_MESH: search = dict(nk=SEARCH_MESH)
        minima = require_gap_regions(h,"the Chern number",metal=True,
                occupations=occupations,**search)[1]
    if not occupations.constant or occupations.low==0: return bs
    if not whole or es is None:
        (nocc,minima) = regions(h)
        if nocc is not None and minima is None: return bs # they touch
    ks = np.array([[k1,k2,0.] for k1 in k1s for k2 in k2s])
    divide |= holds_minimum(ks,dk,minima)
    if np.any(divide):
        bs[divide] = refined_fluxes(states,ks[divide],dk,
                minima=minima)/(4.*dk[0]*dk[1])
    return bs


def chern_qtci(h,mode="Wilson",delta=None,dk=-1,operator=None,
        nk=20,tolerance=1e-3,write=None,**kwargs):
    """Chern number of a 2D system from the sum of the Berry curvature over
    a k-point mesh, as mesh_chern, with the sum taken on a quantics tensor
    cross interpolation of the curvature (qtcitk.trainsum.qtci_mesh_sum),
    which evaluates it at a part of the points.

    nk is rounded up to a power of two, 2^R points per direction, and one nk
    per direction, [n1,n2], takes the larger of the two. Up to nk=32, the
    default nk=20 included, every point of the mesh is evaluated and nothing
    is interpolated, so there is a gain only for a larger nk. If dk is not
    given the Wilson plaquettes have half side 1/(2*2^R), so they tile the
    zone and the sum over the whole mesh is an integer.

    As in mesh_chern, bands that touch at a point raise. So
    does an interpolation that is not close to an integer in an insulator.

    tolerance bounds the error of the interpolation in the Chern number,
    against the sum over the whole mesh. The interpolation starts at the
    minima of the direct gap, so that it does not lose a narrow peak of the
    curvature there. It says nothing about the mesh itself, whose spacing has
    to resolve the peak of the curvature.

    delta, for mode="Green", is the one of mesh_chern.

    operator= switches to mode="Green". It is not checked to commute with
    H: one that commutes gives the Chern number of each of its sectors,
    weighted by its eigenvalue. One that does not, or whose eigenvalue
    changes with k (the valley operator of examples/2d/valley_chern), gives
    the integral of the operator-weighted Berry curvature, well defined but
    not quantized, see chern.

    WHEN TO USE IT. For an operator-weighted number with a small gap, which
    needs a fine mesh. For the valley number of the honeycomb lattice with
    a sublattice imbalance m, against the smallest uniform mesh that
    reaches the same error of 1e-3, it takes 18 percent of the k-points and
    about a third of the time at m=0.02, 6 percent of the k-points and
    about a tenth of the time at m=0.01, and more time at m=0.05. For the
    plain Chern number mesh_chern is better: its sum is an integer on a
    coarse mesh already, and it diagonalizes once per point, against the
    four corners of a plaquette here.

    kwargs go to the interpolation (maxbonddim, ncoarse and those of
    qutecipytk.crossinterpolate2)."""
    mode = berry_mode(mode)
    write = filewrite.resolve(write,True) # the call, else the global switch
    from .qtcitk.meshfields import mesh_exponent
    from .qtcitk.trainsum import qtci_mesh_sum
    if h.dimensionality!=2: # only for 2d
        raise ValueError("the Chern number is only defined for 2d "
                "Hamiltonians, got dimensionality "+str(h.dimensionality))
    operator = get_operator(h,operator) # accept a name, matrix or callable
    R = mesh_exponent(max(nk_per_direction(nk,2)),2) # 2^R per direction
    automatic_dk = np.ndim(dk)==0 and dk<0
    if automatic_dk: dk = 1./(2*2**R) # half the mesh spacing
    if operator is not None and mode=="Wilson":
        mode = "Green" # operator-resolved curvature needs Green's function mode
    if mode=="Green":
        check_green_states(h)
        require_green_gap(h,operator=operator)
        if delta is None: delta = scaled_energy(h,1e-4)
        f = berry_green_batch(h,delta=delta,operator=operator)
        minima = None if h.non_hermitian else gap_regions(h)[1]
    else:
        # occupied bands of an insulator and the minima of its gap, to divide
        # the plaquettes
        if h.os_gen: (nocc,minima) = (None,None) # checked where it is built
        else: (nocc,minima) = require_gap_regions(h,"the Chern number",
                metal=True)
        occupations = Occupations(h) # at the points of the interpolation
        f = lambda ks: berry_curvature_mesh(h,ks,dk=dk,
                nocc=nocc if automatic_dk else None,minima=minima,
                occupations=occupations)
    # the interpolation starts from the minima of the gap, where the curvature
    # can have a peak that is narrower than its first scan of the mesh
    total,_,_ = qtci_mesh_sum(f,R,2.*np.pi*tolerance,
            ks=None if minima is None else minima.ks,**kwargs)
    c = total/(2.*np.pi*4**R) # normalize so that the integral gives an integer
    if (mode=="Wilson" and nocc is not None and automatic_dk
            and occupations.constant):
        # the sum over the whole mesh is an integer in an insulator, and not
        # with a pocket that only the points of the interpolation see
        if abs(c-np.round(c))>10.*tolerance:
            raise ValueError("the interpolation of the Berry curvature gives "
              +"the Chern number "+str(c)+", and the sum over the whole mesh "
              +"is an integer, so it lost a part of the curvature. Use a "
              +"smaller tolerance, a larger ncoarse or maxbonddim, or "
              +"integration='grid'")
    if write: open("CHERN.OUT","w").write(str(c)+"\n") # unless write=False
    return c


def get_berry_curvature(self,**kwargs):
    """Compute Berry curvature"""
    if self.non_hermitian: # non Hermitian case
        from .nonhermitiantk.nhmethods import get_berry_curvature as BNH
        return BNH(self,**kwargs)
    else: # Hermitian case
        return get_berry_curvature_master(self,**kwargs)





def get_berry_curvature_master(h,dk=None,nk=100,
        reciprocal=True,nsuper=1,window=None,
        kpath=None,
               max_waves=None,mode="Wilson",delta=None,operator=None,
               write=None,verbose=0):
    """Berry curvature map in 2D momentum space, returned as (kx,ky,b),
    nk*nk points, or n1*n2 for nk=[n1,n2] with n1 along the first side of
    the window, the first index running along kx.

    With reciprocal=True (default) and a 2d Hamiltonian, kx and ky are
    Cartesian momenta, in units of 2pi over the shorter of the two lattice
    vectors (get_k2K()), and the mesh covers a
    window centered at Gamma that
    holds a whole number of Brillouin zones: a rectangle when the
    reciprocal lattice has vectors along x and along y (one zone for a
    square lattice, of side |b1|; two for a hexagonal one, of sides |b1|
    and sqrt(3)|b1|), and otherwise the parallelogram spanned by the two
    reciprocal lattice vectors, one zone, whose points are then not an
    axis-aligned grid (topologytk.berry.whole_zone_window). nsuper repeats
    the window nsuper times along each side.

    With reciprocal=False kx and ky are reduced momenta, from -nsuper to
    nsuper, so (2*nsuper)^2 zones. A 3d Hamiltonian keeps that square of
    side 2*nsuper at kz=0, converted with get_k2K() when reciprocal=True.

    b is the curvature per unit area of the reduced zone, whose area is
    one. With mode="Wilson" and no dk it is the Berry flux through a plaquette
    around each point, over its area. The plaquettes go along the sides of the
    window and tile it, and for a 2d Hamiltonian the window is a union of
    whole zones, so np.mean(b)/(2*np.pi) is the Chern number of an insulator,
    also with a coarse nk, since the plaquettes are divided as in mesh_chern.
    With window or max_waves they are not divided, so there nk has to resolve
    a small gap. In a metal the mean converges slowly with nk, and
    h.get_anomalous_hall_conductivity() is the method for its Hall
    conductivity. With dk, one number or one per direction, the plaquettes have
    the half sides dk along the reduced axes instead. With mode="Green" b is the
    curvature at each point, and the mean is the Chern number when nk resolves
    it.

    operator= switches to mode="Green" and gives the operator-weighted
    Berry curvature, the trace of the operator against the Green-function
    Berry curvature (topologytk.green.berry_green_function). The operator
    is not checked to commute with H: one that commutes gives the
    curvature of each of its sectors, weighted by its eigenvalue. One that
    does not, or whose eigenvalue changes with k (the valley operator of
    examples/2d/valley_chern), gives a curvature that is well defined but
    whose integral is not quantized, see chern.
    With an operator the derivatives of H(k) are taken at fixed positions of
    the sites (topologytk.green.position_derivative), so the map does not
    depend on the cell each site is folded into. Without one they are in the
    gauge of h.get_hk_gen(), with every orbital at the origin of its cell,
    so the map depends on that cell. The two differ at each k-point also
    for the identity operator, and only their integrals are the same, for
    an insulator. The operator "berry" of h.get_bands() is the curvature at
    fixed positions of the sites.

    delta, for mode="Green", smooths the curvature where the direct gap is
    below 10*delta, see mesh_chern. It is 1e-3 times the largest hopping of
    H by default. window and max_waves need mode="Wilson" without
    an operator."""
    mode = berry_mode(mode)
    write = filewrite.resolve(write,True) # the call, else the global switch
    operator = get_operator(h,operator) # accept a name, matrix or callable
    (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
    # get the right kpoints
    if kpath is None: # no kpath, just to a grid
        if reciprocal and h.dimensionality==2: # whole zones, Cartesian
            from .topologytk.berry import whole_zone_kmesh
            ks = whole_zone_kmesh(h.geometry,nk=nk,nsuper=nsuper)
        else: # square mesh of the coordinates
            ks = [] # list with kpoints
            for x in np.linspace(-nsuper,nsuper,n1,endpoint=False):
              for y in np.linspace(-nsuper,nsuper,n2,endpoint=False):
                  ks.append([x,y,0.])
    else: # kpath provided
        ks = h.geometry.get_kpath(kpath,nk=nk)
        reciprocal = False # if given, assume they are in standard way
    ks = np.array(ks) # convert to array
    ##############
    if operator is not None: mode="Green" # Green function mode
    c = 0.0
    if reciprocal: R = np.array(h.geometry.get_k2K())
    else: R = np.array(np.identity(3))
    points = np.array([R@ki for ki in ks]) # reduced momenta
    (hmap,area,lines) = (h,1.,None)
    if mode=="Wilson" and dk is None and kpath is None and h.dimensionality==2:
        # the lattice whose zone is the window, where the points of the map are
        # a mesh along the axes, and the curvature is per area of the window
        from .topologytk.berry import window_sides,along_sides,window_regions
        sides = window_sides(h.geometry) if reciprocal else 2*np.identity(2,int)
        (hmap,area) = (along_sides(h,sides),np.linalg.det(sides))
        lines = [np.linspace(-nsuper/2.,nsuper/2.,n,endpoint=False)
                for n in (n1,n2)]
        points = np.array([[x,y,0.] for x in lines[0] for y in lines[1]])
        dk = [half_spacing(x) for x in lines]
    if dk is None: dk = 1./float(2*max(n1,n2)) # automatic dk
    ik = 0
    from . import parallel
    if verbose>0: tr = timing.Testimator("BERRY CURVATURE",maxiter=len(ks))
    if mode=="Green": # build the k -> curvature function once
        check_green_states(h,window=window,max_waves=max_waves)
        if delta is None: delta = scaled_energy(h,1e-3)
        fgreen = berry_green_function(h,delta=delta,operator=operator)
    def fp(k): # function to compute the Berry curvature
        if parallel.cores == 1:
            if verbose>0: tr.iterate()
        else:
            if verbose>0:  print("Doing",k)
        if mode=="Wilson":
           b = berry_curvature(hmap,k,dk=dk,window=window,max_waves=max_waves)
        else: b = fgreen(k)
        return b/area
    from .topologytk.berry import use_berry_curvature_mesh
    if lines is not None and window is None and max_waves is None:
        # neighbouring plaquettes share corners, diagonalized once
        def regions(hmap): # searched in one zone of h
            (nocc,minima) = _fast_regions(h)
            return nocc,window_regions(minima,sides)
        bs = _closed_mesh_curvature(hmap,*lines,False,regions=regions)/area
    elif use_berry_curvature_mesh(h,mode=mode,window=window,max_waves=max_waves):
        # batched, numba-parallel path -- no interprocess dispatch
        (nocc,minima) = gap_regions(h) if h.dimensionality==2 else (None,None)
        if minima is None: nocc = None # no plaquette is divided
        bs = berry_curvature_mesh(h,points,dk=dk,nocc=nocc,minima=minima)
    else: # per-kpoint dispatch
        bs = parallel.pcall(fp,points) # compute all the Berry curvatures
    if write: # write result in a file
        fo = open("BERRY_MAP.OUT","w") # open file
        for (b,k) in zip(bs,ks): # write everything
            fo.write(str(k[0])+"   "+str(k[1])+"     "+str(b)+"\n")
            fo.flush()
        fo.close() # close file
    return [ks[:,0],ks[:,1],np.array(bs)] # return result


berry_map = get_berry_curvature # alias

from .topologytk.wannier import smooth_gauge


def z2_wannier_centers(h,full=False,**kwargs):
    """Return the Wannier centers for the Z2 invariant, over half of the
    Brillouin zone, or over all of it with full=True"""
    # full used to be dropped here, so full=True returned half the flow
    return wannier_centers(h,full=full,**kwargs)


z2_vanderbilt = z2_wannier_centers # for compatibility


def wannier_centers(h,nk=30,nt=100,nocc=None,full=False,loop=0,pump=1,
        kfix=0.,gauge="lattice",write=None):
    """Flow of the hybrid Wannier centers (Soluyanov-Vanderbilt algorithm)

    Returns an array whose first row is the momentum t along the reciprocal
    direction pump and whose other rows are the phases of the eigenvalues
    of the Wilson loop along the direction loop, one row per occupied band.
    t runs over half of the Brillouin zone, from t=0 to t=1/2, as the Z2
    invariant needs, or over all of it with full=True.

    loop, pump: indices (0, 1, or 2 in three dimensions) of the reciprocal
        lattice vectors the Wilson loop and the pumping run along
    kfix: in three dimensions, the momentum along the remaining direction,
        so that the flow is the one of the plane at that momentum
    gauge: "lattice" places every orbital at the origin of its cell, as
        pyqula's Bloch Hamiltonian does, which leaves every winding as it
        is; "atomic" places it at its position, so that the centers are
        positions (a phase 2 pi x for a center at the fractional
        coordinate x along loop), which is what a polarization needs
    nocc: the number of bands, counted from the lowest, whose centers are
        followed; by default the ones below zero energy. They have to be
        separated from the band above them by a gap everywhere"""
    from .topologytk.qgt import _check_gauge,_orbital_fractions
    _check_gauge(gauge)
    (ts,ks,wfs) = _loop_states(h,nk=nk,nt=nt,nocc=nocc,full=full,loop=loop,
            pump=pump,kfix=kfix)
    wrap = None
    if gauge=="atomic": # u(k) -> exp(-i 2pi k.x) u(k) on each orbital
        frac = _orbital_fractions(h,h.intra.shape[0]) # (orbitals,dim)
        # rows are conjugated states
        wfs = [[w*np.exp(2j*np.pi*frac@k[:h.dimensionality])[None,:]
                for (w,k) in zip(wft,kt)] for (wft,kt) in zip(wfs,ks)]
        # the loop closes on the periodic image exp(-i 2pi x) u(0)
        wrap = np.exp(2j*np.pi*frac[:,loop])
    return _center_flow(ts,wfs,wrap=wrap,write=write)


def _loop_states(h,nk=30,nt=100,nocc=None,full=False,loop=0,pump=1,kfix=0.):
    """The occupied states that wannier_centers follows: the momenta ts
    along pump, the reduced momenta ks[it][ik] and the states wfs[it][ik]
    there, one conjugated state per row. Every loop goes from 0 to 1, both
    included"""
    require_hermitian(h,"the Wannier-center flow")
    dim = h.dimensionality
    if dim not in (2,3):
        raise ValueError("the Wannier-center flow needs a two- or "
          +"three-dimensional Hamiltonian, and this one has dimensionality "
          +str(dim))
    if loop==pump or not (0<=loop<dim and 0<=pump<dim):
        raise ValueError("loop and pump must be two different directions "
          +"out of "+str(list(range(dim)))+"; got loop="+str(loop)
          +" and pump="+str(pump))
    if dim==2 and kfix!=0.:
        raise ValueError("kfix fixes the third momentum of a "
          +"three-dimensional Hamiltonian, and this one is two-dimensional")
    def kvector(k,t): # fractional momentum at loop momentum k and pump t
        kv = np.zeros(3)
        if dim==3: kv[3-loop-pump] = kfix # the remaining direction
        kv[loop] = k ; kv[pump] = t
        return kv
    path = np.linspace(0.,1.,nk) # set of kpoints
    if full:  ts = np.linspace(0.,1.0,nt,endpoint=False)
    else:  ts = np.linspace(0.,0.5,nt) # from t=0 to t=1/2, both included
    hkgen = h.get_hk_gen() # Bloch Hamiltonian generator
    ks = [[kvector(k,t) for k in path] for t in ts]
    wfs = [[occupied_states(hkgen,k,nocc=nocc) for k in kt] for kt in ks]
    sizes = set([len(wf) for wft in wfs for wf in wft]) # occupied states
    if len(sizes)!=1:
        # the Wilson loop needs the same number of occupied states at every
        # k-point
        raise ValueError("the number of occupied states changes over the "
          +"Brillouin zone (between "+str(min(sizes))+" and "+str(max(sizes))
          +"), so the occupied manifold is not separated by a gap and its "
          +"Wannier centers are not defined. Shift the Fermi energy into a "
          +"gap with h.shift_fermi / h.set_filling first")
    return ts,ks,wfs


def _center_flow(ts,wfs,wrap=None,write=None):
    """The array of wannier_centers from the states of _loop_states. wrap:
    phase of each orbital between the first state of a loop and its image
    at the end of it, none by default"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    out = [] # one row per t
    start = None # first state of the loop, in a continuous gauge along t
    for (t,wft) in zip(ts,wfs):
      start = wft[0] if start is None else smooth_gauge(start,wft[0])
      w = start
      for w1 in wft[1:]: w = smooth_gauge(w,w1) # smooth gauge along the loop
      wf0 = start if wrap is None else start*wrap[None,:]
      evals = lg.eigvals(uij(wf0,w)) # eigenvalues of the rotation
      # the overlap is the conjugate of the Wilson loop, so the centers
      # 2 pi x are minus its phases
      out.append([t]+list(-np.angle(evals)))
    if write: # one row per t: t, then the centers
      fo = open("WANNIER_CENTERS.OUT","w")
      for row in out: fo.write("    ".join([str(r) for r in row])+"\n")
      fo.close()
    return np.array(out).transpose() # transpose the map


def _center_steps(h,ts,ks,wfs,minima,loop=0,pump=1):
    """Change of the sum of the Wannier centers from each loop of states to
    the next one, minus the Berry flux through the strip between them. The
    strip is divided in plaquettes, one per link of the loop, so that a step
    can be larger than pi, and a plaquette that does not resolve its flux, or
    that has one of the minima of the direct gap inside, is divided again
    (topologytk.berry.refined_fluxes)"""
    def links(a,b): # overlaps of the states a with b, see unitary_links
        return unitary_links(np.array([uij(x,y) for (x,y) in zip(a,b)]))
    states = lowest_states(h,len(wfs[0][0]))
    # half the sides of a plaquette
    half = np.array([ks[0][1][loop]-ks[0][0][loop],ts[1]-ts[0]])/2.
    out = []
    (lower,slower) = links(wfs[0][:-1],wfs[0][1:]) # along the loop
    for (it,(a,b)) in enumerate(zip(wfs[:-1],wfs[1:])):
        (upper,supper) = links(b[:-1],b[1:])
        (side,sside) = links(a,b) # from one loop to the next
        m = lower@side[1:]@dagger(upper)@dagger(side[:-1])
        phases = loop_phases(m) # one row per plaquette
        fluxes = np.sum(phases,axis=1)
        divide = unresolved(np.max(np.abs(phases),axis=1),
                np.min([slower,supper,sside[1:],sside[:-1]],axis=0))
        centers = np.array(ks[it])[:-1] + half@np.identity(3)[[loop,pump]]
        divide |= holds_minimum(centers,half,minima,(loop,pump))
        if np.any(divide):
            fluxes[divide] = refined_fluxes(states,centers[divide],half,
                    axes=(loop,pump),minima=minima)
        out.append(-np.sum(fluxes))
        (lower,slower) = (upper,supper)
    return np.array(out)


def z2_invariant(h,nk=60,nt=60,nocc=None,write=None):
  """Compute the Z2 invariant, +1 trivial and -1 topological, of a spinful
  Hamiltonian with time-reversal symmetry, with pumping of Wannier centers,
  see z2_wannier_winding. The flow of the
  centers goes to WANNIER_CENTERS.OUT unless write=False"""
  return z2_wannier_winding(h,nk=nk,nt=nt,nocc=nocc,write=write)




# integration= of chern() -> the routine that evaluates the Chern number
_chern_integrations = {
    "grid": lambda h,**kw: mesh_chern(h,**kw),
    "qtci": lambda h,**kw: chern_qtci(h,**kw),
    "wannier": lambda h,**kw: wannier_winding(h,full=True,**kw),
    }


def chern(h,integration="grid",**kwargs):
    """Compute Chern invariant.

    integration: "grid" (default) sums the Berry curvature over a fixed
    k-point mesh, see mesh_chern. "qtci" takes the sum over a mesh of 2^R
    points per direction from a tensor cross interpolation of the Berry
    curvature, evaluated at a part of the points, see chern_qtci. "wannier"
    counts the winding of the hybrid Wannier centers, see wannier_winding.

    An operator= weights the Berry curvature by an operator, through the
    Green's function (topologytk.green.berry_green_function). The operator
    is not checked to commute with H. One that commutes gives the Chern
    number of each of its sectors, weighted by its eigenvalue. One that
    does not gives the integral of the operator-weighted Berry curvature,
    the trace of the operator against the Green-function Berry curvature,
    which is well defined but not quantized. The same holds for one that
    commutes but whose eigenvalue changes with k, as the valley operator of
    examples/2d/valley_chern, 1 at K, -1 at K' and in between elsewhere.
    The real-space marker (topologytk.realspace.real_space_chern) refuses an
    operator that does not commute with H instead, since there its marker
    depends on the origin of the positions.

    On a Nambu Hamiltonian the name "sz" is the physical spin,
    sigma_z tau_0 in the basis (c_up, c_dn, c^dag_dn, -c^dag_up), which an
    equal-spin pairing does not conserve: the two decoupled sectors of a
    helical p-wave superconductor are labelled by sigma_z tau_z,
    diag(1,-1,-1,1), and with "sz" the weighted Chern number is zero there.
    """
    integration = keywords.canonical(integration,_chern_integrations) # any case
    if integration not in _chern_integrations:
        raise ValueError("unknown integration '"+str(integration)+"' for "
          +"the Chern number; it must be one of "
          +str(list(_chern_integrations)))
    return _chern_integrations[integration](h,**kwargs)


def wannier_winding(h,nk=30,nt=100,full=True,loop=0,pump=1,kfix=0.,
        nocc=None,write=None):
    """Signed number of times the hybrid Wannier centers cross a fixed line

    At each momentum t along the second reciprocal direction, the Wilson
    loop along the first one has the hybrid Wannier centers of the occupied
    bands as the phases of its eigenvalues (wannier_centers). We follow
    them as t runs over the whole Brillouin zone (full=True), or over half
    of it, from the time-reversal-invariant momentum t=0 to t=1/2
    (full=False), and count how many times they cross a horizontal line
    theta0, downwards minus upwards. Over the whole zone the count is the
    Chern number, the same for any line: the Berry flux through the strip
    between two consecutive t is minus the change of the Berry phase along
    the loop, so the sum of the centers moves by -C lattice constants per
    cycle with the orientation of h.get_chern(). Over half of it, its parity is
    the Z2 invariant of a time-reversal-symmetric system, since Kramers
    partners that switch cross any such line an odd number of times
    (Soluyanov-Vanderbilt, arXiv:1102.5600; Z2Pack, arXiv:1610.08983); see
    z2_wannier_winding.

    nk: k-points of each Wilson loop
    nt: values of t
    full: the whole Brillouin zone (the Chern number) or half of it (the
        count whose parity is the Z2 invariant)
    loop, pump, kfix: the directions and the plane, as for wannier_centers;
        exchanging loop and pump reverses the orientation, and so the sign
        of the Chern number
    nocc: the number of bands counted from the lowest, as for
        wannier_centers

    The count needs no tracking of the individual centers. Between two
    consecutive t the sum of the centers moves by dphi, minus the Berry flux
    through the strip between the two loops, taken as the sum over its nk-1
    plaquettes, where the ones that do not resolve their flux are divided
    again (_center_steps). The sum F of the centers measured from
    theta0 in [0,2pi) moves by the same amount, except that it drops by 2pi
    each time a center crosses theta0 upwards and gains 2pi each time one
    crosses it downwards. The count is therefore (F(end) - F(start) - sum of
    dphi)/2pi, and on the closed cycle of full=True the F terms cancel, which
    leaves the total Berry flux over 2pi. theta0 goes in the middle of the
    largest gap between the centers at the two ends, where they are furthest
    from it. The result is an integer at any nk and nt, and the right one when
    the flux of each state through each plaquette is below pi. The flux
    concentrates where the gap is small, and this is why the plaquettes with a
    small minimum of the gap are divided too. When the occupied bands touch
    the ones above in the plane, no count is meaningful and this raises."""
    (ts,ks,wfs) = _loop_states(h,nk=nk,nt=nt,nocc=nocc,full=full,loop=loop,
            pump=pump,kfix=kfix)
    minima = _require_gap_in_plane(h,"the winding of the Wannier centers",
            nocc,loop=loop,pump=pump,kfix=kfix)
    return _count_crossings(h,ts,ks,wfs,full,minima,write=write,loop=loop,
            pump=pump)


def _require_gap_in_plane(h,what,nocc,loop=0,pump=1,kfix=0.):
    """Raise if the occupied bands, the lowest nocc or the ones below zero
    energy, touch the bands above them in the plane of the zone spanned by
    loop and pump, and otherwise return the minima of the gap in the plane"""
    k0 = np.zeros(3)
    if h.dimensionality==3: k0[3-loop-pump] = kfix
    return require_gap_regions(h,what,nocc=nocc,axes=[loop,pump],k0=k0)[1]


def _count_crossings(h,ts,ks,wfs,full,minima,write=None,loop=0,pump=1):
    """The count of wannier_winding, from the states of _loop_states and
    the minima of _require_gap_in_plane"""
    x = _center_flow(ts,wfs,write=write)[1:] # one row per occupied band
    if full: # close the cycle in t
        x = np.concatenate([x,x[:,:1]],axis=1)
        wfs = wfs + wfs[:1]
    dphi = _center_steps(h,ts,ks,wfs,minima,loop=loop,pump=pump)
    theta0 = _largest_gap_center(np.concatenate([x[:,0],x[:,-1]]))
    def F(xt): return np.sum((xt-theta0)%(2.*np.pi)) # measured from theta0
    c = (F(x[:,-1]) - F(x[:,0]) - np.sum(dphi))/(2.*np.pi) # down minus up
    return int(np.round(c))


def _largest_gap_center(thetas):
    """Middle of the largest gap between a set of phases on the circle"""
    t = np.sort(np.mod(thetas,2.*np.pi))
    gaps = np.diff(np.concatenate([t,[t[0]+2.*np.pi]])) # the last one wraps
    i = np.argmax(gaps)
    return t[i] + gaps[i]/2.


def z2_wannier_winding(h,nk=100,nt=100,nocc=None,loop=0,pump=1,kfix=0.,
        write=None):
    """Z2 invariant from the Wannier-center flow over half of the Brillouin
    zone: +1 trivial, -1 topological, the parity of wannier_winding with
    full=False (loop, pump and kfix select the plane, as there)

    The invariant is defined only when the occupied bands are separated
    from the ones above by a gap everywhere in the plane. When they touch at
    a point, as at a topological transition, this raises. The bands have to
    be Kramers pairs, so a spinless Hamiltonian and one that breaks time
    reversal raise too.
    Close to a transition compare two values of nk and nt, see
    wannier_winding."""
    _require_kramers(h)
    if abs(2.*kfix-round(2.*kfix))>1e-8:
        raise ValueError("time reversal maps the plane at kfix to the one at "
          +"-kfix, so only the planes kfix=0 and kfix=1/2 have a Z2 "
          +"invariant; got kfix="+str(kfix))
    plane = dict(loop=loop,pump=pump,kfix=kfix)
    (ts,ks,wfs) = _loop_states(h,nk=nk,nt=nt,nocc=nocc,**plane)
    minima = _require_gap_in_plane(h,"the Z2 invariant",nocc,**plane)
    return 1 - 2*(_count_crossings(h,ts,ks,wfs,False,minima,write=write,
            loop=loop,pump=pump)%2)


def _require_kramers(h):
    """Raise unless the bands of h come in Kramers pairs, those of a spinful
    Hamiltonian with time-reversal symmetry. Without them the centers at t=0
    and t=1/2 are not paired, and the parity of the half-zone flow depends on
    the line and on the unit cell. A Wannier Hamiltonian and one read from a
    file have has_spin=False also when their orbitals are spinors, and then
    nothing in h tells the two cases apart, so the message names
    wannier_winding, which makes no check"""
    if h.dimensionality==3:
        chern = "topology.chern_vector(h)"
        winding = ("topology.wannier_winding(h,full=False,loop=..,pump=..,"
          +"kfix=..) in each plane kfix=0 and kfix=1/2")
    else:
        chern = "h.get_chern()"
        winding = "topology.wannier_winding(h,full=False)"
    if not h.has_spin:
        raise ValueError("the Z2 invariant counts Kramers pairs, which need "
          +"spin and time-reversal symmetry, and this Hamiltonian has "
          +"has_spin=False. For spinless electrons the invariant is the "
          +"Chern number, "+chern+". A Wannier Hamiltonian, or one read "
          +"from a file, has has_spin=False also when its orbitals are "
          +"spinors; if you know that its bands are Kramers pairs, the Z2 "
          +"invariant is the parity of "+winding+", odd for a topological "
          +"insulator")
    if not h.has_time_reversal_symmetry():
        raise ValueError("the Z2 invariant needs time-reversal symmetry, "
          +"which this Hamiltonian breaks; its invariant is the Chern "
          +"number, "+chern)


def z2_invariant_3d(h,nk=60,nt=60):
    """Strong and weak Z2 indices nu0;(nu1 nu2 nu3) of a three-dimensional
    time-reversal-symmetric insulator, each 0 or 1

    The plane k_i=1/2 of the Brillouin zone is time-reversal symmetric and
    has a Z2 invariant of its own, which is the weak index nu_i, and the
    strong index nu0 is the sum modulo 2 of the invariants of the planes
    k_i=0 and k_i=1/2 (the product of their signs (-1)^nu, in the +1/-1
    form of Fu-Kane-Mele), which has to be the same for the three
    directions i
    (Fu-Kane-Mele, cond-mat/0607699; Soluyanov-Vanderbilt, arXiv:1102.5600).
    Each plane goes through z2_wannier_winding, six planes in all; the
    weak indices are the components of G = nu1 b1 + nu2 b2 + nu3 b3 in the
    reciprocal lattice vectors of the geometry.

    nk, nt: k-points of each Wilson loop and momenta of each half-zone flow

    A direct gap that closes anywhere in the zone raises, and so do three
    strong indices that disagree, since the flow was then not resolved."""
    if h.dimensionality!=3:
        raise ValueError("the strong and weak Z2 indices need a "
          +"three-dimensional Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality)+"; use z2_invariant in two dimensions")
    _require_kramers(h)
    require_direct_gap(h,"the Z2 invariant",nk=12) # over the whole zone
    z = np.zeros((3,2),dtype=int) # 1 where the plane k_i=0, 1/2 is odd
    for i in range(3):
        (loop,pump) = [a for a in range(3) if a!=i] # the plane of k_i fixed
        for (j,kfix) in enumerate([0.,0.5]):
            plane = dict(loop=loop,pump=pump,kfix=kfix)
            (ts,ks,wfs) = _loop_states(h,nk=nk,nt=nt,**plane)
            minima = _require_gap_in_plane(h,"the Z2 invariant",None,**plane)
            z[i,j] = _count_crossings(h,ts,ks,wfs,False,minima,loop=loop,
                    pump=pump)%2
    nu0s = (z[:,0]+z[:,1])%2 # the strong index from each direction
    if len(set(nu0s))!=1:
        raise ValueError("the strong Z2 index comes out different from the "
          +"three directions ("+str(list(nu0s))+"), so the Wannier-center "
          +"flow of some plane was not resolved or the gap closes; raise nk "
          +"and nt, and check that the system is gapped")
    return (int(nu0s[0]),tuple(int(v) for v in z[:,1]))


def chern_vector(h,nk=30,nt=100,kfix=0.):
    """Chern numbers (C1,C2,C3) of the planes k_1, k_2 and k_3 fixed at kfix
    of a three-dimensional insulator, from the winding of the hybrid Wannier
    centers

    C_i is the Chern number of the plane spanned by the next two reciprocal
    lattice vectors in cyclic order, the Wilson loop along b_{i+1} and the
    pumping along b_{i+2}, so that C3 is the Chern number of a layer in the
    (b1,b2) plane with the orientation of the two-dimensional h.get_chern().
    In an insulator it does not depend on kfix; the Hall conductivity of a
    layered system is set by these three integers. When the occupied bands
    touch the ones above them anywhere in the zone, as in a Weyl semimetal, the
    planes have different Chern numbers and this raises; wannier_winding gives
    the one of a single plane."""
    if h.dimensionality!=3:
        raise ValueError("the Chern vector needs a three-dimensional "
          +"Hamiltonian, and this one has dimensionality "
          +str(h.dimensionality)+"; use h.get_chern() in two dimensions")
    require_direct_gap(h,"the Chern vector",nk=12) # over the whole zone
    out = []
    for i in range(3):
        out.append(wannier_winding(h,nk=nk,nt=nt,kfix=kfix,
                loop=(i+1)%3,pump=(i+2)%3))
    return tuple(out)



from .topologytk.nestedwilson import wannier_sector_polarization
from .topologytk.nestedwilson import wannier_gap
from .topologytk.nestedwilson import quadrupole_moment

from .topologytk.symmetryeigenvalues import symmetry_eigenvalues
from .topologytk.symmetryeigenvalues import invariant_momenta
from .topologytk.symmetryeigenvalues import rotation_operation
from .topologytk.symmetryeigenvalues import inversion_operation
from .topologytk.symmetryeigenvalues import chern_mod_n
from .topologytk.symmetryeigenvalues import parity_z2
from .topologytk.symmetryeigenvalues import corner_charge
from .topologytk.symmetryeigenvalues import z4_indicator


def _operator_berry_eigenbasis(hin,k,operator):
    """The two k-derivatives of H(k), in the convention of
    multicell.derivative, short by 2*pi, the eigenvalues, the conjugated
    eigenvectors as rows, the operator and the energy difference below which
    two states are one level, for operator_berry and operator_berry_bands.
    With an operator the derivatives are taken at fixed positions of the
    sites (topologytk.green.position_derivative), so that the result does
    not depend on the cell each site is folded into.
    Without one every orbital is at the origin of its cell, as in
    berry_curvature"""
    k = np.array(list(k) + [0.]*(3-len(k))) # multicell.derivative needs 3 components
    h = multicell.turn_multicell(hin) # turn to multicell form
    dhdx = multicell.derivative(h,k,order=[1,0]) # derivative
    dhdy = multicell.derivative(h,k,order=[0,1]) # derivative
    hk = h.get_hk_gen()(k) # get hamiltonian
    if operator is None:
        operator = np.identity(dhdx.shape[0],dtype=np.complex128)
    else:
        from .topologytk.green import orbital_positions,position_derivative
        x = orbital_positions(hin)
        dhdx = dhdx + position_derivative(hk,x[:,0])/(2.*np.pi)
        dhdy = dhdy + position_derivative(hk,x[:,1])/(2.*np.pi)
    (es,ws) = algebra.eigh(hk) # initial waves
    ws = np.conjugate(np.transpose(ws)) # transpose the waves
    tol = level_tolerance(es,scaled_energy(hin,1.))
    return dhdx,dhdy,es,ws,operator,tol


def operator_berry(hin,k=[0.,0.],operator=None,delta=None,ewindow=None):
    """Calculates the Berry curvature using an arbitrary operator

    The operator O enters through its current J = (O v + v O)/2, as the mean
    of the curvature with J1 in the place of the velocity v1 and of the one
    with J2 in the place of v2. This is the antisymmetric part of the
    response of the current J to the field. It is the same
    for all the pairs of lattice vectors that describe the crystal, as long
    as they have the same orientation, and for an O that commutes with H it
    is O times the Berry curvature.

    delta: the regularization of the energy differences, 1e-5 times the
      largest hopping of H by default

    ewindow: None, or a callable taking a band energy and returning
      whether to keep that band, exactly as on bandstructure.get_bands. It
      narrows the occupied (E<=0) manifold the curvature is summed over;
      it does not replace the occupancy condition, so a window covering
      the whole spectrum reproduces the unwindowed value.
    """
    require_hermitian(hin,"the operator-resolved Berry curvature")
    if delta is None: delta = scaled_energy(hin,1e-5)
    (dhdx,dhdy,es,ws,operator,tol) = _operator_berry_eigenbasis(hin,k,operator)
    if ewindow is None: # every occupied band contributes
        from .topologytk.operatorberry import berry_curvature as bc90
        b = bc90(dhdx,dhdy,ws,es,operator,delta,tol) # berry curvature
    else: # restrict the sum to the occupied bands inside the window
        if not callable(ewindow):
            raise TypeError("ewindow must be a callable taking a band energy "
                    "and returning whether to keep that band, and not a "
                    +str(type(ewindow)))
        from .topologytk.operatorberry import berry_curvature_bands as bcb90
        bs = bcb90(dhdx,dhdy,ws,es,operator,delta,tol) # one value per band
        keep = np.array([e<=0. and bool(ewindow(e)) for e in es])
        b = np.sum(bs[keep]) # only the selected bands
    return b*np.pi*np.pi*8 # normalize so the sum is 2pi Chern



def operator_berry_bands(hin,k=[0.,0.],operator=None,delta=None):
    """Calculates the Berry curvature of every band using an arbitrary
    operator, with delta as in operator_berry. The curvature of a degenerate
    level is a matrix, without the states of the level in the sum over the
    other bands, and its bands take the eigenvalues of that matrix"""
    require_hermitian(hin,"the operator-resolved Berry curvature")
    if delta is None: delta = scaled_energy(hin,1e-5)
    (dhdx,dhdy,es,ws,operator,tol) = _operator_berry_eigenbasis(hin,k,operator)
    from .topologytk.operatorberry import berry_curvature_bands as bcb90
    bs = bcb90(dhdx,dhdy,ws,es,operator,delta,tol) # berry curvatures
    return (es,bs*np.pi*np.pi*8) # normalize so the sum is 2pi Chern




from .topologytk.qgt import quantum_geometric_tensor_k
from .topologytk.qgt import quantum_geometric_tensor_path
from .topologytk.qgt import quantum_geometric_tensor_mesh
from .topologytk.qgt import quantum_metric_from_qgt
from .topologytk.qgt import berry_curvature_from_qgt
from .topologytk.qgt import chern_from_qgt


def quantum_geometric_tensor(h,**kwargs):
    """Multiband (non-Abelian) quantum geometric tensor of a multiorbital
    Hamiltonian, see topologytk/qgt.py for the formula and references"""
    return quantum_geometric_tensor_k(h,**kwargs)


def quantum_metric(h,**kwargs):
    """Quantum metric (symmetric part of the quantum geometric tensor)
    of a multiorbital Hamiltonian, at a single k-point"""
    non_abelian = kwargs.get("non_abelian",False)
    Q = quantum_geometric_tensor_k(h,**kwargs)
    return quantum_metric_from_qgt(Q,non_abelian=non_abelian)







def spin_chern(h,nk=40,delta=None,k0=[0.,0.],expandk=1.0,write=None):
  """Calculate the spin Chern number"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
  kxs = np.linspace(-.5,.5,n1,endpoint=False)*expandk + k0[0]
  kys = np.linspace(-.5,.5,n2,endpoint=False)*expandk + k0[1]
  kk = [] # list of kpoints
  for i in kxs:
    for j in kys:
      kk.append(np.array([i,j])) # store vector
  sz = operators.get_sz(h) # get sz operator
  bs = [operator_berry(h,k=ki,operator=sz,delta=delta) for ki in kk] # get all berries
  if write:
    fo = open("BERRY_CURVATURE_SZ.OUT","w") # open file
    for (k,b) in zip(kk,bs):
      fo.write(str(k[0])+"   ")
      fo.write(str(k[1])+"   ")
      fo.write(str(b)+"\n")
    fo.close() # close file
  bs = np.array(bs)/(2.*np.pi) # normalize by 2 pi
  return sum(bs)/len(kk)


def write_spin_berry(h,kpath,delta=None,operator=None):
  """Calculate and write in file the Berry curvature"""
  if operator is None: sz = operators.get_sz(h) # get sz operator
  else: sz = operator # assign operator
  be = [operator_berry(h,k=k,operator=sz,delta=delta) for k in kpath] 
  fo = open("BERRY_CURVATURE_SZ.OUT","w") # open file
  for (k,b) in zip(kpath,be):
    fo.write(str(k[0])+"   ")
    fo.write(str(k[1])+"   ")
    fo.write(str(b)+"\n")
  fo.close() # close file






def precise_spin_chern(h,delta=None,tol=0.1,nk=None):
  """ Calculates the chern number of a 2d system """
  from scipy import integrate
  if nk is not None: # same contract as precise_chern, see the note there
      raise ValueError("precise_spin_chern integrates the Brillouin zone "
          "adaptively (scipy.integrate.dblquad), so it has no k-mesh and "
          "nk is meaningless here; got nk="+str(nk)+". Use tol to set the "
          "integration tolerance, or topology.spin_chern(h,nk=...) for the "
          "same s_z-weighted integral on a fixed mesh")
  err = {"epsabs" : 0.01, "epsrel": 0.01,"limit" : 20}
  sz = operators.get_sz(h) # get sz operator
  def f(x,y): # function to integrate
    return operator_berry(h,np.array([x,y]),delta=delta,operator=sz)
  c = integrate.dblquad(f,0.,1.,lambda x : 0., lambda x: 1.,epsabs=tol,
                          epsrel=tol)
  return c[0]/(2.*np.pi)


from .topologytk.green import berry_green_generator
from .topologytk.green import berry_green
from .topologytk.green import berry_green_function
from .topologytk.green import berry_green_mesh,berry_green_batch
from .topologytk.green import berry_operator
from .topologytk.green import scaled_energy
from .operatortk.degenerate import level_tolerance


from .topologytk.green import berry_green_rmap_kpoint



def spatial_berry_density(h,**kwargs):
    """Berry density at the Fermi energy and spatially resolved"""
    return Omega_rmap(h,integral=False,**kwargs)



def Omega_rmap(h,nrep=5,k=[0.,0.,0.],operator=None,nk=None,write=None,**kwargs):
  """
  Write the spatial resolved Berry curvature of a kpoint in a file.
  If nk is provided, it does a sum over reciprocal space
  """
  write = filewrite.resolve(write,True) # the call, else the global switch
  if operator is not None: # this is a dirty workaround
    if type(operator) is str:
      operator = h.get_operator(operator) 
    else: pass
  if nk is None: # kpoint given
    out = berry_green_rmap_kpoint(h,k=k,operator=operator,**kwargs) 
  else: # kpoint not given
    ks = klist.kmesh(h.dimensionality,nk=nk) # kpoints
    def f(ki):
        print("kpoint",ki)
        return berry_green_rmap_kpoint(h,k=ki,operator=operator,**kwargs)
    out = parallel.pcall(f,ks) # compute all
    out = np.mean(out,axis=0) # resum
  from . import geometry
  from .ldos import spatial_dos
  if write: # write in a file
    geometry.write_profile(h.geometry,
          spatial_dos(h,out),name="BERRY_RMAP.OUT",nrep=nrep)
  return out



# alias for compatibility
from .topologytk.green import dOmega_dE
from .topologytk.green import dOmega_dE_generator,energy_curvature


def dOmega_dE_kmap(h,nk=40,reciprocal=True,nsuper=1,e=0.0,
               delta=None,operator=None,dk=1e-4,write=None):
  """Map of the energy-resolved Berry curvature dOmega/dE (k,e) at the
  energy e, with a Green's function broadening delta (by default the one
  that the mesh resolves, as in h.get_dos()), returned as (kx,ky,b), nk*nk points.

  The window is the one of get_berry_curvature_master: with
  reciprocal=True and a 2d Hamiltonian, Cartesian momenta over a window
  of whole Brillouin zones centered at Gamma
  (topologytk.berry.whole_zone_window); with reciprocal=False, reduced
  momenta from -nsuper to nsuper. In both cases np.mean(b)/(2*np.pi) is
  the Brillouin-zone integral that chern_density returns at the energy e,
  whose integral in energy up to the Fermi level gives the Chern number
  in the limit of a small delta. dk is the finite-difference step of the
  derivatives of H(k)"""
  write = filewrite.resolve(write,True) # the call, else the global switch
  (n1,n2) = nk_per_direction(nk,2) # one number, or one per direction
  if delta is None: delta = mesh_delta(h,nk)
  if reciprocal: R = h.geometry.get_k2K()
  else: R = np.array(np.identity(3))
  if reciprocal and h.dimensionality==2: # whole zones, Cartesian
      from .topologytk.berry import whole_zone_kmesh
      ks = whole_zone_kmesh(h.geometry,nk=nk,nsuper=nsuper)
  else: # square mesh of the coordinates
      ks = [] # list with kpoints
      for x in np.linspace(-nsuper,nsuper,n1,endpoint=False):
        for y in np.linspace(-nsuper,nsuper,n2,endpoint=False):
            ks.append([x,y,0.])
  fdomega = dOmega_dE_generator(h,operator=get_operator(h,operator),
          delta=delta,dk=dk) # built once, not per k-point
  tr = timing.Testimator("BERRY DENSITY",maxiter=len(ks))
  def fp(ki): # function to compute the Berry curvature
      if parallel.cores == 1: tr.iterate()
      else: print("Doing",ki)
      k = R@np.array(ki) # change of basis
      return fdomega(k=k,e=e) # get the density
  bs = parallel.pcall(fp,ks) # compute all the Berry curvatures
  if write:
    fo = open("BERRY_DENSITY_KMAP.OUT","w") # open file
    for (b,k) in zip(bs,ks): # write everything
        fo.write(str(k[0])+"   "+str(k[1])+"     "+str(b)+"\n")
    fo.close() # close file
  ks = np.array(ks)
  return ks[:,0],ks[:,1],np.array(bs)



_max_memory = 2e9 # bytes of the densities that chern_density keeps


def _divide_energies(es,levels,delta,reach,nks):
  """The energies es with every interval divided, and the place of each of es
  among them. The step is at most delta/3 up to a distance reach from the
  levels, or 100*delta if that is larger. Further away the density is a smooth
  tail, and the step is 1/300 of the distance to the closest level. nks is the
  number of k-points, for the memory"""
  levels = np.concatenate([[-np.inf],np.sort(levels),[np.inf]])
  reach = max(reach,100.*delta)
  def distance(a,b): # from each interval to the closest level
      (a,b) = (np.minimum(a,b),np.maximum(a,b))
      i = np.searchsorted(levels,a) # the first level that is not below a
      return np.maximum(np.minimum(a-levels[i-1],levels[i]-b),0.)
  (a,b,owner) = (es[:-1],es[1:],np.arange(len(es)-1))
  while True: # halve the intervals that are longer than their distance
      d = distance(a,b)
      long = np.abs(b-a)>np.maximum(d,reach)
      if not np.any(long): break
      half = (a+b)/2.
      (a,b,owner) = (np.concatenate([a,half[long]]),
              np.concatenate([np.where(long,half,b),b[long]]),
              np.concatenate([owner,owner[long]]))
  step = np.where(d<reach,delta/3.,d/300.)
  parts = np.maximum(np.ceil(np.abs(b-a)/step-1e-6),1).astype(int)
  memory = 8.*np.sum(parts)*nks
  if memory>_max_memory:
      raise ValueError("the integral over the energies from "+str(es[0])
        +" to "+str(es[-1])+" with delta="+str(delta)+" needs "
        +str(np.sum(parts))+" energies at "+str(nks)+" k-points, "
        +"%.1f GB, and at most %.1f are taken. "%(memory/1e9,_max_memory/1e9)
        +"Use a delta of at least %.1g"%(1.5*delta*memory/_max_memory)
        +", a shorter window es= or a smaller nk")
  # in the order of es, which can go down in energy
  order = np.lexsort((np.abs(a-es[owner]),owner))
  out = [np.linspace(a[i],b[i],parts[i],endpoint=False) for i in order]
  at = np.cumsum(np.append(0,np.bincount(owner,weights=parts,
      minlength=len(es)-1))).astype(int)
  return np.concatenate(out+[es[-1:]]),at


def _spectrum(h,ks):
  """The levels at the points ks, their real parts for a non-Hermitian H"""
  from .htk.eigenvectors import hk_matrix_batch
  from .topologytk.green import dense_hamiltonian,levels_at
  hk = dense_hamiltonian(h,"dOmega/dE").get_hk_gen()
  return np.array([levels_at(hk_matrix_batch(hk,[k])[0],h.non_hermitian).real
      for k in ks]).reshape(-1)


def chern_density(h,nk=20,operator=None,delta=None,dk=1e-4,
        write=None,
        es=None,exact_at=None,nodes=8):
  """Compute the Chern density as a function of the energy, the Brillouin
  zone integral of dOmega/dE at each energy of es, and its cumulative
  integral from the first one, returned as (es,cs,csi).

  By default es goes from one hopping below the lowest level to one hopping
  above the highest one, with a step of delta/3, and delta, the broadening,
  is 0.02 times the largest hopping of H. A first energy inside a band
  leaves out of the cumulative integral the states below it. The integral
  takes steps of at most delta/3, also between two energies of es that are
  further apart. Further than two hoppings, and 100*delta, from every level the
  step grows with the distance to it, so a site at a large energy costs
  little. dk is the finite-difference step of the derivatives of
  H(k).

  The broadening delta moves part of the curvature of the states above an
  energy below it, so the cumulative integral inside a gap is below the
  Chern number by an amount that goes to zero linearly with delta. In a
  Haldane model with C=1 it is between 1 and 2 times delta/gap, so 0.035 for
  a gap of 0.9 at the default delta. nk has to resolve the gap too.
  exact_at, a list of energies inside gaps (and within es, whose first
  energy must be below the spectrum), returns a fourth array with the
  cumulative integral at those energies without broadening: the path of
  the integral is closed down to the real axis at both ends, with a
  Gauss-Legendre rule of nodes points. The result does not depend on delta,
  and on a fine enough k-mesh it is the Chern number of the states below each
  energy.
  Inside a band the closing segment is not smooth and the result is
  meaningless."""
  write = filewrite.resolve(write,False) # the call, else the global switch
  operator = get_operator(h,operator) # accept a name, matrix or callable
  ks = klist.kmesh(h.dimensionality,nk=nk)
  if delta is None: delta = scaled_energy(h,0.02)
  (levels,hopping) = (_spectrum(h,ks),scaled_energy(h,1.))
  if es is None:
      es = np.array([np.min(levels)-hopping,np.max(levels)+hopping])
      es = _divide_energies(es,levels,delta,2.*hopping,len(ks))[0]
  es = np.array(es,dtype=float)
  # the energies of the integral
  (xs,at) = _divide_energies(es,levels,delta,2.*hopping,len(ks))
  F = energy_curvature(h,operator=operator,dk=dk) # dOmega/dE is its real part
  # at each k-point, all the energies
  cs = sum(parallel.pcall(lambda k: F([k],xs+1j*delta)[0].real,ks))
  cs = cs/(len(ks)*np.pi*2) # normalize
  from scipy.integrate import cumulative_trapezoid
  cxs = cumulative_trapezoid(cs,x=xs,initial=0) # integrate
  (cs,csi) = (cs[at],cxs[at]) # at the energies es
  if write:
      np.savetxt("CHERN_DENSITY.OUT",np.array([es,cs]).T)
      np.savetxt("CHERN_DENSITY_INTEGRATED.OUT",np.array([es,csi]).T)
  if exact_at is None: return (es,cs,csi)
  from .topologytk.green import dOmega_dE_vertical
  exact_at = np.array(exact_at,dtype=float).reshape(-1)
  tol = 1e-9*np.max(np.abs(es)) # rounding of the ends of es
  if np.min(exact_at)<es[0]-tol or np.max(exact_at)>es[-1]+tol:
      raise ValueError("the energies of exact_at must lie within es, from "
              +str(es[0])+" to "+str(es[-1])+", got "+str(exact_at))
  def vertical(x): # closing segment at the energy x
      return dOmega_dE_vertical(F,ks,x,delta,nodes=nodes).imag/(np.pi*2)
  c0 = vertical(es[0]) # below the spectrum
  cex = np.array([np.interp(e,xs,cxs) - c0 + vertical(e)
      for e in exact_at]) # the path closed on the real axis at both ends
  return (es,cs,csi,cex)








# The zero-temperature intrinsic Hall conductivity in units of e^2/h is the
# Chern number, so this is an alias and not a separate routine -- it takes
# chern's arguments (nk, integration, operator, ...). There used to be a
# second, Monte-Carlo definition of this name earlier in the module, which
# this binding shadowed: the dk/n keywords it advertised had no effect on
# anything, since the name always resolved to chern at import time.
hall_conductivity = chern

# The Fermi-sea Hall conductivity at any Fermi level and temperature, metals
# included, with the triangle or the uniform integration of the Fermi sea
from .topologytk.anomaloushall import anomalous_hall_conductivity




def get_operator(h,op):
    """ Wrapper for operators """
    if op is None: return None
    if type(op)==str: # string
        # the valley operator is the only one that takes projector=True;
        # every other name goes through the ordinary Hamiltonian lookup.
        # Both branches of this test used to return the valley operator,
        # so asking for a "sz"-resolved Berry curvature silently computed
        # the valley-projected one -- and any unrecognised string became
        # "valley" instead of raising.
        if op=="valley": return h.get_operator("valley",projector=True)
        else: return h.get_operator(op)
    if callable(op): return op # function
    # np.array is a function, not a type, so `type(op)==np.array` was never
    # true and a raw matrix fell off the end of the function as None, i.e.
    # unprojected
    if algebra.ismatrix(op): return h.get_operator(op)
    raise TypeError("unrecognised operator of type "+str(type(op))
        +", expected None, a string name, a matrix, an Operator "
        +"or a callable")



from .topologytk import realspace

real_space_chern = realspace.real_space_chern
site_areas = realspace.site_areas # Voronoi area of each site, the marker's normalization


from .topologytk.topologicalsector import get_berry_curvature_operator_sector
from .topologytk.topologicalsector import get_chern_operator_sector
