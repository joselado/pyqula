import numpy as np
from scipy.sparse import csc_matrix,identity
from .. import algebra
from ..check import require_hermitian


def berry_green_generator(f,k=[0.,0.,0.],dk=1e-4,operator=None,
              full=False,gI=None):
  """Function that returns the energy resolved Berry curvature.

  gI, if given, is a callable gI(e=e,k=k) returning the *exact* inverse
  Green's function at the central k-point (e.g. (e+i*delta)*I - H(k),
  already available for free from get_gk_gen's inv=True branch). When
  omitted, gI is approximated by averaging the four finite-difference
  Green's functions and inverting that average -- one extra O(N^3)
  inversion per energy point, and only an approximation of the exact
  central value."""
  k = np.array(k) # set as array
  dx = np.array([dk,0.,0.])
  dy = np.array([0.,dk,0.])
  def fint(e): # function to integrate
#    g = f(e=e,k=k) # compute at this k and this energy
    gxp = f(e=e,k=k+dx) # compute at this k and this energy
    gxm = f(e=e,k=k-dx) # compute at this k and this energy
    gyp = f(e=e,k=k+dy) # compute at this k and this energy
    gym = f(e=e,k=k-dy) # compute at this k and this energy
    if gI is not None: gI0 = gI(e=e,k=k) # exact inverse, no extra inversion
    else:
        g = (gxp + gyp + gxm + gym)/4. # average Green function
        gI0 = algebra.inv(g) # inverse
    # the derivative of g^-1 is -g^-1*g'*g^-1
    omega = -(gxp-gxm)@gI0@(gyp-gym) + (gyp-gym)@gI0@(gxp-gxm)
#    omega = ((gxp-gxm)@(gyp-gym) - (gyp-gym)@(gxp-gxm))@gI
#    omega = g*((gxp.I-gxm.I)*(gyp-gym) -(gyp.I-gym.I)*(gxp-gxm))
#    omega += -g*(gyp.I-gym.I)*(gxp-gxm)
    if operator is not None: omega = operator(omega,k=k)
    if full: return omega/(4.*dk*dk*2.*np.pi) # return the full matrix
    else: return np.trace(omega)/(4.*dk*dk*2.*np.pi) # return contribution
  return fint # return the function



def canonical_phases(h,k):
  """The diagonal u of the canonical Bloch gauge at k, as a vector:
  H_can(k) = U^dagger H(k) U with U = diag(u), the gauge of
  h.get_gk_gen(canonical_phase=True). The phase of every orbital comes
  from the position of its site, not from the cell the site is folded
  into, so the canonical gauge is the same for any choice of the cell"""
  g = h.geometry
  return np.array([g.bloch_phase(k,x) for x in orbital_positions(h)])


def canonical_operator(h,operator):
  """operator(m,k=k) of the cell gauge of h.get_hk_gen() moved to the
  canonical gauge of h.get_gk_gen(canonical_phase=True), U^dagger O U.
  An operator that is diagonal in the sites commutes with U and is the
  same in both. One that is not, such as the valley operator, a
  second-neighbor hopping, changes in the cell gauge with the cell each
  site is folded into, while the canonical Green's function does not, so
  their product depended on the choice of the cell. On the twisted
  bilayer of m0=9 with its right-handed cell, the valley Berry density at
  K differed from minus the one of the left-handed cell of the same
  crystal by 0.10 on a maximum of 0.28, where without the operator it
  is minus it to 1e-7"""
  if operator is None: return None
  def op(m,k=None):
      u = canonical_phases(h,k)
      return np.conj(u)[:,None]*operator(u[:,None]*m,k=k)
  return op


def orbital_positions(h):
  """The position of every orbital in units of the lattice vectors, shape
  (orbitals,3), with zeros along the directions without periodicity"""
  from .qgt import _orbital_fractions
  n = h.intra.shape[0]
  out = np.zeros((n,3))
  if h.dimensionality>0: out[:,:h.dimensionality] = _orbital_fractions(h,n)
  return out


def position_derivative(m,x):
  """2 pi i (m X - X m), with X the diagonal matrix of the positions x of
  the orbitals along one lattice vector (a column of orbital_positions).
  Added to the k-derivative of m, both in the cell gauge of h.get_hk_gen(),
  it gives the derivative at fixed positions, U d(U^dagger m U) U^dagger
  with U = diag(exp(2 pi i k.x)). The derivative of the cell gauge changes
  with the cell each site is folded into, and this one does not. The
  curvature without an operator changes between the two by a total
  derivative in k, so its integral over the zone is the same for an
  insulator. With an operator the integral changes too, unless the operator
  commutes with H and has the same eigenvalues at every k, so an
  operator-weighted curvature takes the derivative at fixed positions, and
  so does the curvature of one state, see berry_operator"""
  if algebra.issparse(m):
      from scipy.sparse import diags
      X = diags(x)
      return 2j*np.pi*(m@X - X@m)
  return 2j*np.pi*np.asarray(m)*(x[None,:] - x[:,None])


def berry_green(f,emin=-10.0,k=[0.,0.,0.],ne=100,dk=1e-4,operator=None,gI=None):
  """Return the Berry curvature using Green functions. This function
  integrated the Green's function expression using complex integration"""
  import scipy.integrate as integrate
  fint = berry_green_generator(f,k=k,dk=dk,operator=operator,gI=gI)
  es = np.linspace(emin,0.,ne) # energies used for the integration
  ### The original function is defined in the coplex plane,
  # we will do a change of variables of the form z = re^(iphi) - r0
  # so that dz = re^(iphi) i dphi
  def fint2(x):
    """Function to integrate using a complex contour, from 0 to 1"""
    z0 = emin*np.exp(-1j*x*np.pi)/2.
    z = z0 + emin/2.
    return -(fint(z)*z0).imag*np.pi # integral after the change of variables
  return integrate.quad(fint2,0.0,1.0,limit=60,epsabs=0.1,epsrel=0.1)[0]
#  return integrate.quad(fint,emin,0.0,limit=60,epsabs=0.01,epsrel=0.01)[0]
#  return np.sum([fint(e) for e in es]) # return



def scaled_energy(h,x):
  """x in units of the largest hopping of h (htk.symmetry.largest_hopping,
  the largest onsite term when there is no hopping). A broadening or an
  energy margin given this way leaves the result the same in any unit of
  energy, and it is x for a hopping t=1. A strong potential on a few sites
  does not change it, since it says nothing about the gap. A pairing between
  two sites counts as a hopping here, and it does not in
  multicell.energy_unit"""
  from ..htk.symmetry import largest_hopping
  s = largest_hopping(h)
  return x*s if s>0. else x


def levels_at(m,non_hermitian=False):
  """The eigenvalues of the Bloch matrix m"""
  if non_hermitian: return np.linalg.eigvals(m)
  return np.linalg.eigvalsh(m)


def contour_start(m,non_hermitian=False,levels=None):
  """Lower end of the energy contour of the Berry curvature for the
  Bloch matrix m: the lowest eigenvalue (the smallest real part for a
  non-Hermitian matrix) minus the bandwidth at this k, or minus 1 when
  the bandwidth is zero to rounding (all the levels degenerate, where
  the floating-point bandwidth is 1e-16 and would put the start on the
  pole). A fixed start cuts a spectrum that reaches
  below it, with no error. The bandwidth counts the empty levels only up
  to as far above zero as the lowest level is below it: an empty site at
  1e6, a vacancy, is not integrated. Returns None when the lowest
  eigenvalue is not below zero, since then nothing is occupied at this k.
  levels are the eigenvalues of m, when they are known already. The zero here
  is the end of the contour, see berry_green_kfunction.

  For a non-Hermitian matrix the contour is the circle through the start
  and zero, and an occupied eigenvalue E (Re E < 0) is inside it only when
  the start is below -|E|^2/|Re E|; the start is then also taken at least
  twice that far, so that an eigenvalue with a large imaginary part close
  to Re E = 0 is still enclosed."""
  ec = levels_at(m,non_hermitian) if levels is None else levels
  es = ec.real
  low = np.min(es)
  if not low<0.: return None # nothing occupied
  w = min(np.max(es),-low) - low # bandwidth at this k
  if not w>1e-10*(1.+np.max(np.abs(es))): w = 1.0 # degenerate levels
  emin = low - w
  if non_hermitian: # every occupied eigenvalue inside the circle
      eo = ec[es<0.]
      emin = min(emin,2.*np.min(-np.abs(eo)**2/np.abs(eo.real)))
  return emin


def contour_breaks(levels,emin,ratio=30.):
  """The points x between 0 and 1 where the integral over the semicircle
  z(x) = emin*(1+exp(-i pi x))/2, from emin to zero, is split, or None.

  The integrand changes next to zero on the scale of the level closest to
  zero, and that part of the contour is a fraction of order scale/|emin| of
  it. With an occupied level at -1e6 no point of the adaptive integral falls
  there, and it returned zero curvature. The splits are at
  |z| = |emin| cos(pi x/2) equal to ratio, ratio^2, ... times the scale, so
  every piece spans at most a factor ratio. A contour shorter than ratio^2
  times the scale is not split"""
  scale = np.min(np.abs(levels))
  n = int(np.log(abs(emin)/scale)/np.log(ratio)) if scale<abs(emin) else 0
  if n<2: return None
  zs = scale*ratio**np.arange(1,n+1)/abs(emin)
  return 1. - 2.*np.arcsin(np.minimum(zs,1.))/np.pi


def dense_hamiltonian(h,what):
  """h itself when it is dense, else a dense copy, since a Green's
  function is dense anyway; above limits.densedimension it raises, with
  what, the noun phrase of the quantity, in the message"""
  from .. import limits
  if not h.is_sparse: return h
  n = h.intra.shape[0]
  if n>limits.densedimension:
      raise ValueError(what+" needs a dense Green's function, and this "
          "Hamiltonian has dimension "+str(n)+", above "
          "limits.densedimension="+str(limits.densedimension)
          +"; raise limits.densedimension to go on")
  h = h.copy() ; h.turn_dense()
  return h


# The smallest distance of the (real part of a) level to the middle of the gap,
# in units of the largest hopping, for which berry_green_kfunction integrates
# its energy contour. Two bands of a honeycomb lattice that cross at this
# distance change the curvature by 1e-5 of it, and the error grows as the
# inverse of the square of the distance
contour_gap = 1e-5


def berry_green_kfunction(h,operator=None,dk=1e-4):
  """Return a function k -> Berry curvature from the Green's function,
  the occupied states being those below zero. It is the integral over the
  energy of -dxG G^-1 dyG + dyG G^-1 dxG, with dG = G dH G, so one inversion
  per energy, and the derivatives of H(k) taken once per k. It is what a
  non-Hermitian H takes, and berry_green_function the general entry.

  The energy contour encloses the occupied levels. It crosses the real axis
  below them, at contour_start, and in the middle of the gap between the
  highest occupied and the lowest empty level at this k, so no broadening is
  needed and a level close to the Fermi energy is not close to the contour.
  A k-point where every state is occupied, or none is, has zero curvature.
  An occupied and an empty level with the same (real part of the) energy
  leave no place for the contour, and raise a ValueError, see contour_gap.
  The function also takes emin=, to fix the start of the contour by hand. The
  integral is split at contour_breaks, so a level very far from the gap does
  not hide the part of the contour next to the Fermi energy.

  operator, if given, is an already resolved operator (see
  topology.get_operator), applied as operator(omega,k=k) on the full
  matrix before the trace. It is not checked to commute with H. One that
  commutes and has the same eigenvalues at every k gives the curvature of
  each of its sectors, weighted by its eigenvalue, so its integral is the
  Chern number of each sector. Any other one gives the operator-weighted
  Berry curvature, the trace of the operator against this Green-function
  curvature, which is well defined but whose integral is not quantized: the
  valley operator of examples/2d/valley_chern commutes with the
  first-neighbor H, but its eigenvalue is a function of k, 1 at K and -1 at
  K'. Of a linear operator that is not Hermitian the Hermitian part is
  taken, as in berry_green_batch. With an operator the derivatives of H(k)
  are taken at fixed positions of the sites, see position_derivative, so the
  result does not depend on the cell each site is folded into. A sparse
  Hamiltonian is turned into a dense copy, since the Green's function is
  dense anyway."""
  import scipy.integrate as integrate
  h = dense_hamiltonian(h,"the Green's function Berry curvature (use "
          "mode='Wilson' without an operator for a large cell)")
  hk = h.get_hk_gen() # Bloch Hamiltonian
  non_hermitian = h.non_hermitian
  smallest = scaled_energy(h,contour_gap)
  # the lower half of the contour below, for H Hermitian: G(z*) = G(z)^dagger
  hermitize = (operator is not None and not non_hermitian
          and getattr(operator,"linear",True))
  positions = None if operator is None else orbital_positions(h)
  def fk(k,emin=None):
      k = np.array(k,dtype=float)
      h0,dhx,dhy = bloch_derivatives(lambda q: algebra.todense(hk(q)),k,
              dk=dk,positions=positions)
      ec = levels_at(h0,non_hermitian)
      occ = ec.real<0.
      if np.all(occ) or not np.any(occ): return 0.0 # one side of the gap
      top = (np.max(ec.real[occ]) + np.min(ec.real[~occ]))/2.
      iden = np.identity(h0.shape[0],dtype=np.complex128)
      h0,ec = h0 - top*iden,ec - top # energies from the end of the contour
      if np.min(np.abs(ec.real))<smallest:
          raise ValueError("the Green's function Berry curvature needs a "
              "gap at the Fermi energy, and at k="+str(k)+" the (real part "
              "of the) energy of an occupied and of an empty level is the "
              "same there. Move the Fermi energy with h.add_onsite, "
              "or take a mesh without this k-point")
      if emin is None:
          emin = contour_start(h0,non_hermitian=non_hermitian,levels=ec)
      else: emin = emin - top
      def trom(z): # trace of the integrand at the complex energy z
          g = np.linalg.inv(z*iden - h0) # Green's function
          a = g@dhx ; b = g@dhy
          om = -(a@b - b@a)@g # -dxG G^-1 dyG + (x<->y), with dG = G dH G
          if operator is None: t = np.trace(om)
          else: t = np.trace(algebra.todense(operator(om,k=k)))
          if hermitize: # the trace with the Hermitian part of the operator
              od = operator(np.conj(om.T),k=k)
              t = (t + np.conj(np.trace(algebra.todense(od))))/2.
          return t/(2.*np.pi)
      def fint2(x):
          """Function to integrate on the semicircle from emin to top,
          parametrized from 0 to 1, as in berry_green. For a Hermitian
          matrix the lower half is minus the conjugate of the upper half,
          so only the upper half is evaluated; a non-Hermitian matrix has
          no such symmetry and the two halves are added"""
          z0 = emin*np.exp(-1j*x*np.pi)/2.
          z = z0 + emin/2.
          if not non_hermitian:
              return -(trom(z)*z0).imag*np.pi
          up = trom(z)*(-1j*np.pi*z0) # upper half, emin to top
          lo = -trom(np.conj(z))*(1j*np.pi*np.conj(z0)) # its mirror image
          return -(up + lo).real/2.
      return integrate.quad(fint2,0.0,1.0,limit=60,epsabs=0.1,epsrel=0.1,
              points=contour_breaks(ec,emin))[0]
  return fk




def berry_green_function(h,delta=None,operator=None,dk=1e-4):
  """Return a function k -> Berry curvature of the occupied states, for the
  callers that go k-point by k-point, see berry_green_batch"""
  if not closed_form_applies(h,operator):
      return berry_green_kfunction(h,operator=operator,dk=dk)
  f = berry_green_batch(h,delta=delta,operator=operator,dk=dk)
  return lambda k: f([k])[0]


def closed_form_applies(h,operator=None):
  """Whether berry_green_mesh can use the closed form of the energy
  contour: a Hermitian H, and an operator that is linear and does not
  depend on the energy"""
  if h.non_hermitian: return False
  if operator is None: return True
  return (getattr(operator,"linear",True)
          and not getattr(operator,"energy_dependent",False))


def berry_green_mesh(h,ks,**kwargs):
  """The curvature of berry_green_kfunction at every k-point of ks, one
  real number per k-point, see berry_green_batch"""
  return berry_green_batch(h,**kwargs)(ks)


def berry_green_batch(h,delta=None,operator=None,dk=1e-4,batch_size=None):
  """Return a function ks -> the curvature of berry_green_kfunction at every
  k-point of ks, from one diagonalization of H(k) per k-point.

  For a Hermitian H the energy contour is a sum of residues. In the
  eigenbasis of H(k), with A = <n|dH/dk1|m> and B = <n|dH/dk2|m>,

    f(k) = Re (i/2) Tr[O M],
    M_np = - sum_m (A_nm B_mp - B_nm A_mp) F_nmp

  and F_nmp the second divided difference of the step function at zero
  energy: 1/((Eo-Ee)(Eo-Ee')) with one of the three states occupied (Eo)
  and two empty, -1/((Ee-Eo)(Ee-Eo')) with two occupied, and zero when the
  three are on the same side. No denominator joins two states on the same
  side of the gap, so degenerate levels are safe. Without an operator it is
  the Kubo sum -2 Im sum A_nm B_mn/(E_n-E_m)^2 over n occupied and m empty,
  with the sign of topology.berry_curvature. An operator O that does not
  commute with H has matrix elements between occupied and empty states, so
  the weighted curvature is not the sum of the curvature of each band times
  <n|O|n>. With an operator, dH/dk1 and dH/dk2 are the derivatives at fixed
  positions of the sites, see position_derivative, which in this basis is
  adding 2 pi i (E_n-E_m) <n|X|m>.

  For an operator that is not Hermitian it takes its Hermitian part. The sum
  diverges when an occupied and an empty level touch. At the k-points whose
  direct gap across zero energy is below 10*delta each 1/(E_n-E_m) is
  replaced by (E_n-E_m)/((E_n-E_m)^2+delta^2), so a gap D enters with the
  factor D^4/(D^2+delta^2)^2, as in topology.operator_berry, and two levels
  that cross there without a matrix element between them do not matter.
  delta is 1e-3 times the largest hopping of H by default. A non-Hermitian
  H, and an operator that is not linear or that depends on the energy, take
  the contour of berry_green_kfunction at every k-point, with no delta.

  batch_size k-points are done together. None takes as many as fit 2^18
  matrix entries, up to 256, since the work arrays are about fifteen times
  the size of the batch of H(k), and one at a time for a large cell."""
  if delta is None: delta = scaled_energy(h,1e-3)
  def points(ks): # three components
      ks = np.array(ks,dtype=float)
      return np.pad(ks,((0,0),(0,3-ks.shape[1])))
  if not closed_form_applies(h,operator):
      from .. import parallel
      contour = berry_green_kfunction(h,operator=operator,dk=dk)
      return lambda ks: np.array(parallel.pcall(contour,points(ks)))
  from ..htk.eigenvectors import peigh_bloch,hk_matrix_batch
  h = dense_hamiltonian(h,"the Green's function Berry curvature (use "
          "mode='Wilson' without an operator for a large cell)")
  hk = h.get_hk_gen()
  if batch_size is None:
      batch_size = max(1,min(256,2**18//h.intra.shape[0]**2))
  dx = np.array([dk,0.,0.]) ; dy = np.array([0.,dk,0.])
  positions = None if operator is None else orbital_positions(h)
  def curvature(ks):
      ks = points(ks)
      out = np.zeros(len(ks))
      for i0 in range(0,len(ks),batch_size):
          kb = ks[i0:i0+batch_size]
          es,U = peigh_bloch(hk,kb) # the columns of U[i] are the eigenvectors
          Ud = np.conj(np.transpose(U,(0,2,1)))
          A = (hk_matrix_batch(hk,kb+dx) - hk_matrix_batch(hk,kb-dx))/(2.*dk)
          B = (hk_matrix_batch(hk,kb+dy) - hk_matrix_batch(hk,kb-dy))/(2.*dk)
          A = Ud@A@U ; B = Ud@B@U
          de = es[:,:,None] - es[:,None,:]
          if positions is not None: # derivatives at fixed positions
              A = A + 2j*np.pi*de*(Ud@(positions[:,0][:,None]*U))
              B = B + 2j*np.pi*de*(Ud@(positions[:,1][:,None]*U))
          occ = es<0.
          s = np.where(occ,-1.,1.) # -1 occupied, +1 empty
          cross = occ[:,:,None]!=occ[:,None,:] # pairs across zero energy
          gap = np.min(np.where(cross,np.abs(de),np.inf),axis=(1,2))
          eta = np.where(gap<10.*delta,delta,0.)[:,None,None]
          d2 = np.where(cross,de**2 + eta**2,np.inf)
          D = np.where(cross,de,0.)/np.where(d2>0.,d2,1.) # 1/(E_n-E_m)
          At = A*D ; Bt = B*D # 1/(E_n-E_m) between occupied and empty
          if operator is None: # only the trace of M
              ba = np.sum(Bt*np.transpose(At,(0,2,1)),axis=2)
              ab = np.sum(At*np.transpose(Bt,(0,2,1)),axis=2)
              out[i0:i0+len(kb)] = -np.sum(s*(ab-ba),axis=1).imag/2.
          else:
              sr = s[:,:,None] ; sc = s[:,None,:] # sign of the row, the column
              Ad = np.where(cross,0.,A) ; Bd = np.where(cross,0.,B)
              def ordered(X,Xt,Xd,Y,Yt,Yd): # sum_m X_nm Y_mp F_nmp
                  return D*((Xt@Yd)*sc + sr*(Xd@Yt)) - sr*(Xt@Yt)
              M = ordered(B,Bt,Bd,A,At,Ad) - ordered(A,At,Ad,B,Bt,Bd)
              M = U@M@Ud # the orbital basis, where the operator acts
              for i in range(len(kb)):
                  t = np.trace(algebra.todense(operator(M[i],k=kb[i])))
                  out[i0+i] = -t.imag/2.
      return out
  return curvature


def bloch_derivatives(hk,k,dk=1e-4,positions=None):
  """H(k) and its central-difference derivatives along k1 and k2, in
  reduced coordinates. H(k) is smooth on the scale of the Brillouin zone,
  so a fixed step is exact to dk^2, whatever the broadening of the Green's
  function built from it. positions, the array of orbital_positions, gives
  the derivatives at fixed positions of the sites, see position_derivative"""
  k = np.array(k,dtype=float)
  dx = np.array([dk,0.,0.]) ; dy = np.array([0.,dk,0.])
  h0 = hk(k)
  dhx = (hk(k+dx) - hk(k-dx))/(2.*dk)
  dhy = (hk(k+dy) - hk(k-dy))/(2.*dk)
  if positions is not None:
      dhx = dhx + position_derivative(h0,positions[:,0])
      dhy = dhy + position_derivative(h0,positions[:,1])
  return h0,dhx,dhy


def berry_operator(h,delta=None,dk=1e-4,operator=None):
    """Return the function (w,k,e) that applies the Berry curvature operator
    B(k,e)*delta on a wavefunction w of energy e, with

      B(k,e) = G [dHx G' dHy - dHy G' dHx] G/(2 pi),  G = (e+i delta-H(k))^-1
      G' = G (1 - i delta G)/2

    which is dG = G dH G put in -dxG G^-1 dyG + dyG G^-1 dxG, with G' for
    the Green's function of the intermediate states. Only G at k
    enters, so no Green's function is differenced in k and the error does
    not grow as delta goes to zero. On an eigenstate at its own energy,
    delta*Re<n|B|n> tends to Omega_n/(2 pi), with Omega_n the curvature of
    the band per unit area of the reduced zone, so its mean over the
    Brillouin zone on the occupied states is the Chern number of
    h.get_chern(). The raw real-axis integrand of berry_green_generator has
    the opposite sign, as dOmega_dE_generator notes.

    The derivatives of H are taken at fixed positions of the sites, see
    position_derivative, so that the value does not depend on the cell each
    site is folded into and has the symmetries of the crystal. It is the
    curvature of h.get_quantum_geometric_tensor(). topology.berry_curvature
    has the same sign convention, and for an insulator the same integral
    over the zone, but it puts every orbital at the origin of its cell, so
    the two differ at each k-point.

    G' leaves out the states at the energy e, as the curvature of a
    degenerate level does: it is zero on them, and on a state at the
    distance D its imaginary part is -delta*D^2/(D^2+delta^2)^2, which has
    the small delta limit -delta/D^2 of G. With G in its place, a level
    whose velocities along the two directions do not commute, such as a
    Kramers doublet with Rashba coupling at Gamma or a Dirac point, would
    get a value that grows as 1/delta^2.

    delta has to be small against the distance to the other bands: with a
    single band at the distance D the curvature comes multiplied by
    D^4/(D^2+delta^2)^2. It is 1e-3 times the largest hopping of H by
    default, see scaled_energy.

    With an operator O, a function (m,k) -> O(k) m, B is the mean of two
    terms, with the current Jx = (O dHx + dHx O)/2 in the place of dHx and
    with Jy in the place of dHy, as in topology.operator_berry, so the value
    on a band is the curvature of topology.operator_berry_bands over 2 pi.
    It is the antisymmetric part of the response of the current J to the
    field, the one that is the same for all the pairs of lattice vectors that
    describe the crystal, as long as they have the same orientation: the
    response has a symmetric part too when O does not
    commute with H, and one of the two terms alone takes some of it.
    An O that commutes with H gives its eigenvalue times the
    curvature. The product O B is another quantity when O does not commute
    with H: <n|O B|n> also has <n|O|p><p|B|n> with the other bands p, and it
    is not the curvature of a spin or valley current.

    B(k,e) has this meaning only at the energy of a state. At a distance of
    about delta from it B(k,e)*delta is of the order of 1/delta, and at a
    fixed distance it goes to zero with delta.

    H has to be Hermitian. With gain and loss the antisymmetric part of B
    has a term that grows as 1/delta, which the average with the adjoint
    removes only for a Hermitian H, so the weight has no small delta
    limit."""
    require_hermitian(h,"the Berry curvature operator (with gain or loss "
            "use h.get_berry_curvature_path(mode='Green') or "
            "h.get_chern(mode='Green'))")
    if h.dimensionality!=2:
        raise ValueError("the Berry operator is only defined for 2d "
                "Hamiltonians")
    if delta is None: delta = scaled_energy(h,1e-3)
    h = h.copy()
    hk = h.get_hk_gen() # get generator
    positions = orbital_positions(h)
    def currents(k): # H(k) and the pairs of currents, see operator_currents
        f = hk if h.is_sparse else lambda q: algebra.todense(hk(q))
        h0,jx,jy = bloch_derivatives(f,k,dk=dk,positions=positions)
        if operator is None: return h0,[(jx,jy)]
        iden = identity(h0.shape[0],dtype=np.complex128,format="csc")
        O = operator(iden if h.is_sparse else iden.toarray(),k=k)
        return h0,operator_currents(O,jx,jy)
    if not h.is_sparse: # dense Hamiltonians
        def outf(w,k,e):
            h0,pairs = currents(k)
            Be = berry_green_matrix(h0,pairs,e,delta)
            Be = (Be + algebra.dagger(Be))/2. # Hermitian
            return Be@(delta*w) # return a vector
    else:
        def outf(w,k,e):
            h0,pairs = currents(k)
            # B(k,e) has no matrix, its Hermitian part is applied to w (a
            # vector, or a block of columns) with linear solves
            w = delta*np.asarray(w,dtype=np.complex128)
            return berry_green_apply_sparse(h0,pairs,e,delta,w)
    return outf


def operator_currents(O,vx,vy):
  """The pairs of vertices whose mean gives the Berry curvature of the
  current of an operator O, for the velocities vx and vy: (Jx,vy) and
  (vx,Jy), with J = (O v + v O)/2.

  The response of J_a to a field along b is a tensor T_ab, and its
  antisymmetric part (T_xy - T_yx)/2 is one number per unit area for every
  choice of the two axes, as the Berry curvature is. When O commutes with H
  the tensor is antisymmetric and the two pairs give the same. Otherwise it
  has a symmetric part, which one pair alone mixes in, by an amount that
  depends on the lattice vectors that describe the same crystal"""
  return [((O@vx + vx@O)/2.,vy),(vx,(O@vy + vy@O)/2.)]


def berry_green_matrix(h0,pairs,e,delta):
  """The matrix B(k,e) of berry_operator, G (jx G' jy - jy G' jx) G over
  2 pi, for a dense Bloch matrix h0, averaged over the pairs (jx,jy)"""
  iden = np.identity(h0.shape[0],dtype=np.complex128)
  g = np.linalg.inv((e+1j*delta)*iden - h0) # Green's function
  gm = (g - 1j*delta*g@g)/2. # of the intermediate states, G'
  m = sum(jx@gm@jy - jy@gm@jx for (jx,jy) in pairs)/len(pairs)
  return g@m@g/(2.*np.pi)


def berry_green_apply_sparse(h0,pairs,e,delta,w):
  """(B + B^dagger)/2 w for the matrix B(k,e) of berry_green_matrix and
  sparse h0 and pairs, from one sparse factorization of e+i delta-h0. B w
  is G (jx G' jy - jy G' jx) G w, over 2 pi, averaged over the pairs
  (jx,jy)"""
  from scipy.sparse.linalg import splu
  a = csc_matrix(identity(h0.shape[0],dtype=np.complex128)*(e+1j*delta)
          - h0)
  lu = splu(a)
  def commutator(g,d,pairs,v): # g (x g' y - y g' x) g v, a product per solve
      def gm(u): # g' = g (1 - i d g)/2, with d the broadening of g
          u = g(u)
          return (u - 1j*d*g(u))/2.
      u = g(v)
      return g(sum(np.asarray(x@gm(np.asarray(y@u)) - y@gm(np.asarray(x@u)))
                   for (x,y) in pairs)/len(pairs))
  gh = lambda v: lu.solve(v,trans="H") # G^dagger v
  dag = algebra.dagger
  bw = commutator(lu.solve,delta,pairs,w)
  bhw = commutator(gh,-delta,[(dag(y),dag(x)) for (x,y) in pairs],w)
  return (bw + bhw)/(4.*np.pi)


def energy_curvature(h,operator=None,dk=1e-4):
  """Return a function (ks,zs) -> F(k,z), an array with one row per k-point
  and one column per complex energy, with

    F(k,z) = Tr[O (G dH1 G dH2 G - G dH2 G dH1 G)]/(2 pi),  G = (z-H(k))^-1

  whose real part at z = e+i delta is dOmega/dE at the energy e. dH1 and dH2
  are the derivatives of H(k) at fixed positions of the sites, see
  position_derivative, so F does not depend on the cell each site is folded
  into. dk is their finite-difference step, 1e-4 for None.

  For a Hermitian H each k-point is diagonalized once. In the eigenbasis G is
  diagonal, and without an operator F is the sum over n and m of
  g_n^2 g_m (A_nm B_mn - B_nm A_mn), with A and B the matrices of dH1 and
  dH2, so many energies cost little more than one. A non-Hermitian H, and an
  operator that is not linear or that depends on the energy, take one
  inversion per k-point and energy."""
  if dk is None: dk = 1e-4
  h = dense_hamiltonian(h,"dOmega/dE")
  hk = h.get_hk_gen()
  positions = orbital_positions(h)
  derivatives = lambda k: bloch_derivatives(lambda q: algebra.todense(hk(q)),
          k,dk=dk,positions=positions)
  iden = np.identity(h.intra.shape[0],dtype=np.complex128)
  closed = closed_form_applies(h,operator)
  def eigenbasis(k,zs): # one diagonalization
      h0,a,b = derivatives(k)
      (e,U) = np.linalg.eigh(h0)
      Ud = np.conj(U.T)
      a = Ud@a@U ; b = Ud@b@U
      g = 1./(zs[:,None] - e[None,:]) # G, one row per energy
      if operator is None:
          c = a*b.T - b*a.T
          chunk = max(1,2**20//len(e)) # energies done together
          return np.concatenate([np.sum(((x*x)@c)*x,axis=1)
              for x in (g[i:i+chunk] for i in range(0,len(g),chunk))])
      o = (Ud@algebra.todense(operator(iden,k=k))@U).T
      def weighted(g): # a stack of energies, one matrix for each
          (row,col) = (g[:,:,None],g[:,None,:])
          return np.sum(o*row*((a*col)@b - (b*col)@a)*col,axis=(1,2))
      chunk = max(1,2**18//o.size) # energies done together
      return np.concatenate([weighted(g[i:i+chunk])
          for i in range(0,len(g),chunk)])
  def inversions(k,zs): # one inversion per energy
      h0,a,b = derivatives(k)
      out = []
      chunk = max(1,2**18//h0.size) # energies done together
      for i in range(0,len(zs),chunk):
          g = np.linalg.inv(zs[i:i+chunk,None,None]*iden - h0)
          om = g@(a@g@b - b@g@a)@g
          if operator is not None:
              om = np.array([algebra.todense(operator(m,k=k)) for m in om])
          out.append(np.trace(om,axis1=1,axis2=2))
      return np.concatenate(out)
  f = eigenbasis if closed else inversions
  def curvature(ks,zs):
      zs = np.array(zs,dtype=np.complex128)
      return np.array([f(np.array(k,dtype=float),zs)
          for k in ks])/(2.*np.pi)
  return curvature


def dOmega_dE_generator(h,operator=None,delta=None,dk=1e-4):
  """Return a function (k,e) that gives dOmega/dE (k,E), the derivative of
  the Berry curvature with respect to the chemical potential, with the sign
  of topology.berry_curvature. delta is the broadening, 0.02 times the
  largest hopping of H by default, see scaled_energy, and dk the
  finite-difference step of the derivatives of H(k), in reduced
  coordinates. H(k) is smooth on the scale of the zone, so the step does not
  have to follow delta"""
  if delta is None: delta = scaled_energy(h,0.02)
  F = energy_curvature(h,operator=operator,dk=dk)
  return lambda k=[0.,0.,0.],e=0.: F([k],[e+1j*delta])[0,0].real


def dOmega_dE_vertical(F,ks,x,delta,nodes=8):
  """Mean over the k-points ks of the integral of F(k,z), the function of
  energy_curvature, along the vertical segment from z=x to z=x+i*delta, with
  a Gauss-Legendre rule of nodes points in the imaginary part y (no node at
  y=0). The cumulative integral of chern_density runs along the line
  Im z = delta; adding this segment at its two ends moves the path down to
  the real axis, which removes the broadening exactly, as long as x is
  below the spectrum or inside a gap, where the integrand is smooth down
  to y=0. Returns a complex number, the integral over y"""
  (ys,ws) = np.polynomial.legendre.leggauss(nodes)
  ys = (ys+1.)*delta/2. ; ws = ws*delta/2. # from [-1,1] to [0,delta]
  return np.mean(F(ks,x+1j*ys),axis=0)@ws


def dOmega_dE(h,k=[0.,0.,0.],e=0.,**kwargs):
  """Compute dOmega/dE (k,E), the derivative of the Berry curvature
  with respect to the chamical potential"""
  return dOmega_dE_generator(h,**kwargs)(k=k,e=e)





def berry_green_rmap_kpoint(h,emin=None,k=[0.,0.,0.],
        ne=100,dk=0.0001,operator=None,integral_mode="complex",
                  delta=None,integral=True,eps=1e-3,
                  energy=0.0,emax=0.0):
    """Return the spatially resolved Berry curvature at a certain kpoint,
    one value per orbital, either integrated up to the Fermi energy
    (integral=True) or at a single energy (integral=False). delta is
    0.002 times the largest hopping of H by default"""
    from ..integration import integrate_matrix
    h = dense_hamiltonian(h,"the spatially resolved Berry curvature")
    if delta is None: delta = scaled_energy(h,0.002)
    f = h.get_gk_gen(delta=delta,canonical_phase=True) # green function generator
    operator = canonical_operator(h,operator) # in the gauge of f
    fgreen = berry_green_generator(f,k=k,dk=dk,operator=operator,full=True)
    # No minimum energy provided
    if emin is None and integral:
        emin = algebra.eigvalsh(h.get_hk_gen()(k))[0] - scaled_energy(h,1.0)
        print("Minimum energy",emin)
    def fint(x):
      return np.diag(fgreen(x)) # return diagonal
    ### The original function is defined in the complex plane,
    # we will do a change of variables of the form z = re^(iphi) - r0
    # so that dz = re^(iphi) i dphi
    if integral: # integrate up to the fermi energy
      def fint2(x):
        """Function to integrate using a complex contour, from 0 to 1"""
        de = emax-emin # energy window of the integration
        ce = de/2. # center of the circle
        z0 = -ce*np.exp(-1j*x*np.pi) # parametrize the circle
        z = z0 + (emin+emax)/2. # shift the circle
        print("Evaluating",x)
        return 1j*(fint(z)*z0)*np.pi # integral after the change of variables
      out = integrate_matrix(fint2,xlim=[0.,1.],eps=eps)
      return (1j*out).imag # Berry curvature
    else: # evaluate at the fermi energy
      # minus Re of the raw real-axis integrand, as in dOmega_dE_generator:
      # the raw one has the opposite sign of the Wilson curvature, so the
      # sum over the orbitals is dOmega/dE at this k and energy
      return -(1j*fint(energy)).imag # Berry curvature
