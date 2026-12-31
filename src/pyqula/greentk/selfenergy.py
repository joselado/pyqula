
from .. import keywords
import numpy as np
from .. import algebra
from .. import integration
from ..kpointstk.kmesh import nk_per_direction,kmesh
from .rg import green_renormalization
from .kchain import green_kchain
from ..topologytk.green import scaled_energy

default_delta = 1e-2 # of the Bloch selfenergies, in units of the largest hopping



_selfenergy_modes = ("adaptive","renormalization","full","full_adaptive",
        "triangle")
def _only_1d_2d(d):
    """The tail of the refusal of the four modes that stop at two
    dimensions, with the remedy for the dimensionality d at hand"""
    out = " is only implemented for 1d and 2d Hamiltonians"
    if d==0: return out+(", and a 0d system has no momentum to integrate "
        "over; for the DOS of an island use mode='ED' or mode='KPM'")
    return out+("; for a 3d crystal use mode='triangle', which an Embedding "
        "takes as eb.gf_mode='triangle'")


def _triangle_green(h,energies,delta,nk=100,gtype="bulk"):
  """Bulk Green's function and selfenergy of a 3d crystal from the
  tetrahedron integration of the band projectors on the uniform nk^3 mesh
  (dostk/simplexdos.green_triangle), at every energy of energies from one
  diagonalization of the mesh: two (len(energies),n,n) arrays. The mesh
  only has to resolve the bands, not delta. In 1d and 2d the decimation
  of mode="adaptive" is faster at equal accuracy
  (future_development/qtci_dos_green.md), so this mode is only offered in
  3d.

  The Green's function depends on z = energy + i delta alone. So a
  complex energy, as in the density-matrix contour of an embedding, is
  the real energy Re z with the broadening Im z, and below the real axis
  (delta<0, the other half of that contour) G(z) = G(z^*)^dagger, since
  the Bloch Hamiltonian is Hermitian. The tetrahedra take one broadening
  per call, so the energies are grouped by |Im z|: a sweep at real
  energies is one call and one diagonalization of the mesh, the same
  numbers as before, and each point of a contour is its own call. The
  density-matrix contour of an embedding keeps the mesh between those
  calls (simplexdos.keep_green_mesh), so it diagonalizes the mesh once.
  On the real axis it raises a ValueError that names the energy and the
  delta that were passed: Im z = 0, or the few ulps that are left when the
  imaginary part of the energy cancels delta."""
  if h.dimensionality!=3:
      raise ValueError("mode='triangle' of the Bloch selfenergy is only for "
              "3d crystals, got dimensionality "+str(h.dimensionality)+
              "; in 1d and 2d use mode='adaptive', which is faster at "
              "equal accuracy")
  if gtype!="bulk":
      raise NotImplementedError("mode='triangle' gives the bulk Green's "
              "function only, got gtype="+repr(gtype))
  from ..dostk.simplexdos import green_triangle
  h = h.get_dense()
  intra = algebra.todense(h.intra)
  n = intra.shape[0]
  energies = np.atleast_1d(np.asarray(energies)).astype(np.complex128)
  z = energies + delta*1j
  eta = np.abs(z.imag) # the broadening of each energy
  # on the real axis: Im z is zero, or it is what the rounding leaves when
  # the imaginary part of the energy cancels delta, a few ulps of the two
  onaxis = eta<=4.*np.finfo(np.float64).eps*(np.abs(energies.imag)+abs(delta))
  if np.any(onaxis):
      raise ValueError("mode='triangle' needs energy + i delta off the "
              "real axis, where the real part of the simplex Green's "
              "function has logarithmic divergences; got energy="
              +str(energies[onaxis][0])+" with delta="+str(delta)
              +", whose sum has no imaginary part")
  g = np.zeros((len(z),n,n),dtype=np.complex128)
  for x in np.unique(eta): # one call of the tetrahedra per broadening
      same = eta==x
      g[same] = green_triangle(h,z.real[same],nk=nk,delta=float(x))
  lower = z.imag<0. # below the real axis, the Hermitian conjugate
  g[lower] = np.conjugate(np.transpose(g[lower],(0,2,1)))
  iden = np.identity(n)
  selfenergy = np.array([iden*zi - intra - algebra.inv(gi)
                         for (zi,gi) in zip(z,g)])
  return g,selfenergy.reshape(g.shape)


def bloch_selfenergy(h,nk=100,energy = 0.0, delta = None,
                         mode="adaptive", # algorithm for integration
                         gtype="bulk", # bulk or surface
                         error=1e-3,numba=None,chain_error=None):
  """Bulk or surface Green's function of h and the selfenergy of its unit
  cell, the effect of the rest of the crystal on it.

  delta is the broadening, by default 0.01 times the largest hopping of h.

  error is relative to the unit of energy of h: the integrals over k stop
  at error/t in the Green's function, with t the largest hopping of h, in
  the cell or between cells (htk.kchain.energy_scale), and the decimations
  at error*tc in the couplings, with tc the largest hopping between the
  cells of the chain (htk.kchain.chain_scale). So a Hamiltonian in units
  of another energy gives the same numbers. chain_error is the one of the
  decimations alone, None for error. A flat level at a distance y from the
  complex energy feels what is left of the couplings divided by y, so close
  to the real axis it has to be small against y (embeddingtk.embedded)"""
  if delta is None: delta = scaled_energy(h,default_delta)
  if mode=="adaptative": mode = "adaptive"
  mode = keywords.canonical(mode,_selfenergy_modes) # any case
  if mode not in _selfenergy_modes:
      raise ValueError("unknown mode "+repr(mode)+" for the Bloch "
              "selfenergy, accepted values are "+", ".join(_selfenergy_modes))
  if mode=="triangle": # 3d only, see _triangle_green
      g,selfenergy = _triangle_green(h,[energy],nk=nk,delta=delta,
              gtype=gtype)
      return g[0],selfenergy[0]
  from ..htk.kchain import (detect_longest_hopping,energy_scale,
          chain_scale)
  if chain_error is None: chain_error = error
  tol_hop = chain_error*chain_scale(h) # on the couplings of a decimation
  tol_g = error/energy_scale(h) # on an integral of the Green's function
  if detect_longest_hopping(h)==1:
      def gr(h):
        """ Calculates G by renormalization"""
        # get_no_multicell() always redoes a full conversion + a
        # multicell<->non-multicell round-trip consistency check (two
        # deepcopies) even when h is already non-multicell -- only
        # turn_no_multicell's *first* step short-circuits for that case,
        # not the method's own consistency check. Skipping the call
        # entirely when nothing needs converting is exact (h already is
        # its own non-multicell form) and removes a call measured to cost
        # as much as the entire self-energy solve it was embedded in, in
        # hot loops like the LocalProbe Keldysh sideband sweep that call
        # this once per energy with the same, unchanging h.
        if h.is_multicell: h = h.get_no_multicell()
        ons,hop = h.intra,h.inter
        gf,sf = green_renormalization(ons,hop,energy=energy,nite=None,
                                error=tol_hop,info=False,delta=delta,
                                numba=numba)
        return gf,sf
  elif detect_longest_hopping(h)==2:
      from ..htk.kchain import kchain_NNN,check_dagger_pairs
      def gr(h):
          check_dagger_pairs(h) # kchain_NNN keeps the forward hoppings
          (ons,t1,t2) = kchain_NNN(h) # return the three matrices
          from ..greentk.dyson import dysonNNN
          gf,sf = dysonNNN(ons,t1,t2,energy=energy,delta=delta,
                  error=tol_hop)
          return gf,sf
  else:
      from ..htk.kchain import kchain_LR,check_dagger_pairs
      def gr(h):
          check_dagger_pairs(h) # kchain_LR keeps the forward hoppings
          hops = kchain_LR(h) # return all matrices
          from ..greentk.dyson import dysonLR
          gf,sf = dysonLR(hops,energy=energy,delta=delta,
                  error=tol_hop)
          return gf,sf
#  else: # too long range hoppings for RG, use full integration
#      mode = "full_adaptive" 
#      print("Changed to full adaptive mode in selfenergy")
  # get_dense() already returns an independent copy (it deepcopies
  # internally before modifying), so an extra h.copy() here would just
  # deepcopy the whole Hamiltonian a second time for nothing -- this
  # function is called once per energy in hot loops like the LocalProbe
  # Keldysh sideband sweep (keldyshtk/current.py), where that redundant
  # deepcopy dominated the profile.
  h = h.get_dense() # dense Hamiltonian
  # `h.get_hk_gen()` goes through `get_multicell()`, a full deepcopy of the
  # Hamiltonian (geometry included), and only the two modes that integrate
  # the Bloch Hamiltonian over the Brillouin zone explicitly ("full" and
  # "full_adaptive") ever call the generator -- "adaptive" and
  # "renormalization" go through the decimation instead and never look at
  # it. Building it eagerly therefore paid that deepcopy once per energy
  # for nothing on exactly the path the LocalProbe Keldysh sideband sweep
  # (keldyshtk/current.py) spends its time on, tens of thousands of times
  # per dI/dV point. Built on first use instead, which keeps it out of
  # every mode that does not ask for it without any mode having to know.
  _hk_gen = [] # holds the generator once something actually calls it
  def hk_gen(k):
      if len(_hk_gen)==0: _hk_gen.append(h.get_hk_gen())
      return _hk_gen[0](k)
  # sanity check for surface mode
  if gtype=="surface": mode = "adaptive" # only the adaptive mode
  #######################################
  d = h.dimensionality # dimensionality of the system
  g = h.intra *0.0j # initialize green function
  e = np.array(np.identity(g.shape[0]))*(energy + delta*1j) # complex energy
  if mode=="full":  # full integration in the BZ
    if d in (1,2): ks = kmesh(d,nk=nk) # one nk, or one per direction
    else: # raise error
      raise NotImplementedError("the full-integration selfenergy"
              +_only_1d_2d(d))
    for k in ks:  # loop in BZ
      g += algebra.inv(e - hk_gen(k))  # add green function  
    g = g/len(ks)  # normalize
  #####################################################
  #####################################################
  elif mode=="renormalization":
    if d==1: # full renormalization
      g,s = gr(h)  # perform renormalization
    elif d==2: # two dimensional, loop over k's
      # the chains run along the second direction, whose sum is exact, so
      # the mesh is the one of the first
      n1 = nk_per_direction(nk,2)[0]
      ks = [[k,0.,0.] for k in np.linspace(0.,1.,n1,endpoint=False)]
#      from ..multicell import rotate90
#      h90 = rotate90(h) # rotated Hamiltonian
      from ..htk.kchain import prepare_kchain
      prepared = prepare_kchain(h) # once for the whole k-loop
      for k in ks:  # loop over k in y direction
 # add contribution to green function
        g += green_kchain(h,k=k,energy=energy,delta=delta,
                error=tol_hop,only_bulk=True,prepared=prepared)
#        g += green_kchain(h90,k=k,energy=energy,delta=delta,error=error)
      g = g/len(ks)
    else:
      raise NotImplementedError("the renormalization selfenergy"
              +_only_1d_2d(d))
  #####################################################
  #####################################################
  elif mode=="adaptive":
    if d==1: # full renormalization
      g,s = gr(h)  # perform renormalization
      if gtype=="surface": g = s.copy() # take the surface one
      elif gtype=="bulk": pass # do nothing
      else:
        raise ValueError("unknown gtype; the accepted ones are 'surface' and "
                "'bulk'")
    elif d==2: # two dimensional, loop over k's
      if gtype=="surface": ig = 1 # take the surface one
      elif gtype=="bulk": ig = 0 # take the bulk one
      else:
        raise ValueError("unknown gtype; the accepted ones are 'surface' and "
                "'bulk'")
      from ..htk.kchain import prepare_kchain
      prepared = prepare_kchain(h) # once for the whole integration
      def fint(k):
        """ Function to integrate """
        return green_kchain(h,k=[k,0.,0.],energy=energy,
                delta=delta,error=tol_hop,only_bulk=False,
                prepared=prepared)[ig]
      # adaptive in k, started from panels so that a smooth integrand
      # does not stop on 5 points (integration.integrate_matrix_panels)
      g = integration.integrate_matrix_panels(fint,xlim=[0.,1.],eps=tol_g)
        # chain in the y direction
    else:
      raise NotImplementedError("the adaptive selfenergy"+_only_1d_2d(d))
  elif mode=="full_adaptive":
    fint = lambda k: algebra.inv(e - hk_gen(k))  # green's function
    if d==1: # adaptive 1D
        # the 1D integrator hands the integrand a scalar, the Bloch
        # generator wants a k-vector
        g = integration.integrate_matrix_panels(lambda k: fint([k]),
              eps=tol_g)
    elif d==2: # adaptive 2D
        g = integration.integrate_matrix_2D(fint,xlim=[0.,1.],ylim=[0.,1.],
              eps=tol_g)
    else:
      raise NotImplementedError("the fully adaptive selfenergy"
              +_only_1d_2d(d))
  # now calculate selfenergy
  selfenergy = e - h.intra - algebra.inv(g)
  return g,selfenergy




def bloch_selfenergy_batch(h,energies,delta=None,mode="adaptive",
                           gtype="bulk",error=1e-3,nk=100,**kwargs):
    """`bloch_selfenergy` at a whole set of energies at once, returned as
    two (len(energies),n,n) arrays -- the Green's function and the
    selfenergy, in the same order the scalar function returns them.

    Only one shape actually batches: a 1d Hamiltonian with first-neighbour
    hoppings solved by decimation (`mode="adaptive"`), where every energy
    runs the same Sancho-Rubio iteration on the same (intra,inter) pair and
    only the complex energy differs. Those go through
    `greentk.rg.green_renormalization_jit_batch`, one numba prange-parallel
    call for the whole set, instead of one Python-level call per energy --
    which is what a LocalProbe's sample selfenergy costs in the Floquet
    sideband sweep of `keldyshtk.current.dc_current`, tens of thousands of
    times per dI/dV point.

    The tetrahedron integration of a 3d crystal (`mode="triangle"`, on the
    nk^3 mesh) also batches: one diagonalization of the mesh serves every
    energy, where a loop would diagonalize the whole mesh once per energy.
    Complex energies there share a diagonalization when they share their
    imaginary part (see _triangle_green).

    Everything else falls back to a plain loop over `bloch_selfenergy`, so
    this is always safe to call: the same numbers either way, and a
    speedup only where there is one to be had."""
    if delta is None: delta = scaled_energy(h,default_delta)
    from ..htk.kchain import detect_longest_hopping,chain_scale
    if mode=="triangle": # 3d only, see _triangle_green
        return _triangle_green(h,energies,nk=nk,delta=delta,gtype=gtype)
    energies = np.asarray(energies)
    # complex energies go through the loop, which keeps their imaginary
    # part; the decimation batch takes real energies, and the cast to
    # them dropped it with only a ComplexWarning
    iscomplex = np.iscomplexobj(energies)
    if not iscomplex: energies = energies.astype(np.float64)
    if iscomplex or not (h.dimensionality==1 and mode=="adaptive"
                and detect_longest_hopping(h)==1):
        out = [bloch_selfenergy(h,nk=nk,energy=e,delta=delta,mode=mode,
                                gtype=gtype,error=error,**kwargs)
               for e in energies]
        return (np.array([o[0] for o in out]),np.array([o[1] for o in out]))
    if gtype!="surface" and gtype!="bulk":
        raise ValueError("unknown gtype; the accepted ones are 'surface' and "
                "'bulk'")
    error = error*chain_scale(h) # as bloch_selfenergy does
    h = h.get_dense() # dense Hamiltonian, as bloch_selfenergy does
    if h.is_multicell: h = h.get_no_multicell()
    from .rg import green_renormalization_jit_batch
    g_bulk,g_surf = green_renormalization_jit_batch(h.intra,h.inter,energies,
                                                     delta=delta,error=error)
    g = g_surf if gtype=="surface" else g_bulk
    intra = algebra.todense(h.intra)
    iden = np.identity(intra.shape[0],dtype=np.complex128)
    # one complex energy per entry of the batch, broadcast over the block
    e = (energies+1j*delta)[:,None,None]*iden[None,:,:]
    selfenergy = e - intra[None,:,:] - np.linalg.inv(g)
    return g,selfenergy
