import numpy as np
from ..green import green_renormalization
from ..greentk.rg import green_renormalization_jit_batch,lead_delta
from ..algebra import dagger
from .. import algebra


def _lead_matrices(self,lead,delta,pristine):
    """The matrices of a lead: its onsite, its hopping, the coupling to the
    cell next to it with the scale of that coupling, and its broadening.
    With pristine=True that cell is another one of the lead."""
    if lead==0: side,scale,extra = "left",self.scale_lc,self.extra_delta_left
    elif lead==1: side,scale,extra = "right",self.scale_rc,self.extra_delta_right
    else: raise ValueError("a junction has two leads, so lead must be 0 or 1")
    intra,inter = getattr(self,side+"_intra"),getattr(self,side+"_inter")
    if pristine: cou,scale = inter,1.
    else: cou = getattr(self,side+"_coupling")
    return intra,inter,cou,scale,delta+extra


def get_selfenergy(self,energy,lead=0,delta=None,pristine=False,numba=None):
   """Return self energy of iesim lead"""
   # in case you use a dummy selfenergy
   if self.use_minimal_selfenergy:
       return minimal_selfenergy(self,lead=lead,pristine=pristine)
   if delta is None:  delta = self.delta
   (intra,inter,cou,scale,deltal) = _lead_matrices(self,lead,delta,pristine)
   # the scale of the coupling is outside of the cache of the leads
   return np.abs(scale)**2*lead_selfenergy(intra,inter,cou,energy=energy,
                                           delta=deltal,numba=numba)


# The selfenergies of the leads are kept between calls, keyed on the content
# of the lead matrices and of the coupling, the energy, the broadening and the
# backend. A loop that changes only the central region (disorder
# realizations, magnetic configurations) builds a new junction each time,
# with the same leads, and then reuses their selfenergies. The key is
# the content and not the object, so a lead modified in place, or a new
# junction with equal leads, is handled right, and the result is the same
# array the decimation gave.
use_lead_cache = True # master switch, see set_lead_cache
# At most this many bytes of arrays are kept: about 3000 selfenergies
# of a lead cell of dimension 64, 80 of dimension 384.
lead_cache_bytes = 2e8
_lead_cache = {}
_lead_cache_nbytes = [0]
# What happens past the limit. A loop over realizations visits the same
# (lead, energy) points in the same order at every pass, so a cache that
# evicts the oldest entry evicts each one just before it is asked for
# again and never hits. So the entries that are kept stay, as long as they
# are used. Two things are tracked for that:
# - _lead_unused, the keys of the entries never hit since they were
#   stored, oldest first;
# - _lead_missed, the keys of the entries that did not fit, stored without
#   their array, up to lead_missed_max of them.
# A key that misses a second time has come back, so it belongs to a loop:
# it is stored in place of the oldest entries never hit, if there are
# enough of them. Entries left by a sweep that is not repeated are never
# hit, and a later loop replaces them from its second pass on, while a loop
# bigger than the cache keeps the part it stored in its first pass.
_lead_unused = {} # a dict keeps the insertion order
_lead_missed = {}
lead_missed_max = 100000 # about 10 MB of keys
# The square roots of the Gamma matrices of the leads (cached_sqrtm) have
# a budget of their own, so that they never take the place of a
# selfenergy, which costs a decimation where they cost one eigh.
sqrtm_cache_bytes = 1e8
_sqrt_cache,_sqrt_unused,_sqrt_missed,_sqrt_cache_nbytes = {},{},{},[0]
_stores = {"lead": (_lead_cache,_lead_unused,_lead_missed,_lead_cache_nbytes),
           "sqrtm": (_sqrt_cache,_sqrt_unused,_sqrt_missed,_sqrt_cache_nbytes)}


def _limit(kind):
    return lead_cache_bytes if kind=="lead" else sqrtm_cache_bytes


def set_lead_cache(enabled=True,max_bytes=None,sqrtm_bytes=None):
    """Turn the cache of the lead selfenergies on or off, and set the
    bytes it may keep, max_bytes for the selfenergies and
    sqrtm_bytes for the square roots of the Gamma matrices. Turning it off
    also empties it."""
    global use_lead_cache,lead_cache_bytes,sqrtm_cache_bytes
    use_lead_cache = bool(enabled)
    if max_bytes is not None: lead_cache_bytes = float(max_bytes)
    if sqrtm_bytes is not None: sqrtm_cache_bytes = float(sqrtm_bytes)
    if not use_lead_cache: clear_lead_cache()


def clear_lead_cache():
    """Empty the cache of the lead selfenergies"""
    for (cache,unused,missed,nbytes) in _stores.values():
        cache.clear()
        unused.clear()
        missed.clear()
        nbytes[0] = 0


def _digest(m):
    """A hash of the content of a dense or sparse matrix"""
    import hashlib
    from scipy.sparse import issparse
    d = hashlib.blake2b(digest_size=16)
    if issparse(m):
        m = m.tocsr(copy=True) # a copy, so the canonical form leaves m alone
        m.sum_duplicates() # canonical form
        d.update(b"sparse"+str(m.shape).encode())
        for a in (m.data,m.indices,m.indptr):
            d.update(np.ascontiguousarray(a).tobytes())
    else:
        a = np.ascontiguousarray(m)
        d.update(b"dense"+str(a.shape).encode()+str(a.dtype).encode())
        d.update(a.tobytes())
    return d.hexdigest()


# The size of the surface Green's function, in units of the inverse hopping,
# above which the lead is solved with 32 digits (greentk.doubledouble). It is
# that of a state of the end of the lead within about 1e-5 hoppings of the
# energy. Up to this size the decimation in double precision gives the
# conductance to 1e-7 or better, on clean ribbons and topological chains. Its
# error grows faster than the square of the size, and at 1e7 it can close an
# open channel. A flat band of the lead, or a level coupled to nothing, makes
# the Green's function g as large, although cou g cou^dag stays of order one.
# So that product is taken with 32 digits too, before any rounding.
extended_size = 1e5


def lead_unit(intra,inter):
    """The largest hopping of a lead, inside its cell and between cells,
    which is its unit of energy. It is 1 for a lead without hoppings"""
    a,b = [np.abs(np.asarray(algebra.todense(m))) for m in (intra,inter)]
    t = max(np.max(b),np.max(a-np.diag(np.diag(a))))
    return float(t) if t>0. else 1.


def _binary_unit(intra,inter):
    """The power of two below lead_unit. Dividing by it is exact, so a lead
    keeps all its digits"""
    return 2.**np.floor(np.log2(lead_unit(intra,inter)))


def _solve_lead(intra,inter,cou,energy,delta,numba=None):
    """The selfenergy cou g cou^dag of a lead, with g its surface Green's
    function. The lead is solved in units of the hopping, since the checks
    of the decimation compare it with 1, and with 32 digits next to a state
    of the lead, or where double precision does not resolve it, see
    extended_size"""
    from ..greentk import doubledouble
    from ..greentk.rg import (dyson_tolerance,causality_ok,_causal_sign,
                              decimation_limits)
    u = _binary_unit(intra,inter)
    a,b,c = [np.asarray(algebra.todense(m)) for m in (intra,inter,cou)]
    a,b,e,d = a/u,b/u,energy/u,delta/u
    decimation_limits(d) # refuses a zero delta
    try:
        g = green_renormalization(a,b,energy=e,delta=d,numba=numba)[1]
        if np.max(np.abs(g))<=extended_size: return c@(g/u)@dagger(c)
    except ValueError: pass # not resolved with 16 digits
    g,selfe,residual = doubledouble.surface_green(a,b,c/u,e,d)
    sign = _causal_sign(a,d) # retarded or advanced, 0 for neither
    if not residual<dyson_tolerance or (sign!=0. and
                                        not causality_ok(g,sign)): # or a NaN
        raise ValueError("the surface Green's function of this lead is not "
            "resolved at energy %g and delta %g. The lead has a state "
            "essentially at that energy, where it grows like 1/delta; use a "
            "larger delta, or evaluate away from that energy"%(energy,delta))
    return selfe*u


def lead_green(intra,inter,energy=0.0,delta=None):
    """The bulk and the surface Green's function of a lead, solved in units
    of the hopping, as _solve_lead. delta is by default 1e-5 times the
    hopping"""
    delta = lead_delta(intra,inter,delta,default=1e-5)
    u = _binary_unit(intra,inter)
    a,b = [np.asarray(algebra.todense(m))/u for m in (intra,inter)]
    return [g/u for g in green_renormalization(a,b,energy=energy/u,delta=delta/u)]


def lead_selfenergy(intra,inter,cou,energy=0.0,delta=None,numba=None):
    """The selfenergy cou g cou^dag that a lead gives to the cell that it
    is coupled to by cou, _solve_lead, through the cache of the leads. See
    the comment above lead_cache_bytes for what happens past the limit.
    delta is by default 1e-5 times the largest hopping of the lead."""
    delta = lead_delta(intra,inter,delta,default=1e-5)
    if not use_lead_cache:
        return _solve_lead(intra,inter,cou,energy,delta,numba=numba)
    key = (_digest(intra),_digest(inter),_digest(cou),complex(energy),
           complex(delta),numba)
    out = _lookup(key,"lead")
    if out is not None: return out
    out = _solve_lead(intra,inter,cou,energy,delta,numba=numba)
    out.flags.writeable = False # shared between calls, so never modified
    _store(key,out,"lead")
    return out


def cached_sqrtm(m):
    """The square root of the Hermitian matrix m (algebra.sqrtm), through
    a cache of its own, keyed on the content of m. The S-matrix needs the
    square roots of the two Gamma matrices of the leads, which depend on
    the lead, the energy and the broadening only, and their eigh was a
    quarter of a didv once the lead selfenergies were cached."""
    from ..algebra import sqrtm
    if not use_lead_cache: return sqrtm(m)
    key = _digest(m)
    out = _lookup(key,"sqrtm")
    if out is not None: return out
    out = sqrtm(m)
    out.flags.writeable = False # shared between calls, so never modified
    _store(key,out,"sqrtm")
    return out


def _lookup(key,kind):
    """The array kept under key, or None"""
    (cache,unused,missed,nbytes) = _stores[kind]
    out = cache.get(key)
    if out is not None: unused.pop(key,None) # it is used now
    return out


def _store(key,gr,kind):
    """Keep gr in the cache if it fits, or in place of entries never hit
    if its key already missed once, see the comment above lead_cache_bytes"""
    (cache,unused,missed,nbytes) = _stores[kind]
    limit = _limit(kind)
    if nbytes[0] + gr.nbytes > limit:
        if key not in missed: # the first miss, only remember it
            if len(missed)<lead_missed_max: missed[key] = None
            return
        free = limit - nbytes[0]
        old = []
        for k in unused: # oldest first
            if free>=gr.nbytes: break
            old.append(k)
            free += cache[k].nbytes
        if free<gr.nbytes: return # not enough entries never hit
        for k in old:
            nbytes[0] -= cache.pop(k).nbytes
            del unused[k]
    missed.pop(key,None)
    cache[key] = gr
    unused[key] = None
    nbytes[0] += gr.nbytes





def get_selfenergy_batch(self,energies,lead=0,delta=None,pristine=False,
                         strict=True):
   """Batched version of get_selfenergy: same lead, many energies at once,
   using the numba prange-parallel Sancho-Rubio iteration
   (greentk.rg.green_renormalization_jit_batch). Does not support
   use_minimal_selfenergy, which is cheap
   already and callers needing this batching (keldyshtk/current.py) never
   set it. With strict=False an energy that the lead does not resolve
   comes back as NaN instead of raising."""
   if self.use_minimal_selfenergy:
       raise NotImplementedError("the batched selfenergy does not support the "
               "minimal selfenergy")
   if delta is None: delta = self.delta
   (intra,inter,cou,scale,deltal) = _lead_matrices(self,lead,delta,pristine)
   return np.abs(scale)**2*lead_selfenergy_batch(intra,inter,cou,energies,
                                                 delta=deltal,strict=strict)


def lead_selfenergy_batch(intra,inter,cou,energies,delta=None,strict=True):
   """lead_selfenergy at many energies, from the batched decimation. With
   strict=False an energy that the lead does not resolve comes back as NaN
   instead of raising"""
   delta = lead_delta(intra,inter,delta,default=1e-5)
   # in units of the hopping, as _solve_lead, which solves again the
   # energies next to a state of the lead
   u = _binary_unit(intra,inter)
   energies = np.asarray(energies,dtype=np.float64)
   a,b = [np.asarray(algebra.todense(m))/u for m in (intra,inter)]
   ggg,gr = green_renormalization_jit_batch(a,b,energies/u,delta=delta/u,
                                            strict=False)
   size = np.max(np.abs(gr),axis=(1,2)) # NaN if not resolved
   c = np.asarray(algebra.todense(cou)) # dense, for the batched matmul
   out = c@(gr/u)@dagger(c) # selfenergy at every energy
   for i in np.where(~(size<=extended_size))[0]:
       try: out[i] = lead_selfenergy(intra,inter,cou,energy=energies[i],
                                     delta=delta)
       except ValueError as err:
           if strict: raise err
           out[i] = np.nan
   return out


def minimal_selfenergy(self,lead=0,pristine=False):
    """The model selfenergy of a metallic lead, -i gamma on each orbital.
    With pristine=True it acts on a cell of the lead itself, as in the
    S-matrix, and with pristine=False on the central region, through the
    coupling scaled by scale_lc or scale_rc"""
    print("Using a dummy metallic selfenergy")
    if not self.use_minimal_selfenergy: # make sure this is ok
        raise ValueError("the dummy metallic selfenergy needs "
                "use_minimal_selfenergy to be set")
    gamma = self.minimal_selfenergy_gamma # get the gamma
    # the scale of the coupling to the center, as in get_selfenergy
    if lead==0: 
        scale = self.scale_lc**2
        n = self.left_inter.shape[0]
    elif lead==1: 
        scale = self.scale_rc**2
        n = self.right_inter.shape[0]
    if pristine: scale = 1.
    out = np.identity(n,dtype=np.complex128) # output matrix
    out = -scale*gamma*out*1j # multiply
    return out

