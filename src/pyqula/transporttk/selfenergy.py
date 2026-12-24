import numpy as np
from ..green import green_renormalization
from ..greentk.rg import green_renormalization_jit_batch
from ..algebra import dagger
from .. import algebra


def get_selfenergy(self,energy,lead=0,delta=None,pristine=False,numba=None):
   """Return self energy of iesim lead"""
   # in case you use a dummy selfenergy
   if self.use_minimal_selfenergy:
       return minimal_selfenergy(self,lead=lead)
   if delta is None:  delta = self.delta
# if the interpolation function has been created
   if self.interpolated_selfenergy:
       raise NotImplementedError("the interpolated selfenergy is not "
               "maintained anymore")
       if lead==0: return np.array(self.selfgen[0](energy)) # return selfenergy
       if lead==1: return np.array(self.selfgen[1](energy)) # return selfenergy
# run the calculation
   else:
       if lead==0:
           intra = self.left_intra
           inter = self.left_inter
           if pristine: cou = self.left_inter
           else: cou = self.left_coupling*self.scale_lc
           deltal = delta + self.extra_delta_left # new delta left
       elif lead==1:
           intra = self.right_intra
           inter = self.right_inter
           if pristine: cou = self.right_inter
           else: cou = self.right_coupling*self.scale_rc
           deltal = delta + self.extra_delta_right # new delta right
       else:
           raise ValueError("a junction has two leads, so lead must be 0 or 1")
       gr = surface_green(intra,inter,energy=energy,delta=deltal,numba=numba)
       selfr = cou@gr@dagger(cou) # selfenergy
       return selfr # return selfenergy


# The surface Green's functions of the leads are kept between calls, keyed
# on the content of the lead matrices, the energy, the broadening and the
# backend. A loop that changes only the central region (disorder
# realizations, magnetic configurations) builds a new junction each time,
# with the same leads, and then reuses their Green's functions. The key is
# the content and not the object, so a lead modified in place, or a new
# junction with equal leads, is handled right, and the result is the same
# array the decimation gave.
use_lead_cache = True # master switch, see set_lead_cache
# At most this many bytes of arrays are kept: about 3000 surface Green's
# functions of a lead cell of dimension 64, 80 of dimension 384.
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
# a budget of their own, so that they never take the place of a surface
# Green's function, which costs a decimation where they cost one eigh.
sqrtm_cache_bytes = 1e8
_sqrt_cache,_sqrt_unused,_sqrt_missed,_sqrt_cache_nbytes = {},{},{},[0]
_stores = {"green": (_lead_cache,_lead_unused,_lead_missed,_lead_cache_nbytes),
           "sqrtm": (_sqrt_cache,_sqrt_unused,_sqrt_missed,_sqrt_cache_nbytes)}


def _limit(kind):
    return lead_cache_bytes if kind=="green" else sqrtm_cache_bytes


def set_lead_cache(enabled=True,max_bytes=None,sqrtm_bytes=None):
    """Turn the cache of the lead surface Green's functions on or off, and
    set the bytes it may keep, max_bytes for the Green's functions and
    sqrtm_bytes for the square roots of the Gamma matrices. Turning it off
    also empties it."""
    global use_lead_cache,lead_cache_bytes,sqrtm_cache_bytes
    use_lead_cache = bool(enabled)
    if max_bytes is not None: lead_cache_bytes = float(max_bytes)
    if sqrtm_bytes is not None: sqrtm_cache_bytes = float(sqrtm_bytes)
    if not use_lead_cache: clear_lead_cache()


def clear_lead_cache():
    """Empty the cache of the lead surface Green's functions"""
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


def surface_green(intra,inter,energy=0.0,delta=1e-5,numba=None):
    """The surface Green's function of a lead, from the decimation of
    greentk.rg, through the cache of the lead Green's functions. See the
    comment above lead_cache_bytes for what happens past the limit."""
    if not use_lead_cache:
        return green_renormalization(intra,inter,energy=energy,delta=delta,
                                     numba=numba)[1]
    key = (_digest(intra),_digest(inter),complex(energy),complex(delta),
           numba)
    gr = _lookup(key,"green")
    if gr is not None: return gr
    gr = green_renormalization(intra,inter,energy=energy,delta=delta,
                               numba=numba)[1]
    gr.flags.writeable = False # shared between calls, so never modified
    _store(key,gr,"green")
    return gr


def cached_sqrtm(m):
    """The square root of the Hermitian matrix m (algebra.sqrtm), through
    a cache of its own, keyed on the content of m. The S-matrix needs the
    square roots of the two Gamma matrices of the leads, which depend on
    the lead, the energy and the broadening only, and their eigh was a
    quarter of a didv once the lead Green's functions were cached."""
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
   use_minimal_selfenergy/interpolated_selfenergy -- those are cheap
   already and callers needing this batching (keldyshtk/current.py) never
   set them. With strict=False an energy that the lead does not resolve
   comes back as NaN instead of raising."""
   if self.use_minimal_selfenergy or self.interpolated_selfenergy:
       raise NotImplementedError("the batched selfenergy does not support the "
               "minimal or the interpolated selfenergy")
   if delta is None: delta = self.delta
   if lead==0:
       intra = self.left_intra
       inter = self.left_inter
       if pristine: cou = self.left_inter
       else: cou = self.left_coupling*self.scale_lc
       deltal = delta + self.extra_delta_left # new delta left
   elif lead==1:
       intra = self.right_intra
       inter = self.right_inter
       if pristine: cou = self.right_inter
       else: cou = self.right_coupling*self.scale_rc
       deltal = delta + self.extra_delta_right # new delta right
   else:
       raise ValueError("a junction has two leads, so lead must be 0 or 1")
   ggg,gr = green_renormalization_jit_batch(intra,inter,energies,delta=deltal,
                                            strict=strict)
   cou = np.asarray(algebra.todense(cou)) # dense, for the batched matmul
   return cou@gr@dagger(cou) # selfenergy at every energy, batched matmul


def minimal_selfenergy(self,lead=0,**kwargs):
    """Function returning a minimal selfenergy"""
    print("Using a dummy metallic selfenergy")
    if not self.use_minimal_selfenergy: # make sure this is ok
        raise ValueError("the dummy metallic selfenergy needs "
                "use_minimal_selfenergy to be set")
    gamma = self.minimal_selfenergy_gamma # get the gamma
    # reescale for compatibility with everything else
    if lead==0: 
        scale = self.scale_lc**2
        n = self.left_inter.shape[0]
    elif lead==1: 
        scale = self.scale_rc**2
        n = self.right_inter.shape[0]
    out = np.identity(n,dtype=np.complex128) # output matrix
    out = -scale*gamma*out*1j # multiply
    return out

