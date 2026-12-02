import numpy as np
from ..green import green_renormalization
from ..greentk.rg import green_renormalization_jit_batch
from ..algebra import dagger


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
# functions of a lead cell of dimension 64, 80 of dimension 384. Past the
# limit the first entries stay, so a sweep where every energy is new (each
# flux of a field sweep changes the leads) fills it once and gains nothing.
lead_cache_bytes = 2e8
_lead_cache = {}
_lead_cache_nbytes = [0]


def set_lead_cache(enabled=True,max_bytes=None):
    """Turn the cache of the lead surface Green's functions on or off, and
    set the bytes it may keep. Turning it off also empties it."""
    global use_lead_cache,lead_cache_bytes
    use_lead_cache = bool(enabled)
    if max_bytes is not None: lead_cache_bytes = float(max_bytes)
    if not use_lead_cache: clear_lead_cache()


def clear_lead_cache():
    """Empty the cache of the lead surface Green's functions"""
    _lead_cache.clear()
    _lead_cache_nbytes[0] = 0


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
    greentk.rg, through the cache of the lead Green's functions. Past
    lead_cache_bytes nothing new is kept and nothing is dropped: a loop
    over realizations visits the same energies each time, and an eviction
    would drop each entry just before it is asked for again."""
    if not use_lead_cache:
        return green_renormalization(intra,inter,energy=energy,delta=delta,
                                     numba=numba)[1]
    key = (_digest(intra),_digest(inter),complex(energy),complex(delta),
           numba)
    gr = _lead_cache.get(key)
    if gr is not None: return gr
    gr = green_renormalization(intra,inter,energy=energy,delta=delta,
                               numba=numba)[1]
    gr.flags.writeable = False # shared between calls, so never modified
    if _lead_cache_nbytes[0] + gr.nbytes <= lead_cache_bytes:
        _lead_cache[key] = gr
        _lead_cache_nbytes[0] += gr.nbytes
    return gr





def get_selfenergy_batch(self,energies,lead=0,delta=None,pristine=False):
   """Batched version of get_selfenergy: same lead, many energies at once,
   using the numba prange-parallel Sancho-Rubio iteration
   (greentk.rg.green_renormalization_jit_batch). Does not support
   use_minimal_selfenergy/interpolated_selfenergy -- those are cheap
   already and callers needing this batching (keldyshtk/current.py) never
   set them."""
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
   ggg,gr = green_renormalization_jit_batch(intra,inter,energies,delta=deltal)
   cou = np.array(cou) # dense, for the batched matmul below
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

