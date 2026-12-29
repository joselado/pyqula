# What a mean-field loop stored in a Hamiltonian (its interaction, its
# temperature and its record), through the sums and the products by a number.
#
# A combination is a list of terms (w,s), the weight w of the LoopState s.
import numpy as np
from copy import deepcopy
from ..algebra import isnumber
from ..multihopping import MultiHopping


# what a mean-field loop writes in its Hamiltonian, None without a loop; the
# names of one entry mean something only together
_interaction = ("V","Vchannels")
_loop_record = [("filling","filling_nk"),("nk",),("holds_filling",),
                ("integration","simplex_filling"),("condensate",),("energy_cut",)]
_entries = [_interaction] + _loop_record


class LoopState():
    """What one Hamiltonian h carries: its matrices with their error, its
    temperature, and the interaction and the record of its mean-field loop.
    It is never changed, so the copies of a Hamiltonian share it. unknown are
    the entries that h lost, see get_terms"""
    def __init__(self,h,unknown=()):
        self.unknown = set(unknown)
        self.space = (h.has_spin,h.has_eh,h.dimensionality,h.intra.shape)
        self.hoppings = h.get_multihopping().copy()
        self.T = h.temperature or 0.
        self.entries = {names:_stored(h,names) for names in _entries}
        if self.entries[_interaction][0] is not None: # of a Nambu loop too
            from ..bsetk.interaction import laboratory_interaction
            self.entries[_interaction][0] = deepcopy(laboratory_interaction(h))
        self.matrix_error = getattr(h,"matrix_error",None)
        self.loop_matrices = getattr(h,"loop_matrices",None)
    def __deepcopy__(self,memo): return self
    def has(self,names):
        """Whether h has the entry names, or had it"""
        return names in self.unknown or _any(self.entries[names])
    def ratio(self,other,tol=1e-10):
        """The number r>=0 for which this state is r times other, the same
        state in another unit of energy, or None if there is none"""
        same = (self.unknown==other.unknown and self.space==other.space
                and all(_equal(self.entries[names],other.entries[names])
                        for names in _loop_record))
        a,b = self._energies(),other._energies()
        if not same or a.keys()!=b.keys(): return None
        norm = lambda x: np.sqrt(sum(m.norm()**2 for m in x.values()))
        r = norm(a)/norm(b) if norm(b)>0. else 1.
        same = (norm({key:a[key]-r*b[key] for key in a})<=tol*norm(a)
                and np.isclose(self.T,r*other.T,rtol=tol,atol=0.))
        return r if same else None
    def _energies(self):
        """The matrices of h, all in units of energy"""
        V,channels = self.entries[_interaction]
        ms = {"V":V,**(channels or {})}
        return {"hoppings":self.hoppings,
                **{a:MultiHopping(m) for (a,m) in ms.items() if m is not None}}


def _stored(h,names): # an older pickle does not have all of the attributes
    return [deepcopy(getattr(h,name,None)) for name in names]


def _any(values): return any(v is not None for v in values)


def _equal(v1,v2): return all(np.array_equal(a,b) for (a,b) in zip(v1,v2))


def get_terms(h):
    """The terms of h: the ones of the sum or the product that made it, or h
    itself. An h that was changed after its sum is a state of its own, and
    what the sum had hidden is then unknown, since h can still hold a part
    of a subtracted interaction. An h without a temperature and without
    anything of a loop has no terms"""
    terms,made = getattr(h,"loop_terms",None) or ([],None)
    if made is None and not h.temperature and not _any(
            _stored(h,sum(_entries,()) + ("matrix_error",))): return []
    state = LoopState(h)
    r = None if made is None else state.ratio(made)
    if r is not None and abs(r-1.)<1e-10: return terms
    state.unknown = {names for names in _entries if _hidden(terms,names)}
    return [(1.,state)]


def _hidden(terms,names):
    """Whether the entry names of the terms is the one of no state: a loop
    that has it is subtracted, or lost it"""
    return any(s.has(names) and (w<0. or names in s.unknown) for (w,s) in terms)


def add_terms(terms1,terms2):
    """The terms of a sum, with the ones of the same state in one, and
    without the ones that cancel"""
    out = list(terms1)
    for (w2,s2) in terms2:
        for (i,(w1,s1)) in enumerate(out):
            r = s2.ratio(s1)
            if r is None: continue
            w = w1 + r*w2
            if abs(w)<1e-10*(abs(w1)+abs(r*w2)): out.pop(i)
            else: out[i] = (w,s1)
            break
        else: out.append((w2,s2))
    return out


def get_temperature(terms):
    """The temperature of a combination. A state at the temperature T, in
    another unit of energy w, is at abs(w)*T. The average of loops at one T,
    with weights that sum to one, is at that T, and any other combination of
    them is W times an average, with W the sum of the weights, so it is at
    abs(W)*T. A term without an interaction, as a Zeeman field, is an energy
    added to these loops and not one more state, so it does not count beside
    them. Loops at different T, and terms without any loop, give the abs(w)*T
    that they share, or zero. A term without a temperature does not count"""
    ts = [(w,s.T,s.has(_interaction)) for (w,s) in terms if s.T!=0.]
    loops = [(w,T) for (w,T,loop) in ts if loop]
    ws,Ts = np.array(loops or [(w,T) for (w,T,loop) in ts] or [(0.,0.)]).T
    one = lambda x: np.allclose(x,x[0],rtol=1e-10,atol=0.)
    if loops and one(Ts):
        W = abs(np.sum(ws))
        return float(W*Ts[0]) if W>1e-10*np.sum(np.abs(ws)) else 0.
    Ts = np.abs(ws)*Ts
    return float(Ts[0]) if one(Ts) else 0.


def set_terms(h,terms):
    """Write in h, whose matrices are set, what its terms give: the sum of
    the interactions, the record that all of the loops share, the
    temperature and the error of the matrices. An entry that a subtracted
    loop has is not the one of any state, so it is None"""
    for names in _entries:
        ts = [(w,s.entries[names]) for (w,s) in terms if s.has(names)]
        out = [None for name in names]
        if len(ts)>0 and not _hidden(terms,names):
            if names==_interaction: out = _sum_interactions(ts)
            elif all(_equal(v,ts[0][1]) for (w,v) in ts): out = deepcopy(ts[0][1])
        for (name,v) in zip(names,out): setattr(h,name,v)
    errors = [abs(w)*s.matrix_error for (w,s) in terms
              if s.matrix_error is not None]
    h.matrix_error = sum(errors) if len(errors)>0 else None
    h.loop_matrices = _loop_matrices(terms)
    h.temperature = get_temperature(terms)
    h.loop_terms = (terms,LoopState(h)) if len(terms)>0 else None


def _loop_matrices(terms):
    """The matrices of the loop of a combination, in its unit of energy, for
    scftk.loopmatrices.require_loop_state. With several loops they are the
    ones of the first in the unit of the sum, which the sum does not have,
    since an average of two states is the state of no loop"""
    ts = [(w,s.loop_matrices) for (w,s) in terms if s.loop_matrices is not None]
    W = sum(w for (w,m) in ts)
    return ts[0][1].scaled(W) if len(ts)>0 and W>0. else None


def _sum_interactions(ts):
    """The sum of w times (h.V,h.Vchannels), for the pairs ts of w and
    those. Without h.Vchannels all of h.V is the density-density one"""
    V = add_interactions([(w,V) for (w,(V,channels)) in ts])
    if not _any(channels for (w,(V,channels)) in ts): return V,None
    cs = [(w,{"d":V} if ch is None else ch) for (w,(V,ch)) in ts]
    names = sorted(set().union(*[c for (w,c) in cs]))
    return V,{a:add_interactions([(w,c.get(a)) for (w,c) in cs]) for a in names}


def add_interactions(ts):
    """The sum of w times v, for v as h.V, None when there is none"""
    ts = [(w,v) for (w,v) in ts if v is not None]
    if len(ts)==0: return None
    if len(ts)==1 and ts[0][0]==1.: return deepcopy(ts[0][1])
    out = MultiHopping(dict())
    for (w,v) in ts: out = out + w*MultiHopping(v)
    return out.get_dict()


def forget_terms(h,h0,a):
    """Drop from h, whose matrices and temperature are set, what the loops
    of h0 stored, for a product h of h0 with a complex number or a matrix a,
    or with another Hamiltonian. A later sum with h does not know what is
    left of these loops, so it shows nothing of them either"""
    lost = get_terms(h0) + (get_terms(a) if hasattr(a,"non_hermitian") else [])
    for name in sum(_entries,()): setattr(h,name,None)
    h.loop_matrices = None
    error = getattr(h0,"matrix_error",None)
    if error is not None: h.matrix_error = error*(abs(a) if isnumber(a) else 1.)
    state = LoopState(h,unknown=[names for names in _entries
                                 if any(s.has(names) for (w,s) in lost)])
    h.loop_terms = ([(1.,state)],state)
