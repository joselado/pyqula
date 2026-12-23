import numpy as np
from ..algebra import isnumber
from ..multihopping import MultiHopping


def add(h1,h2):
    """The sum of two Hamiltonians. The matrices and the interactions a
    mean field stored in them add, so that h+h has those of 2*h, and the
    order of the terms does not matter. The temperature is a condition of
    the state and not a term, so it does not add: two terms at the same T
    give a sum at T, and h+h is at half the temperature of 2*h, which is h
    in another unit of energy. The temperature and what a mean-field loop
    recorded (its filling, its mesh) are kept when only one term has them,
    or when both have the same. Otherwise they are dropped, and the sum is
    at zero temperature"""
    # the two Hamiltonians must act on the same Hilbert space: numpy
    # broadcasts the 1x1 cell of a spinless chain into every entry of a
    # spinful matrix, the spin-flip ones included, with no error
    same = (h1.has_spin==h2.has_spin and h1.has_eh==h2.has_eh
            and h1.dimensionality==h2.dimensionality
            and h1.intra.shape==h2.intra.shape)
    if not same:
        raise ValueError("the sum of two Hamiltonians needs the same Hilbert "
                "space and dimensionality, got has_spin=%r and %r, has_eh=%r "
                "and %r, dimensionality=%r and %r, matrices of shape %r and "
                "%r"%(h1.has_spin,h2.has_spin,h1.has_eh,h2.has_eh,
                    h1.dimensionality,h2.dimensionality,h1.intra.shape,
                    h2.intra.shape))
    h3 = h1.copy()
    h3.set_multihopping((h1.get_multihopping()+h2.get_multihopping()).copy())
    h3.V = _add_interactions(h1.V,h2.V)
    c1,c2 = _channels(h1),_channels(h2)
    if h1.Vchannels is None and h2.Vchannels is None: h3.Vchannels = None
    else: h3.Vchannels = {a:_add_interactions(c1.get(a),c2.get(a))
                          for a in sorted(set(c1)|set(c2))}
    t1,t2 = h1.temperature or 0.,h2.temperature or 0.
    if t1==0. or t2==0.: h3.temperature = t1 + t2 # the one there is
    else: h3.temperature = t1 if np.isclose(t1,t2,rtol=1e-10,atol=0.) else 0.
    e1,e2 = _matrix_error(h1),_matrix_error(h2)
    if e1 is not None or e2 is not None:
        h3.matrix_error = (e1 or 0.) + (e2 or 0.)
    for names in _loop_record: # what the two loops recorded
        v1 = [getattr(h1,name,None) for name in names]
        v2 = [getattr(h2,name,None) for name in names]
        if all(v is None for v in v2): out = v1
        elif all(v is None for v in v1): out = v2
        elif all(np.array_equal(a,b) for (a,b) in zip(v1,v2)): out = v1
        else: out = [None for name in names] # two different loops
        for (name,v) in zip(names,out): setattr(h3,name,v)
    return h3


# what a mean-field loop writes in its Hamiltonian, None without a loop; the
# names of one entry mean something only together
_loop_record = [("filling","filling_nk"),("nk",),("holds_filling",),
                ("integration",),("condensate",),("energy_cut",)]


def _matrix_error(h):
    """h.matrix_error, which an older pickle does not have"""
    return getattr(h,"matrix_error",None)


def _add_interactions(v1,v2):
    """The sum of two interactions as h.V and the entries of h.Vchannels
    keep them, None when there is none"""
    if v1 is None or v2 is None: # nothing to add, a copy of the other one
        from copy import deepcopy
        return deepcopy(v2 if v1 is None else v1)
    return (MultiHopping(v1)+MultiHopping(v2)).get_dict()


def _channels(h):
    """The interaction of h by channels. Without h.Vchannels all of h.V is
    the density-density one"""
    if h.Vchannels is None: return {"d":h.V}
    return h.Vchannels


def _scale_state(h,a):
    """Scale by a, in place, what else h carries in units of energy, the
    interaction a mean field stored in it and the temperature, as its
    matrices are scaled. The temperature takes abs(a), so -h is at the
    temperature of h. Only a positive a is a change of the unit of energy:
    with another one the state of the loop is not the state of the new
    Hamiltonian, so the interaction and the record of the loop are
    dropped"""
    from ..htk.supercell import map_interaction,drop_interaction
    if isnumber(a):
        h.temperature = abs(a)*(h.temperature or 0.)
        error = _matrix_error(h)
        if error is not None: h.matrix_error = abs(a)*error
    if isnumber(a) and np.imag(a)==0. and np.real(a)>0.:
        a = np.real(a)
        map_interaction(h,lambda v: {d:a*m for (d,m) in v.items()})
    else:
        drop_interaction(h)
        for names in _loop_record:
            for name in names: setattr(h,name,None)


def rmul(h,a):
    mo = h.get_multihopping()
    h1 = h.copy() # copy
    h1.set_multihopping(a*mo)
    _scale_state(h1,a)
    return h1


def mul(h,a):
    mo = h.get_multihopping()
    h1 = h.copy() # copy
    h1.set_multihopping(mo*a)
    _scale_state(h1,a)
    return h1
