import numpy as np
from ..algebra import isnumber
from ..multicell import set_multihopping
from ..peierls import phases_of_a_sum
from .loopterms import get_terms,add_terms,set_terms,forget_terms


def add(h1,h2):
    """The sum of two Hamiltonians. The matrices and the interactions a
    mean field stored in them add, so that h+h has those of 2*h, and the
    order of the terms does not matter. The combinations that give back h,
    as 2*h-h and h1-h2+h2, give back its interaction and its record
    (loopterms.get_terms). The difference h1-h2 of two loops is the state of
    no loop, so it shows none. The temperature is a condition of the state
    and not a term: the average of two loops at one T, as (h1+h2)/2 or
    h1+x*(h2-h1), is at that T, and h+h is at 2*T as 2*h, which is h in
    another unit of energy. A term without a temperature, or at the same one,
    does not change it, and a sum of loops at different T is at zero
    temperature (loopterms.get_temperature). What a mean-field loop recorded
    (its filling, its mesh) is kept when only one term has it, or when all
    have the same, and it is dropped otherwise. The sum with a non-Hermitian term is
    non-Hermitian, unless the anti-Hermitian parts of the terms cancel, as
    in h1*h2 + h2*h1"""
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
    set_multihopping(h3,(h1.get_multihopping()+h2.get_multihopping()).copy())
    if h1.non_hermitian or h2.non_hermitian:
        # what is left of the anti-Hermitian parts of the two terms, so a
        # small loss is not lost in a large Hamiltonian
        size = max(_antihermitian(h.get_multihopping()) for h in (h1,h2))
        h3.non_hermitian = _non_hermitian(h3.get_multihopping(),size,(h1,h2))
    h3.has_orbital_field = h1.has_orbital_field or h2.has_orbital_field
    h3.orbital_phases = phases_of_a_sum(h1,h2)
    # a term of the matrices, so it adds with them
    h3.loop_shift = _loop_shift(h1) + _loop_shift(h2)
    set_terms(h3,add_terms(get_terms(h1),get_terms(h2))) # the loops of the sum
    return h3


def _loop_shift(h):
    """h.loop_shift, which an older pickle does not have"""
    return getattr(h,"loop_shift",0.)


def _scale_state(h,h0,a):
    """Write in h, the product of h0 and a, what else h0 carries in units of
    energy, the interaction a mean field stored in it and the temperature, as
    its matrices are scaled. The temperature takes abs(a), so -h is at the
    temperature of h. Only a positive a is a change of the unit of energy:
    with another one the state of the loop is not the state of the new
    Hamiltonian, so it shows no interaction and no record of the loop. After
    a real one h.loop_terms remembers them, so that -h+2*h is h"""
    number = isnumber(a)
    # the shift of the loops scales with the matrices, and the product with a
    # matrix or a complex number has none
    real = number and np.imag(a)==0.
    h.loop_shift = np.real(a)*_loop_shift(h0) if real else 0.
    a1 = float(np.real(a)) if real else 0.
    if real: set_terms(h,[(a1*w,s) for (w,s) in get_terms(h0) if a1!=0.])
    else:
        if number: h.temperature = abs(a)*(h0.temperature or 0.)
        forget_terms(h,h0,a)


def _antihermitian(mh):
    """Norm of the anti-Hermitian part of a set of hoppings, times two"""
    return (mh - mh.get_dagger()).norm()


def _non_hermitian(mh,size,terms):
    """The flag of a combination of the Hamiltonians terms, with the
    hoppings mh. It is non-Hermitian when its matrices are not Hermitian,
    above the rounding of size, or when one of the terms has Hermitian
    matrices and the flag, which was then asked for with
    non_hermitian=True"""
    if _antihermitian(mh)>1e-8*size: return True
    for h in terms:
        if not h.non_hermitian: continue
        m = h.get_multihopping()
        if _antihermitian(m)<=1e-8*m.norm(): return True
    return False


def _product(h,a,mh):
    """h times a, with the hoppings mh of the product. a is a number, a set
    of hoppings or another Hamiltonian"""
    h1 = h.copy() # copy
    set_multihopping(h1,mh)
    terms = [h] + ([a] if hasattr(a,"non_hermitian") else [])
    if h.non_hermitian or not isnumber(a) or np.imag(a)!=0.:
        mh = h1.get_multihopping()
        h1.non_hermitian = _non_hermitian(mh,mh.norm(),terms)
    _scale_state(h1,h,a)
    return h1


def rmul(h,a): return _product(h,a,a*h.get_multihopping())


def mul(h,a): return _product(h,a,h.get_multihopping()*a)
