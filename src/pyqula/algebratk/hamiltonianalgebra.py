

def add(h1,h2):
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
    mo1 = h1.get_multihopping()
    mo2 = h2.get_multihopping()
    h3 = h1.copy()*0. # copy
    h3.set_multihopping((mo1+mo2).copy())
    return h3

def rmul(h,a):
    mo = h.get_multihopping()
    h1 = h.copy() # copy
    h1.set_multihopping(a*mo)
    return h1

def mul(h,a):
    mo = h.get_multihopping()
    h1 = h.copy() # copy
    h1.set_multihopping(mo*a)
    return h1

