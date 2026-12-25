from ..operators import Operator

def get_angular_momenta(H,**kwargs):
    """Return the orbital magnetic moment -dH/dB, with B the out-of-plane
    field of h.add_peierls(), in flux quanta per unit area. The minus sign
    makes its value on a state the slope -dE/dB of its energy"""
    op1 = H.copy()
    op2 = H.copy()
    dB = 1e-4 # infinitesimal
    try:
        op1.add_peierls(dB)
        op2.add_peierls(-dB)
    except ValueError as e: # the gauge of add_peierls is not periodic here
        raise ValueError("the angular momentum operator is the derivative "
          "of H in an out-of-plane orbital field, in the Landau gauge of "
          "h.add_peierls(), which is not periodic on the lattice of this "
          "Hamiltonian; it is defined on a finite system and on a ribbon "
          "along x") from e
    op = (op2-op1)*(1./(2.*dB)) # H(-dB)-H(dB) is a step of 2 dB
    op = Operator(op)
    return op # return operator

