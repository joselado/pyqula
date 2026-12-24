# library to compute the LDOS


def get_ldos(self,mode="diagonalization",**kwargs):
    """LDOS of a non-Hermitian Hamiltonian, from its right eigenvectors, so
    its sum over the sites is h.get_dos() and not -Im Tr G/pi, which weights
    each state with its left eigenvector too. eigmode is the part of the
    eigenvalue compared with the energy e, by default "real" for a real e and
    "complex" for a complex one (see ldostk.ldoswaves.ldos_waves)"""
    # only the ED mode is implemented
    from ..ldos import get_ldos_general
    if mode !="diagonalization": # others should be implemented
        # this used to print and then forward the unsupported mode anyway,
        # so the caller got the diagonalization answer labelled as
        # something else
        raise NotImplementedError("the non-Hermitian LDOS is only "
                "implemented for mode='diagonalization', got mode='"
                +str(mode)+"'")
    return get_ldos_general(self,mode=mode,
            non_hermitian=True,**kwargs)



