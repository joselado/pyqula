from ..greentk.selfenergy import bloch_selfenergy


def get_gf(H,energy=0.0,delta=1e-5,
           gtype="bulk",
           mode="adaptive",
           numba=None,
           **kwargs):
    """Generate the specific Green's function"""
    if H.dimensionality>0:
        gf = bloch_selfenergy(H,energy=energy,
                                         mode=mode,
                                         gtype=gtype,
                                         delta=delta,
                                         numba=numba)[0]
        return gf
    elif H.dimensionality==0: # zero dimensional
        # a sparse H gives a lazy Operator in get_gk_gen; the Green's
        # function is returned as a matrix, as in the periodic branch
        from ..topologytk.green import dense_hamiltonian
        H = dense_hamiltonian(H,"the Green's function of a 0d Hamiltonian")
        return H.get_gk_gen(delta=delta)(e=energy)
    else:
        raise NotImplementedError("this Green's function is only implemented "
                "for 0d and 1d Hamiltonians")

