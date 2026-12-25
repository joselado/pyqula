from ..greentk.selfenergy import bloch_selfenergy


def get_gf(H,energy=0.0,delta=1e-5,
           gtype="bulk",
           mode="adaptive",
           numba=None,nk=None,chain_error=None):
    """The Green's function of the infinite system at one energy, a matrix
    in the basis of the unit cell. nk is the k-mesh, one number or one per
    direction, of the modes that sum over a mesh, "full", "renormalization"
    in 2d and "triangle" in 3d, and 100 by default. chain_error is the
    threshold of the decimations, see bloch_selfenergy"""
    if H.dimensionality>0:
        gf = bloch_selfenergy(H,energy=energy,
                                         mode=mode,
                                         gtype=gtype,
                                         delta=delta,
                                         numba=numba,
                                         chain_error=chain_error,
                                         nk=100 if nk is None else nk)[0]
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

