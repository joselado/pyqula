# compute vacuum expectation values

import numpy as np
from .operators import Operator, vev_operator, is_hermitian

def get_dm_vev(H,A,**kwargs):
    """Compute a vacuum expectation value of two operators"""
    if H.dimensionality != 0:
        raise ValueError("the density-matrix expectation value is only "
                "implemented for 0d Hamiltonians")
    # every keyword (the temperature above all) used to be dropped here,
    # so the vev was the zero-temperature one whatever was asked for
    dm = H.get_density_matrix(**kwargs) # return the DM, as a matrix
    A = Operator(A) # convert to operator
    # on a Nambu Hamiltonian the full density matrix counts a normal
    # observable twice, so drop its hole-hole block as get_vev does
    A = vev_operator(H,A)
    # transposed for the same reason as in spectrum.ev: full_dm's
    # convention is the transpose of the usual density matrix, so
    # contracting it directly gives <A*> instead of <A>
    rho = np.transpose(dm) # the standard density matrix
    if A.matrix is None: # defined only by its action, one column at a time
        rho = np.asarray(rho)
        return np.sum([A(rho[:,j])[j] for j in range(rho.shape[0])])
    return np.trace(A@rho) # return the expectation value



def kresolved_orbital_vev(h,operator,nk=None,fermi=0.0,T=None,delta=None,
        batch_size=16):
    """Expectation value of an operator that is applied inside the sum
    over kpoints, one entry per orbital.

    spectrum.ev contracts the operator with densitymatrix.full_dm, which
    has already summed over the Brillouin zone, so an operator that acts
    with a different matrix at every kpoint -- the unfolding projector,
    for one -- cannot be used there at all, and one that is defined only
    by its action on a wavefunction has no matrix to contract in the
    first place. Here the operator is applied to each occupied eigenstate
    at the kpoint that state belongs to,

        out_a = sum_k sum_n w_nk conj(psi_nk,a) (A(k) psi_nk)_a

    with the same weights that full_dm uses, so this agrees with
    spectrum.ev whenever both can be applied: w_nk = f(e_nk)/Nk with the
    same Fermi-Dirac occupation and the same energy smearing, and the
    weights of the simplices on the mesh of a mean-field loop with
    integration="triangle" or "qtci"
    (temperaturetk.occupations.loop_simplex). Sum the result to get the
    total expectation value, or pass it through h.full2profile to resolve
    it by site. nk is the k-mesh, with the default of spectrum.ev.

    A non-Hermitian h takes the biorthogonal states, as full_dm does
    (densitymatrix.biorthogonal_dm): conj(psi_nk) is then the left
    eigenvector <L_nk|, with <L_nk|R_nk> = 1, psi_nk the right one |R_nk>,
    and the states are occupied by the real parts of their energies. It is
    not implemented for a Nambu one.

    The result is real for a Hermitian operator, whose real part of the sum
    is returned, and complex for another one (operators.vev_values). An
    operator without a matrix is applied to every orbital at one generic
    kpoint to tell which of the two it is."""
    if T is not None and delta is not None and T!=delta:
        raise TypeError("kresolved_orbital_vev got both T="+str(T)+" and "
                "delta="+str(delta)+", which are the same energy smearing "
                "under two names; pass only one")
    # no smearing given: the temperature a self-consistent h was converged
    # at, as full_dm does, else delta_dm. A fixed delta_dm here read a
    # mean-field output at another temperature than spectrum.ev, so the
    # same operator gave two numbers depending on whether it had a matrix
    from .densitymatrix import default_smearing
    smearing = T if T is not None else (delta if delta is not None
            else default_smearing(h))
    op = h.get_operator(operator) # resolve names and matrices alike
    if op is None:
        raise ValueError("kresolved_orbital_vev needs an operator; without "
                "one use the density matrix directly")
    if h.non_hermitian: states = _biorthogonal_states(h,nk,fermi,smearing)
    else:
        states = None
        if fermi==0.: # the simplex weights of the loop, if any
            from .temperaturetk.occupations import loop_simplex_states
            states = loop_simplex_states(h,T=smearing,nk=nk)
        if states is None:
            states = _mesh_states(h,nk,fermi,smearing,batch_size)
        states = ((ks,np.conjugate(vs),vs,ws) for (ks,vs,ws) in states)
    n0 = h.intra.shape[0]
    real = is_real_vev(op,n0,h.dimensionality)
    out = np.zeros(n0,dtype=np.float64 if real else np.complex128) # per orbital
    for ks,ls,vs,ws in states: # batches of kpoints
        for (k,l,v,w) in zip(ks,ls,vs,ws):
            for n in range(len(w)):
                # with the default smearing the occupation is 0 or 1 to
                # many digits, so the empty states are simply skipped
                if w[n]==0.: continue
                u = op(v[:,n],k=k) # the operator, at this kpoint
                lu = l[:,n]*u
                out += w[n]*(lu.real if real else lu)
    return out


def is_real_vev(op,n,dim):
    """Whether the expectation values of op are real: its matrix, or the one
    of its action on the n orbitals at a kpoint of no symmetry, is Hermitian.
    An operator that depends on the state or on its energy (the IPR, the Berry
    curvature) has no such matrix and gives a real quantity"""
    if op.matrix is not None: return is_hermitian(op.matrix)
    if not op.linear or op.energy_dependent: return True
    k = np.array([0.137,0.291,0.213])*(np.arange(3)<dim)
    return is_hermitian(np.array([op.m(e,k=k)
            for e in np.identity(n,dtype=np.complex128)]))


def _biorthogonal_states(h,nk,fermi,smearing):
    """Yields (ks,L,R,w) for a non-Hermitian h on the k-mesh nk (None is
    the default of spectrum.ev), as a single batch: the kpoints, the left
    eigenvectors in the place that the conjugate of the right ones has for
    a Hermitian h, the right ones, and the occupations over the number of
    kpoints, all as in densitymatrix.biorthogonal_dm"""
    if h.has_eh:
        raise NotImplementedError("the expectation value of an operator "
                "without a matrix is only implemented for a normal-state "
                "(non-Nambu) Hamiltonian when it is non-Hermitian")
    from .temperaturetk.occupations import readout_nk, vev_nk
    from .densitymatrix import biorthogonal_eigenstates, nonzero_smearing
    from scipy.special import expit
    nk = readout_nk(h,nk,vev_nk(h),charge=False)
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the mesh of the states
    es,ls,rs = biorthogonal_eigenstates(h,nk=nk)
    occ = expit(-(es.real-fermi)/nonzero_smearing(smearing))
    yield ks,ls,rs,occ/len(ks)


def _mesh_states(h,nk,fermi,smearing,batch_size):
    """Yields (ks,U,w) per batch of the k-mesh nk (None is the default of
    spectrum.ev): the kpoints, the eigenvectors U[k,:,n] and the
    Fermi-Dirac occupations below fermi over the number of kpoints. A level
    that the mean-field loop of h filled in part keeps its fraction, as in
    full_dm (temperaturetk.occupations.loop_occupations). In a Nambu h
    without pairing it has it on the electrons, and one minus it on the
    holes, whose states are then diagonalized apart"""
    from .temperaturetk.occupations import (readout_nk, loop_occupations,
            partly_filled_normal_state, vev_nk)
    from .htk.eigenvectors import peigh_bloch
    ref = loop_occupations(h,smearing) if fermi==0. else None
    electrons = partly_filled_normal_state(h,smearing)[1] if fermi==0. else None
    nk = readout_nk(h,nk,vev_nk(h),charge=False)
    if smearing==0.: smearing = 1e-15 # just very small, as full_dm does
    hk = h.get_hk_gen() # Bloch Hamiltonian generator
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the same mesh full_dm uses
    for i0 in range(0,len(ks),batch_size):
        kbatch = ks[i0:i0+batch_size]
        # diagonalize the batch in parallel across numba threads, as
        # densitymatrix.full_dm_accumulate does
        if electrons is None: es,vs = peigh_bloch(hk,kbatch)
        else: es,vs,holes = _electrons_and_holes(hk,kbatch)
        # the Fermi function, written so that neither tail overflows:
        # 1/(1+exp(x)) is 0.5*(1-tanh(x/2)), and with the default
        # smearing of 1e-6 the exponent reaches several hundred
        if ref is not None: occ = ref.occupations(es)
        elif electrons is not None:
            occ = np.where(holes,1.-electrons.occupations(-es),
                    electrons.occupations(es))
        else: occ = 0.5*(1.0-np.tanh(0.5*(np.array(es)-fermi)/smearing))
        occ[occ<1e-12] = 0. # empty
        yield kbatch,vs,occ/len(ks)


def _electrons_and_holes(hk,ks):
    """The energies es[k,n] and the eigenvectors vs[k,:,n] at the k-points
    ks of a Nambu Hamiltonian without pairing, with every state on the
    electrons or on the holes alone, and whether the state n is a hole"""
    from .htk.eigenvectors import peigh,hk_matrix_batch
    ms = hk_matrix_batch(hk,ks)
    n = ms.shape[1]
    holes = np.arange(n)%4>1 # two electrons and two holes per site
    es,vs = np.zeros((len(ms),n)),np.zeros(ms.shape,dtype=np.complex128)
    for block in (np.where(~holes)[0],np.where(holes)[0]):
        e,v = peigh(ms[np.ix_(range(len(ms)),block,block)])
        es[:,block] = e
        vs[np.ix_(range(len(ms)),block,block)] = v
    return es,vs,holes
