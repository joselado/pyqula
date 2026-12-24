# compute vacuum expectation values

import numpy as np
from .operators import Operator, vev_operator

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

        out_a = (1/Nk) sum_k sum_n f(e_nk) conj(psi_nk,a) (A(k) psi_nk)_a

    with the same Fermi-Dirac occupation, the same energy smearing and
    the same normalization that full_dm uses, so this agrees with
    spectrum.ev whenever both can be applied. Sum the result to get the
    total expectation value, or pass it through h.full2profile to resolve
    it by site. nk is the k-mesh, with the default of spectrum.ev. The sum
    is always over the points, so after a loop with simplex weights nk is
    at least 30 (temperaturetk.occupations.readout_nk)."""
    from .temperaturetk.occupations import readout_nk
    nk = readout_nk(h,nk,30,charge=False)
    from .densitymatrix import default_smearing
    from .htk.eigenvectors import peigh_bloch
    if T is not None and delta is not None and T!=delta:
        raise TypeError("kresolved_orbital_vev got both T="+str(T)+" and "
                "delta="+str(delta)+", which are the same energy smearing "
                "under two names; pass only one")
    # no smearing given: the temperature a self-consistent h was converged
    # at, as full_dm does, else delta_dm. A fixed delta_dm here read a
    # mean-field output at another temperature than spectrum.ev, so the
    # same operator gave two numbers depending on whether it had a matrix
    smearing = T if T is not None else (delta if delta is not None
            else default_smearing(h))
    if smearing==0.: smearing = 1e-15 # just very small, as full_dm does
    op = h.get_operator(operator) # resolve names and matrices alike
    if op is None:
        raise ValueError("kresolved_orbital_vev needs an operator; without "
                "one use the density matrix directly")
    hk = h.get_hk_gen() # Bloch Hamiltonian generator
    ks = np.array(h.geometry.get_kmesh(nk=nk)) # the same mesh full_dm uses
    out = np.zeros(h.intra.shape[0]) # one entry per orbital
    for i0 in range(0,len(ks),batch_size): # batches of kpoints
        kbatch = ks[i0:i0+batch_size]
        # diagonalize the batch in parallel across numba threads, as
        # densitymatrix.full_dm_accumulate does
        es_batch,vs_batch = peigh_bloch(hk,kbatch)
        for ik in range(len(kbatch)):
            x = (es_batch[ik]-fermi)/smearing
            # the Fermi function, written so that neither tail overflows:
            # 1/(1+exp(x)) is 0.5*(1-tanh(x/2)), and with the default
            # smearing of 1e-6 the exponent reaches several hundred
            occ = 0.5*(1.0-np.tanh(0.5*x)) # Fermi-Dirac occupation
            ws = vs_batch[ik] # columns are eigenvectors
            for n in range(len(occ)):
                # with the default smearing the occupation is 0 or 1 to
                # many digits, so the empty states are simply skipped
                if occ[n]<1e-12: continue
                w = ws[:,n] # this eigenstate
                u = op.m(w,k=kbatch[ik]) # the operator, at this kpoint
                out += occ[n]*(np.conjugate(w)*u).real
    return out/len(ks) # normalize by the number of kpoints
