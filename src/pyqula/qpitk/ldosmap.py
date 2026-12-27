import numpy as np
from .. import klist
from ..htk.eigenvectors import peigh_bloch
from ..htk.matrixcomponent import full2profile
from ..check import require_hermitian


def real_space_ldos(h,energies,delta=None,nk=2):
    """Real-space LDOS map of h at each energy in energies, averaged over
    an nk k-mesh: the sum over every eigenstate of H(k) of
    |psi(r)|^2 delta/((e-E)^2+delta^2)/pi. All the energies come from one
    dense diagonalization per k-point. delta is 0.05 times the largest
    hopping by default.

    Every state is kept, since the tail of a Lorentzian falls only as the
    inverse square of the distance: with a flat density of states, the
    states farther than x*delta from the energy give a fraction 2/(pi x)
    of the LDOS, 13% at x=5.

    The LDOS of a Nambu Hamiltonian is its electron part, which is what
    STM measures and what the T-matrix QPI takes (tmatrix.electron_weights),
    so both QPI routes give the same map; with zero pairing it is the LDOS
    of the normal state.

    Returns (r,ldos_r): r is the (nsites,3) array of real-space
    positions, ldos_r is (len(energies),nsites)."""
    require_hermitian(h,"the map of the LDOS around impurities")
    from .tmatrix import electron_weights
    if delta is None:
        from ..topologytk.green import scaled_energy
        delta = scaled_energy(h,0.05)
    w = electron_weights(h) # one per component, 0 on the holes
    hkgen = h.get_hk_gen()
    ks = klist.kmesh(h.dimensionality,nk=nk)
    energies = np.array(energies,dtype=np.float64)
    n = h.intra.shape[0]
    d = np.zeros((len(energies),n))
    # the eigenvectors of one batch are at most about 1e7 complex numbers
    batch_size = max(1,min(64,int(1e7)//(n*n)))
    for i0 in range(0,len(ks),batch_size): # loop over batches of kpoints
        es,vs = peigh_bloch(hkgen,ks[i0:i0+batch_size])
        for (ek,vk) in zip(es,vs): # the states of a kpoint are columns
            lor = delta/((energies[:,None]-ek[None,:])**2+delta**2)
            d += lor@(vk.real**2+vk.imag**2).T
    d = d*w[None,:]/(np.pi*len(ks)) # electron part, average over k
    d = np.array([full2profile(h,di) for di in d]) # resum the site
    return h.geometry.r,d
