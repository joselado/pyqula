"""The harmonic route of the ultracell: an onsite potential and an exchange
field given as functions of position, kept only as their harmonics over the
cells, so that the supercell Hamiltonian is never built.

For a modulation W(R) that is onsite, a matrix on the orbitals of the cell R
that is diagonal in the sites, the ultracell matrix at k_S is

    H_{q m, q' m'} = delta_{q q'} delta_{m m'} eps_m(p_q)
                   + u_m(p_q)^dagger W_{q-q'} u_{m'}(p_{q'}),

    W_s = (1/N) sum_R exp(-2 pi i (M^-1 s).R) W(R),

the band energies of the unit cell on the diagonal and the modulation
coupling only the folded momenta that differ by one of its harmonics. This
is the matrix the projection of matrix.py gives for the same modulation
written on the supercell (decision 1 of future_development/ultra_long_range.md,
checked against it to rounding in tests/ultracell/test_ultracell_harmonics.py).
A modulation with a few harmonics gives a matrix sparse in blocks, which is
what the KPM and ARPACK routes of observables.py use.

The functions are evaluated on the positions of the supercell geometry, the
one h.get_supercell would give, so a function written for hs.add_onsite and
hs.add_exchange gives the same physics here. W_s is kept as one block per
site of the unit cell, (nsites,f,f) with f the orbitals of a site, built
from the blocks that h.add_onsite and h.add_exchange write for a unit field,
so that spin and the electron-hole degree of freedom go with each site as
there. The method is that of T. Mueller, S. Sharma, E. K. U. Gross and
J. K. Dewhurst, Phys. Rev. Lett. 125, 256402 (2020), arXiv:2008.12573.
"""

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix

from .basis import dense

# a harmonic whose largest entry is below this fraction of the largest
# entry of all of them is rounding of the FFT and is dropped, so that a
# modulation with a few harmonics gives a matrix sparse in blocks. It is
# far below any physical amplitude, so it does not change the result
harmonic_cutoff = 1e-14


def supercell_geometry(h,nsuper):
    """The geometry of h.get_supercell(nsuper), with the record of the cell
    and the unit-cell site of every site, without the Hamiltonian: nsuper
    is a number, one per direction, or an integer matrix M, as
    h.get_supercell takes it"""
    if np.ndim(nsuper)==2: # a supercell matrix, A_S = M A
        from ..htk.supercell import matrix_supercell_geometry
        return matrix_supercell_geometry(h.geometry,nsuper)
    from ..hamiltonians import normalize_nsuper
    if np.ndim(nsuper)==0: ns = [nsuper]*h.dimensionality # as get_supercell
    else: ns = list(nsuper)
    return h.geometry.get_supercell(normalize_nsuper(h,ns))


def site_values(f,r,name,ncomp=1):
    """The real values of a modulation on the positions r, (nsites,ncomp):
    f is a callable of the position, a single value, or one value per
    site, as h.add_onsite (ncomp=1) and h.add_exchange (ncomp=3) take it"""
    n = len(r)
    if callable(f): v = [f(ri) for ri in r]
    else:
        v = np.asarray(f)
        if v.size==ncomp: v = [v.ravel() for i in range(n)] # the same
        elif len(v)!=n:
            raise ValueError(name+" must be a callable of the position, a "
                    "single value or one value per site of the supercell, "
                    +str(n)+", got "+str(len(v))+" values")
    try: v = np.array(v,dtype=np.complex128).reshape(n,ncomp)
    except (TypeError,ValueError):
        raise ValueError(name+" must give "+str(ncomp)+" number(s) per "
                "site")
    if np.any(np.abs(v.imag)>0.):
        raise ValueError(name+" must be real, so that the Hamiltonian is "
                "Hermitian")
    return v.real


def site_blocks(h,full,f):
    """The diagonal blocks (nsites,f,f) of a matrix on the orbitals of the
    unit cell h, the part of each site"""
    m = dense(full)
    n = m.shape[0]//f
    return np.array([m[i*f:(i+1)*f,i*f:(i+1)*f] for i in range(n)])


class HarmonicModulation():
    """The harmonics W_s of an onsite potential and an exchange field over
    the cells of the supercell of the folded basis, as blocks per site of
    the unit cell. onsite and exchange are the inputs of hs.add_onsite and
    hs.add_exchange, evaluated on the positions of the supercell geometry
    gs; either can be None"""
    def __init__(self,h,basis,gs,onsite=None,exchange=None):
        f,nat0 = basis.f,basis.nsites
        r = np.array(gs.r)
        W = np.zeros((basis.N,nat0,f,f),dtype=np.complex128) # every s
        if onsite is not None:
            v = site_values(onsite,r,"the onsite potential")[:,0]
            # the block of a unit potential on each site, as add_onsite
            # writes it (spin, electron and hole)
            unit = site_blocks(h,h.spinless2full(csc_matrix(np.identity(
                nat0))),f)
            W += basis.site_harmonics(v)[:,:,None,None]*unit[None]
        if exchange is not None:
            from ..check import require_spin
            from ..magnetism import exchange_matrix
            require_spin(h,"an exchange field")
            m = site_values(exchange,r,"the exchange field",ncomp=3)
            mq = basis.site_harmonics(m.T) # (3,N,nsites)
            for c in range(3): # a unit field along c, as add_exchange
                e = np.zeros((nat0,3)) ; e[:,c] = 1.
                unit = site_blocks(h,h.spinful2full(exchange_matrix(e)),f)
                W += mq[c][:,:,None,None]*unit[None]
        amp = np.max(np.abs(W.reshape(basis.N,-1)),axis=1) # per harmonic
        keep = amp>harmonic_cutoff*np.max(amp) if np.max(amp)>0. else amp>0.
        self.index = np.nonzero(keep)[0] # in the order of basis.q
        self.W = W[keep] # (nharmonics,nsites,f,f)
        self.W0 = W[0] # the lattice-periodic part, s=0
        self.f = f
    @property
    def nharmonics(self):
        """The number of harmonics kept"""
        return len(self.index)
    def periodic_hoppings(self,h):
        """The hoppings of the unit cell h with the lattice-periodic part
        W_0 of the modulation added to its onsite matrix, {d: (norb,norb)},
        for the rebuilt basis (basis.FoldedBasis.rebuilt_from_hoppings)"""
        from scipy.linalg import block_diag
        hop = {tuple(d): dense(m).copy() for d,m in
                h.get_multihopping().get_dict().items()}
        w0 = block_diag(*self.W0)
        hop[(0,0,0)] = hop.get((0,0,0),0.) + w0
        return hop


def harmonic_matrix(basis,mod,E,U,valid,sparse=False):
    """The ultracell matrix of the modulation mod (HarmonicModulation) on
    the kept states E,U,valid of basis.states(kS), in the order of
    valid.ravel() as matrix.ultracell_matrix. Each harmonic s gives the
    blocks u_q^dagger W_s u_{q-s} at every q at once. Returns a csc matrix
    with sparse=True, else a dense array. The states of a rebuilt basis are
    those of h plus W_0, so their energies E hold the harmonic s=0 already,
    and it is left out of the sum"""
    N,bmax = valid.shape
    f = mod.f
    Us = U.reshape(N,basis.nsites,f,bmax) # the components of each site
    Uc = np.conjugate(Us)
    pos = -np.ones(N*bmax,dtype=int) # padded index -> kept index
    pos[valid.ravel()] = np.arange(int(np.sum(valid)))
    pos = pos.reshape(N,bmax)
    rows,cols,data = [pos[valid]],[pos[valid]],[E[valid].astype(complex)]
    rebuilt = basis.hopp is not None # W_0 is in the energies E
    for s,Ws in zip(mod.index,mod.W):
        if rebuilt and s==0: continue
        # q' = q - s on the grid P q, the momentum the harmonic s couples
        qp = np.ravel_multi_index(np.mod(basis.q - basis.q[s][None,:],
            basis.n[None,:]).T,tuple(basis.n))
        Y = np.einsum("iab,qibn->qian",Ws,Us[qp]) # W_s u_{q'}
        blocks = np.einsum("qiam,qian->qmn",Uc,Y) # (N,bmax,bmax)
        mask = valid[:,:,None] & valid[qp][:,None,:]
        r = np.broadcast_to(pos[:,:,None],mask.shape)
        c = np.broadcast_to(pos[qp][:,None,:],mask.shape)
        rows.append(r[mask]) ; cols.append(c[mask]) ; data.append(blocks[mask])
    n = int(np.sum(valid))
    H = coo_matrix((np.concatenate(data),(np.concatenate(rows),
        np.concatenate(cols))),shape=(n,n)).tocsc()
    # W_s^dagger = W_{-s}, so H is Hermitian up to rounding; only the whole
    # matrix is made Hermitian, never a single block
    H = 0.5*(H + H.conj().T)
    if sparse: return H
    return np.asfortranarray(H.toarray()) # column order, as ultracell_matrix
