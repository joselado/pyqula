import numpy as np
from ..algebra import todense


# Floquet-space assembly for the Floquet-Keldysh Josephson/MAR current
# (San-Jose, Cayao, Prada, Aguado, New J. Phys. 15, 075019 (2013),
# arXiv:1301.4408, Appendix A).
#
# A bias V applied across a junction can be gauged away from the (static)
# leads and concentrated entirely into the hopping matrix of a single bond,
# <target|H|source>, the biased bond. Expanding in Floquet sidebands turns
# this into a static problem in an enlarged (site x sideband) space.
#
# The biased bond. The voltage gives the target side, its cells and its
# condensate, the phase phi=V*t. With tauz the Nambu charge (+1 electron,
# -1 hole), the gauge transformation U=exp(-i*phi*tauz) of the target cells
# takes the phase out of that side:
#   the hopping v and the pairing A0 of the condensate of the source side
#     become U v and U A0,
#   the pairing A1 of the condensate of the target side is U^+ A1 U before
#     the transformation, so it becomes U^+ A1.
# So the bond is up*exp(-i*phi) + dn*exp(i*phi), see `biased_bond`, and up
# takes the sideband n of the source to n+1 of the target, dn to n-1.
#
# The current. The charge of the source side, its cells and its condensate,
# is conjugate to phi, so the current out of it is dH/dphi: up counts +1 and
# dn counts -1. This is the charge that v takes from the source cell, the
# charge that A0 puts on the target cell (a pair leaves the source, and one
# of its electrons comes back to it), and minus the charge that A1 puts on
# the source cell. All the paths read
#   Re Tr{up^+ G^<_{target n+1, source n}} - Re Tr{dn^+ G^<_{target n-1, source n}}.


def anomalous_part(m):
    """The electron-hole blocks of a matrix in the Nambu basis, square or
    not: the first two of the four components of a site are the electrons"""
    m = np.array(todense(m), dtype=np.complex128)
    er, ec = [np.arange(n) % 4 < 2 for n in m.shape]
    m[np.ix_(er, ec)] = 0.
    m[np.ix_(~er, ~ec)] = 0.
    return m


def biased_bond(v0, proje_target, projh_target, target_pairing=None):
    """The two parts (up,dn) of the biased bond v0=<target|H|source>, which
    take the sideband n of the source to n+1 and to n-1 of the target (the
    comment at the top of this module). `target_pairing` is the part of v0
    that is pairing of the target side, None when there is none; the
    pairing in the rest of v0 belongs to the source side."""
    v0 = todense(v0)
    if target_pairing is None:
        return proje_target@v0, projh_target@v0
    v = v0 - target_pairing
    return (proje_target@v + projh_target@target_pairing,
            projh_target@v + proje_target@target_pairing)


def floquet_hamiltonian(hlist, link, omega, nmax, proje_target, projh_target,
                         target_pairing=None):
    """Build the Floquet-space Hamiltonian for a 1D block-tridiagonal chain
    `hlist` (list of lists of blocks, as returned by
    transporttk.smatrix.enlarge_hlist(ht).central_intra), where the single
    bond `link=(i0,i0+1)` carries the bias-induced AC phase. The blocks can
    have different sizes.

    `proje_target`/`projh_target` are the electron/hole projectors matching
    the dimension of block `i0+1` (the bond's target block), and
    `target_pairing` the pairing of that side on the bond, see biased_bond.

    Returns the dense Floquet Hamiltonian matrix, of size
    (2*nmax+1)*(the sum of the sizes of the blocks), ordered by block and
    then by sideband, WITHOUT any self-energy or complex-energy
    term added (the caller adds those, since they depend on the quasienergy
    and on which lead is attached where).
    """
    nb = len(hlist)
    dims = [todense(hlist[ib][ib]).shape[0] for ib in range(nb)]
    ns = 2*nmax+1
    starts = ns*np.cumsum([0]+dims) # first row of every block
    ntot = starts[-1]
    H = np.zeros((ntot, ntot), dtype=np.complex128)

    def blk(ib, isb):
        off = starts[ib]+isb*dims[ib]
        return slice(off, off+dims[ib])

    i0, i1 = link
    if i1 != i0+1:
        raise ValueError("link must connect two adjacent blocks")

    # diagonal blocks: h_S,nn - n*omega
    for ib in range(nb):
        hii = todense(hlist[ib][ib])
        for isb in range(ns):
            n = isb-nmax
            s = blk(ib, isb)
            H[s, s] += hii - n*omega*np.eye(dims[ib])

    # off-diagonal (static) bonds, and the single AC-carrying bond
    up, dn = biased_bond(hlist[i1][i0], proje_target, projh_target,
                         target_pairing)
    for ib in range(nb-1):
        if ib == i0:
            for isb in range(ns-1):
                s_src = blk(i0, isb)
                s_tgt = blk(i1, isb+1)
                H[s_tgt, s_src] += up
                H[s_src, s_tgt] += up.conj().T
            for isb in range(1, ns):
                s_src = blk(i0, isb)
                s_tgt = blk(i1, isb-1)
                H[s_tgt, s_src] += dn
                H[s_src, s_tgt] += dn.conj().T
        else:
            vij = todense(hlist[ib+1][ib])
            for isb in range(ns):
                s_a = blk(ib, isb)
                s_b = blk(ib+1, isb)
                H[s_b, s_a] += vij
                H[s_a, s_b] += vij.conj().T
    return H
