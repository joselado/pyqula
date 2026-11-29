"""Bulk Green's function of a supercell of a 1d or 2d crystal, from the
decimation of the unit cell (the route of the nsuper=1 embedding).

The supercell Green's function is G(R_a,R_b), the real-space Green's
function between the unit cells a and b of the supercell. Take the chain
along the last lattice direction, with Bloch momentum k along the other one
in 2d. For each k, the Sancho-Rubio decimation of the unit cell gives the
bulk block G_00 and the surface Green's function g of the chain that goes
to the right, g = (z - H_0 - T g T^dagger)^-1, with T = H_{m,m+1}. Then

    G_{m,0} = (g T^dagger)^m G_00,    G_{-m,0} = G_00 (T g)^m,    m > 0,

and the sum over k with the phase e^{2 pi i k dx} gives G(dx,dy). The
k-mesh is the one of the nsuper=1 Green's function, so a supercell of any
size gives the same local Green's function as the unit cell. The k-sum
over the whole Brillouin zone that this replaces needs about W/delta
points per direction, and the default nk=100 at delta=1e-3 gave a local
Green's function of -20i on a chain where the exact one is -0.5i
(bug_audit_9.md #78)."""

import numpy as np
from .. import algebra
from .rg import green_renormalization


# the modes whose nsuper=1 Green's function is the decimation of the unit
# cell, which the supercell reuses; "full" takes the k-sum of the unit
# cell, and the other ones the Green's function of the whole supercell
_decimation_modes = ("renormalization","adaptive")


def supercell_sizes(h,nsuper):
    """(nx,ny), the number of unit cells along each lattice vector, in
    the convention of embedding.onsite_supercell"""
    from ..checkclass import is_iterable
    if is_iterable(nsuper): nx,ny = nsuper[0],nsuper[1] # one per direction
    else: nx,ny = nsuper,nsuper # a single number, a numpy integer too
    if h.dimensionality==1: ny = 1
    return int(nx),int(ny)


def supercell_green(h,nsuper,energy=0.0,delta=1e-3,nk=100,
                    mode="renormalization",error=1e-3):
    """Bulk Green's function of the supercell of nsuper unit cells, with
    the cells in the order of embedding.onsite_supercell (the order of
    h.get_supercell), computed as the nsuper=1 Green's function of the
    same mode is. With mode "renormalization" or "adaptive" it is the
    decimation of the unit cell: in 1d it does not depend on nk, and in 2d
    nk is the k-mesh along the first lattice vector. With mode "full" it
    is the k-sum on the nk-mesh of the unit cell (dyson.dyson)."""
    from ..htk.kchain import detect_longest_hopping
    from .. import keywords
    from .selfenergy import _selfenergy_modes
    if mode=="adaptative": mode = "adaptive" # as bloch_selfenergy reads it
    mode = keywords.canonical(mode,_selfenergy_modes) # any case
    nx,ny = supercell_sizes(h,nsuper)
    if mode=="full": # the k-sum of the nsuper=1 route, on the same mesh
        from ..dyson import dyson
        return np.array(dyson(h,[nx,ny],nk,energy+1j*delta))
    if mode not in _decimation_modes or detect_longest_hopping(h)!=1:
        # hoppings beyond the next cell, or a mode that integrates the
        # Bloch Hamiltonian: the Bloch Green's function of the supercell,
        # in the same mode, at a cost of (number of cells)^3
        from .selfenergy import bloch_selfenergy
        hs = h.get_supercell([nx,ny] if h.dimensionality==2 else nx)
        return bloch_selfenergy(hs,energy=energy,delta=delta,nk=nk,
                mode=mode,error=error)[0]
    h = h.get_dense().get_multicell() # converted once, not once per k
    if h.dimensionality==1: # the chain is the crystal, there is no k
        gm = chain_blocks(h,0.,nx,energy,delta,error)[:,None,:,:]
    elif h.dimensionality==2: # chain along y, momentum along x
        dxs = np.arange(-nx+1,nx) # the cell distances along x
        def f(k): # G(dx,dy) at this k, the phase of dx included
            gy = chain_blocks(h,k,ny,energy,delta,error)
            return np.exp(2j*np.pi*k*dxs)[:,None,None,None]*gy[None,:,:,:]
        if mode=="renormalization": # the mesh of the nsuper=1 route
            ks = np.linspace(0.,1.,nk,endpoint=False)
            gm = sum(f(k) for k in ks)/len(ks)
        else: # adaptive integration, as the nsuper=1 route does
            from .. import integration
            gm = integration.integrate_matrix(f,xlim=[0.,1.],eps=error)
    else:
        raise NotImplementedError("the supercell Green's function is only "
                "implemented for 1d and 2d Hamiltonians")
    return assemble(gm,nx,ny)


def chain_blocks(h,k,n,energy,delta,error):
    """G_{m,0} of the chain along the last lattice vector at the momentum
    k along the first one, for m = -n+1,...,n-1: an array of shape
    (2n-1,dim,dim) whose entry m+n-1 is G_{m,0}"""
    from ..htk.kchain import kchain_NN
    (ons,hop) = kchain_NN(h,k=[k,0.,0.]) # chain at this k
    ons,hop = algebra.todense(ons),algebra.todense(hop)
    gb,gs = green_renormalization(ons,hop,energy=energy,nite=None,
            error=error,info=False,delta=delta) # bulk and right surface
    right = gs@algebra.dagger(hop) # G_{m,0} = right G_{m-1,0}
    left = hop@gs # G_{-m,0} = G_{-m+1,0} left
    out = np.zeros((2*n-1,)+gb.shape,dtype=np.complex128)
    out[n-1] = gb
    for m in range(1,n):
        out[n-1+m] = right@out[n-2+m]
        out[n-1-m] = out[n-m]@left
    return out


def assemble(gm,nx,ny):
    """The supercell matrix whose block (a,b) is gm[xa-xb+nx-1,ya-yb+ny-1],
    for the cells a=(xa,ya) in the order a = xa*ny + ya"""
    xs,ys = np.divmod(np.arange(nx*ny),ny) # the cell of each block
    blocks = gm[xs[:,None]-xs[None,:]+nx-1,ys[:,None]-ys[None,:]+ny-1]
    nc,dim = nx*ny,gm.shape[-1]
    return blocks.transpose(0,2,1,3).reshape(nc*dim,nc*dim)
