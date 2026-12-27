"""Observables of the ultracell: the unfolded spectral function, the density
of states, the local density of states and expectation values per site, and
the harmonics of a quantity defined on the sites.

Every Lorentzian sum goes through dostk.eigtodos.calculate_dos with the 1/pi
of the rest of the package, so that each routine gives the number its
counterpart on the unit cell or on the supercell gives: the unfolded
spectral function at zero modulation is h.get_kdos_bands() of the unit cell,
the density of states is per unit cell, and the local density of states and
the expectation values are those of the supercell, site by site.
"""

import numpy as np

from .. import filewrite
from .. import keywords
from ..operators import is_hermitian
from ..dostk.eigtodos import calculate_dos
from ..topologytk.green import scaled_energy
from .basis import pad3
from .matrix import (eigenstates, eigenvalues, nearest_eigenstates,
        real_space_states, state_chunks)


def check_nk(nk):
    """nk is one positive integer, the same in every direction, or one per
    direction, as klist.kmesh takes it"""
    ns = np.atleast_1d(np.asarray(nk)).ravel()
    if len(ns)==0 or np.any(ns<1) or np.any(ns!=np.round(ns)):
        raise ValueError("nk must be a positive integer or one per "
                "direction, got "+repr(nk))
    return int(ns[0]) if np.ndim(nk)==0 else [int(n) for n in ns]


def check_delta(delta):
    from ..utilities import check_delta as check
    check(delta)
    return delta


def kdos_bands(u,kpath=None,energies=np.linspace(-3.0,3.0,200),delta=None,
        nk=100,mode="ED",scale=None,write=None):
    """Unfolded spectral function along a path of the unit cell's Brillouin
    zone, from the weight of each ultracell state on the folded momentum
    equal to the point of the path, sum_m |c_{q=0,m}|^2, which is the weight
    per unit cell. Returns the three columns of h.get_kdos_bands(): position
    along the path, energy and spectral function. Only the states inside
    the window (emin,emax) are solved, so energies outside it carry no
    weight: the states above emax are not in the basis, and the frozen
    states below emin are not drawn. delta is 0.01 times the largest hopping
    of the unit cell by default.

    mode="ED" diagonalizes the ultracell matrix at every point and draws
    each state as a Lorentzian of half width delta. mode="KPM" expands
    sum_m <0,m|delta(E-H)|0,m> in Chebyshev polynomials from the kept
    states of the block q=0 as start vectors, one each, deterministic, the
    factored moments of kpm.factored_dos that the KPM unfolding of the
    supercell uses, with the Jackson kernel at the number of polynomials
    that gives a peak at the center the half width delta. It applies the
    matrix to vectors only, so it pays for the sparse matrix of the
    harmonic route. scale=None centers the expansion on the
    spectrum of the ultracell matrix, which a cut can leave far from zero
    energy (kpm_spectral); a given scale bounds the spectrum about zero, as
    in h.get_kdos_bands(). In both a peak has the half width delta at the
    center c of the expansion only, and narrows as sqrt(1-((E-c)/scale)^2)
    toward its ends, with the same weight: about 0.6 delta at 0.8 of the
    half width, and less at the band edges, where the peaks are too tall"""
    from ..kdos import write_kdos_bands
    write = filewrite.resolve(write,True) # the call, else the global switch
    if delta is None: delta = scaled_energy(u.h,0.01) # as h.get_kdos_bands
    check_delta(delta)
    mode = keywords.canonical(mode,kdos_modes) # any case, as h.get_kdos_bands
    if mode not in kdos_modes:
        raise ValueError("unknown mode "+repr(mode)+" of the unfolded "
                "spectral function of the ultracell; the accepted modes are "
                +", ".join(repr(m) for m in sorted(kdos_modes)))
    spectral = kdos_modes[mode]
    kpath = u.h.geometry.get_kpath(kpath,nk=nk,write=write) # unit-cell path
    out = []
    for p in kpath:
        kS = u.basis.M@pad3(p) # so that the folded momentum q=0 is p itself
        out.append((energies,spectral(u,kS,energies,delta,scale)))
    return write_kdos_bands(kpath,out,write=write)


def exact_spectral(u,kS,energies,delta,scale=None):
    """The unfolded weight at kS from the eigenstates, as Lorentzians"""
    es,vs,U,valid = eigenstates(u,kS)
    b0 = np.sum(valid[0]) # the kept states of q=0 come first
    w = np.sum(np.abs(vs[0:b0])**2,axis=0) # weight on q=0
    return calculate_dos(es,energies,delta,w=w)/np.pi


def kpm_spectral(u,kS,energies,delta,scale=None):
    """The unfolded weight at kS from the Chebyshev moments of the kept
    states of q=0, which come first in the ultracell matrix. With
    scale=None the expansion is centered on the spectrum of the matrix and
    scaled to its half width (kpm_window), since the Jackson kernel gives
    the half width delta only at the center of [-scale,scale] and narrows
    as sqrt(1-(E/scale)^2) away from it, and the kept levels of a cut can
    sit far from zero energy. A given scale is a bound about zero, as in
    h.get_kdos_bands()"""
    from scipy.sparse import csc_matrix, identity
    from .. import kpm
    from ..kpmtk.kernels import jackson_npol
    E,U,valid = u.basis.states(kS)
    b0,n = int(np.sum(valid[0])),int(np.sum(valid))
    if b0==0: return np.zeros(len(energies)) # nothing kept at this momentum
    H = csc_matrix(u.matrix(kS,E,U,valid,sparse=True))
    if scale is None: c,scale = kpm_window(H,delta)
    else: c = 0.
    npol = jackson_npol(scale,delta) # the half width delta, as kdos.py
    start = csc_matrix((np.ones(b0),(np.arange(b0),np.arange(b0))),
            shape=(n,b0)) # the kept states of q=0
    x,ys = kpm.factored_dos(H-c*identity(n,format="csc"),start,scale=scale,
            npol=npol,ne=4*npol,x=np.asarray(energies)-c)
    return ys


def kpm_window(H,delta):
    """The center c and the half width plus delta of an interval that holds
    the spectrum of the Hermitian H, dense or sparse: the union of its
    Gershgorin discs, diag -+ the absolute row sum off the diagonal"""
    from scipy.sparse import csc_matrix
    H = csc_matrix(H)
    d = np.real(H.diagonal())
    r = np.asarray(abs(H).sum(axis=1)).ravel() - np.abs(d) # off the diagonal
    lo,hi = np.min(d-r),np.max(d+r)
    return 0.5*(lo+hi),0.5*(hi-lo)+delta


# the modes of the unfolded spectral function, each a function
# (u,kS,energies,delta,scale) returning the weight at the energies
kdos_modes = {"ED": exact_spectral, "KPM": kpm_spectral}


def ultracell_kmesh(u,nk):
    from ..klist import kmesh
    return kmesh(u.basis.dimensionality,nk=check_nk(nk))


def folded_broadening(u,nk):
    """The width h.get_dos() would use on a mesh of the unit cell with as many
    momenta as the folded mesh, N times the kpoints of the ultracell, the
    same number in every direction"""
    d = u.basis.dimensionality
    nks = np.zeros(d) + np.atleast_1d(check_nk(nk))[0:d] # per direction
    # the folded momenta per direction of the unit-cell zone; for a
    # supercell matrix that is not diagonal they are not a rectangular
    # mesh of the unit cell, so only their number measures them
    return scaled_energy(u.h,5./(u.basis.N*np.prod(nks))**(1./d)) # as dos_kmesh


def dos(u,energies=np.linspace(-4.0,4.0,400),delta=None,nk=10,write=None):
    """Density of states per unit cell, on an nk mesh of the ultracell's
    Brillouin zone. delta defaults to the width h.get_dos() would use on a
    mesh of the unit cell with as many momenta as the folded mesh, N times
    the kpoints of the ultracell, the same number in every direction. For
    the sqrt3 x sqrt3 cell of graphene and nk=10 this is 300 momenta, about
    17 per direction. Energies outside the window (emin,emax) carry no
    weight: the states above emax are not in the basis, and the frozen
    states below emin are not drawn"""
    from ..dos import write_dos
    write = filewrite.resolve(write,True) # the call, else the global switch
    ks = ultracell_kmesh(u,nk)
    if delta is None: delta = folded_broadening(u,nk)
    check_delta(delta)
    es = np.concatenate([eigenvalues(u,k) for k in ks])
    ys = calculate_dos(es,energies,delta)/(np.pi*len(ks)*u.basis.N)
    if write: write_dos(energies,ys)
    return (energies,ys)


def site_sum(u,kS,weight,operator=None,frozen=False,num_bands=None,e=0.):
    """sum_s weight(e_s) |Phi_s(a)|^2 on every orbital a of the supercell,
    or with conj(Phi_s(a)) (O Phi_s)(a) for an operator matrix O, of which
    the real part is taken when O is Hermitian (operators.vev_values), over
    the eigenstates at kS whose weight is not zero, a chunk of states at a
    time. Returns it and the eigenvalues at kS, and with frozen=True also
    the frozen states (Ef,Uf,validf) of the same basis states. With
    num_bands the states are only the num_bands nearest the energy e, from
    ARPACK (matrix.nearest_eigenstates)"""
    if num_bands is None:
        es,vs,U,valid,*fz = eigenstates(u,kS,frozen=frozen)
    else: es,vs,U,valid = nearest_eigenstates(u,kS,e,num_bands) ; fz = ()
    w = weight(es)
    # the states with a weight; the eigenvectors are local here, so the
    # copy of the kept columns replaces them instead of living beside them
    keep = w!=0.
    w,vs = w[keep],vs[:,keep]
    real = is_hermitian(operator)
    out = np.zeros(u.basis.N*u.basis.norb, # every orbital of the supercell
            dtype=np.float64 if real else np.complex128)
    for sl in state_chunks(u.basis,len(w)):
        Phi = real_space_states(u.basis,kS,vs[:,sl],U,valid)
        if operator is None: w2 = np.abs(Phi)**2
        else: w2 = np.conjugate(Phi)*np.asarray(operator@Phi)
        if real: w2 = np.real(w2)
        out += w2@w[sl]
    if frozen: return out,es,tuple(fz)
    return out,es


def ldos(u,e=0.0,delta=None,nk=10,num_bands=None,write=None):
    """Local density of states per site of the supercell at energy e,
    averaged over an nk mesh of the ultracell's Brillouin zone, with the
    normalization of hs.get_ldos(mode="diagonalization"). Returns x, y and
    the value on each site. Energies outside the window (emin,emax) carry
    no weight: the states above emax are not in the basis, and the frozen
    states below emin are not drawn. With num_bands=n only the n states
    nearest e at each kpoint enter, from ARPACK in shift-invert mode on the
    ultracell matrix, sparse for the harmonic route, so that the cost does
    not grow as the cube of the kept states; the states left out add only
    the tails of their Lorentzians, and a degenerate level split by the
    cut of n is taken in an arbitrary part. delta defaults to the width
    that the folded mesh resolves, the one of u.get_dos()"""
    from ..ldos import write_ldos
    write = filewrite.resolve(write,True) # the call, else the global switch
    if delta is None: delta = folded_broadening(u,nk)
    check_delta(delta)
    if num_bands is not None and (int(num_bands)!=num_bands or num_bands<1):
        raise ValueError("num_bands must be a positive integer, got "
                +repr(num_bands))
    ks = ultracell_kmesh(u,nk)
    d = 0.
    def lor(es): return delta/((e-es)**2 + delta**2)/np.pi # per state
    for k in ks: d = d + site_sum(u,k,lor,num_bands=num_bands,e=e)[0]
    d = site_profile(u,d/len(ks)) # sum the orbitals of each site
    g = u.geometry
    if write: write_ldos(g.x,g.y,d)
    return (np.array(g.x),np.array(g.y),np.array(d))


def vev(u,operator=None,nk=None):
    """Expectation value per site of the supercell with the Fermi level at
    zero energy, averaged over an nk mesh of the ultracell's Brillouin
    zone, with the Fermi-Dirac occupations of hs.get_vev(): at the
    temperature of the mean field that gave hs, else at the one of
    densitymatrix.default_smearing, so that a level at zero energy is half
    occupied. Without an operator it is the occupation of each site, as
    hs.get_vev(), and on a Nambu hs the hole-hole block of the operator is
    dropped as there (operators.vev_operator), so that an electron counts
    once. It needs every occupied state in the basis, so emax must be above
    zero, and with a cut zero energy must lie below the highest kept state
    of hs, as meanfield.fermi_level requires of a filling. The frozen states
    below emin are full and add their part, the frozen density matrix of
    meanfield.frozen_entries at the entries of the operator; every one of
    them must lie below zero energy by meanfield.empty_ratio smearings in
    hs. nk=None is the mesh of the loop that gave hs, on which the charge is
    the one of the filling, and 10 for a hs that comes from no loop, as
    hs.get_vev() chooses it (temperaturetk.occupations.readout_nk)"""
    from scipy.special import expit
    from ..densitymatrix import default_smearing, nonzero_smearing
    from ..temperaturetk.occupations import readout_nk
    from ..operators import vev_operator, vev_values
    from .meanfield import (empty_ratio, require_kept_above,
            require_frozen_below, periodic_part, frozen_levels)
    if u.emax is not None and u.emax<=0.:
        raise ValueError("the expectation values occupy every state below "
                "zero energy, and with emax="+str(u.emax)+" the states of "
                "the unit cell between emax and zero are not in the basis; "
                "build the ultracell with an emax above zero")
    # counted once on a Nambu hs, as in hs.get_vev(); None stays None on a
    # normal hs, the occupation
    op = vev_operator(u.hs,u.hs.get_operator(operator))
    if op is not None:
        op = op.get_matrix(required=False)
        if op is None:
            raise NotImplementedError("the ultracell takes an operator with "
                    "a matrix on the supercell, not one defined only by its "
                    "action on a state or depending on k")
    ks = ultracell_kmesh(u,readout_nk(u.hs,nk,10,charge=False))
    # the smearing hs.get_vev() reads, so that a level at the Fermi energy
    # (the two degenerate states of a metal the loop left there, or a
    # level at zero up to rounding) shares its electron as it does there,
    # instead of being counted by the sign of its rounding
    delta = nonzero_smearing(default_smearing(u.hs))
    def occupied(es): # empty from empty_ratio smearings above zero
        return np.where(es<=empty_ratio*delta,expit(-es/delta),0.)
    hp = periodic_part(u.basis,u.hs) # the energies of the frozen states
    d,esk,efk,frozen = 0.,[],[],[]
    for k in ks:
        dk,es,(Ef,Uf,validf) = site_sum(u,k,occupied,operator=op,
                frozen=True)
        d = d + dk ; esk.append(es)
        frozen.append(Uf) ; efk.append(frozen_levels(u.basis,k,Ef,Uf,validf,hp))
    nfrozen = sum(len(e) for e in efk)
    # a lattice-periodic shift in hs can occupy states the cut left out,
    # even with emax above zero, or empty frozen ones. A BdG window
    # (-emax,emax), with a center, drops the mirror of the frozen states,
    # which are empty, so nothing is lost above
    what = "zero energy, the Fermi level of the expectation values,"
    if u.basis.center is None:
        require_kept_above(esk,u.hs.intra.shape[0],delta,u.emax,what,
                nfrozen=nfrozen)
    require_frozen_below(efk,delta,u.emin,what)
    d = d/len(ks)
    if nfrozen>0: d = d + frozen_site_sum(u,ks,frozen,op)
    return vev_values(op,site_profile(u,d))


def site_profile(u,d):
    """The sum of d over the orbitals of each site of the supercell, as
    increase_hilbert.full2profile: the f orbitals of a site (spin, electron
    and hole) are consecutive"""
    return np.asarray(d).reshape(-1,u.basis.f).sum(axis=1)


def frozen_site_sum(u,ks,frozen,operator=None):
    """The part of the frozen states in site_sum averaged over the mesh
    ks, on every orbital a: sum_b O[a,b] dmf[(0,0,0)][a,b] with dmf the
    frozen density matrix (meanfield.frozen_entries), elementwise because
    dm is the transpose of rho, or dmf[(0,0,0)][a,a] without an
    operator, and of it the real part for a Hermitian O, as in site_sum.
    frozen holds the frozen vectors Uf of every kpoint"""
    from scipy.sparse import coo_matrix
    from .meanfield import frozen_entries
    n = u.hs.intra.shape[0]
    if operator is None:
        r = np.arange(n) ; c = r ; o = np.ones(n)
    else:
        m = coo_matrix(operator)
        r,c,o = m.row,m.col,m.data
    v = frozen_entries(u.basis,ks,frozen,{(0,0,0): (r,c)})[(0,0,0)]
    out = np.bincount(r,weights=np.real(o*v),minlength=n)
    if is_hermitian(operator): return out
    return out + 1j*np.bincount(r,weights=np.imag(o*v),minlength=n)


def harmonics(u,values):
    """Fourier components over the cells of a quantity given on the sites of
    the supercell (the order of hs.geometry.r):
    f_Q(s) = (1/N) sum_R exp(-2 pi i Q.R) f(R,s), with s a site of the unit
    cell. Returns the Q vectors, (N,3) in reduced coordinates of the unit
    cell, and the components, (N,number of unit-cell sites). R is the cell
    index the supercell builder records, and the builders center the
    positions, so the phase of f_Q is measured from that cell and not from
    the origin of the positions; the modulus does not depend on it"""
    b = u.basis
    values = np.asarray(values).ravel()
    if len(values)!=len(b.site_cell):
        raise ValueError("harmonics takes one value per site of the "
                "supercell, "+str(len(b.site_cell))+", got "+str(len(values)))
    F = np.zeros((b.N,b.nsites),dtype=np.complex128)
    F[b.site_cell,b.site_primal] = values
    F = F.reshape(tuple(b.n)+(b.nsites,))
    F = np.fft.fftn(F,axes=(0,1,2)).reshape(b.N,b.nsites)/b.N
    return b.folded_momenta(np.zeros(3)),F
