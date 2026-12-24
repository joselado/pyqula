# Multiband (non-Abelian) quantum geometric tensor for multiorbital
# tight-binding Hamiltonians, via the sum-over-states Kubo formula
#
#   Q_{ij}^{mn}(k) = sum_{l not in S} <u_m|dH/dk_i|u_l><u_l|dH/dk_j|u_n>
#                    / [(E_m - E_l)(E_n - E_l)]
#
# for a chosen band subspace S (occ_idxs), with l running over its
# complement. This is the sum-over-states form of the projector-based
# definition Q_ij(k) = <partial_i u|(1-P)|partial_j u> (Provost & Vallee,
# Commun. Math. Phys. 76, 289 (1980); see also Resta, Rev. Mod. Phys. 66,
# 899 (1994), and the multiband/non-Abelian projector generalization
# reviewed e.g. in Yu, Bernevig, Queiroz, Rossi, Toermae, Yang, "Quantum
# Geometry in Quantum Materials", arXiv:2501.00098, Eqs. (1) and (6)).
#
# Because only states outside S enter the energy denominators, this stays
# well defined when S itself contains an exactly (or nearly) degenerate
# multiplet -- e.g. a spin-degenerate pair, or several orbitals meeting at
# a high-symmetry point -- which a single-band (non-degenerate) Kubo
# formula cannot handle. The quantum metric (symmetric part) and Berry
# curvature (antisymmetric part) follow from Q as in the Abelian case.
#
# The band-resolved Q_ij^{mn} is only gauge covariant: a unitary rotation U
# of the states of S, which any eigensolver is free to pick inside a
# degenerate multiplet, turns it into U^dag Q U. So the non-Abelian tensor
# returned here is the gauge-independent one, written in the orbital basis,
#
#   Q_ij(k) = sum_{m,n in S} |u_m> Q_ij^{mn} <u_n| = P d_iP d_jP P,
#
# with P the projector on S. Its trace is the Abelian tensor, and the
# band-resolved tensor in any basis |v_m> of S is <v_m|Q_ij|v_n>.
#
# ORBITAL POSITIONS (the gauge argument). The tensor is built from the
# cell-periodic Bloch states, and these depend on where the orbitals sit
# inside the unit cell. pyqula's hk_gen writes H(k) with the Bloch phase of
# the lattice vector alone, exp(2 pi i k.R) (the "lattice" gauge, all
# orbitals effectively at the cell origin), whereas the Bloch Hamiltonian of
# orbitals at their actual positions carries the full bond vector,
# exp(2 pi i k.(R + f_j - f_i)) with f the fractional orbital coordinates
# (the "atomic" gauge). The two are related by the k-dependent diagonal
# unitary D(k) = diag(exp(2 pi i k.f_j)), H_A = D^dag H_L D, so their
# projectors differ by more than a change of basis, and so do the pointwise
# Berry curvature, the pointwise quantum metric and the BZ integral of the
# metric; only the Chern number is the same in both. The atomic one is the
# physical one: it respects the point group (the lattice-gauge Berry
# curvature is not C3 symmetric on the honeycomb lattice) and it does not
# depend on which unit cell describes the crystal (the BZ average of Tr g,
# the Marzari-Vanderbilt gauge-invariant spread, doubles under a doubled
# cell only in the atomic gauge), both checked in
# tests/topology/test_quantum_geometric_tensor.py. This is the dependence
# on orbital positions of Simon & Rudner, PRB 102, 165148 (2020), and of
# Huhtinen, Herzog-Arbeitman, Chew, Bernevig & Toermae, PRB 106, 014518
# (2022), arXiv:2203.11133, and it is the convention of PythTB, whose
# Bloch Hamiltonian carries tau_j - tau_i in the phase. gauge="atomic" is
# the default; gauge="lattice" is kept for comparisons with results derived
# in the lattice convention, e.g. the flat-band superfluid-weight identity
# of Liang et al. checked in tests/superfluid.
#
# The atomic gauge needs no second Bloch generator. Since
# dH_A/dk_i = D^dag (dH_L/dk_i + 2 pi i [H_L, F_i]) D, with F_i the diagonal
# matrix of the fractional coordinates along a_i, and since
# <m|[H_L,F_i]|l> = (E_m - E_l) <m|F_i|l> in the eigenbasis of H_L, every
# energy-weighted matrix element of the formula above just picks up
# 2 pi i <m|F_i|l>, and the eigenvectors of H_A are D^dag times those of
# H_L, which is how the orbital-basis tensor is brought to the atomic basis.
#
# Numerical conventions (denominator convention, Abelian
# g_ij=Re Q_ij/Omega_ij=-2 Im Q_ij, non-Abelian
# Omega_ij=i(Q_ij-Q_ij^dag)/g_ij=(Q_ij+Q_ij^dag)/2) match
# PythTB's TBModel.quantum_geometric_tensor/berry_curvature/quantum_metric
# (GPLv3, https://github.com/pythtb/pythtb), and in the atomic gauge so do
# the values: PythTB 2.0.2 on the Haldane model with a sublattice mass
# agrees with this module to all printed digits. Correctness is checked in
# tests/topology/test_quantum_geometric_tensor.py against the Chern number
# of the independent Wilson-loop method (topology.chern), the
# model-independent quantum geometric bounds (e.g. Roy, PRB 90, 165139
# (2014)), a finite difference of the projector in both gauges, the
# closed-form two-band and SSH results, the exact massive-Dirac values at
# the K point, the C3 symmetry and the supercell invariance above, and the
# spin Chern numbers of the Kane-Mele model.
#
# COORDINATES. The tensor is computed with the derivatives along the
# reduced momenta k_i (k = sum_i k_i b_i), the natural choice for a
# Brillouin-zone integral of unit area, but since the b_i are not
# orthogonal in general its components are not those of any orthonormal
# frame: the trace of the reduced metric is not g_xx+g_yy and is not
# invariant under the point group (on the honeycomb lattice it differs
# between the three M points). coordinates="cartesian" returns
# J Q J^T with J[a,i] = a_i[a]/(2 pi), the tensor in the Cartesian
# momentum, checked in tests/topology/test_qgt_cartesian.py against a
# finite difference of the projector along Cartesian directions.
import numpy as np
from .. import algebra
from .. import klist
from ..check import require_hermitian


_gauges = ("atomic","lattice") # accepted values of gauge=, see above

_coordinates = ("reduced","cartesian") # accepted values of coordinates=

_chunk_bytes = 2**28 # memory budget of one batch of k-points in _qgt_batch


def _check_gauge(gauge):
    """Raise unless gauge is one of the accepted values"""
    if gauge not in _gauges: raise ValueError("unknown gauge '"+str(gauge)
            +"'; it must be one of "+str(list(_gauges)))


def _check_coordinates(coordinates):
    """Raise unless coordinates is one of the accepted values"""
    if coordinates not in _coordinates: raise ValueError("unknown "
            "coordinates '"+str(coordinates)+"' for the quantum geometric "
            "tensor; they must be one of "+str(list(_coordinates)))


def _to_coordinates(h,Qs,coordinates):
    """Bring a batch of tensors Qs, (nk,dim,dim) or (nk,dim,dim,n,n), from
    the reduced coordinates it is computed in to the requested ones.

    With k = sum_i k_i b_i and k_i = a_i.K/(2 pi) for a Cartesian momentum
    K, d/dK_a = sum_i J[a,i] d/dk_i with J[a,i] = a_i[a]/(2 pi), so the
    Cartesian tensor is J Q J^T on the two direction indices. It has the
    three Cartesian components (x,y,z) whatever the dimensionality, built
    from the true lattice vectors, with the components along a direction
    that has no periodicity identically zero, as for the optical
    conductivity. The reduced tensor is the one to integrate over the
    Brillouin zone of unit area (chern_from_qgt); only the Cartesian one
    has the point-group symmetry of the crystal, since the reciprocal
    lattice vectors are not orthogonal in general, so that e.g. its trace
    g_xx+g_yy is the same at the three M points of the honeycomb lattice,
    and it is the one to compare with a continuum model."""
    if coordinates=="reduced": return Qs
    g = h.geometry
    dim = Qs.shape[1]
    A = np.array([g.a1,g.a2,g.a3][:dim],dtype=float) # (dim,3), rows a_i
    J = A.T/(2.*np.pi) # (3,dim), J[a,i] = a_i[a]/(2 pi)
    return np.einsum("ai,bj,kij...->kab...",J,J,Qs)


def _orbital_fractions(h,n):
    """Fractional coordinates f[orbital,i] of every orbital along the
    periodic lattice vectors a_i, the positions entering the atomic gauge
    (see the module comment). They are solved for directly from the
    lattice vectors, r = sum_i f_i a_i plus a part outside the lattice
    that carries no Bloch phase, so a chain or a plane need not be aligned
    with the Cartesian axes. pyqula orders the basis as (site,spin) --
    (site,spin,electron-hole) for Nambu -- with the site index slowest,
    and every component of a site sits at that site: the hole component
    c^dag_{-k} of a Nambu spinor carries the same position phase as c_k."""
    g = h.geometry
    dim = h.dimensionality
    A = np.array([g.a1,g.a2,g.a3][:dim],dtype=float) # (dim,3)
    r = np.array(g.r,dtype=float) # (nsites,3)
    if n%len(r)!=0: raise ValueError("the Hamiltonian dimension "+str(n)
            +" is not a multiple of the number of sites "+str(len(r))
            +", so its orbitals cannot be given positions")
    f = r@A.T@np.linalg.inv(A@A.T) # (nsites,dim)
    return np.repeat(f,n//len(r),axis=0) # (n,dim), one row per orbital


def _multicell_and_orders(h,gauge="atomic"):
    """Return a multicell copy of h, the list of derivative "orders"
    (multicell.derivative's convention) for dH/dk_i (one per periodic
    direction), the Bloch Hamiltonian generator hk_gen=hm.get_hk_gen(),
    built once and reused at every k-point below (rebuilding it inside a
    per-k-point function did real setup work -- filtering/densifying
    every hopping -- on every call, ~65x slower on a mesh sweep), a
    characteristic hopping energy scale used to make degeneracy_tol
    physically meaningful (see _qgt_batch), and the fractional orbital
    positions for gauge="atomic" (None for gauge="lattice").

    h.get_multicell() can hand back matrices stored as the legacy
    numpy.matrix (whose "*" operator means matrix product, not elementwise,
    unlike plain numpy.ndarray) -- e.g. Hamiltonians built via
    get_supercell() keep their hoppings as numpy.matrix. Converting
    hm.intra and every hopping's .m to numpy.ndarray once, here, means
    every elementwise operation downstream in this module (see
    _hk_derivatives_batch and _qgt_batch) only ever sees plain ndarrays --
    no per-k-point or per-use patching needed. h.get_multicell() returns a
    copy, so converting its matrices does not touch the caller's
    Hamiltonian."""
    _check_gauge(gauge)
    require_hermitian(h,"the quantum geometric tensor")
    dim = h.dimensionality
    if dim not in (1,2,3): raise ValueError("the quantum geometric tensor "
        "needs a periodic Hamiltonian (dimensionality 1, 2 or 3), and this "
        "one has dimensionality "+str(dim))
    hm = h.get_multicell() # a copy, modified below
    # algebra.todense, not np.asarray: the latter turns a scipy sparse
    # matrix (what get_supercell() stores) into a 0-d object array
    hm.intra = algebra.todense(hm.intra)
    for t in hm.hopping: t.m = algebra.todense(t.m)
    orders = [[int(a==i) for a in range(dim)] for i in range(dim)] # d/dk_i
    hkgen = hm.get_hk_gen() # build once, reuse at every k-point
    scale = max(np.max(np.abs(hm.intra)),
                max((np.max(np.abs(t.m)) for t in hm.hopping),default=0.0),
                1e-12) # characteristic hopping energy scale (floored so a
                       # Hamiltonian with a zero intra/hopping norm still
                       # gets a small but nonzero scale)
    if gauge=="atomic": frac = _orbital_fractions(h,hm.intra.shape[0])
    else: frac = None
    return hm,orders,hkgen,scale,frac


def _karray(ks,dim):
    """k-points as a (nk,dim) array of their periodic components, padding
    a k-point given with fewer than three components with zeros"""
    return np.array([(list(k)+[0.,0.,0.])[:3] for k in ks],
            dtype=float)[:,:dim]


def _hk_derivatives_batch(hm,orders,ks):
    """Exact analytic k-derivatives dH/dk_i of a multicell Hamiltonian's
    Bloch matrix at every k in ks, shape (nk,dim,n,n). Since
    H(k) = intra + sum_R t_R exp(2 pi i k.R), dH/dk_i = sum_R
    (2 pi i R_i) t_R exp(2 pi i k.R), with k in reduced coordinates; this
    is current.hk_derivative (multicell.derivative times its missing
    2*pi) evaluated for all k-points at once, in the lattice gauge of
    hk_gen, and it is checked against a finite difference of the projector
    in tests/topology/test_quantum_geometric_tensor.py."""
    dim = len(orders)
    ks = _karray(ks,dim)
    n = hm.intra.shape[0]
    out = np.zeros((len(ks),dim,n,n),dtype=np.complex128)
    for t in hm.hopping:
        d = np.array(t.dir,dtype=float)[:dim]
        phase = np.exp(2j*np.pi*(ks@d)) # (nk,)
        for i,o in enumerate(orders):
            pref = np.prod([(2j*np.pi*d[a])**o[a] for a in range(dim)])
            if pref==0.: continue
            out[:,i] += phase[:,None,None]*(pref*np.asarray(t.m))[None]
    return out


def _qgt_batch(hm,orders,hkgen,ks,occ_idxs,non_abelian,degeneracy_tol,
        scale,frac=None,below_zero=False):
    """Core computation for a batch of k-points, given an already-multicell
    Hamiltonian, derivative orders and Bloch generator, in the atomic
    gauge if the fractional orbital positions frac are given and in the
    lattice gauge otherwise (see the module comment). Returns an array
    with one tensor per k-point, (nk,dim,dim) for the trace over the
    subspace or (nk,dim,dim,n,n) for the orbital-basis non-Abelian tensor.

    The diagonalization is batched (htk.eigenvectors), which is safe
    because nothing returned depends on the basis the solver picks inside
    a degenerate multiplet: the band-resolved tensor is built in whatever
    basis comes out and then sandwiched back into the orbital basis.

    degeneracy_tol is interpreted as *relative* to `scale` (the
    Hamiltonian's characteristic hopping energy, from _multicell_and_orders)
    rather than as an absolute energy: an absolute tolerance would be
    meaningless across Hamiltonians at different energy scales -- e.g. it
    would silently accept a nonzero-but-numerically-unresolvable gap on a
    Hamiltonian with O(1) hoppings (letting the sum-over-states denominator
    blow the tensor up to a huge, effectively-noise-dominated value instead
    of raising), while over-eagerly flagging a perfectly healthy gap as
    degenerate on a meV-scale Hamiltonian.

    occ_idxs=None is the default subspace, the bands below zero energy at
    the first k-point of the batch, read from the same eigenvalues that
    the rest of the batch uses (_default_subspace). below_zero=True says
    that occ_idxs is that default subspace, fixed by an earlier batch,
    and checks that it stays so at every k-point of this batch, see
    _check_below_zero. Returns (occ_idxs,Q), with the indices resolved."""
    from ..htk.eigenvectors import peigh_bloch
    dim = len(orders)
    (es,ws) = peigh_bloch(hkgen,ks) # ws[k][:,n] eigenvector of es[k][n]
    nk,n = es.shape
    if occ_idxs is None: # the default subspace, from these eigenvalues
        occ_idxs = _default_subspace(es[0],scale)
        below_zero = True
    occ_idxs = np.array(occ_idxs,dtype=int)
    if below_zero: _check_below_zero(es,ks,len(occ_idxs),scale)
    cond_idxs = np.setdiff1d(np.arange(n),occ_idxs)
    if len(cond_idxs)==0: # subspace is everything, nothing to project onto
        if non_abelian:
            return occ_idxs,np.zeros((nk,dim,dim,n,n),dtype=np.complex128)
        return occ_idxs,np.zeros((nk,dim,dim),dtype=np.complex128)
    Eo = es[:,occ_idxs]; Ec = es[:,cond_idxs]
    denom = Eo[:,:,None] - Ec[:,None,:] # (nk,n_occ,n_cond)
    if np.any(np.abs(denom)<degeneracy_tol*scale):
        raise ValueError("Degenerate bands across occ_idxs and its "
            "complement: the quantum geometric tensor requires a gap "
            "between the chosen subspace and the rest of the spectrum")
    inv_oc = 1./denom
    dhs = _hk_derivatives_batch(hm,orders,ks) # (nk,dim,n,n)
    wo = ws[:,:,occ_idxs] # (nk,n,n_occ)
    wc = ws[:,:,cond_idxs] # (nk,n,n_cond)
    wod = np.conj(wo.transpose(0,2,1)) # (nk,n_occ,n)
    # <m|dH_i|l> and <l|dH_j|n>, each divided by its energy difference
    voc = wod[:,None]@dhs@wc[:,None] # (nk,dim,no,nc)
    voc = voc*inv_oc[:,None]
    vco = np.conj(wc.transpose(0,2,1))[:,None]@dhs@wo[:,None] # (nk,dim,nc,no)
    vco = vco*inv_oc.transpose(0,2,1)[:,None]
    if frac is not None: # atomic gauge: add 2 pi i <m|F_i|l>, see above
        xoc = np.array([(wod*frac[:,i][None,None,:])@wc
                        for i in range(dim)]).transpose(1,0,2,3)
        voc = voc + 2j*np.pi*xoc
        vco = vco - 2j*np.pi*np.conj(xoc.transpose(0,1,3,2))
    Q = voc[:,:,None]@vco[:,None,:] # (nk,dim,dim,no,no)
    if not non_abelian: return occ_idxs,np.trace(Q,axis1=-2,axis2=-1)
    # back to the orbital basis, where the solver's gauge drops out
    Q = wo[:,None,None]@Q@wod[:,None,None]
    if frac is not None: # and to the atomic Bloch basis, Q -> D^dag Q D
        ph = np.exp(2j*np.pi*(_karray(ks,dim)@frac.T)) # (nk,n), D=diag(ph)
        Q = np.conj(ph)[:,None,None,:,None]*Q*ph[:,None,None,None,:]
    return occ_idxs,Q


def quantum_geometric_tensor_k(h,k=[0.,0.,0.],occ_idxs=None,
        non_abelian=False,degeneracy_tol=1e-8,gauge="atomic",
        coordinates="reduced"):
    """Quantum geometric tensor of a multiorbital Bloch Hamiltonian at a
    single k-point.

    occ_idxs selects the band subspace S (default: the bands with E<0,
    matching the E<0 "occupied"/Fermi-level convention used everywhere
    else in this codebase, e.g. topologytk/occstates.py's occupied_states
    and topologytk/operatorberry.py -- not just the lower half of the
    bands, so this tracks h.shift_fermi(...) the same way h.get_chern()
    does); an eigenvalue within ZERO_TOL of zero, relative to the energy
    scale of the hoppings, counts as at zero and not below it. At a single
    k-point the default is the bands below zero at that k, and a metal
    cannot be detected from one k-point. quantum_geometric_tensor_path,
    _mesh and chern_from_qgt check it on every k-point they evaluate, and
    raise a ValueError when zero energy cuts a band; pass occ_idxs to
    choose the bands of a metal by hand. The check sees only the k-points
    of the path or mesh, so a small pocket of a band that crosses zero
    between two of them is not seen, and a finer mesh can refuse a
    Hamiltonian that a coarse one accepts.
    Set non_abelian to True to get the full band-pair-resolved
    tensor instead of its trace (sum_{m in S} Q_ij^{mm}) over the
    subspace. It is returned in the orbital basis,
    Q_ij = sum_{m,n in S} |u_m> Q_ij^{mn} <u_n|, which does not depend on
    the basis the diagonalization picks inside a degenerate multiplet;
    the band-resolved Q_ij^{mn} in a basis |v_m> of S of your choice is
    <v_m|Q_ij|v_n>.

    gauge="atomic" (default) places every orbital at its position in the
    geometry, which is the physical quantum geometry; gauge="lattice"
    drops the positions from the Bloch phase, as h.get_hk_gen() does (see
    the module comment). With coordinates="reduced" (default) the
    derivatives are with respect to k in reduced coordinates,
    k = sum_i k_i b_i with b_i the reciprocal lattice vectors, and the
    direction indices run over the periodic directions; with
    coordinates="cartesian" they are with respect to the Cartesian
    momentum, in units of the inverse of the geometry's length unit, and
    run over x, y and z whatever the dimensionality (see _to_coordinates).

    degeneracy_tol is relative to the Hamiltonian's characteristic hopping
    energy scale (see _multicell_and_orders/_qgt_batch),
    not an absolute energy.

    Returns
    -------
    Q : ndarray, complex
      shape (dim,dim,n,n) if non_abelian, n the number of orbitals
      shape (dim,dim) (trace over the subspace) otherwise
      with dim replaced by 3 for coordinates="cartesian"
    """
    _check_coordinates(coordinates)
    hm,orders,hkgen,scale,frac = _multicell_and_orders(h,gauge=gauge)
    occ_idxs,Qs = _qgt_batch(hm,orders,hkgen,[k],occ_idxs,non_abelian,
            degeneracy_tol,scale,frac)
    return _to_coordinates(h,Qs,coordinates)[0]


def berry_curvature_from_qgt(Q,non_abelian=False):
    """Berry curvature tensor (antisymmetric part) of a QGT array."""
    if non_abelian: return 1j*(Q - np.conjugate(np.swapaxes(Q,-1,-2)))
    return -2.*Q.imag


def quantum_metric_from_qgt(Q,non_abelian=False):
    """Quantum metric tensor (symmetric part) of a QGT array."""
    if non_abelian: return 0.5*(Q + np.conjugate(np.swapaxes(Q,-1,-2)))
    return Q.real


ZERO_TOL = 1e-12 # an eigenvalue within ZERO_TOL*scale of zero is at zero


def _count_below_zero(es,scale):
    """Number of eigenvalues below zero in each row of es, where an
    eigenvalue within ZERO_TOL*scale of zero is at zero and not below it:
    a band exactly at zero (the flat band of the Lieb lattice) comes out
    of the solver at +-1e-15 with a sign that depends on the rounding"""
    return np.sum(np.asarray(es)<-ZERO_TOL*scale,axis=-1)


def _default_subspace(es0,scale):
    """The default band subspace, the bands below zero (see
    _count_below_zero) at a reference k-point with the sorted eigenvalues
    es0: the first point of the path or mesh, Gamma for klist.kmesh. It is
    fixed once from there, instead of resolving "E<0" again at every
    k-point, which would change the shape and meaning of the subspace from
    one k-point to the next. es0 comes from the same diagonalization as
    the rest of the batch, so the reference point always passes its own
    check. The callers then check the subspace at every other k-point
    (_check_below_zero), which raises where the number of bands below zero
    differs from the one at the reference point: zero energy cuts a band
    there, the Hamiltonian is a metal, and the bands below zero do not
    form a subspace over the mesh. This is needed because the degeneracy
    check of _qgt_batch only sees bands that touch, and a band cut by zero
    energy can be isolated from all the others. For a band subspace of a
    metal, or of a model whose bands touch zero energy, pass occ_idxs
    explicitly: no check of the energies against zero is then made. A
    reference point with no band below zero is refused, since the tensor
    of an empty subspace is zero and says nothing; it is also what a band
    edge within ZERO_TOL of zero gives."""
    nocc = int(_count_below_zero(es0,scale))
    if nocc==0:
        raise ValueError("the default band subspace of the quantum geometric "
            "tensor is the bands below zero energy, and there is none at the "
            "first k-point (a band within %g of zero counts as at zero); "
            "shift the Fermi energy with h.shift_fermi() or pass occ_idxs"
            %(ZERO_TOL*scale))
    return np.arange(nocc)


def _check_below_zero(es,ks,nocc,scale):
    """Raise unless every k-point has nocc eigenvalues below zero, the
    number of bands of the default subspace (_default_subspace); es holds
    the sorted eigenvalues of the k-points ks, one row each"""
    counts = _count_below_zero(es,scale)
    bad = np.where(counts!=nocc)[0]
    if len(bad)==0: return
    i = bad[0]
    raise ValueError("the default band subspace of the quantum geometric "
        "tensor is the bands below zero energy, %d at the first k-point, "
        "but k=%s has %d: zero energy cuts a band, so this is a metal. "
        "Move the Fermi level into a gap with h.shift_fermi() or choose "
        "the bands with occ_idxs"
        % (nocc,[float(x) for x in np.round(ks[i],6)],counts[i]))


def _chunk_size(n,dim):
    """Number of k-points per batch in _qgt_over_kpoints, so that the
    batch's arrays -- Bloch matrices, eigenvectors, derivatives and the
    orbital-basis output, roughly (dim**2+2*dim+3) complex n x n matrices
    per k-point -- stay within _chunk_bytes. A fixed 256 k-points cost
    4.8 GB of peak memory at 400 orbitals."""
    per_k = 16*(dim*dim+2*dim+3)*n*n
    return int(max(1,min(256,_chunk_bytes//per_k)))


def _qgt_over_kpoints(hm,orders,hkgen,ks,occ_idxs,non_abelian,degeneracy_tol,
        scale,frac=None,chunk=None):
    """Shared core of quantum_geometric_tensor_path/_mesh: resolve
    occ_idxs once from the first k-point (see _default_subspace) and
    evaluate the QGT at every k in ks, reusing the same hm/orders/hkgen/
    scale/frac throughout. Returns (occ_idxs,Qs).

    The k-points go through _qgt_batch in chunks of `chunk` (by default
    sized from the number of orbitals, see _chunk_size), which bounds the
    memory of the per-k-point arrays without affecting the result. This
    used to be a serial per-k-point loop, because the non-Abelian tensor
    was returned in the band basis and a batched solver picks a different
    basis inside a degenerate multiplet; it is now returned in the orbital
    basis, where that choice drops out."""
    below_zero = occ_idxs is None # the first batch resolves the default
    if chunk is None: chunk = _chunk_size(hm.intra.shape[0],len(orders))
    Qs = []
    for i in range(0,len(ks),chunk):
        occ_idxs,Q = _qgt_batch(hm,orders,hkgen,ks[i:i+chunk],occ_idxs,
                non_abelian,degeneracy_tol,scale,frac,below_zero=below_zero)
        Qs.append(Q)
    return occ_idxs,np.concatenate(Qs,axis=0)


def quantum_geometric_tensor_path(h,kpath=None,nk=100,occ_idxs=None,
        non_abelian=False,degeneracy_tol=1e-8,gauge="atomic",
        coordinates="reduced"):
    """quantum_geometric_tensor_k evaluated along a k-path. Returns the
    path index, the quantum metric and the Berry curvature at each point,
    in the coordinates of quantum_geometric_tensor_k"""
    _check_coordinates(coordinates)
    hm,orders,hkgen,scale,frac = _multicell_and_orders(h,gauge=gauge)
    kpath = klist.get_kpath(h.geometry,kpath=kpath,nk=nk)
    occ_idxs,Qs = _qgt_over_kpoints(hm,orders,hkgen,kpath,occ_idxs,
            non_abelian,degeneracy_tol,scale,frac)
    Qs = _to_coordinates(h,Qs,coordinates)
    g = quantum_metric_from_qgt(Qs,non_abelian=non_abelian)
    omega = berry_curvature_from_qgt(Qs,non_abelian=non_abelian)
    inds = np.array(range(len(Qs)))
    return inds,g,omega


def quantum_geometric_tensor_mesh(h,nk=30,occ_idxs=None,non_abelian=False,
        degeneracy_tol=1e-8,gauge="atomic",coordinates="reduced"):
    """quantum_geometric_tensor_k evaluated on a uniform k-mesh of nk points
    per periodic direction, one number or one per direction. Returns the
    k-points, in reduced coordinates whatever the coordinates of the tensor, and the QGT at every point,
    e.g. for BZ integration or pointwise validation."""
    _check_coordinates(coordinates)
    hm,orders,hkgen,scale,frac = _multicell_and_orders(h,gauge=gauge)
    ks = klist.kmesh(h.dimensionality,nk=nk)
    occ_idxs,Qs = _qgt_over_kpoints(hm,orders,hkgen,ks,occ_idxs,
            non_abelian,degeneracy_tol,scale,frac)
    return ks,_to_coordinates(h,Qs,coordinates)


def chern_from_qgt(h,nk=30,occ_idxs=None,gauge="atomic"):
    """Chern number of the chosen band subspace (default: the E<0 bands,
    see quantum_geometric_tensor_k, which raises when zero energy cuts a
    band somewhere on the mesh), obtained by integrating the xy
    component of the Berry curvature that
    comes out of the sum-over-states quantum geometric tensor over a
    uniform BZ mesh: C = (1/2pi) sum_k Omega_xy(k) dkx dky. This offers an
    independent cross-check of quantum_geometric_tensor_k against
    topology.chern (Fukui-Hatsugai-Suzuki Wilson-loop method). Both gauges
    give the same Chern number, since the two Berry curvatures differ by
    the curl of a periodic function."""
    if h.dimensionality!=2: raise ValueError("the Chern number needs a "
        "two-dimensional Hamiltonian, and this one has dimensionality "
        +str(h.dimensionality))
    ks,Qs = quantum_geometric_tensor_mesh(h,nk=nk,occ_idxs=occ_idxs,
                non_abelian=False,gauge=gauge)
    omega_xy = berry_curvature_from_qgt(Qs,non_abelian=False)[:,0,1]
    dA = 1./len(ks) # reduced-coordinate area element (full BZ area = 1)
    return (np.sum(omega_xy)*dA/(2.*np.pi)).real
