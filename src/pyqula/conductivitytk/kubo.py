# Kubo-Greenwood optical conductivity of a periodic tight-binding
# Hamiltonian. The physics, the units and the sign conventions are
# documented in the public entry point, conductivity.py -- read that
# first; this module only holds the machinery.
import warnings
from .. import keywords
import numpy as np
from numba import jit, prange

from .. import algebra
from .. import current
from .. import gpu
from .. import klist
from .. import parallel
from ..check import require_hermitian
from ..temperaturetk.defaults import kubo_temperature
from ..temperaturetk.defaults import fermi_surface_temperature
from ..htk.eigenvectors import hk_matrix_batch, parallel_diagonalization
from ..htk.eigenvectors import bloch_on_gpu, peigvalsh_bloch
from ..kpointstk.bandsearch import closest_level
from ..topologytk.green import scaled_energy


_kbatch = 64 # k-points whose Bloch matrices are held in memory at once by
             # the batched loops below (same convention as ldos.py and
             # densitymatrix.py). It bounds the Bloch matrices and the
             # eigenvectors; what the k-sums of the grid conductivity
             # hold is bounded by their slabs, _slab_size
_slab_bytes = 2e8 # bytes of velocities and occupation weights held at once
                  # by the k-sums, see _mesh_sum


# k-points per direction at nk=None, for each dimensionality. The errors are
# the largest over several fillings of one-band and multiband lattices
_default_nk_weights = {1:200,2:40,3:40} # Drude and sum-rule weights
_default_nk_conductivity = {1:100,2:58,3:28} # optical conductivity. At
             # T = delta = 0.1 the error is below 0.1% for a metal with one
             # band at the Fermi level, and up to 2% in 2D and 3% in 3D of the
             # largest conductivity where bands touch there. The mesh of
             # 2D is not a multiple of 3, so K, the Dirac point of the
             # honeycomb lattice, is not one of its points


def _resolve_nk(h,nk,defaults):
    """nk, or if it is None the entry of defaults for the dimensionality of
    h. A dimensionality with no entry is refused later by _cell_factors"""
    if nk is None: return defaults.get(h.dimensionality,1)
    return nk


def conductivity_nk(h,nk=None):
    """The k-points per direction optical_conductivity uses for nk"""
    return _resolve_nk(h,nk,_default_nk_conductivity)


def frequencies_and_broadening(h,energies=None,delta=None):
    """The frequencies and the broadening delta of an optical response: the
    ones given, or by default 100 frequencies from 0 to 4 and delta=0.1, in
    units of the largest hopping of h, so that the default response does not
    depend on the unit of energy. With a hopping much smaller than another
    term this window can miss the response, and energies and delta have to
    be given"""
    if energies is None: energies = scaled_energy(h,np.linspace(0.,4.,100))
    if delta is None: delta = scaled_energy(h,0.1)
    return np.array(energies,dtype=np.float64),delta


def _setup(h):
    """Return everything that only depends on the Hamiltonian (not on k):
    a multicell copy hm of h, the derivative "orders" (one per periodic
    direction, in multicell.derivative's convention), the Bloch generator
    hkgen, the reduced->Cartesian Jacobian jac (see _velocities), the
    intracell bond vectors dr (see _bond_vectors), the unit cell volume
    and a characteristic hopping energy scale (used to make
    degeneracy_tol relative rather than absolute, as in topologytk/qgt.py).

    As in topologytk/qgt.py's _multicell_and_orders: get_multicell()
    returns a copy, so the caller's Hamiltonian is untouched, and every
    stored matrix is coerced to a plain dense numpy.ndarray because
    Hamiltonians built through get_supercell() keep their hoppings as the
    legacy numpy.matrix, whose "*" is a matrix product -- that would
    silently corrupt the elementwise algebra downstream -- and those made
    spinful with turn_spinful() keep them as scipy sparse matrices, which
    np.asarray would wrap into a useless object array. hkgen is built once here
    and reused at every k-point (rebuilding it per k-point does real setup
    work and is dramatically slower on a mesh sweep)."""
    hm = h.get_multicell() # a copy, modified below
    hm.intra = algebra.todense(hm.intra)
    for t in hm.hopping: t.m = algebra.todense(t.m)
    orders,jac,cellvol = _cell_factors(h)
    hkgen = hm.get_hk_gen() # build once, reuse at every k-point
    scale = max(np.max(np.abs(hm.intra)),
                max((np.max(np.abs(t.m)) for t in hm.hopping),default=0.0),
                1e-12) # characteristic hopping energy (floored, so that a
                       # Hamiltonian with vanishing hoppings still gets a
                       # small but nonzero scale)
    dr = _bond_vectors(h,hm.intra.shape[0])
    return hm,orders,hkgen,jac,dr,cellvol,scale


def _cell_factors(h):
    """The derivative orders (one per periodic direction), the
    reduced->Cartesian Jacobian jac[i,alpha] = a_i[alpha]/(2 pi) (see
    _velocities) and the unit cell volume"""
    dim = h.dimensionality
    g = h.geometry
    if dim==1:
        orders = [[1]]
        avecs = np.array([g.a1])
        cellvol = np.sqrt(g.a1.dot(g.a1)) # length of the unit cell
    elif dim==2:
        orders = [[1,0],[0,1]]
        avecs = np.array([g.a1,g.a2])
        cellvol = np.linalg.norm(np.cross(g.a1,g.a2)) # area of the unit cell
    elif dim==3:
        orders = [[1,0,0],[0,1,0],[0,0,1]]
        avecs = np.array([g.a1,g.a2,g.a3])
        cellvol = abs(np.dot(g.a1,np.cross(g.a2,g.a3))) # volume of the cell
    else: raise NotImplementedError(
        "the Kubo velocities are implemented for dimensionality 1, 2 or 3, "
        "got dimensionality "+str(dim))
    return orders,np.array(avecs)/(2.*np.pi),cellvol


def flat_axes(h):
    """The Cartesian axes along which h has no bond: every lattice vector
    of a periodic direction and every offset between two sites of the cell
    have a zero component there (z in a planar 2D cell, y and z in a
    straight chain). Every k-derivative of H along such an axis is exactly
    zero, and so is every response with an index on it. A buckled or
    multilayer cell has z offsets, so z is not flat there."""
    jac = _cell_factors(h)[1]
    r = np.array(h.geometry.r,dtype=np.float64)
    return [a for a in range(3)
            if not np.any(jac[:,a]!=0.) and not np.any(r[:,a]!=r[0,a])]


def nonflat_components(h,labels):
    """Positions in labels, a list of Cartesian index tuples such as
    (0,1,1), of the components with no index on a flat axis of h
    (flat_axes). The response of every other component is exactly zero"""
    flat = flat_axes(h)
    return [i for (i,lab) in enumerate(labels)
            if not any(a in flat for a in lab)]


def _bond_vectors(h,n):
    """Intracell bond vectors dr[alpha,i,j] = r_j[alpha] - r_i[alpha]
    between the orbitals of the unit cell, with r taken from the geometry
    (the standard tight-binding approximation of a position operator
    diagonal in the orbital basis). See _velocities for what they are for.

    pyqula orders the basis as (site,spin) -- and (site,spin,electron-hole)
    for Nambu -- with the site index slowest, so the site positions simply
    repeat n/len(geometry.r) times. Nambu Hamiltonians are rejected: there
    the charge vertex is not the identity (the hole block carries the
    opposite charge), so the current operator is not i[H,r] and this
    module's formula does not apply as written."""
    rr = _orbital_positions(h,n)
    return np.array([rr[None,:,a]-rr[:,None,a] for a in range(3)])


def _orbital_positions(h,n):
    """Position of every orbital, (n,3), see _bond_vectors"""
    if h.has_eh: raise NotImplementedError(
        "optical conductivity is not implemented for Nambu (superconducting) "
        "Hamiltonians: the charge current operator there is not i[H,r]")
    require_hermitian(h,"the response of the current")
    r = np.array(h.geometry.r)
    nsites = len(r)
    if n%nsites!=0: raise ValueError(
        "Hamiltonian dimension is not a multiple of the number of sites")
    return np.repeat(r,n//nsites,axis=0) # one position per orbital


def _hopping_arrays(hm):
    """Stack the multicell hoppings of hm into a single (nhop,n,n) tensor
    and their lattice vectors into a (nhop,3) array. Purely a
    rearrangement, done once per calculation, so that every k-derivative
    of H can be built for a whole batch of k-points with one einsum over
    the Bloch phases (see _derivative_batch) instead of with a Python
    loop over the hoppings at every single k-point."""
    n = hm.intra.shape[0]
    nhop = len(hm.hopping)
    tms = np.zeros((nhop,n,n),dtype=np.complex128)
    dirs = np.zeros((nhop,3),dtype=np.float64)
    for i in range(nhop): # loop over the stored hoppings
        tms[i] = hm.hopping[i].m
        dirs[i] = hm.hopping[i].dir
    return tms,dirs


def _bloch_phases(dirs,ks):
    """exp(2 pi i R.k) for every hopping lattice vector R (the rows of
    dirs) and every k-point of ks, as a (nk,nhop) array. This is the only
    k-dependent ingredient of any k-derivative of H (see
    _derivative_batch)."""
    return np.exp(2j*np.pi*(np.array(ks,dtype=np.float64)@dirs.T))


def _derivative_batch(tms,dirs,ph,order):
    """Reduced-coordinate derivative dH/dk_i...dk_j (order in
    multicell.derivative's convention) on a whole stack of k-points at
    once: the batched equivalent of current.hk_derivative, with exactly
    its normalization, the factor 2*pi per derivative order included.
    Returns a (nk,n,n) array.

    Every hopping enters H(k) as t exp(2 pi i R.k), so differentiating it
    order[i] times with respect to k_i just multiplies it by the
    k-independent prefactor (2 pi i R_i)^order[i] -- which is therefore
    folded in once for the whole mesh rather than rebuilt at every
    k-point. The intracell block carries no Bloch phase and so does not
    contribute, exactly as in current.derivative."""
    pref = np.full(len(dirs),(2.*np.pi)**sum(order),dtype=np.complex128)
    for i in range(len(order)): # one factor per periodic direction
        if order[i]!=0: pref = pref*(dirs[:,i]*1j)**order[i]
    return np.einsum("kh,h,hnm->knm",ph,pref,tms,optimize=True)


def _velocities_batch(orders,jac,dr,hks,dhs):
    """Cartesian velocity operators v[k,alpha] on a whole stack of
    k-points at once, from the stacked Bloch Hamiltonians hks (nk,n,n)
    and the stacked reduced-coordinate derivatives dhs (one (nk,n,n)
    array per periodic direction, from _derivative_batch). The physics,
    the Jacobian and the intracell-bond term are documented in
    _velocities, the single-k reference implementation."""
    nk,n = hks.shape[0],hks.shape[1]
    v = np.zeros((nk,3,n,n),dtype=np.complex128)
    for alpha in range(3): # loop over Cartesian directions
        for i in range(len(orders)): # loop over periodic directions
            v[:,alpha] = v[:,alpha] + jac[i,alpha]*dhs[i]
        v[:,alpha] = v[:,alpha] + 1j*hks*dr[alpha] # intracell bonds
    return v


def _second_derivatives_batch(orders,jac,dr,hks,tms,dirs,ph):
    """Cartesian second derivatives d2H/dK_a dK_b on a whole stack of
    k-points at once, as a 3x3 nested list of (nk,n,n) arrays. The
    (a,b) and (b,a) entries are literally the same array, since the
    tensor is symmetric. See _second_derivatives, the single-k reference
    implementation, for the physics."""
    dim = len(orders)
    # reduced-coordinate first and second derivatives, whole batch at once
    d1 = [_derivative_batch(tms,dirs,ph,o) for o in orders]
    d2 = [[None for j in range(dim)] for i in range(dim)]
    for i in range(dim):
        for j in range(i,dim):
            order = [orders[i][d]+orders[j][d] for d in range(dim)]
            d2[i][j] = _derivative_batch(tms,dirs,ph,order)
            d2[j][i] = d2[i][j] # symmetric in (i,j)
    # Cartesian lattice-gauge derivatives, one per Cartesian direction
    dK = [sum(jac[i,a]*d1[i] for i in range(dim)) for a in range(3)]
    out = [[None for b in range(3)] for a in range(3)]
    for a in range(3):
        for b in range(a,3):
            m = sum(jac[i,a]*jac[j,b]*d2[i][j]
                    for i in range(dim) for j in range(dim))
            out[a][b] = m + 1j*dK[a]*dr[b] + 1j*dK[b]*dr[a] - hks*dr[a]*dr[b]
            out[b][a] = out[a][b] # symmetric in (a,b)
    return out


def _velocities(hm,orders,jac,dr,hk,k):
    """Cartesian velocity operators v_alpha = i[H,r_alpha] (alpha = x,y,z)
    of the Bloch Hamiltonian at the reduced-coordinate k-point k, with
    hbar = 1 (so v carries units of energy times length).

    Two ingredients, both necessary:

    1) current.hk_derivative gives dH/dk_i with respect to the *reduced*
    (crystal) coordinate k_i -- it is the shared, correctly-normalized
    wrapper around multicell.derivative, whose raw output is short by a
    factor 2*pi per derivative order (see its docstring; derivative()
    itself must not be touched, other callers compensate locally). Since
    the Bloch phase is exp(2 pi i k.R) with R = sum_i R_i a_i, the crystal
    momentum is K = sum_i k_i b_i with a_i.b_j = 2 pi delta_ij, so
    k_i = a_i.K/(2 pi) and the chain rule gives

        dH/dK_alpha = sum_i (a_i[alpha]/(2 pi)) dH/dk_i = sum_i jac[i,alpha] dH/dk_i

    which is what jac (from _setup) encodes.

    2) pyqula builds H(k) in the "lattice" (Wannier90 convention I) gauge,
    where the Bloch phase carries only the lattice vector R and not the
    intracell offset r_j - r_i. dH/dK is therefore *not* the velocity: it
    misses every intracell bond, so e.g. on the honeycomb lattice (whose
    two sites sit at +-x/2) it would leave the x direction with only two
    of the three nearest-neighbour bonds and break the C3 symmetry of the
    answer, giving sigma_xx != sigma_yy. The Peierls substitution
    t_ij -> t_ij exp(i A.d_ij) with the *full* bond vector d_ij = R + r_j
    - r_i gives the correct current operator, and the missing piece is
    exactly a commutator with the (diagonal) position operator:

        v_alpha = dH/dK_alpha + i [H(k), r_alpha] ,

    elementwise i H_ij (r_j - r_i)_alpha, i.e. 1j*hk*dr[alpha] here. This
    is Wannier90/PythTB's "atomic" gauge (convention II) for the velocity
    matrix elements, evaluated in pyqula's lattice-gauge eigenbasis, which
    is legitimate because the two gauges differ by the diagonal unitary
    exp(-i K.r_j) that relates the two Hamiltonians. The correction does
    not touch the diagonal (band velocity) elements -- <n|[H,r]|n> = 0 --
    so it leaves the Drude weight alone and only changes the interband
    (optical) matrix elements.

    The normalization of the whole chain is pinned by analytic benchmarks
    in tests/conductivity: the 1D chain (dE/dK = -2 t sin K, f-sum-rule
    weight 2|t|/pi at half filling) and the universal optical conductivity
    of graphene, pi e^2/(4 h) per spin.

    This is the single-k reference implementation, kept because
    operators.get_velocity needs the velocity at one given k-point and
    because it is the independent code path the tests check the batched
    twin against; the mesh sweeps here go through _velocities_batch."""
    dhs = [current.hk_derivative(hm,k,order=o) for o in orders]
    n = hk.shape[0]
    v = np.zeros((3,n,n),dtype=np.complex128)
    for alpha in range(3): # loop over Cartesian directions
        for i in range(len(orders)): # loop over periodic directions
            v[alpha] = v[alpha] + jac[i,alpha]*dhs[i]
        v[alpha] = v[alpha] + 1j*hk*dr[alpha] # intracell bonds
    return v


def _second_derivatives(hm,orders,jac,dr,hk,k):
    """Cartesian second derivatives d2H/dK_a dK_b of the Peierls-coupled
    Hamiltonian, i.e. the inverse effective mass operator that enters the
    f-sum rule (see sum_rule_weight). Applying the same "full bond vector"
    rule twice (see _velocities: the velocity multiplies every hopping by
    i*d_ij, so the second derivative multiplies it by -d_ij d_ij) gives

      d2H/dK_a dK_b = d2H/dK_a dK_b|lattice + i (dH/dK_a) o dr_b
                      + i (dH/dK_b) o dr_a - H o dr_a o dr_b

    with "o" an elementwise (Hadamard) product. Returns a 3x3 nested list
    of matrices. Single-k reference implementation, as _velocities is;
    sum_rule_weight itself uses _second_derivatives_batch."""
    dim = len(orders)
    # reduced-coordinate first and second derivatives
    d1 = [current.hk_derivative(hm,k,order=o) for o in orders]
    d2 = [[None for j in range(dim)] for i in range(dim)]
    for i in range(dim):
        for j in range(i,dim):
            order = [orders[i][d]+orders[j][d] for d in range(dim)]
            d2[i][j] = current.hk_derivative(hm,k,order=order)
            d2[j][i] = d2[i][j] # symmetric in (i,j)
    # Cartesian lattice-gauge derivatives, one per Cartesian direction
    dK = [sum(jac[i,a]*d1[i] for i in range(dim)) for a in range(3)]
    out = [[None for b in range(3)] for a in range(3)]
    for a in range(3):
        for b in range(3):
            m = sum(jac[i,a]*jac[j,b]*d2[i][j]
                    for i in range(dim) for j in range(dim))
            out[a][b] = m + 1j*dK[a]*dr[b] + 1j*dK[b]*dr[a] - hk*dr[a]*dr[b]
    return out


def _kmesh(h,nk):
    """Uniform Gamma-centered k-mesh of the Brillouin zone. nk is the
    number of points *per periodic direction*, so a 2D mesh holds nk*nk
    points."""
    return klist.kmesh(h.dimensionality,nk=nk)


def _hk(hkgen,k):
    """Bloch Hamiltonian at k, as a plain dense array (the elementwise
    products in _velocities require an ndarray, not a sparse matrix or the
    legacy numpy.matrix)"""
    return np.asarray(algebra.todense(hkgen(k)))


def gapless_limit(h):
    """The largest distance of a level to the Fermi level that counts as no
    gap, 1e-6 times the energy scale of h"""
    return 1e-6*_setup(h)[6]


def _bands_and_velocities(h,ks,setup=None,T=None,bands=None):
    """Diagonalize H(k) on every k-point of ks and rotate the Cartesian
    velocity operators into the instantaneous eigenbasis. Returns the band
    energies es[k,n], the velocity matrix elements vs[k,alpha,n,m] =
    <n|v_alpha|m>, the unit cell volume and the Hamiltonian's energy
    scale.

    The whole mesh is processed in batches of _kbatch k-points: the Bloch
    matrices are stacked with hk_matrix_batch and diagonalized by one
    thread-parallel numba kernel, the derivatives of H come out of a
    single einsum over the Bloch phases, and the rotation into the
    eigenbasis is one batched matmul -- instead of one LAPACK call, one
    Python loop over every hopping and six (n,n) matmuls per k-point.

    The eigenbasis this returns is *not* the one scipy's algebra.eigh
    would return: numba's eigh picks different eigenvector phases and a
    different basis inside a degenerate multiplet, so the individual
    matrix elements vs differ by O(1) between the two. Every consumer
    below is built to be invariant under exactly that freedom (see
    _response_weights and _weight_sums), and the invariance is checked
    directly in tests/conductivity/test_kubo_batched_paths.py -- the
    physical output is what must agree, never vs itself.

    setup, if given, is the tuple (_setup(h), _hopping_arrays(...)) built
    once by a caller that diagonalizes many small sets of k-points (the
    quantics path of kubosimplex.py), so that it is not rebuilt per call.

    bands, if given, is the dostk.bandsectors.BandSectors of h, and the
    bands are then ordered by energy inside each of its sectors, one sector
    after the other, for the consumers that interpolate them in k.

    With a temperature T the diamagnetic weight of these k-points, the 3x3
    matrix W of _slab_weights, is returned as a fifth element."""
    if setup is None:
        hm,orders,hkgen,jac,dr,cellvol,scale = _setup(h)
        tms,dirs = _hopping_arrays(hm) # hoppings, stacked once for the mesh
    else: (hm,orders,hkgen,jac,dr,cellvol,scale),(tms,dirs) = setup
    nk = len(ks)
    n = hm.intra.shape[0]
    es = np.zeros((nk,n),dtype=np.float64)
    vs = np.zeros((nk,3,n,n),dtype=np.complex128)
    W = np.zeros((3,3),dtype=np.float64)
    for i0 in range(0,nk,_kbatch): # loop over batches of k-points
        kb = ks[i0:i0+_kbatch]
        i1 = i0 + len(kb)
        hks = hk_matrix_batch(hkgen,kb) # H(k) for the batch, densified
        if bands is None: eb,wb = parallel_diagonalization(hks) # batched
        else: eb,wb = bands.diagonalize(kb) # sector by sector
        ph = _bloch_phases(dirs,kb) # Bloch phases of the batch
        dhs = [_derivative_batch(tms,dirs,ph,o) for o in orders]
        v = _velocities_batch(orders,jac,dr,hks,dhs)
        wc = np.conjugate(wb).transpose(0,2,1) # the bras <n|, every k-point
        es[i0:i1] = eb
        for alpha in range(3): # one Cartesian slice at a time
            vs[i0:i1,alpha] = wc@v[:,alpha]@wb # <n|v_alpha|m>
        if T is None: continue
        d2 = _second_derivatives_batch(orders,jac,dr,hks,tms,dirs,ph)
        # sum_n f_n <n|d2H/dK_a dK_b|n>, the trace with the density matrix
        rhot = (np.conjugate(wb)*_fermi(eb,T)[:,None,:])@wb.transpose(0,2,1)
        for a in range(3):
            for b in range(3): W[a,b] += np.sum(d2[a][b]*rhot).real
    if T is None: return es,vs,cellvol,scale
    return es,vs,cellvol,scale,W


def _fermi(es,T):
    """Fermi occupations at temperature T. The chemical potential is
    always zero in pyqula (use h.shift_fermi to move the Fermi level).
    T<=0 gives the sharp zero-temperature step."""
    if T<=0.: return np.where(es<0.,1.,0.)
    return 1./(1.+np.exp(np.clip(es/T,-500.,500.)))


def _minus_dfermi(es,T):
    """-df/dE, the (normalized) thermal weight of the Fermi surface. At
    T<=0 this is a Dirac delta, which cannot be represented on a discrete
    k-mesh, so it is returned as zero -- i.e. the intraband/Drude channel
    silently vanishes at exactly T=0 and a positive temperature is
    required for it (see conductivity.optical_conductivity)."""
    if T<=0.: return np.zeros(es.shape)
    f = _fermi(es,T)
    return f*(1.-f)/T


def _response_weights(es,T,tol,intraband=True,interband=True):
    """Occupation weights of the Kubo formula, ratio[k,n,m], together with
    the transition energies dE[k,n,m] = E_m - E_n.

    ratio is (f_n - f_m)/(E_m - E_n), the factor that multiplies
    v^a_nm v^b_mn / (omega + i delta - (E_m - E_n)) in the Kubo formula.
    Its m -> n limit is -df/dE(E_n), which is exactly the intraband/Drude
    channel: computing the degenerate (|E_m - E_n| < tol) entries with that
    limit rather than with the raw quotient is what lets a single sum over
    *all* band pairs cover the interband and the Drude term at once, and
    is also what keeps a (near-)degenerate multiplet -- a spin-degenerate
    pair, a band crossing -- from blowing up on 0/0. intraband/interband
    switch the two families of terms on and off independently."""
    f = _fermi(es,T)
    dE = es[:,None,:] - es[:,:,None] # dE[k,n,m] = E_m - E_n
    df = f[:,:,None] - f[:,None,:] # df[k,n,m] = f_n - f_m
    small = np.abs(dE)<tol # (near-)degenerate pairs, including n==m
    safe = np.where(small,1.,dE) # avoid a 0/0 warning on the small entries
    fp = np.broadcast_to(_minus_dfermi(es,T)[:,:,None],dE.shape)
    ratio = np.where(small,fp,df/safe)
    if not intraband: ratio = np.where(small,0.,ratio)
    if not interband: ratio = np.where(small,ratio,0.)
    return ratio,dE


@jit(nopython=True,parallel=True,cache=True)
def _sigma_jit(dE,ratio,vs,omegas,delta):
    """Sum of the Kubo-Greenwood formula over k-points and band pairs, for
    every frequency and every Cartesian pair (a,b). The k-sum is *not*
    normalized here (the caller divides by nk times the cell volume) and
    the overall factor i is applied at the end.

    The parallel loop runs over frequencies rather than over k-points so
    that each thread owns one output slice out[iw] -- no reduction and no
    race, and no (nk,nomega,3,3) temporary, which would dominate the
    memory footprint on a fine mesh.

    This is the direct form of the sum, which redoes every product of
    velocities at every frequency. The mesh sums use _sigma_sum, which
    gives the same result faster; this one is kept as its reference in
    tests/conductivity."""
    nk = dE.shape[0]
    n = dE.shape[1]
    nw = omegas.shape[0]
    out = np.zeros((nw,3,3),dtype=np.complex128)
    for iw in prange(nw): # parallel loop over frequencies
        acc = np.zeros((3,3),dtype=np.complex128)
        w = omegas[iw]
        for ik in range(nk): # loop over k-points
            for i in range(n): # loop over bands
                for j in range(n): # loop over bands
                    r = ratio[ik,i,j]
                    if r==0.: continue # switched off or unoccupied pair
                    pref = r/(w + 1j*delta - dE[ik,i,j])
                    for a in range(3): # Cartesian component
                        va = vs[ik,a,i,j] # <i|v_a|j>
                        if va==0.: continue
                        for b in range(3): # Cartesian component
                            acc[a,b] = acc[a,b] + pref*va*vs[ik,b,j,i]
        out[iw] = acc
    return 1j*out


def _sigma_sum(dE,ratio,vs,omegas,delta):
    """The same sum as _sigma_jit, with the same arguments and output,
    but with the work that does not depend on the frequency done once.

    The numerators M[p,ab] = ratio_nm v^a_nm v^b_mn are built a single
    time, only for the band pairs p = (k,n,m) with ratio != 0 and only for
    the Cartesian axes where the velocity is not identically zero (x and y
    in a planar 2D cell, x in a straight chain). The loop over frequencies
    is then a contiguous sum over p of M[p]/(w + i delta - dE[p])
    (_sigma_pairs_jit). The components with an inactive axis are exactly
    zero, as in _sigma_jit."""
    nw = len(omegas)
    act = [a for a in range(3) if np.any(vs[:,a]!=0.)] # nonzero velocities
    comps = [(a,b) for a in act for b in act]
    out = np.zeros((nw,3,3),dtype=np.complex128)
    if not comps: return out
    comps = np.array(comps,dtype=np.int64)
    npair = np.count_nonzero(ratio) # the pairs that contribute
    dEp,Mp = _numerators_jit(dE,ratio,vs,comps,npair)
    s = _sigma_pairs_jit(dEp,Mp,np.asarray(omegas,dtype=np.float64),delta)
    for (c,(a,b)) in enumerate(comps): out[:,a,b] = s[:,c]
    return out


@jit(nopython=True,cache=True)
def _numerators_jit(dE,ratio,vs,comps,npair):
    """The transition energies dEp[p] and the numerators Mp[p,c] =
    ratio_nm v^a_nm v^b_mn, (a,b) = comps[c], of the npair band pairs
    p = (k,n,m) with ratio != 0, in the order of the mesh, see _sigma_sum"""
    nk = dE.shape[0]
    n = dE.shape[1]
    nc = comps.shape[0]
    dEp = np.empty(npair,dtype=np.float64)
    Mp = np.empty((npair,nc),dtype=np.complex128)
    p = 0
    for ik in range(nk): # loop over k-points
        for i in range(n): # loop over bands
            for j in range(n): # loop over bands
                r = ratio[ik,i,j]
                if r==0.: continue # switched off or unoccupied pair
                dEp[p] = dE[ik,i,j]
                for c in range(nc):
                    Mp[p,c] = r*vs[ik,comps[c,0],i,j]*vs[ik,comps[c,1],j,i]
                p += 1
    return dEp,Mp


@jit(nopython=True,parallel=True,cache=True)
def _sigma_pairs_jit(dEp,Mp,omegas,delta):
    """i sum_p Mp[p,c]/(w + i delta - dEp[p]) for every frequency w and
    every column c, see _sigma_sum. The resolvent is written in real
    arithmetic, (x - i delta)/(x^2 + delta^2) with x = w - dE, which
    avoids a complex division per term. As in _sigma_jit the parallel loop
    runs over frequencies, so each thread owns its output row."""
    npair = dEp.shape[0]
    nc = Mp.shape[1]
    nw = omegas.shape[0]
    d2 = delta*delta
    out = np.zeros((nw,nc),dtype=np.complex128)
    for iw in prange(nw): # parallel loop over frequencies
        w = omegas[iw]
        acc = np.zeros(nc,dtype=np.complex128)
        for p in range(npair): # loop over the contributing band pairs
            x = w - dEp[p]
            inv = 1./(x*x + d2)
            g = complex(x*inv,-delta*inv) # 1/(w + i delta - dE)
            for c in range(nc): acc[c] += g*Mp[p,c]
        out[iw] = acc
    return 1j*out


def _slab_size(n):
    """k-points per slab of the mesh sums with n bands: the velocities
    (48 n^2 bytes per k-point), the occupation weights with their
    temporaries (about 41 n^2) and the numerators of _sigma_sum (up to
    152 n^2, nine components in 3D) of one slab fit in _slab_bytes, with
    a margin, but a slab is never
    smaller than one batch of the diagonalization, _kbatch, which holds as
    much per k-point already and keeps the threads of the batched eigh
    busy"""
    return max(_kbatch,int(_slab_bytes//(300.*n*n)))


def _mesh_sum(h,ks,window,degeneracy_tol,term,T=None):
    """sum over the k-points ks of term(es,vs,scale,W), with es and vs the
    bands and velocity matrix elements of a slab of ks, scale the
    energy scale of h and W the diamagnetic weight of the slab at the
    temperature T (_bands_and_velocities, None with no T or with a band
    window), together with the cell volume. The sum is linear in
    k, so it is added up one slab at a time, and the memory does not grow
    with the mesh beyond the k-points themselves (24 bytes each).

    With a band window the range of bands is fixed on the whole mesh
    (kubowindow.py), so the bands and velocities of the window are found
    on the whole mesh first, nw^2 per k-point, and only the sum runs by
    slabs."""
    if window is not None:
        esw,vsw,cellvol,scale = mesh_bands(h,ks,window,degeneracy_tol)
        size = _slab_size(esw.shape[1])
        slabs = ((esw[i:i+size],vsw[i:i+size],None)
                for i in range(0,len(ks),size))
    else:
        setup = _setup(h)
        setup = (setup,_hopping_arrays(setup[0]))
        cellvol,scale = setup[0][5],setup[0][6]
        size = _slab_size(setup[0][0].intra.shape[0])
        def slab(kb): # with the weight if there is a temperature
            out = _bands_and_velocities(h,kb,setup=setup,T=T)
            return out[0],out[1],None if T is None else out[4]
        slabs = (slab(ks[i:i+size]) for i in range(0,len(ks),size))
    out = 0.
    for es,vs,W in slabs: # one slab at a time
        out = out + term(es,vs,scale,W)
        del es,vs # freed before the next slab is built
    return out,cellvol


def _sigma_grid(h,energies,nk,T,delta,intraband,interband,degeneracy_tol,
        tolerance=None,window=None):
    """Optical conductivity tensor as a plain sum over the uniform mesh"""
    return _sigma_grid_channels(h,energies,nk,T,delta,
            [(intraband,interband)],degeneracy_tol,window=window)[0]


def _sigma_grid_channels(h,energies,nk,T,delta,channels,degeneracy_tol,
        window=None,bands=False):
    """The grid conductivity for every (intraband,interband) switch pair of
    channels, as an array (len(channels),len(energies),3,3), from one
    diagonalization of the mesh.

    The interband part is the sum of the Kubo formula, and the intraband one
    is i D/(w + i delta), with D the Drude weight of the same mesh from the
    f-sum rule, _drude_from_weights. The sum over the Fermi surface converges
    slowly with the mesh, and here the total weight is the one of the sum
    rule on any mesh, up to the correction of a mesh that is too coarse. A
    band window does not have all the occupied states, and there D is the sum
    over the Fermi surface.

    With bands=True the bands on the mesh and the search for a gap of
    _drude_from_weights are returned too, as (None,None) with a window"""
    ks = _kmesh(h,nk)
    intra = any(channel[0] for channel in channels)
    out = None
    if window is None and gpu.get_gpu(): # the whole sum on the device
        out = _sums_device(h,ks,energies,T,delta,degeneracy_tol)
    if out is None:
        out = _sums_host(h,ks,energies,T,delta,intra,degeneracy_tol,window)
    inter,(W,I,F),es,cellvol = out
    level = None
    if not intra: D = np.zeros((3,3))
    elif window is None: D,level = _drude_from_weights(h,nk,W,I,F,es)
    else:
        D = F
        warn_zero_temperature(es,T)
    drude = _drude_response(D,energies,delta)
    sigma = np.array([float(a)*drude + float(b)*inter for (a,b) in channels])
    sigma = sigma/(len(ks)*cellvol) # (1/V) sum_k, with V = N_k * V_cell
    if bands: return sigma,((es,level) if window is None else (None,None))
    return sigma


def warn_zero_temperature(es,T):
    """Warn when the Drude term is a sum over the Fermi surface, which is
    zero at T = 0, and the bands es, one row per k-point, are those of a
    metal"""
    filled = np.sum(es<0.,axis=1) # filled bands at each k-point
    if T>0. or np.all(filled==filled[0]): return
    warnings.warn("with a band window or integration='qtci' the Drude term "
        "is a sum over the Fermi surface of width T, so at T=0 this metal has "
        "none; use a finite T, or integration='grid' without a window")


def _drude_response(D,energies,delta):
    """The intraband conductivity i D/(w + i delta) at every frequency, zero
    for the components with no weight. With a weight it is infinite at
    w = delta = 0, and this is refused"""
    if delta==0. and np.any(D!=0.) and np.any(energies==0.):
        raise ValueError("the conductivity of a metal is infinite at zero "
                "frequency with delta=0; use delta>0, or intraband=False "
                "for the interband part alone")
    out = np.zeros((len(energies),3,3),dtype=np.complex128)
    a = D!=0.
    out[:,a] = 1j*D[a][None,:]/(energies + 1j*delta)[:,None]
    return out


def _sums_host(h,ks,energies,T,delta,intra,degeneracy_tol,window):
    """The interband Kubo sum over the k-points ks, (len(energies),3,3), the
    weights W, I and F of _slab_weights (zero without the intraband part), not
    normalized, the bands and the volume of the cell"""
    weights = np.zeros((3,3,3))
    bands = []
    def term(es,vs,scale,W): # the sums over the k-points of a slab
        parallel.set_num_threads() # set the number of threads for numba
        tol = degeneracy_tol*scale
        bands.append(es)
        if intra:
            weights[:] += _slab_weights(es,vs,
                    np.zeros((3,3)) if W is None else W,T,tol)
        ratio,dE = _response_weights(es,T,tol,intraband=False)
        return _sigma_sum(dE,ratio,vs,energies,delta)
    inter,cellvol = _mesh_sum(h,ks,window,degeneracy_tol,term,
            T=T if intra else None)
    return inter,weights,np.concatenate(bands),cellvol


def _sums_device(h,ks,energies,T,delta,degeneracy_tol):
    """_sums_host under pyqula.gpu.set_gpu(True): the Bloch sum,
    the velocities, the eigensolve, the matrix elements and the sum over
    frequencies in one jit per chunk of the k-mesh (kubojax.py), so that
    only the finished sums and the bands come back. None when the device
    route does not apply, a generator without bloch_data (a sparse
    Hamiltonian) or a cell below eigenvectors.gpu_min_dimension, and the
    caller then takes the CPU route"""
    hm,orders,hkgen,jac,dr,cellvol,scale = _setup(h)
    data = bloch_on_gpu(hkgen) # the hoppings of H(k), if worth the device
    if data is None: return None
    from . import kubojax
    tms,dirs = _hopping_arrays(hm) # the hoppings of the velocities
    out = kubojax.kubo_sums(data[0],data[1],tms,dirs,jac,dr,ks,
            energies,delta,T,degeneracy_tol*scale)
    return None if out is None else (*out,cellvol)


def mesh_bands(h,ks,window,degeneracy_tol):
    """Bands and velocity matrix elements on the k-points ks: all the
    bands if window is None, else those of the band window
    (kubowindow.py)"""
    if window is None: return _bands_and_velocities(h,ks)
    from . import kubowindow
    es,vs,cellvol,scale,_ = kubowindow.bands_and_velocities(h,ks,window,
            tol_rel=degeneracy_tol)
    return es,vs,cellvol,scale


def _sigma_triangle(h,energies,nk,T,delta,intraband,interband,
        degeneracy_tol,tolerance=None,window=None):
    """The interband part with the simplices, and the Drude term, which has
    no transition energy to interpolate, from the grid"""
    from . import kubosimplex
    sigma = np.zeros((len(energies),3,3),dtype=np.complex128)
    if interband:
        sigma = sigma + kubosimplex.sigma_triangle(h,energies,nk,T,delta,
                degeneracy_tol,window=window)
    if intraband:
        sigma = sigma + _sigma_grid(h,energies,nk,T,delta,True,False,
                degeneracy_tol,window=window)
    return sigma


def _sigma_qtci(h,energies,nk,T,delta,intraband,interband,degeneracy_tol,
        tolerance=1e-6,window=None):
    if h.dimensionality==3: raise NotImplementedError(
        "integration='qtci' of the optical conductivity is not implemented "
        "in 3D; use integration='triangle' (tetrahedra) or 'grid'")
    from . import kubosimplex
    if intraband and T==0.: # on the coarse scan
        warn_zero_temperature(peigvalsh_bloch(h.get_hk_gen(),_kmesh(h,32)),T)
    return kubosimplex.sigma_qtci(h,energies,nk,T,delta,intraband,
            interband,degeneracy_tol,tolerance=tolerance,window=window)


_integrations = {
    "grid": _sigma_grid, # plain sum over the mesh
    "triangle": _sigma_triangle, # exact resolvent over linear simplices
    "qtci": _sigma_qtci, # the same on a quantics-interpolated fine mesh
    }


def get_integration_names():
    """Accepted values of integration= in optical_conductivity"""
    return list(_integrations)


def optical_conductivity(h,energies=None,nk=None,T=None,delta=None,
        intraband=True,interband=True,component=None,degeneracy_tol=1e-6,
        integration="grid",tolerance=1e-6,ewindow=None,nv=None,nc=None):
    """Kubo-Greenwood optical conductivity tensor, see
    conductivity.optical_conductivity for the documentation."""
    nk = conductivity_nk(h,nk)
    window,integration,energies,T,delta = _arguments(h,energies,T,delta,
            integration,ewindow,nv,nc)
    sigma = _integrations[integration](h,energies,nk,T,delta,intraband,
            interband,degeneracy_tol,tolerance=tolerance,window=window)
    if component is not None:
        return energies,sigma[:,_index(component[0]),_index(component[1])]
    return energies,sigma


def _arguments(h,energies,T,delta,integration,ewindow,nv,nc):
    """The band window, the integration name, the frequencies, the
    temperature and the broadening of optical_conductivity, checked and with
    their defaults"""
    from .kubowindow import get_window
    window = get_window(ewindow=ewindow,nv=nv,nc=nc)
    integration = keywords.canonical(integration,_integrations) # any case
    if integration not in _integrations:
        raise ValueError("unknown integration '"+str(integration)+"' for "
          +"the optical conductivity; it must be one of "
          +str(get_integration_names()))
    energies,delta = frequencies_and_broadening(h,energies,delta)
    T = kubo_temperature(T,delta) # T=None is T=delta
    return window,integration,energies,T,delta


def optical_conductivity_parts(h,energies=None,nk=None,T=None,delta=None,
        degeneracy_tol=1e-6,integration="grid",tolerance=1e-6,ewindow=None,
        nv=None,nc=None,bands=False):
    """The interband and the intraband parts of optical_conductivity,
    returned as (energies, sigma_inter, sigma_intra), each of shape
    (len(energies),3,3), with the same keywords. With integration="grid"
    both come from one diagonalization of the mesh; the other integrations
    compute the two parts one after the other. With bands=True the pair of
    _sigma_grid_channels comes fourth, the bands on the mesh and the search
    for a gap, (None,None) for the other integrations"""
    nk = conductivity_nk(h,nk)
    window,integration,energies,T,delta = _arguments(h,energies,T,delta,
            integration,ewindow,nv,nc)
    channels = [(False,True),(True,False)] # interband, intraband
    known = (None,None)
    if integration=="grid":
        (inter,intra),known = _sigma_grid_channels(h,energies,nk,T,delta,
                channels,degeneracy_tol,window=window,bands=True)
    else:
        inter,intra = [_integrations[integration](h,energies,nk,T,delta,
                ia,ie,degeneracy_tol,tolerance=tolerance,window=window)
                for (ia,ie) in channels]
    if bands: return energies,inter,intra,known
    return energies,inter,intra


def _index(c):
    """Cartesian index of a component label ("x", "y" or "z")"""
    d = {"x":0,"y":1,"z":2}
    if c not in d: raise ValueError("Unknown Cartesian component "+str(c))
    return d[c]


def drude_weight(h,nk=None,T=None,degeneracy_tol=1e-6):
    """Drude (intraband) weight tensor, see conductivity.drude_weight"""
    T = fermi_surface_temperature(T,h) # the default follows the hopping
    nk = _resolve_nk(h,nk,_default_nk_weights)
    return _drude_from_weights(h,nk,*_weight_sums(h,nk,T,degeneracy_tol))[0]


def sum_rule_weight(h,nk=None,T=None):
    """Diamagnetic (inverse effective mass) weight tensor, see
    conductivity.sum_rule_weight"""
    T = fermi_surface_temperature(T,h) # the default follows the hopping
    nk = _resolve_nk(h,nk,_default_nk_weights)
    return _weight_sums(h,nk,T)[0]


def _weight_sums(h,nk,T,degeneracy_tol=1e-6):
    """The sums W, I and F of _slab_weights over the k-mesh, divided by the
    volume, and the bands on the mesh, one row per k-point"""
    ks = _kmesh(h,nk)
    bands = []
    def term(es,vs,scale,W): # the sums over the k-points of a slab
        bands.append(es)
        return _slab_weights(es,vs,W,T,degeneracy_tol*scale)
    sums,cellvol = _mesh_sum(h,ks,None,degeneracy_tol,term,T=T)
    W,I,F = sums/(len(ks)*cellvol)
    return W,I,F,np.concatenate(bands)


def _slab_weights(es,vs,W,T,tol):
    """The weights of the f-sum rule on a set of k-points, not normalized: the
    diamagnetic weight W, which _bands_and_velocities gives, the interband
    weight I and the Drude weight F as a sum over the Fermi surface,

      W_ab = sum_k sum_n f_n <n|d2H/dK_a dK_b|n>
      I_ab = sum_k sum_{n,m} (f_n - f_m)/(E_m - E_n) v^a_nm v^b_mn
      F_ab = sum_k sum_{n,m} (-df/dE) v^a_nm v^b_mn

    with I over the pairs that are not degenerate, |E_m - E_n| above tol, and
    F over the degenerate ones, n = m included.

    W - I is the Drude weight too. With F'(E) = f(E), at each k-point

      d2/dK_a dK_b Tr F(H) = sum_n f_n <n|d2H/dK_a dK_b|n>
             - sum_{n,m} (f_n - f_m)/(E_m - E_n) v^a_nm v^b_mn ,

    where a degenerate pair, n = m included, enters with the limit -df/dE of
    the quotient. Tr F(H) is periodic in K, so the integral of the left-hand
    side over the Brillouin zone is zero, and what W - I leaves is the sum
    over the degenerate pairs, the Drude weight."""
    def pairs(**kwargs): # real and symmetric, as the weights of (n,m)
        ratio = _response_weights(es,T,tol,**kwargs)[0]
        return np.einsum("knm,kanm,kbmn->ab",ratio,vs,vs,optimize=True).real
    return np.array([W,pairs(intraband=False),pairs(interband=False)])


def _drude_from_weights(h,nk,W,I,F,es):
    """The Drude weight from the sums of _slab_weights, normalized or not,
    and the bands es on the mesh. It is W - I, a sum over the occupied states
    that does not need the mesh to resolve the Fermi surface. With a gap at
    the Fermi level F only has the thermal carriers, and it does not need the
    mesh to resolve the gap. The folded bands of a metal can touch at the
    Fermi level, with no gap, so the edges are searched between the points of
    the mesh, unless W - I and F are the same to 1e-3 of W.

    A Drude weight is a positive matrix. When W - I is not, the mesh misses
    the Fermi surface. The result is then its positive part, the closest
    positive matrix, which is never farther from the converged weight, and
    there is a warning.

    Return the weight and the result of the search, closest_level, None without
    it"""
    D = W - I
    level = None
    filled = np.sum(es<0.,axis=1) # filled bands at each k-point
    if np.all(filled==filled[0]): # maybe an insulator
        if np.max(np.abs(D-F))<=1e-3*np.max(np.abs(W)): return F,None
        level = closest_level(h,nk,gapless_limit(h),energies=es)
        if not level.closed: return F,level
    axes = np.flatnonzero(np.any(D!=0.,axis=0)) # the ones with a weight
    if len(axes)==0: return D,level
    block = np.ix_(axes,axes)
    ws,vs = np.linalg.eigh(D[block])
    if ws[0]>=0.: return D,level
    total = np.max(np.abs(W))
    if ws[0]<-1e-2*total: # above the error of a mesh that resolves the bands
        warnings.warn("the k-mesh nk="+str(nk)+" is too coarse for the "
            "Drude weight: it comes out negative, %.2g of the total weight "
            "of the f-sum rule. Only its positive part is kept, so the sum "
            "rule does not hold on this mesh; increase nk until the result "
            "does not change"%(ws[0]/total))
    D[block] = (vs*np.maximum(ws,0.))@vs.T
    return D,level
