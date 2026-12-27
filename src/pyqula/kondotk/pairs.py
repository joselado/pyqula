"""What the routines of kondotk read from a Kondo lattice mean field: the
list of Kondo pairs (c_j, f_j), one per moment, the moment f_j and the
conduction site it sits on, the hybridization V_j that the Hamiltonian
holds between the two orbitals of a pair, and a copy of the Hamiltonian
with the hybridization rescaled.

The Kondo coupling does not have to be onsite (see scftk.kondolattice): a
moment can be coupled to conduction electrons of other sites and of other
cells, each bond with its own field. The pairs stay one per moment, since
the moment, the tip of a cotunneling spectrum and the composite fermion
are all at one site. What depends on the bonds is read from the
Hamiltonian: the hybridization of the onsite bond is the element
[f_j, c_j] of the intracell matrix, and every other bond is an element
between a c and an f orbital of some direction. site_bonds lists the
bonds that touch the conduction site of a pair, which the composite
fermion of that site is made of.

The hybridization is read from the matrix elements of the Hamiltonian, not
from the `hybridization` attribute of a converged loop, so a Hamiltonian
whose V_j was set by hand works too. The mean-field term is
V_j f^dag_j c_j + h.c., so V_j is the element [f_j, c_j] of the intracell
matrix.

A loop with a form factor (form_factor= of scftk.kondolattice) couples the
moment to one combination of conduction orbitals, psi_j = sum_b phi_b c_b,
with one field, V_j f^dag_j psi_j + h.c. The Hamiltonian then carries its
bonds and their amplitudes (kondo_bonds, kondo_form_factor), the element
of the bond b is V_j phi_b, and V_j is read as the projection of those
elements on phi. It is the field of the channel of the moment, the one
that takes the place of the onsite V_j in every amplitude."""
import numpy as np
from scipy import linalg
from ..algebratk.lapackeigh import lapack_eigh

from .. import algebra
from .. import check
from ..multihopping import MultiHopping


def get_pairs(h, what):
    """Return the Kondo pairs of h, or raise if h is not a Kondo lattice.
    `what` is the noun phrase the message opens with."""
    if not hasattr(h, "_kondo_pairs"):
        raise TypeError(what+" needs a KondoLatticeHamiltonian "
                "(or the Hamiltonian returned by its "
                "get_mean_field_hamiltonian), which carries the list of "
                "Kondo pairs; got "+type(h).__name__)
    check.require_spin(h, what)
    if h.has_eh:
        raise ValueError(what+" needs a Hamiltonian without "
                "the Nambu degree of freedom")
    return list(h._kondo_pairs)


def select_sites(site, npairs):
    """Indices of the Kondo pairs that are computed"""
    if site is None: return list(range(npairs))
    sites = [int(site)] if np.ndim(site) == 0 else [int(s) for s in site]
    for s in sites:
        if not -npairs <= s < npairs:
            raise ValueError("site="+str(s)+" is not a Kondo pair of this "
                    "Hamiltonian, which has "+str(npairs)+" pairs (0 to "
                    +str(npairs-1)+")")
    return [s % npairs for s in sites]


def scaled_energy(h, pairs, x):
    """x in units of the largest hopping between two conduction sites, the
    unit of energy of the default broadenings, so that a Hamiltonian in
    another unit of energy gives the same response. The hybridization is not
    a hopping here, since it can be larger than the hopping t and the
    defaults are x for t=1. Without conduction hopping, as for one moment on
    one site, it is the largest hopping of h"""
    from ..topologytk.green import scaled_energy as scaled
    c = np.setdiff1d(np.arange(h.intra.shape[0]//2), [f for (c, f) in pairs])
    c = np.sort(np.concatenate([2*c, 2*c+1])) # the conduction orbitals
    t = 0.
    for (d, m) in h.get_multihopping().get_dict().items():
        m = np.abs(np.asarray(algebra.todense(m)))[np.ix_(c, c)]
        if tuple(d) == (0, 0, 0): # not the terms of one site
            m = m*(c[:, None]//2 != c[None, :]//2)
        t = max(t, np.max(m, initial=0.))
    return x*t if t > 0. else scaled(h, x)


def _intra(h):
    """Dense intracell matrix of h"""
    return np.array(algebra.todense(h.get_multihopping().get_dict()[(0, 0, 0)]),
            dtype=np.complex128)


def pair_hybridization(h, pairs):
    """Hybridization V_j of the onsite bond of every Kondo pair, read from
    the Hamiltonian: the average over the two spins of the element
    [f_j, c_j] of the intracell matrix. For a Hamiltonian with a form
    factor it is the field of the channel of the moment, the projection
    sum_b conj(phi_b) m_b / sum_b |phi_b|^2 of the elements m_b = V_j phi_b
    of its bonds."""
    phi = getattr(h, "kondo_form_factor", None)
    if phi is None:
        m = _intra(h)
        return np.array([(m[2*fi, 2*ci] + m[2*fi+1, 2*ci+1])/2.
                for (ci, fi) in pairs])
    hop = h.get_multihopping().get_dict()
    num = np.zeros(len(pairs), dtype=np.complex128)
    den = np.zeros(len(pairs))
    for (c, j, R, Jb), a in zip(h.kondo_bonds, phi):
        m, fi = hop[tuple(int(x) for x in R)], pairs[j][1]
        num[j] += np.conjugate(a)*(m[2*fi, 2*c] + m[2*fi+1, 2*c+1])/2.
        den[j] += abs(a)**2
    # a moment whose form factor has no bond has no field
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0.)


def onsite_coupling(J, h, pairs, sites=None):
    """The Kondo coupling of the onsite bond of the pairs `sites` (indices
    into pairs, every pair by default), from the J= of a routine: a number,
    or a function J(rc, rm) of the position of the conduction site and of
    the site that holds the moment, the one given to the self-consistent
    loop, evaluated at rc = rm."""
    sites = list(range(len(pairs))) if sites is None else list(sites)
    if not callable(J): return np.full(len(sites), float(J))
    r = np.array(h.geometry.r)
    out = []
    for m in sites:
        ci = pairs[m][0]
        Jm = J(r[ci], r[ci])
        if not np.isfinite(Jm) or np.imag(Jm) != 0.0:
            raise ValueError("the Kondo coupling J(rc, rm) must be a real "
                    "and finite number; got %s at the moment %d" % (Jm, m))
        out.append(float(np.real(Jm)))
    return np.array(out)


def site_bonds(J, h, pairs, sites=None):
    """The Kondo bonds that touch the conduction site c_j of each pair j in
    `sites` (indices into pairs, every pair by default), with their
    coupling from the J= of a routine.

    A bond couples a moment m of the cell d to c_j of the cell 0, the
    element [c_j, f_m] of the hopping of direction d. It is the bond
    (c_j, m, R=-d) of the self-consistent loop, so a function J(rc, rm) is
    evaluated as the loop does, at the conduction site in the cell R and at
    the site of the moment in the cell 0. The bonds are those of the model,
    not of the fields, since a field can be zero (the trivial solution, or
    a bond that vanishes by symmetry) and its coupling still counts:

    - A Hamiltonian of the loop carries its bonds, h.kondo_bonds, and the
      bonds of c_j are exactly those with c = c_j. A number J is the onsite
      model, so it raises if one of them is not onsite. A function J is
      evaluated at each of them, and raises if it is zero there, since
      then it is not the J of the loop.
    - A Hamiltonian built by hand, without kondo_bonds, has the bonds of
      its nonzero elements [c_j, f_m], and a number J adds the onsite one.
      A nonzero element whose coupling is zero raises, since it means that
      J is not the one of the model.

    Returns one list per site of (m, d, J_b), with J_b nonzero."""
    sites = list(range(len(pairs))) if sites is None else list(sites)
    g = h.geometry
    r = np.array(g.r)
    cells = np.array([g.a1, g.a2, g.a3][:g.dimensionality], dtype=float)
    loop = getattr(h, "kondo_bonds", None)
    if loop is None: # built by hand: the nonzero elements
        hop = {tuple(int(x) for x in d): algebra.todense(m)
                for d, m in h.get_multihopping().get_dict().items()}
    onsite = (0, 0, 0)
    out = []
    for j in sites:
        cj = pairs[j][0]
        if loop is not None:
            candidates = {(int(m), tuple(-int(x) for x in R))
                    for (c, m, R, Jb) in loop if c == cj}
        else:
            candidates = set()
            for d, m in hop.items():
                for im, (cm, fm) in enumerate(pairs):
                    if np.any(np.array(m[2*cj:2*cj+2, 2*fm:2*fm+2]) != 0.0):
                        candidates.add((im, d))
            if not callable(J): candidates.add((j, onsite))
        bonds = []
        for (im, d) in sorted(candidates):
            cm = pairs[im][0]
            if not callable(J):
                if not (cm == cj and d == onsite):
                    raise ValueError("a number J is the onsite Kondo "
                            "coupling, and the conduction site of the pair "
                            "%d is coupled to the moment %d of the cell %s; "
                            "pass the function J(rc, rm) of the "
                            "self-consistent loop" % (j, im, d))
                Jb = float(J)
            else:
                shift = -np.array(d[:len(cells)], dtype=float)@cells \
                        if len(cells) > 0 else np.zeros(3)
                Jb = J(r[cj] + shift, r[cm])
                if not np.isfinite(Jb) or np.imag(Jb) != 0.0:
                    raise ValueError("the Kondo coupling J(rc, rm) must "
                            "be a real and finite number; got %s for "
                            "the conduction site of the pair %d and "
                            "the moment %d of the cell %s"
                            % (Jb, j, im, d))
                Jb = float(np.real(Jb))
            if Jb == 0.0:
                raise ValueError("the conduction site of the pair %d is "
                        "coupled to the moment %d of the cell %s, and J= "
                        "is zero for that bond; pass the J of the "
                        "self-consistent loop (a function J(rc, rm) when "
                        "the coupling is not onsite)" % (j, im, d))
            bonds.append((im, d, Jb))
        out.append(bonds)
    return out


def site_coupling(J, h, pairs, sites=None):
    """The coupling J_j that normalizes the composite fermion of the
    conduction site of each pair in `sites`, the root of the sum of the
    squares of the couplings of the bonds that touch it (site_bonds),
    J_j = sqrt(sum_b J_b^2). The equation of motion fixes only the product
    v F_j with v = 3J_j/4, so the norm is a convention, and this one is
    |J_b| for one bond, is zero only for a site without bonds, does not
    depend on the signs of the couplings, and keeps the weight of F_j of
    order one when the moments are independent. Raises for a site without
    bonds, which has no composite fermion."""
    sites = list(range(len(pairs))) if sites is None else list(sites)
    bonds = site_bonds(J, h, pairs, sites)
    for j, b in zip(sites, bonds):
        if len(b) == 0:
            raise ValueError("the conduction site of the pair %d has no "
                    "Kondo bond, so it has no composite fermion with J=; "
                    "pass J=None for F=f" % j)
    return np.array([np.sqrt(sum(Jb**2 for (m, d, Jb) in b))
            for b in bonds], dtype=float)


def require_onsite_coupling(Jm, what, sites=None):
    """Raise if a moment has no onsite coupling, for an amplitude that is
    divided by it. Jm is the coupling of the pairs `sites`, as given to
    onsite_coupling, so that the message names the moment itself"""
    bad = np.nonzero(Jm == 0.0)[0]
    if len(bad) > 0:
        m = int(bad[0]) if sites is None else int(list(sites)[bad[0]])
        raise ValueError(what+" with J= needs the onsite Kondo coupling of "
                "the moment, J(rm, rm), and it is J=0 at the moment %d; the "
                "amplitude of the f fermion in the spin-flip operator of "
                "the moment, (sigma.S)c of its own site or (sigma.S)psi of "
                "its channel with a form factor, is divided by it, so with "
                "a coupling to other sites only pass J=None for an "
                "amplitude of 1" % m)


def scale_hybridization(h, scale, pairs):
    """Return h with the hybridization of every Kondo bond multiplied by
    scale (a copy, h itself when scale is 1): every element between a c and
    an f orbital, in every direction, so that a bond to another site or to
    another cell is scaled as the onsite one. The f levels, the hoppings
    between the moments and the conduction bands are not touched."""
    if scale == 1.0: return h
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("hybridization_scale must be a positive number, "
                "the factor that multiplies the hybridization V; got "
                +str(scale))
    isf = np.zeros(h.intra.shape[0], dtype=bool) # the f orbitals
    for (ci, fi) in pairs: isf[[2*fi, 2*fi+1]] = True
    cf = np.outer(~isf, isf) | np.outer(isf, ~isf) # between a c and an f
    hop = dict()
    for d, m in h.get_multihopping().get_dict().items():
        m = np.array(algebra.todense(m), dtype=np.complex128)
        m[cf] *= scale
        hop[d] = m
    out = h.copy()
    out.set_multihopping(MultiHopping(hop))
    if hasattr(h, "hybridization"):
        out.hybridization = scale*np.asarray(h.hybridization)
    return out


def is_spin_degenerate(h):
    """True if h is the same for the two spins and does not mix them, the
    case of a Kondo lattice mean field without a Zeeman field or a
    spin-orbit coupling"""
    from ..chitk.localspinchi import is_spin_degenerate
    return is_spin_degenerate(h)


def spin_components(m, degenerate):
    """Eigenstates of the spinful matrix m, as (energies, components,
    multiplicity): components is the list of the amplitudes [site, state]
    of the spin components that are kept, and every state counts
    multiplicity times.

    In general these are the two spin components of the states of m. With
    degenerate=True, m is the same for the two spins and does not mix them,
    so the block of one spin is diagonalized, a matrix of half the size,
    and each of its states comes twice, once per spin."""
    if degenerate:
        es, vs = lapack_eigh(m[0::2, 0::2])
        return es, [vs], 2.
    es, vs = lapack_eigh(m)
    return es, [vs[0::2, :], vs[1::2, :]], 1.


def pair_weights(m, ci, fi, degenerate):
    """Return (energies, wcc, wff, wcf): the eigenvalues of the Bloch
    matrix m and the weights [pair, state] of every eigenstate on the two
    orbitals of the Kondo pairs (ci[j], fi[j]), summed over the spin,

        wcc = sum_s |<c_js|n>|^2 , wff = sum_s |<f_js|n>|^2 ,
        wcf = sum_s <c_js|n> <n|f_js> ,

    from one diagonalization, of half the size with degenerate=True (see
    spin_components)."""
    es, comps, mult = spin_components(m, degenerate)
    wcc = mult*sum(np.abs(u[ci, :])**2 for u in comps)
    wff = mult*sum(np.abs(u[fi, :])**2 for u in comps)
    wcf = mult*sum(u[ci, :]*np.conjugate(u[fi, :]) for u in comps)
    return es, wcc, wff, wcf


def orbital_widths(h, pairs, gamma_c, gamma_f):
    """The width of every spin orbital of the cell, from the width gamma_c
    of the conduction orbitals and gamma_f of the f orbitals of the Kondo
    pairs, each a number or one number per pair. None when both vanish."""
    width = np.zeros(h.intra.shape[0])
    for name, gamma, col in (("gamma_c", gamma_c, 0), ("gamma_f", gamma_f, 1)):
        g = np.asarray(gamma, dtype=np.float64)
        if g.ndim == 0: g = np.full(len(pairs), float(g))
        if g.shape != (len(pairs),) or not np.all(np.isfinite(g)) \
                or np.any(g < 0.0):
            raise ValueError(name+", the width of an orbital, must be a "
                    "number that is not negative, or one per Kondo pair (%d "
                    "here); got %s" % (len(pairs), gamma))
        for j, pair in enumerate(pairs):
            width[[2*pair[col], 2*pair[col]+1]] = g[j]
    return width if np.any(width > 0.0) else None


def open_components(m, width, degenerate):
    """Eigenmodes of the spinful matrix m with a width on its orbitals,
    m - i diag(width), which is not Hermitian: (energies, right, left,
    multiplicity), with complex energies, right[s][site, mode] the
    amplitude of the mode on the spin component s and left[s][mode, site]
    the one of its left vector, so that the Green function is
    sum_n right_n left_n/(z - e_n). The spin components kept and the
    multiplicity are those of spin_components."""
    eff = np.array(m, dtype=np.complex128) - 1j*np.diag(width)
    if degenerate:
        es, R = linalg.eig(eff[0::2, 0::2])
        return es, [R], [linalg.inv(R)], 2.
    es, R = linalg.eig(eff)
    L = linalg.inv(R)
    return es, [R[0::2, :], R[1::2, :]], [L[:, 0::2], L[:, 1::2]], 1.
