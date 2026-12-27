"""Matrix spectral function of the conduction electron and the composite
fermion of a Kondo lattice mean field, resolved in momentum.

Chen, Stoudenmire, Komijani and Coleman, arXiv:2302.09701, write the Kondo
lattice as

    H = sum_k eps_k c^dag_k c_k + J' sum_j (c^dag_j sigma c_j).S_j ,

and define the composite fermion, an electron together with a spin flip of
the moment of the same site,

    F_j,a = (2/3) sum_b (sigma.S_j)_ab c_j,b .

It is the operator that the Kondo term couples to the electron, since
i d/dt c_j = [c_j, H] gives eps c_j + (3J'/2) F_j. The paper combines the
two operators in the spinor psi = (c, F) and computes the retarded matrix
Green function (its Eq. green)

    G(k,t) = -i theta(t) <{psi_k(t), psi^dag_k(0)}> = [[G_cc, G_cF],
                                                        [G_Fc, G_FF]] ,

with matrix product states, and compares its spectral functions
A_cc = -Im G_cc/pi and A_FF = -Im G_FF/pi with the auxiliary fermion mean
field. The equation of motion of c makes three relations exact (its Eq.
relations and Eq. matrixG), with g_c = 1/(z - eps_k):

    G_cc = g_c + g_c (3J'/2) G_FF (3J'/2) g_c ,
    G_cF = G_Fc = g_c (3J'/2) G_FF ,
    g_F = 1/[G^-1]_FF ,

where g_F is the propagator of the composite fermion without its
hybridization with the conduction electrons.

In the mean field the moment is S_j = f^dag_j sigma f_j / 2 and the Kondo
term becomes V_j f^dag_j c_j + h.c., so the same equation of motion reads
i d/dt c_j = eps c_j + conj(V_j) f_j. The composite fermion is therefore
the f fermion times an amplitude,

    F_j = z_j f_j ,     z_j = 2 conj(V_j)/(3J') = 4 conj(V_j)/(3J) ,

with J = 2J' the Coqblin-Schrieffer coupling that the self-consistent loop
of this library takes (the quartic term of J'(c^dag sigma c).S is
-J' X^dag X with X = sum_a c^dag_a f_a, and the loop decouples
-(J/2) X^dag X). The matrix Green function of the mean field is then

    G_cc = G^mf_cc ,  G_cF = conj(z) G^mf_cf ,  G_FF = |z|^2 G^mf_ff ,

and it obeys the three relations above exactly.

Two things are known about the mean field and are left to the caller as
keywords:

- At strong coupling the loop gives V = J' and the exact energy to add or
  remove one electron is 3J'/2, so the mean field has the right two bands
  with a hybridization that is 2/3 of the exact one, and a weight
  |z|^2 = 4/9 instead of 1. The paper rescales V by 3/2 by hand when it
  compares the bands with the matrix product states (its section
  "Comparison with strong coupling and mean-field"); this is
  hybridization_scale=1.5 here. The rescale keeps the f levels, so the
  f occupation stays at one only where the spectrum is particle-hole
  symmetric.
- The paper identifies F with f. With J=None the amplitude is z=1, which
  is that identification. With J given, z is the amplitude above.

The spectral functions are built from the eigenstates of the mean-field
Hamiltonian, one diagonalization per k-point, with the weights of every
state on the two orbitals of each Kondo pair, as kondotk.cotunneling does
for the sum over k. So no matrix is inverted per energy and a cell of a
few hundred Kondo pairs is affordable. Energies are measured from the
chemical potential of the self-consistent loop.

Three extensions beyond the paper. With Kondo bonds to other sites
(J(rc, rm) in the loop, each bond b = (c, m, R, J_b) with its own field
V_b), the equation of motion of the conduction site c_j reads
i d/dt c_j = eps c_j + sum_b (3J'_b/2) F_b, with F_b = (2/3)(sigma.S_m) c_j
the composite fermion of the bond. The composite fermion of the site is
their sum weighted by the couplings,
F_j = sum_b (J_b/J_j) F_b = (2/3) sum_b (J_b/J_j)(sigma.S_m) c_j, so that
i d/dt c_j = eps c_j + (3J'_j/2) F_j as for an onsite coupling J_j. The
equation of motion fixes only the product J_j F_j, so the norm J_j is a
convention; we take J_j = sqrt(sum_b J_b^2), which is |J_b| for one bond,
is zero only for a site without bonds, does not depend on the signs of
the couplings, and keeps {F_j, F_j^dag} of order one when the moments are
independent, since the cross terms between different moments average
out. In the mean field F_b = (4 conj(V_b)/(3J_b)) f_m, and
F_j = (4/(3J_j)) sum_m H(k)[c_j, f_m] f_m: the f fermions of every moment
coupled to c_j, with the Bloch phase of each bond. The three relations
above then hold with v = 3J'_j/2 = 3J_j/4, and the onsite model is the
case of one bond. F_j belongs to the conduction site: it is what enters
the Green function of c_j, its T-matrix, and not the operator that a tip
above one moment couples to, which is the cotunneling spectrum of
kondotk.cotunneling. With a form factor in the loop
(scftk/kondolattice.py) the moment is coupled to one orbital
psi_j = sum_i phi_ji c_i, the composite fermion is the one of that channel,
F_j = (2/3)(sigma.S_j) psi_j = z_j f_j with the field and the coupling of
the channel, and the first relation reads, for one moment per cell,
G_cc = g_c + g_c |phi(k)|^2 (3J'/2)^2 G_FF g_c. And gamma_c, gamma_f give
the orbitals a width, G = [z - H(k) + i Gamma]^-1 with Gamma diagonal, the
wide-band limit of a bath under the orbital (a metallic substrate); the
Green functions are then built from the modes of the non-Hermitian matrix
H(k) - i Gamma (pairs.open_components), still without an inverse per
energy. The width is in the spectral function alone: the self-consistent
loop does not know about it.

Nothing here is specific to the chain of the paper. The Hamiltonian can
have any dimensionality, 0D (a finite cluster, one k-point), 1D, 2D or 3D,
and any number of Kondo pairs per unit cell. With several pairs the matrix
Green function is a matrix in the pairs too, G^-1 = z - H(k) in the basis
of every c and every F of the cell, and g_F is the inverse of its FF
block, the Schur complement G_FF - G_Fc G_cc^-1 G_cF. The routine returns
the elements that are diagonal in the pair."""
import numpy as np

from .. import algebra
from . import pairs as pairstk


def composite_amplitudes(h, pairs, J, sites=None):
    """The composite fermion of the Kondo pairs `sites` (indices into pairs,
    every pair by default) as a combination of the f fermions of the cell,
    F_j = sum_m A[j, m] f_m, with an amplitude that can depend on k.

    Returns a function of the Bloch matrix H(k) that gives the matrix A,
    one row per selected pair and one column per pair of the cell:

    - J=None: F_j = f_j, the identification of the paper.
    - A mean field with a form factor: F_j = (2/3)(sigma.S_j) psi_j, the
      composite of the channel of the moment, z_j f_j with
      z_j = 4 conj(V_j)/(3J_j) and the field and the coupling of the
      channel. It is the operator that the Kondo term gives in the
      equation of motion of every conduction site of the channel,
      i d/dt c_b = ... + conj(phi_b) (3J'/2) F_j.
    - Independent bonds: the composite fermion of the conduction site c_j
      of the pair. Each bond b = (c_j, m, R, J_b) gives the term
      J'_b (sigma.S_m)c_j = (3J'_b/2) F_b in the equation of motion of c_j,
      with F_b = (2/3)(sigma.S_m)c_j its own composite and J' = J/2. The
      composite of the site is their sum weighted by the couplings,
      F_j = sum_b (J_b/J_j) F_b with J_j = sqrt(sum_b J_b^2)
      (pairs.site_coupling). So i d/dt c_j = ... + (3J'_j/2) F_j, the
      equation of motion of the onsite model with the coupling J_j. In
      the mean field (3J'_b/2) F_b is the term of the bond, the element
      [c_j, f_m] of the Bloch matrix times f_m, so
      A[j, m] = 4 H(k)[c_j, f_m]/(3J_j), with the Bloch phase of every
      bond in it. For the onsite model this is 4 conj(V_j)/(3|J|) on the f
      of the pair, the amplitude of the site."""
    sites = list(range(len(pairs))) if sites is None else list(sites)
    A0 = np.zeros((len(sites), len(pairs)), dtype=np.complex128)
    rows = np.arange(len(sites))
    if J is None:
        A0[rows, sites] = 1.0
        return lambda hk: A0
    if not callable(J) and J == 0.0:
        raise ValueError("J=0 makes the amplitude 4V/(3J) of the composite "
                "fermion undefined; pass the Coqblin-Schrieffer coupling "
                "used in the self-consistent loop, or J=None for an "
                "amplitude of 1")
    if getattr(h, "kondo_form_factor", None) is not None: # the channel
        Jm = pairstk.onsite_coupling(J, h, pairs, sites)
        pairstk.require_onsite_coupling(Jm, "the composite fermion", sites)
        V = pairstk.pair_hybridization(h, pairs)[sites]
        A0[rows, sites] = 4.*np.conjugate(V)/(3.*Jm)
        return lambda hk: A0
    Jj = pairstk.site_coupling(J, h, pairs, sites) # independent bonds
    ci = np.array([pairs[s][0] for s in sites])
    fall = np.array([p[1] for p in pairs])
    def amplitudes(hk):
        hcf = (hk[np.ix_(2*ci, 2*fall)] + hk[np.ix_(2*ci+1, 2*fall+1)])/2.
        return 4.*hcf/(3.*Jj[:, None])
    return amplitudes


def composite_amplitude(h, pairs, J, sites=None):
    """Amplitude z_j of the composite fermion F_j = z_j f_j of the Kondo
    pairs `sites`, for a composite that is the f fermion of its own pair
    times a number: J=None (z_j = 1), the onsite model or a site whose
    only bond is the onsite one (z_j = 4 conj(V_j)/(3|J|)), and a mean field
    with a form factor (the channel). A site that is coupled to other
    moments or to other cells has a composite made of several f fermions
    with Bloch phases; it raises here, and composite_amplitudes gives it."""
    sites = list(range(len(pairs))) if sites is None else list(sites)
    if J is not None and getattr(h, "kondo_form_factor", None) is None:
        for j, bonds in zip(sites, pairstk.site_bonds(J, h, pairs, sites)):
            if any(m != j or d != (0, 0, 0) for (m, d, Jb) in bonds):
                raise ValueError("the conduction site of the pair %d is "
                        "coupled to other moments or to other cells, so its "
                        "composite fermion is a sum of f fermions with "
                        "Bloch phases and not one amplitude; use "
                        "composite_amplitudes" % j)
    hk = np.asarray(algebra.todense(h.get_multihopping().get_dict()[
            (0, 0, 0)]), dtype=np.complex128) # only the onsite bond enters
    A = composite_amplitudes(h, pairs, J, sites)(hk)
    return A[np.arange(len(sites)), sites]


def _composite_weights(hk, ci, fcols, A, degenerate, width=None):
    """Return (energies, w): the eigenvalues of the Bloch
    matrix hk, or its modes with a width on the orbitals (see
    pairs.open_components), and a dictionary w with the residues
    [pair, state] of G_cc, G_FF,
    G_cF and G_Fc at each of them, summed over the spin, with c the
    conduction site ci[j] of the pair j and F = sum_m A[j, m] f_m the
    composite fermion. ci and fcols are sites of hk, fcols the f sites of
    every pair of the cell, one per column of A (the f block of hk alone
    has fcols = 0, 1, ..., and ci=None)."""
    if width is None:
        es, comps, mult = pairstk.spin_components(hk, degenerate)
        right = comps
        left = [np.conjugate(u).T for u in comps]
    else:
        es, right, left, mult = pairstk.open_components(hk, width,
                degenerate)
    w = dict(cc=0., FF=0., cF=0., Fc=0.)
    for R, L in zip(right, left):
        RF = A@R[fcols, :] # <F|n>
        LF = (L[:, fcols]@np.conjugate(A).T).T # <n|F^dag>
        w["FF"] = w["FF"] + mult*RF*LF
        if ci is not None:
            w["cc"] = w["cc"] + mult*R[ci, :]*L[:, ci].T
            w["cF"] = w["cF"] + mult*R[ci, :]*LF
            w["Fc"] = w["Fc"] + mult*RF*L[:, ci].T
    return es, w


def _default_energies(es, delta, ne, emax):
    """Energy grid that covers the bands of the first k-point"""
    if emax is None: emax = 1.2*np.max(np.abs(es)) + 10*delta
    return np.linspace(-emax, emax, ne)


def composite_spectral_function(h, kpath=None, energies=None, delta=None,
        J=None, hybridization_scale=1.0, site=None, green=False, nk=100,
        ne=400, emax=None, gamma_c=0.0, gamma_f=0.0):
    """Spectral functions of the conduction electron c and the composite
    fermion F of a Kondo lattice mean field along a k-path, and the
    propagator g_F of the composite fermion without its hybridization
    (arXiv:2302.09701, see the module docstring).

    h: Hamiltonian of a Kondo lattice mean field, the one returned by
        KondoLatticeHamiltonian.get_mean_field_hamiltonian (dense, spinful).
    kpath: k-points in units of the reciprocal lattice vectors, or labels of
        high-symmetry points, as in get_bands. Default: the path of the
        geometry with nk points. A finite (0D) system has no momentum: the
        result has one k-point, and its spectral functions are the local
        ones of each Kondo pair.
    energies: array of energies, measured from the chemical potential.
        Default: ne points from -emax to emax, with emax given or 1.2 times
        the largest |eigenvalue| at the first k-point plus 10*delta.
    delta: Lorentzian broadening of the levels, in the units of h. Default:
        0.02 times the largest hopping of the conduction electrons.
    J: None, and the composite fermion is the f fermion (F = f, the
        identification of the paper). Or the Coqblin-Schrieffer coupling of
        the self-consistent loop, twice the J of the paper, and F is
        (4 conj(V)/(3J)) f, the amplitude that the equation of motion of c
        gives, so that A_FF integrates to |4V/(3J)|^2. With a coupling to
        other sites, pass the same function J(rc, rm) as to the loop. F is
        then the composite fermion of the conduction site c of the pair,
        sum_b (J_b/J_c) F_b over the bonds b that touch it, with
        J_c = sqrt(sum_b J_b^2), and in the mean field
        (4/(3J_c)) sum_m H(k)[c, f_m] f_m (composite_amplitudes), so that
        G_cc = g_c + g_c (3J_c/4)^2 G_FF g_c and G_cF = g_c (3J_c/4) G_FF
        hold as for an onsite coupling. So the index of FF and cF is a
        conduction site, and F is what enters the Green function of that
        conduction electron, its T-matrix. For a tip above one moment use
        J=None (F=f) or get_cotunneling_didv. A site without a Kondo bond
        raises. With a form factor F is the composite fermion of the
        channel of the moment.
    hybridization_scale: factor that multiplies the hybridization V of the
        mean field before the spectrum is computed. The paper uses 1.5 to
        compare with the matrix product states, since the mean field gives
        2/3 of the exact hybridization at strong coupling.
    site: Kondo pair index, or list of them. Default: the average over the
        pairs of the unit cell.
    green: if True, return the retarded Green functions G(k, w + i delta)
        themselves, complex, instead of their spectral functions, together
        with "Fc", so that the 2 x 2 matrix can be inverted as in the paper.
    gamma_c, gamma_f: width of the conduction orbitals and of the f
        orbitals, a number for all the Kondo pairs or one per pair, zero by
        default. With a width the Green function is
        [w + i delta - H(k) + i Gamma]^-1 with Gamma diagonal: the orbital
        leaks into a bath with a flat density of states, as a metallic
        substrate under the sample, and its levels are Lorentzians of that
        width whatever delta is. It enters these spectral functions only.
        The self-consistent loop does not know about it, so it is right
        for a width that is small against the scales of the mean field.
        g_F takes the width of the f orbitals.

    Returns (ks, energies, out). ks are the k-points, an array of shape
    (number of k-points, 3). out is a dictionary of arrays of shape (number
    of k-points, number of energies), with one more leading index when site
    is a list:

        "cc": A_cc = -Im G_cc/pi, the conduction electron,
        "FF": A_FF = -Im G_FF/pi, the composite fermion,
        "cF": the spectral function of G_cF, i(G_cF - conj(G_Fc))/(2 pi),
              which is real when V is real,
        "gF": g_F(k, w + i delta), complex, the composite fermion without
              the hybridization, 1/[G^-1]_FF.

    Each one is the average over the two spin components, so that A_cc
    integrates to one, and diagonal in the Kondo pair. One diagonalization
    per k-point is done, of the block of one spin when the Hamiltonian is
    the same for the two spins and does not mix them."""
    what = "the composite fermion spectral function"
    pairs = pairstk.get_pairs(h, what)
    sites = pairstk.select_sites(site, len(pairs))
    if delta is None: delta = pairstk.scaled_energy(h, pairs, 2e-2)
    if delta <= 0.0:
        raise ValueError("delta must be positive, the broadening of the "
                "levels; got "+str(delta))
    h = pairstk.scale_hybridization(h, hybridization_scale, pairs)
    amplitudes = composite_amplitudes(h, pairs, J, sites)
    width = pairstk.orbital_widths(h, pairs, gamma_c, gamma_f)
    ci = np.array([pairs[s][0] for s in sites])
    # every f site of the cell, and its spin orbitals: the composite
    # fermion of a site can hold the f of several moments
    fall = np.array([p[1] for p in pairs])
    forb = np.concatenate([[2*f, 2*f+1] for f in fall])
    fblock = np.arange(len(pairs)) # the f sites in the f block alone
    if h.dimensionality == 0: # a finite system has no momentum
        kpath = np.zeros((1, 3))
    else:
        kpath = np.asarray(h.geometry.get_kpath(kpath, nk=nk, write=False),
                dtype=float)
    hkgen = h.get_hk_gen()
    nsel = len(sites)
    degenerate = pairstk.is_spin_degenerate(h) # one spin block is enough
    out = None
    for ik, k in enumerate(kpath):
        hk = np.asarray(algebra.todense(hkgen(k)))
        A = amplitudes(hk) # F_j = sum_m A[j, m] f_m at this k
        # weights of every eigenstate on c and F of each pair, over spin,
        # from one diagonalization, or from the modes of H(k) - i Gamma,
        # with complex energies and weights
        es, w = _composite_weights(hk, ci, fall, A, degenerate, width)
        if out is None:
            if energies is None:
                energies = _default_energies(es.real, delta, ne, emax)
            energies = np.atleast_1d(np.asarray(energies, dtype=float))
            shape = (nsel, len(kpath), len(energies))
            out = {key: np.zeros(shape, dtype=np.complex128)
                    for key in ("cc", "FF", "cF", "Fc", "gF")}
        # poles of the two spin components, averaged
        pole = 0.5/(energies[:, None] + 1j*delta - es[None, :])
        for key in ("cc", "FF", "cF", "Fc"):
            out[key][:, ik, :] = w[key]@pole.T
        # the f block alone: the composite fermion without hybridization
        ef, wf = _composite_weights(hk[np.ix_(forb, forb)], None, fblock, A,
                degenerate, None if width is None else width[forb])
        pole = 0.5/(energies[:, None] + 1j*delta - ef[None, :])
        out["gF"][:, ik, :] = wf["FF"]@pole.T
    if not green: # the spectral functions
        Fc = out.pop("Fc")
        out["cF"] = 1j*(out["cF"] - np.conjugate(Fc))/(2*np.pi)
        out["cc"] = -out["cc"].imag/np.pi
        out["FF"] = -out["FF"].imag/np.pi
    if site is None: # the average over the pairs of the cell
        out = {key: np.mean(val, axis=0) for (key, val) in out.items()}
    elif np.ndim(site) == 0: # one pair, one array
        out = {key: val[0] for (key, val) in out.items()}
    return kpath, energies, out
