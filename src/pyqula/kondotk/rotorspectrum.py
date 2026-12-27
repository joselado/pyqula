"""Spectral functions of the slave-rotor mean field of an Anderson lattice
(scftk/andersonlattice.py), with the Hubbard bands of the f orbital.

In the mean field the f electron is f = s e^{-i theta}, and the spinons s
and the rotors are independent, with one rotor per orbital. Its Green
function is then the product of the two, G_f(R, t) = G_s(R, t) G_theta(R, t)
(Florens and Georges, arXiv:cond-mat/0404334, Eq. Gd_tau and rhod). For
two different orbitals, or the same orbital in two different cells, the
rotors are independent and G_theta = X_m conj(X_m'), with
X = <e^{-i theta}>. For the same orbital G_theta is the propagator of its
rotor. So

    G_f(k, w) = X_m conj(X_m') G_s(k, w)_mm' + delta_mm' G_inc,m(w) ,

a coherent part, the spinon bands with the weight Z = |X|^2, the heavy
bands, and a local part that does not depend on k, the Hubbard bands.
In the eigenstates n of the rotor, with weights p_n and energies E_n,
and the local spinon levels e of the orbital with weights w_e,

    G_inc(w) = sum_{n,m} |<n|e^{i theta}|m>|^2 sum_e w_e
               [p_m (1 - n_F(e)) + p_n n_F(e)] / (w - e - (E_n - E_m))
             - |X|^2 sum_e w_e/(w - e) ,

the convolution of Eq. rhod of the paper written in the Lehmann form: an
electron is added as a spinon above the Fermi level and a raise of the
rotor m -> n, or removed as a spinon below it and a lowering n -> m. Its
spectral function is not negative, since sum_m p_m |<m|e^{i theta}|m>|^2 >=
|X|^2, and the f spectral function integrates to one, since e^{i theta} is
unitary. In the atomic limit, V = 0 at half filling, it gives two poles at
+-U/2 of weight 1/2, the exact atomic spectrum, and with a hybridization the
heavy band keeps Z and the Hubbard bands the rest. The Hubbard bands of
this mean field have the shape of the local spinon spectrum, so their
width is the one of the heavy band and not the one of the bare
hybridization, which is the known limit of the single-site rotor (Sec.
III.A of the paper). Their poles are then given the width of the golden
rule, the decay of an empty or doubly occupied orbital into the
conduction electrons at the energy of the pole (hubbard_widths), which
is zero outside the conduction band. A width gamma_f of the f orbital, a
bath under it, gives the spinon the width Z gamma_f, the width of the
heavy band, and the Hubbard poles 2 gamma_f (see
rotor_spectral_function).

The conduction electrons couple only to the spinons in the mean field, so
G_cc is the one of the spinon Hamiltonian, and G_cf = conj(X) G_cs. The
conduction electrons do not see the Hubbard bands at this level: the exact
relation G_cc = g_c + g_c t G_f t g_c holds for the coherent part only."""
import numpy as np
from numba import jit

from .. import algebra
from ..dmtk.simplexdm import _step_fraction
from . import pairs as pairstk
from .rotor import rotor_state, rotor_transitions


def get_anderson_pairs(h, what):
    """The (c, f) pairs of a converged Anderson lattice mean field, or
    raise if h is not one"""
    if not hasattr(h, "rotor") or not hasattr(h, "_kondo_pairs"):
        raise TypeError(what+" needs the Hamiltonian returned by "
                "AndersonLatticeHamiltonian.get_mean_field_hamiltonian, "
                "which carries the rotors of the mean field; got "
                +type(h).__name__)
    return list(h._kondo_pairs)


def _modes(hk, width, degenerate):
    """(energies, right, left, multiplicity) of the Bloch matrix hk, with a
    width on the orbitals or without one, so that the Green function of
    the orbitals i, j is sum_n right[i, n] left[n, j]/(z - e_n) summed
    over the spin components that are kept"""
    if width is None:
        es, comps, mult = pairstk.spin_components(hk, degenerate)
        return es, comps, [np.conjugate(u).T for u in comps], mult
    return pairstk.open_components(hk, width, degenerate)


def _weights(R, L, mult, i, j):
    """The residues of G_ij at every mode, summed over the spin"""
    return mult*sum(r[i, :]*l[:, j].T for r, l in zip(R, L))


HUBBARD_MESH_CAP = 2**17 # most k-points of the mesh of hubbard_widths
HUBBARD_MESH_START = 8 # k-points per direction of the first mesh


@jit(nopython=True, cache=True)
def _binned_count(sim, es, W, edges, cum, full):
    """The number of states of every channel below every edge, from the
    linear simplices: cum[j, c] gets the part of the simplices that the
    edge j cuts, and full[j, c] the whole weight of a simplex whose highest
    vertex is at or below the edge j and above the edge j-1, so that the
    count is cum + cumsum(full). A flat simplex is a step, whole in one
    bin. The weight of a simplex is the average of W on its vertices."""
    ns, p = sim.shape
    nb, nc = es.shape[1], W.shape[2]
    e = np.zeros(p)
    wbar = np.zeros(nc)
    for it in range(ns):
        for n in range(nb):
            for v in range(p): e[v] = es[sim[it, v], n]
            e.sort()
            for c in range(nc):
                wbar[c] = 0.0
                for v in range(p): wbar[c] += W[sim[it, v], n, c]
                wbar[c] /= p
            j0 = np.searchsorted(edges, e[0], side="right")
            j1 = np.searchsorted(edges, e[p-1], side="left")
            for j in range(j0, j1):
                x = _step_fraction(e, p, edges[j])
                for c in range(nc): cum[j, c] += x*wbar[c]
            if j1 < len(edges):
                for c in range(nc): full[j1, c] += wbar[c]


def hubbard_widths(h, pairs, sites, delta, gamma_c, span=(0.0, 0.0)):
    """The width of the Hubbard poles of every selected moment from the
    golden rule: an empty or doubly occupied orbital decays into the
    conduction electrons, of either spin, through the hybridization, so a
    pole at the energy E has the half width

        Gamma_m(E) = sum_s (pi/Nk) sum_{k,n} |<n k|v_ms(k)>|^2 P(E - e_nk) ,

    with e_nk and |n k> the bands of the conduction electrons alone (the
    conduction block of h, measured from mu), v_ms(k) the column of the
    hybridization of the orbital m of spin s with them at X = 1 (from
    h.anderson_bonds, the form factor included), and P a delta function.
    This is pi times the local density of states of the channel
    sum_b t_b c_b of the moment, summed over the spin, the width of the
    peaks of an atomic orbital in a bath (Gamma = N pi rho t^2 with N = 2
    for the onsite hybridization of a flat band). A pole outside the
    conduction band has no width, and an f hopping gives none, since it is
    not a continuum. It holds when Gamma is small against U and smooth on
    its scale, and it is the width of one moment in the bare band: the
    hybridization of the other moments with the band is left out.

    In a periodic system the density of states of the channel is the one
    of the linear tetrahedron method (dostk/simplexdos.py, triangles in
    2D), with the bands linear and the weight of the channel constant in
    each simplex, integrated over a bin around each energy, on a uniform
    k-mesh doubled until Gamma changes by less than 1e-3 of its integral,
    so the mesh resolves the bands and not a broadening. Gamma is
    smoothed by a Gaussian of width delta, the broadening of the poles,
    since a structure finer than delta does not show in the spectrum,
    while the peak of a logarithmic van Hove singularity of a 2D band
    converges only slowly with the mesh. gamma_c, one per pair, is the
    width of the conduction orbital of the pair, a bath under it. The one
    of the pair of the moment broadens the bands into Lorentzians of that
    half width, which is exact when every conduction orbital has the same
    width. Gamma is computed on a grid of energies with a spacing of a
    quarter of delta, over the bands and over span, the range of the
    energies of the poles, and interpolated.

    A finite system has no continuum, so without gamma_c its Hubbard poles
    have no width from it. With gamma_c the width is exact, the resolvent
    of the conduction block with the widths of the conduction orbitals,
    Gamma_m(E) = -sum_s Im v_ms^dag (E - H_c + i W_c)^-1 v_ms, at the
    energy of each pole.

    Returns one function of the energies for every selected moment."""
    from ..dostk import simplexdos
    from ..dostk.bandtouching import average_levels, neighbor_mean
    hop = {}
    fsites = [p[1] for p in pairs]
    norb = h.intra.shape[0]
    for (c, m, R, t) in h.anderson_bonds:
        R = tuple(int(x) for x in R)
        mR = tuple(-x for x in R)
        for d in (R, mR, (0, 0, 0)):
            hop.setdefault(d, np.zeros((norb, norb), dtype=np.complex128))
        for sp in (0, 1):
            hop[R][2*fsites[m]+sp, 2*c+sp] += t
            hop[mR][2*c+sp, 2*fsites[m]+sp] += np.conjugate(t)
    fset = set(fsites)
    corb = np.array([i for i in range(norb) if i//2 not in fset], dtype=int)
    fcol = np.array([[2*fsites[s], 2*fsites[s]+1] for s in sites], dtype=int)
    gamma_c = np.asarray(gamma_c, dtype=np.float64) # one per pair
    dim = h.dimensionality
    if dim == 0 and np.any(gamma_c > 0.0):
        return _finite_widths(h, pairs, sites, fcol, corb, gamma_c)
    gamma_c = gamma_c[sites] # the bath of each selected moment
    if len(hop) == 0 or len(corb) == 0 or (dim == 0 and
            not np.any(gamma_c > 0.0)): # no continuum, no width
        return [lambda e: np.zeros(np.shape(e)) for s in sites]
    from ..multihopping import MultiHopping
    hb = h.copy()
    hb.set_multihopping(MultiHopping(hop))
    hgen, vgen = h.get_hk_gen(), hb.get_hk_gen()
    from ..topologytk.green import scaled_energy
    scale = scaled_energy(h, 1.) # of the degenerate multiplets

    def modes(nk):
        """Bands e[k, n] of the conduction block on the uniform mesh and
        the weights W[k, n, j] of the channel of every selected moment,
        summed over the spin and averaged over degenerate multiplets, and
        with a smaller difference between two bands that nearly touch"""
        ks = simplexdos.uniform_mesh(dim, nk)
        es, W = [], []
        for c in range(0, len(ks), 4096): # pieces of the mesh
            hk = simplexdos._hk_batch(hgen, ks[c:c+4096])[:, corb][:, :, corb]
            vk = simplexdos._hk_batch(vgen, ks[c:c+4096])[:, corb]
            e, u = np.linalg.eigh(hk)
            proj = np.swapaxes(u.conj(), 1, 2)@vk # <n|v> for every column
            es.append(e)
            W.append(np.stack([np.sum(np.abs(proj[:, :, cols])**2, axis=2)
                for cols in fcol], axis=2))
        es = np.ascontiguousarray(np.concatenate(es))
        W = np.ascontiguousarray(np.concatenate(W).astype(np.complex128))
        average_levels(es, neighbor_mean(simplexdos.simplices(dim, nk)[0], es),
                W, simplexdos._degeneracy_tol(es, scale))
        return es, W

    def smooth(g, de):
        """g on the grid of spacing de, convolved with a Gaussian of
        width delta"""
        x = np.arange(-int(4*delta/de) - 1, int(4*delta/de) + 2)*de
        kernel = np.exp(-0.5*(x/delta)**2)
        return np.convolve(g, kernel/np.sum(kernel), mode="same")

    def width(nk, es, W, energies):
        out = np.zeros((len(sites), len(energies)))
        de = energies[1] - energies[0]
        for g in np.unique(gamma_c): # the sites with the same bath
            sel = np.nonzero(gamma_c == g)[0]
            if g > 0.0: # Lorentzians, smooth at the scale of g
                rho = simplexdos.simplex_channels_from_fields(dim, nk, es,
                        W[:, :, sel], energies, g)
            else: # the count in every bin around a grid energy
                sim, frac = simplexdos.simplices(dim, nk)
                edges = np.append(energies - 0.5*de, energies[-1] + 0.5*de)
                cum = np.zeros((len(edges), len(sel)))
                full = np.zeros((len(edges), len(sel)))
                _binned_count(sim, es, np.ascontiguousarray(
                    W[:, :, sel].real), edges, cum, full)
                count = (cum + np.cumsum(full, axis=0))*frac
                rho = np.diff(count, axis=0)/de
            out[sel] = np.pi*np.asarray(rho).T
        return np.array([smooth(g, de) for g in out])

    # the widths on a grid of energies over the bands and over span, the
    # energies of the poles, so that the tail of a Lorentzian of gamma_c is
    # computed and not cut, interpolated at the poles
    nk = HUBBARD_MESH_START
    es, W = modes(nk)
    lo = min(np.min(es), span[0]) - 10.*delta
    hi = max(np.max(es), span[1]) + 10.*delta
    grid = np.linspace(lo, hi, int((hi - lo)/(0.25*delta)) + 2)
    out = width(nk, es, W, grid)
    while True: # the k-mesh until Gamma does not change
        nk = 2*nk
        if nk**dim > HUBBARD_MESH_CAP:
            raise ValueError("the width of the Hubbard poles does not "
                    "converge on a k-mesh of %d points with the broadening "
                    "delta=%g: use a larger delta, the scale on which the "
                    "width is resolved" % (HUBBARD_MESH_CAP, delta))
        es, W = modes(nk)
        new = width(nk, es, W, grid)
        done = np.sum(np.abs(new - out)) <= 1e-3*np.sum(np.abs(new)) + 1e-12
        out = new
        if done: break
    return [(lambda e, g=g: np.interp(e, grid, g, left=0.0, right=0.0))
            for g in out]


def _finite_widths(h, pairs, sites, fcol, corb, gamma_c):
    """hubbard_widths of a finite system with widths of the conduction
    orbitals: -sum_s Im v_s^dag (E - H_c + i W_c)^-1 v_s, through the modes
    of the non-Hermitian H_c - i W_c, exact at every energy"""
    norb = h.intra.shape[0]
    width = np.zeros(norb) # the width of every conduction orbital
    for j, (c, f) in enumerate(pairs): width[[2*c, 2*c+1]] = gamma_c[j]
    H = np.asarray(algebra.todense(h.get_hk_gen()(np.zeros(3))))
    hop = np.zeros((norb, norb), dtype=np.complex128)
    fsites = [p[1] for p in pairs]
    for (c, m, Rv, t) in h.anderson_bonds:
        for sp in (0, 1):
            hop[2*c+sp, 2*fsites[m]+sp] += np.conjugate(t) # the column [c, f]
    # with the two spins the same, one spin block, counted twice: the
    # doublets of the full matrix would make its modes ill-conditioned
    mult = 1.0
    if pairstk.is_spin_degenerate(h):
        corb, fcol, mult = corb[corb % 2 == 0], fcol[:, :1], 2.0
    Hc = H[np.ix_(corb, corb)] - 1j*np.diag(width[corb])
    lam, R = np.linalg.eig(Hc)
    L = np.linalg.inv(R)
    out = []
    for cols in fcol:
        v = hop[np.ix_(corb, cols)]
        res = mult*np.sum((np.conjugate(v).T@R)*(L@v).T, axis=0)
        out.append(lambda e, res=res: -np.imag(np.sum(res[None, :]/(
            np.asarray(e)[..., None] - lam[None, :]), axis=-1)))
    return out


def incoherent_poles(h, pairs, sites, degenerate, gamma, delta=None,
        gamma_c=None):
    """The poles of G_inc of every selected moment: a list, one per site,
    of (energies, residues), from the local spinon levels of the k-mesh of
    the loop and the transitions of the rotor (see the module docstring),
    summed over the spin and divided by the number of k-points. The
    spinon levels are those of the mean field, without a width, so that
    their occupations are exact, and gamma[j], the width of the f orbital
    of the site, is the imaginary part of every pole. Z is the one of the
    rotor that gives the transitions, so the part with dE = 0 is not
    negative. With delta, every pole of a transition with dE != 0, a
    Hubbard excitation, also takes the width from the conduction electrons
    at its energy (hubbard_widths, with the broadening delta and the
    widths gamma_c of the conduction orbitals of the pairs)."""
    from scipy.special import expit
    T = h.temperature
    ks = np.array(h.geometry.get_kmesh(nk=h.nk))
    hkgen = h.get_hk_gen()
    fall = np.array([p[1] for p in pairs])
    es, ws = [], [[] for s in sites]
    for k in ks:
        hk = np.asarray(algebra.todense(hkgen(k)))
        e, R, L, mult = _modes(hk, None, degenerate)
        es.append(e)
        for j, s in enumerate(sites):
            ws[j].append(_weights(R, L, mult, fall[s], fall[s]))
    es = np.concatenate(es)
    occ = expit(-es/T) # Fermi-Dirac
    allt = [] # the transitions of every site, None without a rotor
    for j, s in enumerate(sites):
        if not h.hubbard_U[s] > 0.0: # no rotor, no Hubbard bands
            allt.append(None)
            continue
        st = rotor_state(h.hubbard_U[s], -h.constraint_lambda[s],
                h.rotor_coupling[s], T)
        Z = abs(st.X)**2
        trans = rotor_transitions(st)
        if not any(dE == 0.0 for (dE, a, r) in trans):
            trans.append((0.0, 0.0, 0.0))
        # the coherent part, Z G_s, is in the k-resolved term
        allt.append([(dE, a - Z, r - Z) if dE == 0.0 else (dE, a, r)
                for (dE, a, r) in trans])
    widths = None
    if delta is not None:
        dEs = [dE for t in allt if t is not None for (dE, a, r) in t]
        span = (np.min(es) + min(dEs, default=0.0),
                np.max(es) + max(dEs, default=0.0))
        widths = hubbard_widths(h, pairs, sites, delta, gamma_c, span=span)
    out = []
    for j, s in enumerate(sites):
        if allt[j] is None:
            out.append((np.zeros(0), np.zeros(0)))
            continue
        w = np.concatenate(ws[j])/len(ks)
        # the transitions with dE = 0 are not Hubbard excitations
        poles = [es + dE - 1j*(gamma[j] + (widths[j](es + dE) if widths
            is not None and dE != 0.0 else 0.0)) for (dE, a, r) in allt[j]]
        res = [w*(a*(1.0 - occ) + r*occ) for (dE, a, r) in allt[j]]
        out.append((np.concatenate(poles), np.concatenate(res)))
    return out


def rotor_spectral_function(h, kpath=None, energies=None, delta=None,
        site=None, green=False, nk=100, ne=400, emax=None, gamma_c=0.0,
        gamma_f=0.0):
    """Spectral functions of the conduction electron c and of the f
    electron of a slave-rotor mean field of an Anderson lattice along a
    k-path, with the heavy bands and the Hubbard bands of f (see the module
    docstring).

    h: the Hamiltonian returned by
        AndersonLatticeHamiltonian.get_mean_field_hamiltonian.
    kpath: k-points in units of the reciprocal lattice vectors, or labels
        of high-symmetry points, as in get_bands. Default: the path of the
        geometry with nk points. A finite (0D) system has one k-point, and
        its spectral functions are the local ones.
    energies: array of energies, measured from the chemical potential.
        Default: ne points from -emax to emax, with emax given or 1.2 times
        the largest energy of a pole at the first k-point and of the
        Hubbard bands, plus 10*delta.
    delta: Lorentzian broadening of the levels. Default: 0.02 times the
        largest hopping of the conduction electrons.
    site: index of a moment, or a list of them. Default: the average over
        the moments of the cell.
    green: if True, return the retarded Green functions, complex, with
        "fc" too, instead of the spectral functions.
    gamma_c, gamma_f: width of the conduction orbitals of the pairs and of
        the f orbitals, a number or one per moment, as in
        KondoLatticeHamiltonian.get_composite_spectral_function: the
        orbital leaks into a flat bath, for a metallic substrate, and the
        loop does not know about it. A bath coupled to f = s e^{-i theta}
        gives the spinon the width Z gamma_f, so the heavy band has the
        width Z gamma_f, as Gamma_eff = Z Gamma of the paper. The Hubbard
        bands, the excitations of the bare orbital, take the width of the
        golden rule, which the single-site rotor does not give: an empty
        or a doubly occupied orbital decays through either spin, so every
        pole of G_inc has the half width 2 gamma_f plus the width from the
        conduction electrons at its energy (hubbard_widths), on top of
        delta. This is the half width 2 Gamma of the atomic peaks of the
        Anderson impurity, Gamma = pi rho V^2 the half width at U=0
        (arXiv:1302.3334, Sec. on the single-impurity problem). gamma_c
        broadens the conduction electrons of the coherent part, and the
        bath of that width.

    Returns (ks, energies, out), out a dictionary of arrays of shape
    (number of k-points, number of energies), one more leading index when
    site is a list, each the average over the two spin components:

        "cc": A_cc, the conduction electron,
        "ff": A_ff, the f electron, which integrates to one,
        "ff_incoherent": the part of A_ff that does not depend on k, the
              Hubbard bands, so that "ff" minus it is Z times the spinon
              bands,
        "cf": the spectral function of G_cf, i(G_cf - conj(G_fc))/(2 pi).
    """
    what = "the spectral function of the slave-rotor mean field"
    pairs = get_anderson_pairs(h, what)
    sites = pairstk.select_sites(site, len(pairs))
    if delta is None: delta = pairstk.scaled_energy(h, pairs, 2e-2)
    if not delta > 0.0:
        raise ValueError("delta must be positive, the broadening of the "
                "levels; got "+str(delta))
    width = pairstk.orbital_widths(h, pairs, gamma_c, gamma_f)
    degenerate = pairstk.is_spin_degenerate(h)
    ci = np.array([pairs[s][0] for s in sites])
    fi = np.array([pairs[s][1] for s in sites])
    X = np.asarray(h.rotor)[sites]
    gamma = np.zeros(len(sites)) # the width of the f orbital of each site
    gc = np.zeros(len(pairs)) # and of the conduction orbital of every pair
    if width is not None:
        gamma = width[2*fi]
        gc = width[[2*c for (c, f) in pairs]]
        # a bath coupled to f = s e^{-i theta} gives the spinon the width
        # Z gamma_f, the width of the heavy band
        width = width.copy()
        for m, (c, f) in enumerate(pairs):
            width[[2*f, 2*f+1]] *= abs(h.rotor[m])**2
        if not np.any(width > 0.0): width = None
    if h.dimensionality == 0: kpath = np.zeros((1, 3))
    else:
        kpath = np.asarray(h.geometry.get_kpath(kpath, nk=nk, write=False),
                dtype=float)
    # the Hubbard poles take 2 gamma_f from the bath under the orbital, an
    # empty or a doubly occupied orbital decaying through either spin, and
    # the width from the conduction electrons (hubbard_widths); an exact
    # diagonalization of one orbital in a bath gives the ratio 2.02 to the
    # width at U=0
    inc = incoherent_poles(h, pairs, sites, degenerate, 2.0*gamma,
            delta=delta, gamma_c=gc)
    hkgen = h.get_hk_gen()
    out = None
    for ik, k in enumerate(kpath):
        hk = np.asarray(algebra.todense(hkgen(k)))
        es, R, L, mult = _modes(hk, width, degenerate)
        w = dict(cc=_weights(R, L, mult, ci, ci),
                ff=_weights(R, L, mult, fi, fi)*np.abs(X[:, None])**2,
                cf=_weights(R, L, mult, ci, fi)*np.conjugate(X[:, None]),
                fc=_weights(R, L, mult, fi, ci)*X[:, None])
        if out is None:
            if energies is None:
                top = np.max(np.abs(es.real))
                for (p, r) in inc:
                    if len(p): top = max(top, np.max(np.abs(p.real)))
                if emax is None: emax = 1.2*top + 10*delta
                energies = np.linspace(-emax, emax, ne)
            energies = np.atleast_1d(np.asarray(energies, dtype=float))
            shape = (len(sites), len(kpath), len(energies))
            out = {key: np.zeros(shape, dtype=np.complex128)
                    for key in ("cc", "ff", "cf", "fc", "ff_incoherent")}
        pole = 0.5/(energies[:, None] + 1j*delta - es[None, :]) # spin average
        for key in ("cc", "ff", "cf", "fc"):
            out[key][:, ik, :] = w[key]@pole.T
    z = energies + 1j*delta
    for j, (p, r) in enumerate(inc): # the same at every k
        g = np.zeros(len(energies), dtype=np.complex128)
        for c in range(0, len(p), 4096): # pieces of the poles
            g += (0.5/(z[:, None] - p[None, c:c+4096]))@r[c:c+4096]
        out["ff_incoherent"][j, :, :] = g[None, :]
    out["ff"] += out["ff_incoherent"]
    if not green:
        fc = out.pop("fc")
        out["cf"] = 1j*(out["cf"] - np.conjugate(fc))/(2*np.pi)
        for key in ("cc", "ff", "ff_incoherent"):
            out[key] = -out[key].imag/np.pi
    if site is None:
        out = {key: np.mean(val, axis=0) for (key, val) in out.items()}
    elif np.ndim(site) == 0:
        out = {key: val[0] for (key, val) in out.items()}
    return kpath, energies, out
