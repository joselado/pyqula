"""KondoLatticeHamiltonian: Abrikosov-pseudofermion (Read-Newns) mean-field
theory for the Kondo lattice / periodic Anderson model -- the standard
minimal model of heavy-fermion compounds.

Each localized moment is represented as S_j = 1/2 f_j^dagger sigma f_j
(Abrikosov pseudofermions), subject to the hard local constraint
f_j^dagger f_j = 1, and exchange-coupled to a conduction electron at the
same site through the Coqblin-Schrieffer Kondo interaction -- or, with J
given as a function of two positions, to the conduction electrons of other
sites and of other unit cells, one hybridization field per bond (see
scftk/kondolattice.py). Following
P. Coleman, "Heavy Fermions: electrons at the edge of magnetism",
arXiv:cond-mat/0612006, Sec. II.C ("The Large N Kondo Lattice", Eq.
65-99), this is decoupled in the large-N (here N=2, spin-1/2) saddle-point
approximation into a self-consistent hybridization field
V_j = -(J/2) <c_j^dagger f_j> (a composite fermion, "half electron, half
spin-flip", Eq. 100-102) plus a Lagrange multiplier lam_j enforcing
<f_j^dagger f_j> = 1 -- see scftk/kondolattice.py for the SCF
loop and the exact equations it implements.

Normalization: J here is Coleman's Coqblin-Schrieffer coupling (Eq. 73,
entering the interaction as J/N). For N=2 it is the coefficient of a Kondo
term written as J S_j.s_j, with s_j = (1/2) c^dag sigma c, since
sum_ab S_ab c^dagger_b c_a = 2 S.s; it is twice the J' of a term written as
J' (c^dag sigma c).S. The Schrieffer-Wolff transformation of the symmetric
Anderson model gives J = 8 t^2/U in this convention (andersonlattice.py).

Physically, the T=0 large-N theory predicts the textbook heavy-fermion band
structure: an indirect hybridization gap of width ~ T_K = D*exp(-1/(J*rho))
(Eq. 88-89) separating a renormalized/"heavy" quasiparticle band (effective
mass m*/m ~ 1 + q/(rho*T_K), Eq. 99) from the rest of the conduction band,
with the Kondo scale T_K exponentially sensitive to J*rho (rho = conduction
band density of states at the Fermi level) -- i.e. a hybridization that, in
principle, turns on continuously (if exponentially slowly) as soon as J>0.
This SCF loop, however, necessarily runs at a finite Fermi-Dirac smearing
T>0 (its `T` kwarg -- needed for numerical stability of the local
constraint's feedback, see scftk/kondolattice.py's docstring),
and observably (see tests/kondolattice/) shows a genuine finite-temperature
Kondo crossover instead of a continuously-vanishing gap: for J*rho too
small that T_K(J) < T, thermal smearing washes out the hybridization
entirely and V=0 is the ONLY self-consistent solution; the threshold J at
which a nonzero V first appears moves to smaller J as T is lowered
(consistent with, not contradicting, the T=0 exponential-onset picture
above). Right at and above that threshold, V jumps directly to an O(1)
value rather than growing continuously from zero -- e.g. for the 1D chain
in tests/kondolattice/, V=0 is the only solution up to J=1.0 (at T=0.02),
then a second, distinct solution appears abruptly at V~0.14 by J=1.05 --
so within this finite-T mean field the onset is first-order-like, with
V=0 and V!=0 coexisting as self-consistent solutions on either side of
(and, likely, exactly at) the threshold, rather than the T=0 theory's
single, continuously-connected branch.

V=0 is always itself a self-consistent solution of the saddle-point
equation (Eq. 77), exactly like the trivial root of the BCS gap equation --
an unseeded SCF run (the default, mf=None) starts there and stays there
even for a J that also supports a genuine hybridized state; a seed away
from zero (mf=(V, lam), see get_mean_field_hamiltonian below) is needed to
find that other state. Where both coexist, the hybridized state is the
true ground state, with the lower grand potential at the same chemical
potential and T -- see tests/kondolattice/test_kondolattice.py::
test_kondo_branch_has_lower_energy_than_trivial_branch. The energy that
return_total_energy=True gives is that grand potential per unit cell,
-T (1/Nk) sum_kn ln(1+exp(-(e_kn-mu)/T)) plus Eq. 83's constants
sum N|V|^2/J - sum lam Q, so it is stationary in V and lam at the
converged point and its derivative in mu is minus the electron count
(tests/kondolattice/test_kondolattice_energy.py).

Only the U(1) (hybridization-only) large-N saddle point is implemented --
this is the same approximation level Coleman's review presents as the
standard Kondo-lattice mean field theory (the Read-Newns path integral,
Eq. 80-81); it does not capture magnetism or superconductivity (both
explicitly listed among the large-N approach's known limitations in the
review's Sec. II.D), nor the combined Kondo-Heisenberg (RKKY + Kondo,
Eq. 133-134) model, which needs a Nambu-doubled SU(2) gauge theory and is
out of scope here."""
import numpy as np

from . import check
from .hamiltonians import Hamiltonian, _mean_field_scf_result
from .htk import fusion
from .scftk.kondolattice import kondo_lattice_mean_field


class KondoLatticeHamiltonian(Hamiltonian):
    """A Hamiltonian for Abrikosov-pseudofermion mean-field theory of the
    Kondo lattice / periodic Anderson model, built from a conduction-
    electron Hamiltonian `hc`.

    A second, initially decoupled sublattice of localized f-sites (one per
    site of `hc`'s geometry, offset in z purely so the two sublattices do
    not spatially overlap) is fused on top of `hc` with zero bare hopping
    -- see the module docstring for the physics. The Kondo coupling is
    supplied entirely through get_mean_field_hamiltonian's `J` kwarg, a
    number for an onsite coupling::

        from pyqula import geometry
        from pyqula.kondolattice import KondoLatticeHamiltonian
        gc = geometry.chain()
        hc = gc.get_hamiltonian(has_spin=True)   # conduction electrons
        h = KondoLatticeHamiltonian(hc)
        seed = ([0.3+0.0j], [0.0])   # (V, lam) -- see the module docstring
                                      # for why an unseeded run finds V=0
        h2 = h.get_mean_field_hamiltonian(J=1.5, filling=0.15, nk=150, mf=seed)
        h2.local_occupation   # <n_f,j> per localized site, target 1.0
        h2.hybridization      # converged V_j per localized site
        h2.constraint_lambda  # converged per-site Lagrange multipliers

    or a function J(rc, rm) of the position rc of a conduction site and the
    position rm of the site that holds a moment, for a coupling between
    different sites, in the same cell or in different cells (every bond up
    to the distance rcut, 5.0 by default for a periodic system and every
    pair for a finite one; a bond with J=0 is dropped)::

        def J(rc, rm): # onsite 1.5, and 0.4 to the first neighbors
            d = np.linalg.norm(rc - rm)
            if d < 1e-3: return 1.5
            if abs(d - 1.0) < 1e-3: return 0.4
            return 0.0
        h2 = h.get_mean_field_hamiltonian(J=J, filling=0.15, nk=150,
                                          mf=(0.3, 0.0))
        h2.kondo_bonds    # the bonds (c, m, R, J_b): the moment m of the
                          # cell 0 and the conduction site c of the cell R
        h2.hybridization  # one converged V_b per bond, in the same order

    The bonds are sorted by moment and then by distance, so for a number J
    there is one bond per moment and hybridization keeps one V per moment.
    The seed mf=(V, lam) takes one V per bond and one lam per moment, or a
    number for all of them.

    With `form_factor=`, a function phi(rc, rm), each moment is coupled to
    one combination of conduction orbitals, psi_m = sum phi c, instead of
    one independent channel per bond (the p-wave Kondo chain of
    arXiv:1403.6819 is psi_m = c_{m+1} - c_{m-1}; see
    scftk/kondolattice.py)::

        def phi(rc, rm): # the two first neighbors, with opposite signs
            d = rc[0] - rm[0]
            return np.sign(d)/np.sqrt(2.) if abs(abs(d)-1.0) < 1e-6 else 0.0
        h2 = h.get_mean_field_hamiltonian(J=3.0, form_factor=phi,
                                          filling=0.5, nk=200, mf=(1.0, 0.0))
        h2.hybridization      # one V per moment, the hopping of a bond is
                              # V times h2.kondo_form_factor of the bond

    J is then the coupling of the channel, a number or a function read at
    the site of the moment, and the seed takes one V per moment.

    `fermi=` holds a chemical potential fixed in the loop, in place of the
    one that `filling` gives. The f level follows it through lam, so it
    is the chemical potential of the conduction electrons, and the way to
    dope a finite system, where the one of `filling` is pinned at the flat
    f level. `h2.conduction_occupation` is the number of conduction
    electrons on the site of each moment, and `h2.conduction_electrons`
    their number in the unit cell.

    `conduction_electrons=` holds that number instead, per unit cell or in
    the whole of a finite system, and the loop finds the chemical
    potential, which comes back as `h2.fermi`. For an open chain of 10
    sites with one hole, with the form factor above::

        g = geometry.chain().get_supercell(10)
        g.dimensionality = 0 # a finite chain
        h = KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
        h2 = h.get_mean_field_hamiltonian(J=3.0, form_factor=phi,
                conduction_electrons=9, mf=(1.0, 0.0), T=1e-2, tol=1e-7)
        h2.fermi                 # the chemical potential found, -0.6798
        h2.conduction_electrons  # 9, to tol

    The f fermions are not counted, the constraint holds one on every
    moment. For the fields of each iteration the loop finds the lam of
    every moment and the chemical potential that hold the occupations,
    so every iterate has the number (see
    scftk.kondolattice.kondo_lattice_mean_field for the method and for
    what was measured). The number does not have to be whole, it needs
    T > 0, and it cannot be given together with `fermi`; `filling` is
    then not used. With `return_total_energy=True` the energy is the free
    energy, the grand potential plus the chemical potential times the
    total number of fermions, so two states with the same number compare
    by it. The state is a solution of the mean-field equations at
    `h2.fermi`, and where the loop with `fermi=` at that value converges
    it gives the same state; it does not always converge to it. Where the
    chemical potential goes down with the number, the loop with `fermi=`
    gives another state with a lower grand potential, which in a periodic
    cell is phase separation, and the held state is the solution
    constrained to the cell. A whole number of electrons in a finite
    system can put the chemical potential inside a gap of the levels, and
    then `h2.fermi` is the exact solution at `T`, where the tails of the
    Fermi function balance, close to the middle of the gap and the same
    for every seed up to the error of the occupations.

    `filling` sets a lattice-wide chemical potential ONCE, from the bare
    (V=0, lam=0) conduction+f bands, and holds it fixed through the SCF
    loop (Hamiltonian.get_fermi4filling's usual fraction-of-all-spin-
    orbitals convention, covering both the conduction and f sectors, but
    see scftk.kondolattice.kondo_lattice_mean_field's docstring
    for why it is not re-solved every iteration, and for its "avoid the
    bare f-sector's massively degenerate flat band" caveat); the local
    constraint on the f-sector is enforced separately and automatically,
    not through this kwarg. `mf=(V, lam)` restarts the SCF loop from a
    previous run's converged (or intermediate) `(h2.hybridization,
    h2.constraint_lambda)` pair, on the lattice `h` before its mean field
    (a converged `h2` holds these fields in its hoppings, so the loop
    refuses it), instead of the default all-zero guess (see
    the module docstring for why a nonzero seed is generally needed at
    all). `rcut=`, `nk=`, `mix=`, `tol=`, `maxiter=`, `T=` are
    forwarded to the SCF loop (scftk.kondolattice.kondo_lattice_mean_field)
    unchanged. With `return_total_energy=True` it also returns the grand
    potential per unit cell at the fixed chemical potential and at the
    smearing `T` of the loop (see the module docstring).

    The routines below work with any of these couplings, since they take
    the Bloch Hamiltonian of the converged mean field with all its bonds.
    Their own `J=` keyword, which sets the amplitude of the composite
    fermion of a site, takes the same number or function. The composite
    spectral function uses every bond that touches the conduction site,
    and the cotunneling spectrum the onsite bond of each moment.

    An external Zeeman/magnetic field couples EXACTLY to both fermion
    species here (the conduction electron and the localized moment
    S_j=1/2 f_j^dagger sigma f_j, already bilinear in f -- see the module
    docstring) -- it is a single-particle term, added via the inherited
    Hamiltonian.add_zeeman/add_exchange called on this instance BEFORE
    get_mean_field_hamiltonian, exactly like SpinonHamiltonian::

        h = KondoLatticeHamiltonian(hc)
        h.add_zeeman([0., 0., 0.05])  # or h.add_exchange([0.,0.,0.05])
        h2 = h.get_mean_field_hamiltonian(J=1.5, filling=0.15, nk=150, mf=seed)

    add_zeeman applies to EVERY site in this fused Hamiltonian's geometry,
    i.e. both the conduction and the f sublattice (offset in z, see
    __init__) -- pass a position-dependent callable instead of a constant
    vector to target only one of them. As with SpinonHamiltonian, the
    argument is the coefficient of sigma, not of S=sigma/2. The f-site
    local constraint (a total-occupation, not a spin, constraint) stays
    exact under a field. Genuine physics, not a bug: a field competes with
    the Kondo singlet, so |V| SHRINKS as the field grows at fixed J, and a
    strong enough field destroys the hybridized state entirely -- the SCF
    then correctly reports non-convergence (get_mean_field_hamiltonian
    raises scftk.convergence.MeanFieldConvergenceError), the same
    "decays toward the always-self-consistent V=0 branch" signal a
    subcritical J produces (see kondo_lattice_mean_field's `residual`
    docstring) -- not a smaller-but-nonzero V. See
    tests/kondolattice/test_kondolattice_zeeman.py."""

    def __init__(self, hc=None):
        super().__init__(None)
        if hc is None: return
        fuse_localized_orbitals(self, hc, "KondoLatticeHamiltonian")

    def get_supercell(self, nsuper, **kwargs):
        """The supercell, as Hamiltonian.get_supercell, with a localized site
        on top of every conduction site that has one in the unit cell. It
        is a lattice of the same model, whose mean field is then run in
        the larger cell. A converged mean field is refused: see
        supercell_of_lattice"""
        hs = super().get_supercell(nsuper, **kwargs)
        return supercell_of_lattice(hs, self, "KondoLatticeHamiltonian")

    def set_finite_system(self, n=1, periodic=False):
        """The finite system of n repetitions of the unit cell, as
        Hamiltonian.set_finite_system. With periodic=True, before the mean
        field, the coupling has to be onsite: see closed_cluster"""
        hs = super().set_finite_system(n=n, periodic=periodic)
        return closed_cluster(hs, self, periodic)

    def remove_sites(self, store):
        """Keep only the sites where store is 1 (or True), as
        Hamiltonian.remove_sites, in the order of h.geometry: in the cell the
        class builds, the conduction sites first and then the localized
        ones, and in a supercell of n repetitions the same in every unit
        cell. A moment can be removed alone, which leaves its conduction
        site without a Kondo coupling, but not the conduction site of a
        moment that stays, and only before the mean field: see
        pairs_after_removal"""
        pairs = pairs_after_removal(self, store, "KondoLatticeHamiltonian")
        super().remove_sites(store)
        self._kondo_pairs = pairs

    def get_mean_field_hamiltonian(self, return_total_energy=False, **kwargs):
        require_normal_spinful(self, "KondoLatticeHamiltonian")
        if hasattr(self, "constraint_lambda"):
            raise ValueError("this KondoLatticeHamiltonian is a converged "
                    "mean field, whose hoppings hold the hybridization and "
                    "the multipliers already. Run the loop on the lattice "
                    "before its mean field; mf=(h2.hybridization, "
                    "h2.constraint_lambda), with h2 this Hamiltonian, "
                    "starts from its state")
        if callable(kwargs.get("J")) or kwargs.get("form_factor") is not None:
            require_onsite_coupling(self, "a function J(rc, rm) or a form "
                    "factor")
        scf = kondo_lattice_mean_field(self, self._kondo_pairs, **kwargs)
        if scf.converged:
            scf.hamiltonian.local_occupation = scf.local_occupation
            scf.hamiltonian.hybridization = scf.hybridization
            scf.hamiltonian.kondo_bonds = scf.kondo_bonds
            scf.hamiltonian.kondo_form_factor = scf.form_factor
            scf.hamiltonian.conduction_occupation = scf.conduction_occupation
            scf.hamiltonian.conduction_electrons = scf.conduction_electrons
            scf.hamiltonian.constraint_lambda = scf.constraint_lambda
        return _mean_field_scf_result(scf, return_total_energy)

    def get_cotunneling_didv(self, **kwargs):
        """Cotunneling STM dI/dV of a converged Kondo lattice mean field,
        resolved by Kondo pair: the tip tunnels into psi = tc*c + tf*f
        (Maltseva, Dzero and Coleman, arXiv:0910.1138), giving
        tc^2 N_cc + tf^2 N_ff + 2 tc tf N_cf at the site under the tip.
        Call it on the Hamiltonian returned by get_mean_field_hamiltonian.
        Returns (energies, dIdV), plus the cc, ff and interference parts
        with return_parts=True; see kondotk.cotunneling.cotunneling_didv
        for the keywords (tc, tf, J, nk, delta, T, site). nk and T are by
        default the k-mesh and the temperature of the loop; another nk,
        such as a finer mesh, is read as given."""
        from .kondotk import cotunneling
        return cotunneling.cotunneling_didv(self, **kwargs)

    def get_composite_spectral_function(self, **kwargs):
        """Momentum-resolved spectral functions of the conduction electron
        c and of the composite fermion F = (2/3) (sigma.S) c, an electron
        together with a spin flip of the moment, and the propagator g_F of
        the composite fermion without its hybridization: the matrix
        spectral function of Chen, Stoudenmire, Komijani and Coleman,
        arXiv:2302.09701, in the mean field, where F is the f fermion
        times an amplitude. Call it on the Hamiltonian returned by
        get_mean_field_hamiltonian. Returns (ks, energies, out) with out a
        dictionary with "cc", "FF", "cF" and "gF"; see
        kondotk.compositespectrum.composite_spectral_function for the
        keywords (kpath, energies, delta, J, hybridization_scale, site,
        nk, and gamma_c and gamma_f for a width of the orbitals). With
        J= and a coupling to other sites, F is the composite fermion of
        the conduction site c of the pair, the sum of the composite
        fermions of the bonds that touch it weighted by their couplings,
        normalized by J_c = sqrt(sum_b J_b^2). So the index of "FF" and
        "cF" is a conduction site, and F is what enters the Green function
        of that conduction electron, its T-matrix. For a tip above one
        moment use J=None (F=f) or get_cotunneling_didv."""
        from .kondotk import compositespectrum
        return compositespectrum.composite_spectral_function(self, **kwargs)

    def get_moment_spinchi(self, **kwargs):
        """Dynamical spin susceptibility of the local moments of a
        converged Kondo lattice mean field, the convolution of two f
        propagators, dressed with a residual interaction U(q) in the
        random phase approximation, 1/(1/chi - U): the mean-field and RPA
        susceptibilities of arXiv:2302.09701. Call it on the Hamiltonian
        returned by get_mean_field_hamiltonian. Returns (energies, chi)
        with one matrix between the moments of the unit cell per energy;
        see kondotk.momentchi.moment_spinchi for the keywords (q,
        energies, U, nk, delta, T, hybridization_scale)."""
        from .kondotk import momentchi
        return momentchi.moment_spinchi(self, **kwargs)

    def get_moment_magnon_chern(self, window, **kwargs):
        """Chern number of a band of the magnon of the moments, the spin
        exciton of the local moments of a converged two-dimensional Kondo
        lattice mean field, from the null vectors of the RPA kernel with
        the residual interaction U(q) at its zeros inside the frequency
        window. Call it on the Hamiltonian returned by
        get_mean_field_hamiltonian; see chitk.kernelchern.moment_rpa_chern
        for the keywords (U, bands, nq, nk, T, channel,
        hybridization_scale, shift, tol, full_output)."""
        from .chitk import kernelchern
        return kernelchern.moment_rpa_chern(self, window, **kwargs)


def supercell_of_lattice(hs, h, name):
    """Return hs, the supercell of the lattice h of the class name, with
    the pairs of conduction and localized sites of h repeated in it, one
    pair per moment, in the order of the localized sites of hs. The
    conduction site of a moment is the copy in the same unit cell.

    A converged mean field is refused in any cell but its own, with the
    same lattice vectors and the same sites in the same order up to a
    common shift, since its bonds and its fields are those of that cell"""
    if _same_cell(hs.geometry, h.geometry): return hs
    if hasattr(h, "constraint_lambda"):
        raise NotImplementedError("the supercell of the converged mean "
                "field of a "+name+" is not implemented: its bonds and its "
                "fields are those of the cell it was converged on. Take the "
                "supercell of the "+name+" before "
                "get_mean_field_hamiltonian and run the mean field on it. "
                "The ribbon and the film of a converged mean field are "
                "implemented, with the fields of the bulk")
    from .unfolding import get_supercell_map
    M, R, primal = get_supercell_map(hs.geometry, h.geometry)
    D, r = split_cells(M, R)
    site = {(int(p), *ri): i for i, (p, ri) in enumerate(zip(primal,
            r.tolist()))}
    conduction = {fi: ci for (ci, fi) in h._kondo_pairs}
    pairs = [(site[(conduction[int(p)], *r[i].tolist())], i)
            for i, p in enumerate(primal) if int(p) in conduction]
    shift = np.zeros_like(D)
    for (ci, fi) in pairs: shift[fi] = D[ci] - D[fi]
    if np.any(shift): shift_sites(hs, shift, M, R)
    hs._kondo_pairs = pairs
    return hs


def split_cells(M, R):
    """The unit cell R of every site, one per row, written as R = r + D M,
    with D a cell of the supercell of matrix M and r one of the unit cells
    inside it. Returns D and r"""
    D = np.floor(R@np.linalg.inv(M) + 1e-6).astype(int)
    return D, R - D@M


def _same_cell(gs, g):
    """True when gs has the lattice vectors of g and the same sites in the
    same order, up to a common shift"""
    if gs.r.shape != g.r.shape: return False
    dr = gs.r - g.r # the shift of every site
    a = [[gi.a1, gi.a2, gi.a3][:gi.dimensionality] for gi in (g, gs)]
    return np.allclose(dr, dr[0], rtol=0., atol=1e-6) and \
            np.allclose(a[0], a[1], rtol=0., atol=1e-6)


def shift_sites(hs, shift, M, R):
    """Move, in place, every site i of the supercell hs by the lattice
    vector shift[i] of hs, which is the same crystal with another choice of
    the sites of its cell. The hoppings, the interaction of a mean field and
    the records of the unit cells follow the sites. M and R are the matrix
    of the supercell and the unit cell of every site.

    A general supercell matrix takes the sites inside a box, and the
    localized sites are drawn above their conduction sites, so when the
    cell is periodic along z the two sites of a pair can come from
    different cells of the supercell"""
    from scipy.sparse import coo_matrix, csc_matrix
    from .htk.supercell import keep_format, map_interaction
    from .multihopping import MultiHopping
    g = hs.geometry
    g.r = g.r + shift@np.array([g.a1, g.a2, g.a3])
    g.r2xyz()
    g.center()
    g.get_fractional()
    g.supercell_replica = R + shift@M
    if g.supercell_ancestor_records is not None:
        g.supercell_ancestor_records = [(Ma, na + shift@Ma, pa)
                for (Ma, na, pa) in g.supercell_ancestor_records]
    def moved(blocks, sparse):
        """The {cell: matrix} dictionary with the sites moved"""
        out = {}
        for d, m in blocks.items():
            m = coo_matrix(m)
            no = m.shape[0]//len(g.r) # orbitals per site
            # the site i of the cell 0 and the site j of the cell d
            dn = np.array(d) + shift[m.row//no] - shift[m.col//no]
            out.setdefault((0, 0, 0), csc_matrix(m.shape, dtype=m.dtype))
            for key in np.unique(dn, axis=0):
                s = np.all(dn == key, axis=1)
                block = csc_matrix((m.data[s], (m.row[s], m.col[s])),
                        shape=m.shape)
                key = tuple(int(x) for x in key)
                out[key] = out[key] + block if key in out else block
        return out if sparse else {d: m.todense() for d, m in out.items()}
    hs.set_multihopping(MultiHopping(moved(hs.get_dict(), hs.is_sparse)))
    map_interaction(hs, lambda v: keep_format(v, moved))


def closed_cluster(hs, h, periodic):
    """Return hs, the finite system of the lattice h, marked as closed on
    itself when periodic is True. The hoppings of a closed cluster are
    folded onto its one cell, while a coupling given as a function of two
    positions sees an open cluster, so the mean field refuses it: see
    require_onsite_coupling"""
    if periodic and h.dimensionality > 0: hs._closed = True
    return hs


def require_onsite_coupling(h, what):
    """Refuse the coupling what, which joins different sites, in a cluster
    that closes on itself, where its bonds across the boundary would be
    missing"""
    if getattr(h, "_closed", False):
        raise NotImplementedError(what+" joins different sites, and in a "
                "cluster closed with set_finite_system(periodic=True) its "
                "bonds across the boundary are not implemented. Run the mean "
                "field on the supercell of n repetitions, "
                "h.get_supercell(n), with nk=1, which is the same cluster, "
                "or on the unit cell with nk=n")


def bands_of_mean_field(h):
    """The converged mean field of a Kondo or Anderson lattice as an
    ordinary Hamiltonian: the same hoppings, hybridization included, with
    the Fermi level, the temperature and the k-mesh of the loop, and
    without the pairs and the fields of its moments. A ribbon or a film cut
    from it has the bands of the bulk mean field with open edges, and the
    readouts of the moments refuse it, since it is not converged with its
    edges. Any other Hamiltonian is returned as it is, and so is a lattice
    before its loop, whose Kondo coupling an ordinary Hamiltonian would
    lose"""
    if not (hasattr(h, "_kondo_pairs") and hasattr(h, "constraint_lambda")):
        return h
    out = Hamiltonian(h.geometry)
    kept = set(vars(out)) | {"intra", "hopping", "fermi", "nk"}
    vars(out).update({name: value for (name, value) in
            vars(h.get_multicell()).items() if name in kept})
    return out


def pairs_after_removal(h, store, name):
    """The (c, f) site pairs of the lattice h of the class name after
    h.remove_sites(store), with the sites numbered as in the cell that is
    left, one pair per moment that stays. A converged mean field is
    refused, since its fields are those of the cell with every site, and so
    is a moment that stays without its conduction site, which would be read
    as a conduction electron"""
    if hasattr(h, "constraint_lambda"):
        raise NotImplementedError("the mean field of a "+name+" was "
                "converged with every site of its cell, so its sites "
                "cannot be removed; call remove_sites on the "+name
                +" before get_mean_field_hamiltonian")
    kept = np.flatnonzero(np.array(store, dtype=int) == 1)
    new = {int(old): i for i, old in enumerate(kept)} # index in the new cell
    pairs = [(ci, fi) for (ci, fi) in h._kondo_pairs if fi in new]
    if len(pairs) == 0:
        raise ValueError("remove_sites takes away every moment of the "+name
                +", which leaves no Kondo coupling; use the Hamiltonian of "
                "the conduction electrons")
    for (ci, fi) in pairs:
        if ci not in new:
            raise ValueError("remove_sites takes away the conduction site "
                    +str(ci)+" and keeps the moment on it, the site "+str(fi)
                    +"; remove the moment too")
    return [(new[ci], new[fi]) for (ci, fi) in pairs]


def require_normal_spinful(h, name):
    """Raise unless the Hamiltonian h of the lattice of the class name has
    two components per site, the two spins, and is Hermitian. The site
    pairs are read as the spin orbitals 2 i and 2 i + 1, which are other
    orbitals in a Nambu or in a spinless matrix"""
    what = "the mean field of a "+name
    check.require_spin(h, what)
    if h.has_eh:
        raise ValueError(name+" does not support a "
                "BdG (Nambu) conduction-electron Hamiltonian")
    check.require_hermitian(h, what)


def fuse_localized_orbitals(self, hc, name):
    """Build in self the conduction electrons of hc with a second, initially
    decoupled sublattice of localized f-sites on top, one per site of hc's
    geometry, offset in z purely so that the two sublattices do not
    spatially overlap, with zero bare hopping; self._kondo_pairs are the
    (c, f) site pairs. name is the class, for the error message."""
    if hc.has_eh:
        raise ValueError(name+" does not support a "
                "BdG (Nambu) conduction-electron Hamiltonian")
    check.require_hermitian(hc, "the mean field of a "+name)
    hc = hc.copy()
    hc.turn_spinful()
    hc = hc.get_dense()
    nc = len(hc.geometry.r)
    gf = hc.geometry.copy()
    gf.r = gf.r.copy()
    gf.r[:, 2] += 1.0 # offset only so the two sublattices do not overlap
    gf.r2xyz()
    hf = gf.get_hamiltonian(has_spin=True, tij=[0.0]) # localized, no bare hopping
    h0 = fusion.hamiltonian_fusion(hc, hf)
    # re-run the base __init__ against the fused geometry -- the first
    # call (geometry=None, before h0 existed) left
    # dimensionality/num_orbitals at their geometry=None defaults (0),
    # which silently collapses get_fermi4filling/eigenvalues etc. to a
    # single (Gamma-point-only) k-point for any dimensionality>0 system
    Hamiltonian.__init__(self, h0.geometry)
    self.set_multihopping(h0.get_multihopping())
    self.is_multicell = h0.is_multicell
    self._kondo_pairs = [(i, nc + i) for i in range(nc)]
