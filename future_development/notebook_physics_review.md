# Physics review of the notebooks, and the fixes it led to (2026-09-26)

Every executed notebook in `jupyter-notebooks/` was read against its own
figures and printed numbers: the 82 functionality notebooks linked from the
README's FUNCTIONALITIES list, then the 11 tutorials. For each one the question
was whether the case and the result make physical sense: printed numbers
against the analytic value where one exists, every claim in the prose against
the figure, and the convention in the source (spin degeneracy, the
normalization of a coupling, the sign of an invariant) before calling anything
a mismatch. A second pass then fixed what the review found, in the library and
in the notebooks, and re-executed every notebook whose case or output changed.

## Literature cells

56 notebooks end with a "Comparison with the literature" cell that says which
figure, equation or result of which paper the notebook reproduces ("... compare
with Fig. 2 in Ref. [1]"), with the journal reference from the arXiv abstract
page (or crossref when arXiv lists none) and an arXiv link. Each figure or
equation number was read in the paper itself (`pdftotext` of the arXiv PDF);
papers older than arXiv (Haldane 1988, BTK 1982, Onsager 1944, Jackiw-Rebbi
1976, ...) are cited by DOI and never with a figure number. All 85 titles and
journal references were checked against arXiv and crossref by script. Where the
notebook differs from the paper (a normalization, spinful against spinless, a
different lattice) the cell says so. The conventions that came up again and
again:

- the Haldane amplitude is $(\sqrt3/2)t_2$, so the phase boundary at
  $\phi=\pi/2$ sits at $|m|=4.5\,t_2$ rather than $3\sqrt3\,t_2$
- `add_soc(λ)` is Kane-Mele's $\lambda_{SO}=(\sqrt3/2)\lambda$ on the flat
  honeycomb lattice, a Dirac mass of $4.0\lambda$ on
  `buckled_honeycomb_lattice`, whose bonds are shorter in plane, and
  Fu-Kane-Mele's $\lambda_{SO}=2\lambda/3$ on the diamond lattice
- `add_rashba(c)` is Kane-Mele's $\lambda_R=c$
- the default Hamiltonian is spinful
- `get_magnetization()` returns $\langle\sigma\rangle$, and
  `extract("mz")` returns the exchange field $Um/2$, not the moment
- the RKKY map uses $J>0$ ferromagnetic, the opposite of the classical-spin
  notebooks

## What the fix pass changed in the library

Each item has a regression test that fails on the old code, and each test file
that moved records the old and new value and why.

- **Kane-Mele and Haldane couplings on multicell Hamiltonians**
  (`kanemele.py`) only reached the cells that already had a first-neighbour
  hopping: on the diamond lattice 6 of the 12 second-neighbour bonds, so the
  spectrum was not cubic symmetric and $E(W)$ was $\pm0.33$ instead of
  $\pm0.53$ for `add_soc(0.1)`; a 3D stack of Haldane layers missed 2 of 6.
  The $\mathbb Z_2$ indices of topology 10 are unchanged. The sentence
  written here then, that 2D results are unchanged, was wrong (found on 29
  November 2026 while re-running the Advanced Quantum Materials 2025
  notebooks): on `geometry.honeycomb_lattice()` each site had 4 of its 6
  Kane-Mele bonds before the fix and has 6 after it, so the bulk spin-orbit
  mass of `add_soc(0.1)` went from 0.30 to 0.45, which is
  $3\sqrt3\lambda_{SO}$ with $\lambda_{SO}=(\sqrt3/2)\,0.1$.
- **Non-Hermitian mean field**: the density matrix went through `eigh`, which
  reads the lower triangle, so gain, loss and non-reciprocity were silently
  dropped. The SCF now uses the biorthogonal density matrix
  $\sum f(\mathrm{Re}E)|R\rangle\langle L|$ (Brody arXiv:1308.2609), with the
  Hatano-Nelson imaginary gauge transformation as its exact test; the
  Hermitian path is bit for bit unchanged. `set_filling` takes the real parts
  too.
- **`Vr` and `Jr` in the SCF are per pair**, as V1 is and as the BSE and the
  charge RPA take them; they were effectively $2V_r$. The graphene Coulomb
  reference moved from 140.48297 to 136.51566 (exactly the old code at
  $V_r/2$). That test was removed on 6 October 2026: its ferromagnet was an
  artifact of the 4x4 mesh, the Fermi level sitting inside an 8-fold
  degenerate shell whose filling a tie-break decides, so the moment was two
  states' worth (1/32 per site, 1/128 at an 8x8 mesh, zero at $T=0.01$) and
  another machine filled the shell differently. Here the old code at
  $V_r/2$ and the new one at $V_r$ give the same 137.98281, which confirms
  the per-pair convention, but not the recorded number.
- **Charge RPA** (`chitk/densitychi.py`) put every neighbour shell in at half
  strength; `V(q)` on a chain is now $2V_1\cos q$.
- **Exactly degenerate pairs in the Lindhard function** (`chiAB.py`,
  `chijax.py`) were dropped; they now give $f'$ at $\omega=0$ (the static,
  compressibility limit) and vanish for $|\omega|\gg\delta$. At nesting q
  with a mesh through the nesting points the static value was 4% off
  ($-1.1635$ against $-1.2135$).
- **p-wave magnet**: the claim that it gives a nonlinear spin current at
  $l=0$ was $k$-mesh noise (the $l=0$ entry is a zone integral of a total
  derivative, and the p-wave bands are one rigidly shifted cosine per spin);
  removed from docstrings, guide, example and the test that asserted it.
- **Wannier Hamiltonian** is Hermitian at every $k$: hoppings on the
  Wigner-Seitz cells of the $n_k$ supercell with Wannier90's degeneracy
  weights. The default initial guess is deterministic (SCDM column selection,
  arXiv:1507.03354); the random draw ended in a wrong minimum in 3 of 12 runs.
- **KPM resolution**: `delta` is now the half width of a level's peak in every
  KPM routine (`kpmtk.kernels.jackson_npol`), as in the ED and Green's
  function modes; before, the same `delta` gave widths from $0.37\delta$ to
  $1.86\delta$. Also fixed: `get_dos(use_kpm=True)` ignored `energies`,
  `dm_vivj_energy` mixed two kernels, `correlator0d`'s file had its columns in
  the wrong order.
- **Local probe S-matrix** carried an $i\delta_{smatrix}$ sink on the central
  blocks, which left an in-gap floor of $\sim10^{-11}$ ($\kappa(0)=0.80$ at
  weak coupling); it is now unitary to $10^{-15}$ and $\kappa(0)=2.000$.
- **Real-space Chern marker** is normalized by each site's Voronoi area; the
  old disk estimate read 3% low on a triangular island. Crystalline islands
  now give exactly 1 (spinless) and 2 (spinful).
- **Amorphous Chern insulator** (new): `geometry.amorphous_lattice` and the
  Agarwala-Shenoy model (arXiv:1701.00374) in `geometrytk/amorphous.py`, so
  the README bullet on amorphous systems is now true.
- **Quantum metric in Cartesian coordinates**: `coordinates="cartesian"` in
  `topologytk/qgt.py`; the reduced-coordinate trace is not $g_{xx}+g_{yy}$
  and breaks the lattice symmetry.
- **Superfluid weight** can be split into conventional and geometric parts
  when a band touching sits on the mesh (the K point of kagome, $\Gamma$ with
  Rashba).
- `h.get_chi(energies=[0.])` works with a list; docstrings of
  `z2_invariant_3d` (sum modulo 2, not product) and `get_magnetization`;
  Coleman's review cited as Sec. II.C; the Lindhard occupation factor in the
  guide; the guide's kagome Wannier example (the flat band is index 0).

## User-visible changes (read before upgrading)

- `Vr` and `Jr` in the mean field are per pair, as V1: a script passing `Vr=`
  or `Jr=` gets half the interaction it got before (for example
  `examples/2d/hopping_renormalization_V1`, whose `Vr=[1.0]` now means $V_1=1$,
  and `examples/2d/graphene_coulomb_interaction`).
- `delta` in every KPM routine is the half width of a level's peak: at the
  same `delta`, `dos_kpm` and the KPM path of `set_filling` use 1.85 times the
  polynomials, `dos_site_kpm` 0.37 times, and `get_kdos_bands(mode="KPM")`
  about 0.6 times.
- The Wannier default initial guess is deterministic (SCDM), and the hoppings
  sit on the Wigner-Seitz cells, which changes the interpolation between mesh
  points and the number of hopping cells (never the bands on the mesh).
- `non_hermitian=True` Hamiltonians now get the biorthogonal density matrix,
  Fermi level and filling; Hermitian results are bit for bit unchanged.
- The charge RPA (`get_densitychi_RPA`, `get_plasmon_bands`) uses every
  neighbour shell at full strength, and every Lindhard response gets the
  static $-N(0)$ at $q=0$ from its degenerate pairs.
- `add_soc`/`add_kane_mele`/`add_haldane` on multicell lattices couple
  every second-neighbour bond: in 3D, and also on the 2D honeycomb lattice,
  whose Kane-Mele mass for `add_soc(0.1)` moved from 0.30 to 0.45.
- The real-space Chern marker is normalized by each site's Voronoi area.
- Local-probe conductances inside a gap drop by about $10^{-11}$.
- The superfluid-weight decomposition no longer raises when a band touching
  sits on the mesh.

## What the fix pass changed in the notebooks

Every notebook whose case, code or output changed was re-executed single core
and its prose aligned with the new output. The recurring problem was a
self-consistent calculation on the default `nk=8`, where a metal's Fermi level
lands on a degenerate level and the state is pinned to a van Hove point, at the
wrong filling and with a gap several times too large (mean-field 03, 04, 05,
16, single-particle 02, 05, and the README superconductivity examples). Each now
passes a converged `nk`, and the superconducting ones are checked against an
independent solution of the BCS gap equation on the same band (to four digits
at the loop's chemical potential). The `nk=8` default itself was left alone.
Other notebooks got a case that is physically meaningful and comparable to a
reference, for example: a topological superconducting lead with the $2e^2/h$
Majorana peak (transport 04, Law-Lee-Ng), BTK and multiple Andreev reflection
against Cuevas et al. (transport 02, 09), the Hayata-Yamamoto non-Hermitian
Hubbard model (mean-field 08), the honeycomb Heisenberg magnon (mean-field 18,
Peres et al.), the mean-field Hubbard curves of Raczkowski et al. (tutorial 05),
the extended Hubbard chain (mean-field 09, Hirsch, Jeckelmann), cRPA-type
screening with a positive-definite interaction (mean-field 21, Wehling et al.),
the Fu-Kane-Mele bands (single-particle 07), the 2D RKKY asymptote (response 05,
Beal-Monod) and the valley Chern number tending to 1 (topology 02).

## Corrections to the first review

- The BdG Wannier error of 0.046 (Wannier 04) is slow interpolation
  convergence, not the Hermiticity defect: both codes give it at nk=24, and it
  falls to $1.8\times10^{-4}$ at nk=192.
- Topology 03's plateau falls short of 2 by about $2.3\delta$; the recipe is
  to extrapolate in $\delta$ with an energy grid of at most $\delta/3$, not
  a particular `dk`.
- Topology 08's point at 1.237 was mostly $k$-mesh error (1.121 converged).
- Mean-field 10's upper branch is a longitudinal bound state, not a spin-flip
  one.

## What is still open

- Conventions still inconsistent: `get_berry_curvature` returns the
  lattice-gauge curvature (topology 07 explains it); the Heterostructure
  S-matrix keeps its central $i\delta$ on purpose, since bound states need it.
- In mean-field 08, states with $\mathrm{Re}E$ exactly at the Fermi level and
  purely imaginary energies get occupation 1/2, where Hayata-Yamamoto fill the
  $\mathrm{Im}E<0$ one; the two agree on the Néel branch the notebook shows.
  Without the no-in-plane constraint the SCF finds an in-plane order there that
  was not checked.
- Notebook 15's small-$\Delta$ dispersive corner needs nk~48 (30 min) to
  converge; the Wannier-Mott hydrogenic comparison of mean-field 17 was not
  done (the Coulomb tail is cut at `rcut=5`).
- KPM 05's "about 6 GB" peak memory for $10^7$ sites was measured again on
  28 November 2026, closing this item: the loop of its first cell, run as a
  script on one core, peaks at 6.4 GiB (a maximum resident set of 6,683,224
  kB), reached at the $10^7$-site chain, 2.3 GiB at $3\times10^6$ and 0.9
  GiB at $10^6$. The sentence of the notebook stands. The times of that run
  were 2.9 times those of the notebook because the machine was loaded, so
  the notebook's 109 s was not re-measured.
- Cosmetic, left as they are: mean-field 08's $\kappa=0.30$ point is half
  cut at the heatmap's edge; tutorials 08 and 10 keep em-dashes and a
  contraction in their original sentences.

## Closed on 16 October 2026

- The decimation that looped on NaN: `green_renormalization_python` now
  raises `ValueError` as soon as the decimated couplings stop being finite,
  as the numba twin already did through its `solve`, and the broadening
  escalation of `smatrix._lead_selfenergies` takes over. The reproducer is
  the topological Rashba lead of quantum transport 04 at
  $E=0.23164556962025312$: at the commit before, `didv` of its junction ran
  past a 120 s timeout; now the decimation diverges after 49 iterations and
  `didv` returns 0.400 with the escalation warning
  (`tests/green/test_rg_nonfinite_decimation.py`).
- `lorentz_kernel` takes $\lambda$ (`lorentz_lambda` of `kpm.correlator0d`,
  `generate_profile` and `generate_green_profile`, default 3). On a 12-site
  chain at $\delta=0.02$, with $n_{\rm pol}=\lambda s/(2\delta)$, the error
  against the matrix inversion is 9% at $\lambda=3$, 1.1% at 5, 0.3% at 8 and
  12, and against an inversion at $\delta\sqrt{1-(E/s)^2}$, the energy
  dependence of the Lorentz half width, 9e-4 at 8 and 4e-4 at 12. On a
  200-site chain, whose levels the broadening does not resolve, the error is
  2% whatever $\lambda$ is, and it comes from that energy dependence, not
  from the truncation (`tests/kpm/test_lorentz_lambda.py`).
- The Nambu `VJinteraction` loop from `mf="random"` (bichain, $V_1=-2$,
  exchange 0.3): 40 seeds at the default `mix=0.1` all converge, to the same
  state (gap 0.83457, energy -3.170172), in 523 to 998 iterations against
  `maxite=1000`, which is why the test depended on the random numbers drawn
  before it. At `mix=0.3` they take 182 to 330 iterations, at `mix=0.5` 110 to
  196, with energies within 7e-7. The test now runs at `mix=0.5`.
- Two defaults, decided by the maintainer. `mf="pwave"` seeded d along z
  only, the opposite-spin triplet, a poor start for an equal-spin state; it
  now seeds d along (1,1,1), with the same amplitude, which is exactly the
  sum of the three d components over $\sqrt3$ and puts weight on the
  equal-spin and the opposite-spin entries of the Nambu blocks
  (`tests/scf/test_pwave_guess_dvector.py`). The default linear mixing of
  the numpy mean-field loops (`generic_densitydensity`, its `linear` solver,
  `generic_densitydensity_kpm`, `Jinteraction` and `VJinteraction`) went
  from 0.1 to 0.3: 0.1 was 4 times slower than 0.5 on the equal-spin
  triplet and 5 times on the Nambu loop below, and the maintainer chose 0.3.
  The jax `fixed_point` solver (`linear_mixing`) followed, also at 0.3.
- `Hamiltonian.turn_multicell`, in place, kept `h.inter` (and `tx`, `ty`,
  `txy`, `txmy` in 2D) beside the new hopping list, where the copy of
  `multicell.turn_multicell` drops them. It went stale at the first change
  of the hoppings: `add_swave` on a chain left a 2x2 `inter` beside a 4x4
  `intra`, and on a chain whose hopping was doubled after the conversion
  `dos_surface` decimated with the old one, a bulk DOS of 0.756 at $E=1.5$
  against the 0.270 of hopping 2. The method now drops them, and
  `dos_surface` and `ldos1d` convert a multicell Hamiltonian before reading
  `h.inter` (`tests/hopping/test_turn_multicell_drops_stale_inter.py`).
- The docstring of `keldyshtk/current.py` about the local probe says that the
  central block carries no broadening of its own, and the guide, the figure
  scripts and the MAR example call `build(h1,h2)` of two superconductors a
  junction between them rather than an SNS junction.

## Closed on 28 November 2026

- The pair of a site with itself, $V_r(r_i,r_i)$, is an onsite Hubbard
  $U=V_r(r_i,r_i)$ in every route that takes `Vr`, decided by the
  maintainer. The mean field already gave this. `density_interaction` (the
  Bethe-Salpeter kernel) dropped the pair, and `chitk.densitychi._density_v`
  (the charge RPA) took it whole, where $U$ enters the charge channel at
  $U/2$, so $V_r(0)=2$ acted as $U=4$ there. Both now add it to $U$, on the
  up-down entries of the site; keeping it on all four spin entries, the
  storage of the mean field, would have been seen by the screening bubble,
  0.008 off $U$ on the gapped honeycomb lattice with `screening="rpa"`. In a
  spinless Hamiltonian it is the one-body term $n_in_i=n_i$, which has no
  effect in the spinless mean field (checked from a CDW guess, bands equal
  to the last bit), and it is dropped. `Jr` was not touched: only the mean
  field (the spinons through it) and the magnons take it, and
  `tests/magnon/test_exchange_rung.py` already pins the two together. The tails of the
  guide, the examples, the figure scripts and the notebooks were rewritten
  zero at $r=0$, and the interaction they build is identical, to the last
  bit, to the one before (spinful, spinless and the gated tail of
  notebook 21), so no figure or stored notebook output moved and none was
  re-run. `tests/bse/test_vr_self_pair_is_u.py`.
- The mean field stored the self pair as $V_r(0)/2$ on all four spin
  entries of the site, which gives the same mean field but a different
  `h.V`, and `h.get_bse(screening="rpa")` screens `h.V` by default: 0.0095
  off the one of $U$ on the gapped honeycomb lattice. The dense, KPM and
  sparse builders now move it to the up-down entries
  (`densitydensity.take_self_pair`), and `h.V` of `Vr=` with only a self pair
  is the one of `U=`, to the last bit. `Jr` keeps its diagonal.
- User-visible, read before upgrading:
  - a `Vr` tail given to `density_interaction` with a finite value at zero
    distance (a soft core) now carries an onsite $U=V_r(0)$ in the
    Bethe-Salpeter kernel, and a bare $1/r$ tail that is infinite there
    raises, as it already did in the mean field;
  - a spinful `get_densitychi_RPA` or `get_plasmon_bands` with such a tail
    gets half of its value at zero distance, and a spinless one drops it;
  - the `h.V` of a spinful mean field with such a tail holds it on the
    up-down entries, and a spinless one drops it (the mean field itself does
    not change);
  - the RKKY coupling of `mode="LR"` is at `T=0.05` by default, `delta=`
    raises a TypeError, and `chitk.magneticresponse.rkky_loop` is gone;
  - `h.get_chi()` and `chiAB_q` take `broadening=`, `"lorentzian"` by
    default, which leaves every number as it was.
- The RKKY routine (`chitk/magneticresponse.py`) is a Matsubara sum,
  $J_{ij}(R)=-T\sum_n G_{ij}(R,i\omega_n)G_{ji}(-R,i\omega_n)$, up to
  $|\omega_n|$ about 40 times the largest $|e|$, with the $1/z^2$ to $1/z^4$
  tail of $G\,G$ summed in closed form from the first three moments of $G$.
  It costs $N_{\rm states}\times N_\omega$ per $R$ instead of
  $N_{\rm states}^2$, gives a degenerate pair its weight $f'$, and agrees
  with the double sum written out to 1e-10 (honeycomb with a Zeeman field
  and a doped chain, $T=0.05$ and $0.01$). The temperature is now the keyword
  `T=0.05` (maintainer's choice), no longer $\delta/2$ with $\delta=1/n_k$,
  and `delta=` raises a TypeError naming `T`; the iδ² of the old denominator
  is gone. The doped chain of the guide converges to 1e-7 by `nk=200`; its
  couplings at distances 1, 2, 3 and 10 are $-0.0252$, $-0.0254$, $+0.0280$
  and $-0.0025$ (they were $-0.027$, $-0.025$, $+0.028$ and $-0.006$ at the
  mesh-tied temperature $1/400$). The sign convention, positive
  ferromagnetic, is the one before. The FFT over all $R$ at once was not
  needed at these sizes (121 cells of graphene at `nk=30` in 3 s) and is
  not built. `tests/chi/test_rkky_generator.py`.
- The degenerate-pair overcount of the Lindhard function has an option,
  not a new default (maintainer's choice): `broadening="mermin"` of
  `chiAB_q` and `h.get_chi()`, Mermin's conserving form on the sites of the
  lattice, $\chi_M = z\chi_s[\omega\chi_s+(z-\omega)\chi(z)]^{-1}\chi(z)$
  with $z=\omega-i\delta$. It was derived here, not copied: relaxation at
  rate $\delta$ toward the local equilibrium $f(H+V-\delta\mu)$, with one
  $\delta\mu_i$ per site fixed so that the local equilibrium has the same
  site densities. The search for a published matrix form found only the
  multi-species plasma one (arXiv:2405.07871, after Selchow and Röpke),
  where every species keeps its own number, which a lattice, with hopping
  between the sites, does not. The scalar limit is Mermin's formula, and the
  invariants are tested: the static value is the exact one at any `delta`
  and `nk` (against the triangle integration at delta=0, $-0.6068$ on the
  half-filled chain at q=π, T=0.1, where the Lorentzian gave $-0.5756$ at
  nk=200 and $-0.5515$ at nk=201), the total charge does not respond at
  q=0 and ω≠0, and small delta is the Lorentzian response. Inside it the
  degenerate pairs take their finite-delta limit, zero
  (`lindhard_pair(fdeg=0)`). Built for the numba kernel of the site basis
  (`integration="grid"`, CPU, double), for a density that h conserves; the
  jax kernels, the pair basis and the triangle integration raise
  NotImplementedError with it. `tests/chi/test_mermin_broadening.py`.

