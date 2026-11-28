# Combinations of existing methods worth a prototype

Status, 28 November 2026: **a plan, nothing built and nothing measured.** Every gain
quoted here is an estimate. This file records which pairings of pieces the package already
has could give a method that reaches a new regime, what was checked in the code and in the
literature, and the smallest measurement that decides each one.

## Summary

Three combinations of existing pieces could open new regimes. (1) An AAA rational fit on a
Chebyshev resolvent taken at a wide broadening, for in-gap states on $10^5$ to $10^6$
sites: the cheapest to decide, with one Yu-Shiba-Rusinov test. (2) Time-dependent
Hartree-Fock applied as an operator on the truncated density matrix of the sparse KPM mean
field, for magnons and excitons of large non-periodic itinerant states: the largest
payoff, and a new engine. (3) The Kondo and spinon mean fields on the sparse KPM engine: a
port. Novelty was checked with eight web searches only.

## How the candidates were chosen

A pairing was kept only if three things hold. The cheap piece is the bottleneck after
combining (a linear-scaling ground state under a dense kernel opens nothing). A physical
regime that is out of reach today opens. A dense route at small size, already in the
package, can serve as the oracle.

The recommended order is 1, then 2, then 3. Candidate 1 needs no new engine and is decided
in an afternoon. Candidate 2 is the real project.

Before any of them is built as a feature, the rule of the `new-feature` skill applies: a
formalism that is not in the codebase starts from an arXiv paper read from its source and
an open-source benchmark. The papers below are the starting points found so far, not yet
read in full.

## 1. AAA rational fit on a Chebyshev resolvent

**Idea.** Compute the local Green's function $G_{ii}(E+i\eta)$ at a wide broadening $\eta$
with a Chebyshev expansion at complex energy. The coefficients fall as $|q|^n$, so no
kernel is needed and about $\ln(1/\mathrm{tol})\,W/\eta$ moments are enough, with $W$ the
bandwidth. Then fit the samples along $E$ with the AAA rational interpolant and read the
poles and the residues. An isolated pole is the exact ansatz of the fit, so its energy
comes out at a resolution far below $\eta$.

**What exists.**

- `aaatk/aaa.py`, the AAA fit. It is used today only for lead self-energies
  (`keldyshtk/current.py`, `transporttk/didv.py`, `qtcitk/selfenergy_qtci.py`).
- `bsetk/chebyshev.py`, the complex-energy Chebyshev resolvent, for the Tamm-Dancoff BSE
  block only.
- `kpmtk/ldosmap.py`, the block recursion that gives the diagonal moments of every site at
  once.

**What is new.** The complex-energy resolvent of $H$ itself. It is the open item "an exact
Lorentzian for the KPM DOS" of [`chebyshev_methods.md`](chebyshev_methods.md), so half of
this candidate is already on the list.

**Regime.** In-gap states (Yu-Shiba-Rusinov, Majorana, vortex cores, impurity levels, flat
bands) on $10^5$ to $10^6$ sites. With the Jackson kernel, two levels split by
$\varepsilon$ need about $W/\varepsilon$ moments. Here $\eta$ is set by the gap $\Delta$,
so the estimate of the saving is $\Delta/\varepsilon$.

**Incumbents.** ARPACK gives a few states of one matrix. `embeddingtk/ingap.py` minimizes
a DOS scan. This route would give the poles on every site from one recursion, and it may
give resonances inside a continuum, which neither of the two does.

**Most likely killers.**

- The continuation is ill-conditioned when the poles are close to a continuum or to each
  other, compared with $\eta$. A dense in-gap band is not resolvable.
- The fit cost per site. The header of `aaatk/selfenergy_aaa.py` records that fewer solves
  did not give less wall time for the lead self-energies.
- The moments must be deterministic (one start vector per site), since a stochastic trace
  puts a noise floor on the continuation.

**Deciding measurement.** One Yu-Shiba-Rusinov impurity in a 2D s-wave superconductor: the
energy of the bound state against the number of moments, for AAA on the resolvent, for the
Jackson KPM and for ARPACK on the same sparse matrix. Then two impurities, to see at which
splitting the fit stops separating the two levels.

**Novelty.** A known idea. Poles from Chebyshev moments is the low-storage filter
diagonalization of Mandelshtam and Taylor (J. Chem. Phys. 106, 5085, 1997). No AAA variant
and no use in a tight-binding code was found in two searches.

## 2. Matrix-free TDHF on the truncated density matrix

**Idea.** The linearized time-dependent Hartree-Fock equation needs only the mean-field
Hamiltonian and the ground-state density matrix,

$$L[X] = [H_{MF}, X] + [V[X], \rho_0] ,$$

with $X$ the change of the density matrix and $V[X]$ the mean field it induces. In a
gapped or finite-temperature state $X_{ij}$ decays with $|r_i-r_j|$, even when the mode is
extended, so $X$ is a banded matrix and one application of $L$ costs the number of sites
times the volume of the ball. The response of a probe then follows from a Chebyshev
resolvent of $L$, with no eigenstate.

**What exists.**

- The sparse KPM mean field with `kpm_radius`
  ([`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md)) gives $H_{MF}$ and $\rho_0$ as
  sparse matrices at $10^5$ sites.
- The pair-basis TDHF and its Casida metric ([`magnons_tdhf.md`](magnons_tdhf.md)), the
  oracle at small size.
- The operator-on-vector Chebyshev resolvent of `bsetk/chebyshev.py`, Tamm-Dancoff only.
  The non-Tamm-Dancoff case is open in
  [`kpm_excitonic_optics.md`](kpm_excitonic_optics.md).

**What limits today.** The pair-basis ladder has $N(z+1)$ pairs, linear in the sites, but
its bubble comes from a diagonalization and its inversion is dense in the pairs.
`h.get_kpm_chi()` gives only the bare response of total operators, from two-index moments,
so a site-resolved dressing built on it is not linear. This candidate is therefore a new
engine, not a new option of an existing one.

**Regime.** Magnons, excitons and plasmons of itinerant states with no small unit cell:
skyrmions, domain walls, atomistic moiré magnets, quasicrystals, disorder. Linear spin-wave
theory needs a spin model there, and a flat-band or itinerant magnet does not have one.

**Expected scaling.** Sites times ball volume times $W/\delta$ moments, per probe. In a
metal at low temperature $X$ is not short ranged and the truncation does not apply.

**Most likely killers.**

- A truncated $\rho_0$ is not idempotent, so the projection on particle-hole pairs leaks
  near $\omega=0$, which is where the Goldstone mode lives.
- The truncation can break the Casida metric and give complex frequencies, on which a
  Chebyshev recursion diverges. A complex-energy expansion tolerates an imaginary part
  below $\delta$ only.
- The exchange term of an extended interaction makes $V[X]$ as wide as the interaction.

**Deciding measurement.** The Goldstone residual, the acceptance test of every magnon
route in the package, against the truncation radius of $X$ and of $\rho_0$. On a small
gapped antiferromagnet (a Hubbard chain or a honeycomb cell of about 100 sites), with a
dense $L$ masked to a band and the pair-basis route as oracle. No sparse engineering is
needed for it. If the residual falls exponentially with the radius, the method works.

**Novelty.** The ingredients are known, the combination was not found.

- Linear-scaling TDHF and TDDFT with a localized density matrix: quantum chemistry, 1999
  to 2015 (Liang, Yokojima and Chen; Yam, Yokojima and Chen; Challacombe,
  arXiv:1001.2586; O'Rourke and Bowler for the real-time form). arXiv:1303.0259 notes
  that truncating the response matrix removes long-range charge-transfer states.
- Liouville-Lanczos magnons in plane-wave TDDFT: turboMagnon (arXiv:2203.01120) and
  arXiv:2409.19504.
- KPM for linear spin waves: arXiv:2312.08349, in Sunny.jl. How it handles the indefinite
  metric was not verified; read it from the source before using it as the starting paper.
- Real-space TDHF of a quasiperiodic 1D moiré system: arXiv:2510.04132.
- No linear-scaling version for itinerant tight-binding magnets was found in three
  searches.

## 3. Kondo and spinon mean fields on the sparse KPM engine

**Idea.** The Read-Newns mean field of the Kondo lattice is a quadratic Hamiltonian with
one hybridization $V_j$ and one Lagrange multiplier $\lambda_j$ per moment. Its
self-consistency reads only local elements of the density matrix,
$\langle c^\dagger_j f_j\rangle$ and $\langle f^\dagger_j f_j\rangle$, which is what the
truncated recursion returns.

**What exists.** The Kondo loop calls `h0.get_dense()` (`scftk/kondolattice.py:329`), and
[`kondo_tunneling.md`](kondo_tunneling.md) and [`spinon_response.md`](spinon_response.md)
quote their costs at about 200 sites. `spinon.py` is partly sparse.

**Regime.** Kondo holes, moiré heavy-fermion bilayers and Kondo quasicrystals at $10^4$ to
$10^5$ sites, with the cotunneling spectra already built on top.

**Most likely killers.**

- The hybridization gap is small, so the number of moments and the radius of the light
  cone grow as $W/T_K$.
- One constraint per moment. Whether the sparse engine takes it was not verified: a grep
  for constraints in `scftk/sparsemeanfield.py` found nothing.

**Deciding measurement.** One KPM evaluation of the density matrix on the converged dense
mean field of a 200-site Kondo cell: the error of $V_j$ and of the f occupation against
the number of moments and `kpm_radius`.

**Novelty.** A new regime, not a new method. One search found no real-space KPM Kondo
lattice. The tensor-network KPM mean field (arXiv:2512.18397 and the billion-site
self-consistent method of the same line) already reaches far larger ground states on
simpler models, so what this adds is the heavy-fermion decoupling and its spectra.

## Left out, and why

- **QTCI pairings.** Measured to lose on disordered supercells, in wall time in 3D and
  against AAA for lead self-energies ([`qtci_dos_green.md`](qtci_dos_green.md),
  [`qtci_optical_response.md`](qtci_optical_response.md)). The quantics BSE wins only for
  a narrow band window on a fine mesh ([`bse_excitons.md`](bse_excitons.md)).
- **Embedding with a mean field.** Already built (`examples/2d/embedding_scf`,
  `tests/embedding/test_embedding_mean_field.py`).
- **Ultracell with response.** It is stage 4 of
  [`ultra_long_range.md`](ultra_long_range.md).
- **The Chebyshev propagator.** Already surveyed in
  [`sparse_kpm_mean_field.md`](sparse_kpm_mean_field.md).
- **Collective modes bound to a defect, through the embedding.** Not checked. Nothing in
  `chitk` or `bsetk` uses the embedding today.

## Sources

Found by web search on 28 November 2026 and read only as search excerpts.

- Low-storage filter diagonalization: https://www.osti.gov/biblio/495857
- Green's functions from the Chebyshev expansion: https://arxiv.org/abs/1310.2724
- Hybrid kernel polynomial method: https://arxiv.org/abs/1909.09649
- KPM for linear spin-wave theory: https://arxiv.org/abs/2312.08349
- turboMagnon: https://arxiv.org/abs/2203.01120
- Magnons from TDDFPT with Hubbard functionals: https://arxiv.org/abs/2409.19504
- Linear-scaling time-dependent SCF equations: https://arxiv.org/abs/1001.2586
- Linear-scaling TDDFT in linear response: https://arxiv.org/abs/1303.0259
- Real-space TDHF of quasiperiodic 1D moiré systems: https://arxiv.org/abs/2510.04132
- Tensor networks for spectroscopy of super-moiré systems: https://arxiv.org/abs/2512.18397
