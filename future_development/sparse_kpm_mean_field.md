# The KPM mean field for large sparse systems

Status, 6 October 2026: **the four steps are built** (the construction
path, the sparse self-consistent loop under both KPM entry points, the
kernel with the lagged Fermi level, and the truncated recursion, below),
and an iteration at $10^5$ sites takes under a minute; since 7 October the
same recursion also gives the LDOS map of every site, see the last section. This is the plan for a KPM mean field
(`h.get_mean_field_hamiltonian_kpm`, and `integration="kpm"` of
`h.get_mean_field_hamiltonian`) whose memory is linear in the number of
orbitals, so that a self-consistent calculation on $10^5$ sites, with
non-collinear magnetism or with a Nambu Hamiltonian, fits in memory. We will
now see what scales today and what does not, what sets the time, the four
steps in the order they are to be built, the checks, and the four decisions
the maintainer took. The engine this builds on is described in
[`gpu_kpm_mean_field.md`](gpu_kpm_mean_field.md).

## What scales today and what does not

The Chebyshev recursion is already linear in memory. The block recursion of
`kpmtk/pairmomentsjax.py` streams the starting orbitals in blocks capped by
`_MAX_BLOCK`, so at $N=2\times10^5$ orbitals it would run about 55 of them at
a time, on block arrays of about 0.5 GB. Its constant is set by XLA rather
than by that budget: a 3200-orbital spinful island sat at 6 GB, of which the
block arrays and the dense copies below account for about 2 GB, the rest
being XLA's working set (the gathered temporaries of the ELL product, the
`vmap` over k, the compilation). So the footprint of the sparse path is to be
measured, not computed.

What is quadratic is everything the recursion is wrapped in. At $10^5$ sites
a dense $N\times N$ complex matrix is 640 GB spinful and 2.6 TB with Nambu,
and the loop holds several. Found by reading the path and by building
spinful square islands with Rashba coupling at 900 and 10,000 sites (on a
laptop under other load, so the times are a scaling, not a rate):

- `Vinteraction_kpm` and `densitydensity_kpm`
  (`scftk/densitydensity_kpm.py`): `h.get_dense()` at entry, and the
  interaction `v` built as a dense $2n\times 2n$ matrix by a Python double
  loop over sites, $10^{10}$ iterations at $10^5$ sites.
- `neighbor.neighbor_distances`, which `Vinteraction_kpm` calls for
  $V_1$ to $V_3$: an $n\times n$ array of distances, 28 s at 10,000 sites
  and 80 GB at $10^5$.
- `kpmtk/densitymatrix_kpm.py::_dm_kpm_from_needed`: only the needed entries
  are computed, and they are written into a dense $N\times N$ matrix per
  direction; `get_dm_kpm` fills missing directions the same way.
- `scftk/densitydensity.py::random_hermitian_guess`: a dense guess.
- `normal_term_*_jit`, `get_dc_energy_jit` (`scftk/densitydensity.py`) and
  `anomalous_term_ij_jit` (`scftk/superscf.py`): loops over all $n^2$ pairs
  of dense matrices.
- `get_fermi4filling_kpm`: the exact trace by `kpm.full_trace`, one
  recursion per orbital, so the Fermi search costs as much as the density
  matrix; for Nambu it also copies h and removes the doubling every
  iteration.
- The tail of `densitydensity_kpm`: `h.get_total_energy(nk=h.nk)`, which
  densifies and diagonalizes; `get_total_energy_kpm` exists and refuses
  Nambu.
- On the construction path, `magnetism.add_magnetism` (behind
  `add_exchange`), `superconductivity.time_reversal` (behind
  `setup_nambu_spinor`) and the s-wave pairing (behind `add_swave`) build a
  block-diagonal operator with `scipy.sparse.bmat` on an $n\times n$ Python
  list of blocks: 90 s, 183 s and 54 s at 10,000 sites with a 2 GB peak.
  Building the sparse Hamiltonian, the Rashba coupling and `get_hk_gen` scale
  fine.
- `scftk/spinspin.py`: the `VJinteraction` KPM path keeps h sparse
  (`keep_sparse`), and still builds $n\times n$ boolean masks
  (`_build_sparse_pairs`) and a dense density matrix.

`mix_mf`, `diff_mf`, `update_hamiltonian`, `get_eh_sector` and
`build_nambu_matrix` keep a sparse matrix sparse, and return a dense
`np.matrix` only when one input is dense, so they need no rewrite once the
mean field is sparse, and neither does `obj2mf`, which passes a dictionary
through. The guesses and the constraints do, measured on spinful square
islands at 625 and 2500 sites, where a linear routine takes 4 times longer:

- `meanfield.guess` with `"random"`, `"Fully random"` or `"dimerization"`
  returns a dense $N\times N$ array, so the random guess most examples use
  densifies the loop from its first iteration.
- The guesses that stay sparse scale as 10 to 13 times for 4 times the
  sites (`"ferro"`, `"XY"`, `"magnetic"` and `"randomXY"` through the `bmat`
  of `add_exchange`, `"kekule"`, `"swave"`), and `"pwave"` goes through
  `superconductivity.pairing_block`, which calls the pairing function once
  for every pair of sites and assembles an $n\times n$ list of blocks: 39 s
  at 625 sites, 552 s and a 6 GB peak at 2500. This is the builder behind
  `add_pairing`, so every pairing other than the s-wave one is quadratic to
  build, not only the guess.
- `enforce_constrains` with `"no_magnetism"` or `"no_inplane_magnetism"`
  assigns the onsite spin entries one site at a time on a CSC matrix, and an
  assignment that changes the pattern rebuilds it (7 times for 4 times the
  sites); `"no_normal_term"` and `"no_SC"` on a Nambu mean field scale as
  10 to 13 times. `"no_charge"` and `"no_offplane_magnetism"` are linear.

## What sets the time

With every dense piece removed, a recursion started on every orbital is still
$N$ recursions of length $N$, meaning that the time per iteration grows as
$N^2$. Scaling the per-iteration times of the GPU roadmap (18 s on six CPU
cores and 2.8 s on a consumer card at 3072 orbitals; 20 s and 1.9 s for a
3456-orbital Nambu island) by $N^2$ gives roughly 13 min and 2 min at
20,000 orbitals, 20 h and 3 h at $2\times10^5$, and 75 h and 7 h at
$4\times10^5$ with Nambu. The last two are extrapolations by 4000 to 13000
in $N^2$ from one family of Hamiltonians at `npol=200`. Moment doubling,
$T_{2n}=2T_n^2-T_0$, halves the time and keeps the $N^2$. So the exact route
is practical up to about $10^4$ sites.

Linear time needs locality. After $n$ steps the vector started on orbital $j$
is nonzero only within $n$ hops of $j$, meaning that the moments
$\langle i|T_n(H)|j\rangle$ for $i$ near $j$, computed on $H$ restricted to
a ball of radius $R$ around $j$, are exact up to $n=2R$. Running each block
of starting orbitals on such a ball costs $N$ times the size of the ball
instead of $N^2$, and the memory is that of the ball. With `npol=200` on a 2D
lattice the exact radius is 200 hops, which is the whole $10^5$-site island,
so the gain comes only from truncating below it, and this is allowed by the
state, not by the code: the density matrix decays exponentially with a
length $v_F/\Delta$ in a gapped state (a few lattice constants for an
antiferromagnet at $U$ of a few $t$, tens for a superconductor at
$\Delta=0.1t$) and $v_F/T$ at finite temperature, while a metal at $T=0$ has a
power-law tail and no truncation of it is controlled. The radius is then a
keyword converged as `nk` is, by comparing the density matrix at two radii.

## The plan, in build order

**The construction path.** The $n\times n$ `bmat` in `magnetism.py`,
`superconductivity.time_reversal` and the s-wave pairing is replaced by a
direct block-diagonal build (COO arrays, or `kron` with the identity),
`neighbor_distances` by a `cKDTree` query (`neighbor.py` already uses one),
and `pairing_block` evaluates the pairing function only on the pairs within
its range, found the same way, instead of on every pair of sites. The
constraints act on the onsite blocks as arrays rather than entry by entry,
and the dense random guesses are drawn on the sparse pattern. This is
independent of the KPM and repairs those routines for every large sparse
Hamiltonian.

This step is built. Two more quadratic pieces turned up while it was
measured and are repaired with it: the sparse Nambu reordering
(`sctk/reorder.py`) grew its index lists by concatenation, and the Kekule
term (`kekule.py`) evaluated its bond function on every pair and found the
hexagon centers and the registry from arrays of every pairwise difference,
36 GB at 40,000 sites. A spinful square island with Rashba coupling, built
sparse on six desktop cores, now takes, at 10,000 and at 99,856 sites:
0.01 s and 0.05 s for the exchange, 0.01 s and 0.14 s for the Nambu
doubling, 0.03 s and 0.31 s for the neighbor shells, 0.5 s and 5.0 s for a
p-wave pairing, 0.4 s and 4.4 s for the Kekule guess, and below 0.1 s for
every constraint, with a peak of 1.3 GB for the whole sequence at $10^5$
sites. Before, on a laptop under load, the exchange took 90 s, the Nambu
doubling 183 s, the neighbor shells 28 s and the Kekule guess 216 s at
10,000 sites, and the p-wave guess 552 s with a 6 GB peak at 2500, each
growing as the square of the number of sites. Every term is
the same as before to 1e-12, checked on 337 cases (exchange, Zeeman and
antiferromagnetic fields, Nambu doubling, every registered pairing mode
inside a cell and towards every neighboring cell, the neighbor shells of
0D to 3D lattices, the constraints, the Kekule terms and registries), with
four changes a user can see:

- The random guess (`mf="random"`, `"Fully random"`, `"dimerization"`) of a
  sparse Hamiltonian is drawn on the sparsity pattern of h and on the onsite
  block of every site, and stays sparse; of a dense one it is the fully
  random matrix it was.
- `neighbor_distances(n=...)` returns the n shells asked for. It used to
  return every distinct distance, since a local variable overwrote `n`;
  every caller in the package reads only the first few.
- `add_pairing` with `mode="dpid"` or `"chiral_dwave"` and `nn>1` builds the
  pairing of the nn-th shell, where it stopped with an `AttributeError`.
- A Kekule term added to a sparse spinless island keeps its intracell
  matrix sparse, where it became a dense `np.matrix`.

A pairing whose range is unknown, given as a callable `mode`, still
evaluates every pair of sites, as does the antisymmetry check that runs on
it; the registered modes report their range to `pairing_block`, and
`tests/superconductivity/test_pairing_range.py` holds every one of them to
the evaluation of every pair. `tests/hopping/test_linear_construction.py`
bounds the peak memory of each step at 10,000 sites, where any $n\times n$
object is 0.8 GB.

**A sparse self-consistent loop on a fixed pattern.** The interaction
becomes a list of bonds $(d,i,j,V)$ built with `cKDTree`, the Hubbard $U$
being the onsite spin-flip bonds, which fixes once the density-matrix
entries the loop reads. The density matrix is a vector over those entries,
computed for $i\le j$ only, with the partner set by conjugation as the
present engine does: computing both from their own moments lets roundoff
open an anti-Hermitian part that the loop amplifies until the recursion
diverges (`bug_audit_5.md`). The mean field has a fixed pattern too (Hartree
on the diagonal, Fock on the bonds, pairing on the pairing bonds), so
$H_0+\mathrm{MF}$ lives on one CSR pattern built once, and each iteration only
replaces a data vector, with mixing and the convergence error as operations
on that vector. Hartree, Fock, pairing and the double counting become numba
loops over the bonds, linear in their number. The string guesses are drawn on
the same pattern, and the total energy comes from the KPM density of states,
with a BdG version added to `get_total_energy_kpm`. Non-collinear magnetism
comes with no extra work, since the spin-flip entries $(2i,2i+1)$ are
already needed by the Hubbard Fock term, and Nambu comes through
`required_elements_eh`, whose index maps exist, so `integration="kpm"` stops
refusing a Nambu Hamiltonian and the `VJinteraction` KPM path moves onto the
same core. The dense KPM engine stays as it is, and the entry points route
on the Hamiltonian they are given: a sparse h (`h.is_sparse`) goes to the
sparse engine by default, a dense one to the dense engine, so that
`tests/scf/test_kpm_block_density_matrix.py` and
`tests/scf/test_densitydensity_kpm.py` keep checking the dense one unchanged
and the two engines are held to each other by the first of the checks below.
This step gives linear memory, exact results and $N^2$ time.

This step is built, in `scftk/sparsemeanfield.py`, in a simpler form than
the one above: the interaction, the density matrix and the mean field are
dictionaries of CSR matrices holding only the entries the interaction
couples, rather than one fixed pattern with a data vector, and the mean
field is assembled with sparse-matrix operations rather than numba loops,
which already makes every step of an iteration other than the recursion
linear and negligible (the mean field of 20,000 orbitals took below 0.01 s,
as printed to two decimals). Both entry points route on `h.is_sparse`: `Vinteraction_kpm` (and
`hubbard_kpm`) build the interaction with a KD-tree (`site_pairs`), and
`VJinteraction` builds its four channels the same way, with the spin weights
$\pm 1/4$ of the exchange channels, and asks for the density matrix on whole
$2\times 2$ blocks when an exchange channel is decoupled in a rotated frame,
since the rotation mixes the two indexes of each block; its dense KPM path
still refuses a Nambu Hamiltonian, and its sparse one takes it. The density
matrix comes from the same `_kpm_pair_values` as the dense engine, split out
of `_dm_kpm_from_needed`, so the two engines agree to roundoff: the mean
field after six iterations differs by below 1e-15 on a non-collinear Rashba
Hubbard island, on a honeycomb lattice with $V_1$ on a k-mesh, on a Nambu
island with attractive $U$ and an in-plane field, and through `VJinteraction`
with isotropic and anisotropic exchange. The Nambu case with exchange, for
which there is no dense KPM path, converges to exact diagonalization at a
fixed chemical potential as `npol` grows (5e-3 in the normal part and 9e-3
in the pairing at `npol=150`, 2e-4 and 3e-4 at 600). The total energy is
$\mathrm{Tr}(H\rho)$ from the KPM density matrix on the hoppings
(`get_band_energy_kpm`), with the trace of the electron block added and
halved for Nambu as `spectrum.total_energy` does, taken at $T=0$ whatever
the temperature of the loop, since the dense engine's energy is the sum of
the occupied levels and the two have to stay comparable; against the sum of the
occupied levels its relative error is 1e-3 to 2e-5 at `npol=100` and 2e-7 to
5e-9 at 1600, on islands and on a k-mesh, normal and Nambu.

Two quadratic pieces outside the mean field turned up on the way and are
repaired with it: `MultiHopping.dot`, behind every Hermiticity check, made
both matrices dense (2 GB at 1600 Nambu sites), and `kpm.full_trace`, behind
the Fermi search, stacked one dense $N\times N$ block of site vectors; it now
takes them in chunks of $2^{24}$ entries. With the working buffers of the
recursion and of the trace made small, the traced memory of one iteration
grows from 0.012 to 0.020 to 0.044 GB from 400 to 1600 to 6400 sites, and
with the default buffers it saturates at a few hundred MB above the linear
part.

One iteration at 10,000 sites (20,000 spinful orbitals, `npol=100`) on six
desktop cores takes 103 s for the Fermi search and 292 s for the density
matrix, with a peak of 1.9 GB, which is the $N^2$ extrapolation of the dense
engine's measured times, and on a consumer card 43 s and 44 s, with 1.4 GB.
With Nambu (40,000 orbitals, the same island with attractive $U$) the
density matrix takes 1184 s on the CPU and 182 s on the card, four times
the normal case as $N^2$ says, at the same peak memory, while the Fermi
search stays at 103 s and 43 s, since it runs on the electron sector. The
Fermi search costs a third of an iteration in the normal case on the CPU,
which is what the lagged trace of the next step removes.

One difference with exact diagonalization that is a convention and not an
error: for a filling whose number of electrons is not a whole number, as
0.4 of the 18 electron states of a 9-site island, the Fermi search of
exact diagonalization rounds it to whole states (7 electrons) while the KPM
one holds the fractional count (7.2), so the two converge to slightly
different states; at a whole number of electrons the two Fermi levels agree
to 1e-5. The dense KPM engine has the same difference.

**The kernel and the Fermi level.** On the CPU the recursion becomes a numba
kernel, a CSR product with the block of starting orbitals in `prange` over
its columns, compiled once and cached, with jax's ELL kernel kept for the
card. The reasons are measured: jax recompiles for every block shape (one
compile of `_contracted` took 2 min at 3200 orbitals, and 400 orbitals spent
23 s in 19 compiles), XLA's thread count ignores `parallel.set_enabled(False)`,
and an in-place CSR product has none of the gathered temporaries behind the
memory constant above. On the card the blocks are padded to one shape, and
the zeros of the fixed pattern are kept as stored entries, since `_ell`
drops entries that are zero and a pairing amplitude passing through zero
would change the width and recompile the kernel. The moment doubling is added
for the pairs whose two orbitals are both starting orbitals, which is every
pair of an onsite interaction. The Fermi level comes from the exact trace of
the same recursion, the diagonal moments summed as they are produced, used
for the next iteration: free whenever every orbital is a starting orbital,
and exact at convergence, where the Hamiltonian no longer changes. It needs
one trace pass before the first iteration, and the convergence criterion
includes the filling error, since the iterates are not at the requested
filling until the mean field stops moving.

This step is built, with the doubling on the CPU only. The CPU kernel is
`kpmtk/pairmomentsnumba.py`, with the two entry points of the jax one, and
the package-wide switch picks between them. Three things set its speed,
measured on a spinful square island of 10,000 sites with Rashba coupling
(20,000 orbitals, ten stored entries per row) at `npol=100`. The block is
kept as two real arrays, one for the real and one for the imaginary part,
which numba vectorizes: a step of 256 columns took 17 ms against 38 ms with
a complex array (on a laptop), and a Hamiltonian whose entries are exactly
real at a k-point runs on the real part alone, 10 ms; exactly real, since a
tolerance would drop the small imaginary seed of a chiral state in a
mean-field loop. The width of the block: on six desktop cores a step costs
the same per starting column from 64 to 256 columns, and 1.6 and 2.4 times
more at 16 and 8, so a block holds at least 64 columns, and beyond 65,536
orbitals the memory of the blocks grows linearly, at 2 kB per orbital in
double precision. And the doubling, which on the pairs of an onsite Hubbard
interaction took 3.7 ms per starting column against 5.4 ms read on the
rows, 0.69 of the time rather than one half, since the inner products of
the pairs that are not diagonal are taken one pair at a time; those of the
diagonal pairs are the norms of the columns, taken for every column at
once. Whether a block is doubled is decided by a cost model, with the
orbitals of the pairs that are not starting columns added to the block when
this pays, and never for every pair of a small cell, which the dense engine
asks for on a k-mesh and whose inner products would cost $N^3$ per step.
The jax engine of the previous step took 292 s for the same density
matrix on the same cores, 14.6 ms per starting column, so the kernel is
about four times faster. A first version split the rows of every block
among the threads, which on a small cell costs more than the rows
themselves: a two-orbital chain on 8 k-points took 0.29 s per density
matrix against 5 ms with jax, which runs every k-point in one call. So a
cell small enough runs one k-point per thread, and a block of at most 4096
entries runs its rows in one thread, after which, on a laptop, the chain
takes 1.5 ms, a six-orbital cell on 144 k-points 58 ms against 82 ms with
jax, and honeycomb islands of 144 and 576 orbitals 0.04 s and 0.28 s
against 0.10 s and 1.30 s. It agrees with the jax kernel to 1e-12 in double
precision (`tests/scf/test_kpm_block_density_matrix.py`), and becomes
serial with `parallel.set_enabled(False)`, which jax's CPU backend did not.

The Fermi level is lagged in both engines, the dense and the sparse one
(`LaggedFermi` in `kpmtk/densitymatrix_kpm.py`). The diagonal pair of every
orbital is added to the pairs of the recursion, and the sum of their
moments is the trace the Fermi search inverts. The first Hamiltonian gets
an exact search, and so does every Nambu one, whose Fermi level is that of
the electron-only Hamiltonian, a different matrix from the one the
recursion runs on. The convergence check holds the filling error, read
from the same trace, to the tolerance together with the change in the mean
field. Three consequences were measured, all in
`tests/scf/test_kpm_lagged_fermi.py` or `tests/scf/test_vjinteraction_kpm.py`.
The path to convergence is not that of an exact search, so where several
self-consistent states exist the loop can settle in another one: on the
spinful chain at $U=5$, $J_{1z}=-1$ and filling 0.2 the lagged loop reaches
the fully polarized state, at $E=-0.606$, where exact diagonalization from
the same guess stops in a partially polarized one at $E=-0.564$, and stays
in the polarized one when it is started there; the test that compared the
two moved to filling 0.15, where both reach the polarized state. The
converged state is not that of an exact search either, by what the
expansion resolves: the lagged loop ends at the Fermi level whose filling,
read on the expansion of the shifted Hamiltonian, is the requested one,
while an exact search reads it on the unshifted one, whose scale is
different, and on a 16-site Hubbard island at `npol=150` the two differ by
2e-3 in the Fermi level and 1.5e-2 in the mean field. A final exact search,
to return the Fermi level of the returned Hamiltonian, was tried and
dropped, since it gives up the filling the convergence check measured. And
on that island the lagged loop took 40 iterations where an exact search
every iteration took 32.

On the card every call of the kernel has one shape: the last block of
starting columns is padded with zero columns, the pairs of every block to
the most any block has, and the k-points to a whole number of calls, and
the ELL width keeps the one last used for the same dimension when the
pattern loses a few entries, so that the kernel compiles once per
Hamiltonian. The diagonal moments are summed in the same kernel, so the
lagged Fermi level is free on the card as well. The doubling was left out
on the card, where its inner products would be summed in single precision.

One iteration against the previous step, on six desktop cores and on the
consumer card, the square island of 10,000 sites at `npol=100` and the
honeycomb islands of the GPU roadmap at `npol=200` (the card in single
precision; the exact search is the first iteration's, and with Nambu every
iteration's, included):

| case | orbitals | CPU | CPU before | card | card before |
|---|---|---|---|---|---|
| square, Hubbard | 20,000 | 76 s | 395 s | 44 s | 87 s |
| square, Nambu | 40,000 | 334 s | 1287 s | 232 s | 225 s |
| honeycomb, Hubbard | 1728 | 1.1 s | 6.2 s | 0.37 s | 0.82 s |
| honeycomb, Hubbard | 3072 | 3.5 s | 18.0 s | 1.5 s | 2.8 s |
| honeycomb, Nambu | 3456 | 5.7 s | 20.1 s | 1.8 s | 1.9 s |

So on the CPU an iteration is 5 times faster in the normal case, the
kernel and the lag together, and 4 times with Nambu, where the
electron-only search stays (60 s of the 334 s), and the CPU now overtakes
exact diagonalization already at 1728 orbitals (4.1 s) and at the
3456-orbital Nambu island by 6 times (35.6 s). On the card the normal case
is twice as fast, the trace now coming from the density-matrix recursion,
and the Nambu case is unchanged, as it should be, since it neither
lags nor doubles there. A first version of the padding padded a last
block of 220 starting columns to the 3236 of the first one, which made the
3456-orbital Nambu island 1.7 times slower on the card; the blocks and the
groups of k-points are now made equal, so the padding is at most one
column or k-point per call.

Two more pieces of the loop were changed with this step. The convergence
check (`diff_mf`) averaged the change of each matrix of the mean field over
all of its $N^2$ entries, most of them zero, so a change of 0.1 on every
diagonal entry of 20,000 orbitals read 1e-5 and passed the default
`maxerror`, and at $10^5$ sites a loop would have stopped after its first
iteration; a sparse mean field is now averaged over the entries it holds,
and a dense one as before. Measured per entry, the change of the mean
field in single precision stops at about 1e-6 (1e-6 to 3e-6 on the CPU,
where the doubled moments are inner products of single-precision
vectors, 8e-7 to 1e-6 on the card), which the diluted check hid, so a
`maxerror` below that needs `kpm_prec="double"`. Since 1 December the loop
holds the charge, the filling error times the number of states, to `tol`,
and in single precision on the card the lagged charge is noise of about
1e-8 per state, so the default `tol` meets that floor at a few times 10^4
states (`mean_field_survey.md`, "The charge of the KPM loop"). On a 16-site Hubbard
island started from a uniform ferromagnet, the CPU run in single
precision then left the state the double-precision run converges to (a
net moment of 0.78, $E=-16.817$) for a less polarized one of lower energy
(0.10, $E=-16.832$ after 200 iterations), so the first is a saddle point
that the roundoff of single precision is enough to leave. And the trace of the exact search, the first iteration's and
every Nambu one's, goes through the same block kernel instead of
`kpm.full_trace`.

**The truncated recursion.** An opt-in radius keyword, with the starting
orbitals tiled in space so that a tile and its halo share one ball. With
truncation the lagged trace inherits the truncation error, which the
convergence in the radius already controls.

This step is built, in `kpmtk/truncation.py`, as the keyword
`kpm_radius` of both entry points, a whole number of hops on the site
graph, two sites joined whenever $H(k)$ has an entry between their
orbitals at some k-point (a decision of 6 October 2026, over a distance in
the units of the geometry): it is the light cone itself, so a spin flip or
a pairing on one site is not a hop and a bond across a periodic cell is
one. The sites of the starting orbitals are cut into tiles of at most 64
orbitals by halving at the median along the longest side, and every tile
runs on the Hamiltonian restricted to its region, the tile and the rows
of its pairs with every site within the radius, found by a breadth-first
search; the restriction keeps the spectrum inside that of $H$, so the scale
of the expansion stays valid. The tiles are independent problems for the
same kernels, so they go to the CPU one per thread (twice as fast as
splitting the rows of each tile among the threads, 7.3 s against 15.0 s at
10,000 sites on a laptop) and to the card as members of one batch, padded
to one shape per kind, so that the kernel compiles once whatever the sizes
of the regions. The density matrix, the lagged trace, the exact search
(the electron-only one of a Nambu loop included) and the band energy all
take the radius.

The error falls exponentially with the radius in a gapped state, as it
should. On a spinful honeycomb island of 200 sites with Rashba coupling
and a sublattice imbalance of 0.6, at half filling and `npol=150`, the
density matrix differs from the full one by 2.8e-2, 6.4e-3, 1.5e-3, 3.2e-4
and 1.9e-5 at 2, 4, 6, 8 and 12 hops, and the self-consistent exchange
field of a collinear antiferromagnet ($U=3$, 128 sites) by 0.11, 0.023,
0.005 and 0.001 at 2 to 8 hops. The Fermi level of the same kind of
island with 392 sites at filling 0.3, inside a band, differs by 1.3e-2 at
2 hops and 5e-4 at 12 at zero temperature, slowly, as in a metal, and by
8.5e-3 and 1e-6 at a temperature of 0.1; at half filling, inside the gap,
it moves by up to 0.36, which changes nothing, since every Fermi level in
the gap gives the same state.

At `kpm_radius=10` and `npol=100` on the square islands of the previous
table, the density matrix of an iteration and the exact search of the
first one take, with the peak memory of the process:

| case | orbitals | where | first search | iteration | memory |
|---|---|---|---|---|---|
| Hubbard, $10^4$ sites | 20,000 | CPU | 2.1 s | 2.5 s | 0.8 GB |
| | | card | 2.3 s | 2.3 s | 1.9 GB |
| Nambu, $10^4$ sites | 40,000 | CPU | 2.1 s | 10.6 s | 0.9 GB |
| | | card | 1.9 s | 7.8 s | 2.2 GB |
| Hubbard, $10^5$ sites | 199,712 | CPU | 19.5 s | 24.8 s | 0.9 GB |
| | | card | 19.3 s | 19.2 s | 2.1 GB |
| Nambu, $10^5$ sites | 399,424 | CPU | 19.5 s | 107 s | 1.5 GB |
| | | card | 19.4 s | 81 s | 2.8 GB |

(the Nambu iteration includes its electron-only search). So at $10^4$
sites an iteration is 30 times faster than the full recursion on the CPU
(2.5 s against 76 s, 10.6 s against 334 s), and from $10^4$ to $10^5$ sites
the time grows by 10 and the memory barely moves, which is what linear
means here: the memory is that of the tiles handed over at once
(`_TILES_PER_CALL`), since handing over every tile at once took 9 GB at
$4\times10^5$ orbitals. On the CPU the recursion is three quarters of a
call at $10^5$ sites, the rest finding the regions (4.4 s, kept from one
call to the next, since the site graph does not change along a loop) and
restricting the matrices to them (2 s). The card is only 1.3 to 1.4
times faster than the CPU here, against 3.4 for the full recursion; where
its time goes was not measured. Four self-consistent iterations at
$10^5$ sites, with the first search and the final energy, took 136 s on
the CPU and 116 s on the card for the Hubbard model (a peak of 1.2 GB on
the CPU), and 538 s and 399 s with Nambu (2.3 GB), the two backends giving
the same errors of the loop to 1e-8.

The doubling on the card is built too, with the same cost model as the
CPU, and only in double precision. In double precision a density matrix
takes 0.68 to 0.73 of the time it takes read on the rows (0.92 s against
1.34 s for a 1728-orbital island, 4.3 s against 6.3 s for a 3456-orbital
Nambu one, 94 s against 128 s for 20,000 orbitals). In single precision,
the default on the card, it was no faster (0.26 s against 0.31 s, 1.35 s
against 1.25 s, and 35 s against 22 s) and moved the density matrix by
5e-8 instead of 1e-8, since its inner products are summed in single
precision over every orbital, so there the blocks stay read on the rows.
The 22 s of the 20,000-orbital island read on the rows in single
precision (21 s again in a second run) is half the 44 s of the table of
the previous step, with the same kernel apart from the padding; the
difference was not traced.


## The checks

The sparse engine against the present dense KPM engine where both run, which
use the same moments and so agree to roundoff, as in
`tests/scf/test_kpm_block_density_matrix.py`: a Rashba Hubbard non-collinear
state, a $V_1$ Fock term, and a Nambu island with attractive $U$ and an
in-plane field. The numba CPU kernel against the jax kernel to roundoff. The
peak memory at $N$ and $4N$ within a factor of about 4.5, as an invariant of
linear scaling. For the truncation, the error against the full recursion
decreasing with the radius in a gapped state.

## Decisions taken, 6 October 2026

- Scope: the exact path first (the construction path, the sparse loop and
  the kernel), the truncated recursion after it as an opt-in keyword. Kept
  apart from it were "exact only", which leaves $10^5$ sites at hours per
  iteration, and "truncation built in from the start".
- Fermi level: the lagged exact trace. The alternatives were a stochastic
  trace with fixed random vectors, which shifts the filling by about
  $1/\sqrt{RN}$, and storing every moment of every needed pair, exact with
  no lag at $2\,$`npol` moments per pair, roughly 2 GB at $2\times10^5$
  orbitals in double precision.
- CPU kernel: numba on the CPU, jax on the card. This revisits `3854931`,
  which made the jax ELL kernel the engine on both backends.
- The dense engine: kept, with the sparse engine the default whenever the
  Hamiltonian given is sparse, and the dense one for a dense Hamiltonian.

Taken while the kernel and the truncation were built, the same day:

- The lag in both engines, so that they stay equal to roundoff at every
  iteration. Kept apart were the lag in the sparse engine only, which
  keeps the dense one on the path of exact diagonalization, and an opt-in
  keyword with an exact search by default, at about 1.8 times the
  density-matrix time per iteration.
- On the card, the padding to one shape and the trace in the same kernel,
  without the doubling.
- The convergence check of a sparse mean field averaged over its stored
  entries, the dense check unchanged. Kept apart were the stored entries
  everywhere, which moves the iteration counts of every dense loop, and
  leaving it with a `maxerror` that has to shrink with the size.
- With Nambu, the Fermi level of the electron-only Hamiltonian searched
  every iteration, the convention of the dense engine and of exact
  diagonalization. Kept apart was the number equation on the electron
  count of the BdG density matrix, free from the same recursion but a
  different state at the same filling.
- The truncation radius `kpm_radius` in hops on the site graph, the light
  cone itself. Kept apart was a distance in the units of the geometry,
  like `rcut`, which needs minimum images in a periodic supercell and
  whose exactness depends on the range of the hopping.

## Left open

- `scf.dm` of the sparse engine holds only the entries the loop read, as
  the dense KPM engine's does, and a Nambu one lacks the raw, unmapped
  entries the dense engine also computes and never reads.
- The per-site (array) filling of `VJinteraction` with `integration="kpm"`,
  closed on 16 October 2026 on both engines: the scheme of the ED branch,
  the site-resolved $\lambda$ stepped once per iteration with the uniform
  part from the lagged Fermi level, and the occupation read off the diagonal
  of the KPM density matrix (the sparse engine asks for every diagonal entry
  when the filling is an array). On the gapped two-site chain ($U=3$,
  $J_1=0.5$, $T=0.05$, targets 0.3 and 0.7) the per-site potentials agree
  with exact diagonalization to 1e-5, the total energy to 2e-8 on the
  sparse engine and 2e-5 on the dense one, in 446 iterations against 278
  (`tests/scf/test_vjinteraction_local_filling.py`).
- An a-posteriori error estimate for the truncation radius, beyond comparing
  two radii.
- With Nambu, the Fermi level of the electron-only Hamiltonian is still a
  trace of its own every iteration, truncated with the rest when a radius
  is given, a fifth of an iteration.
- The doubling on the card in single precision, its default, where it was
  no faster; a summation of the inner products in double precision would
  remove the precision loss but costs the card's float64.

## Other observables of the same recursion, 7 October 2026

Once the block recursion and its truncation exist, the question is which
other calculation on a large sparse Hamiltonian they make linear in the
number of sites. A survey of the package that day found the total density
of states already linear (`h.get_dos(mode="KPM")`, a stochastic trace, 0.1,
0.3 and 1.4 s at 3200, 12800 and 51200 sites of a honeycomb island), and
four observables that were not: the LDOS map, `h.get_ldos()`, a dense
diagonalization that took 7.8 s at 3200 sites and refused at 12800 through
`algebra.maxsize`, with the per-site `dos_site_kpm` one full recursion per
site and so quadratic for a map; the local Chern marker, `real_space_chern`,
dense; the conductivity of a disordered sample, which exists only as the
k-space Kubo-Greenwood formula of a clean crystal; and the time evolution,
`timeevolution.py`, an `eigh` of the dense matrix in 0d only. The
maintainer picked the LDOS map first.

### The LDOS map, built

`mode="KPM"` of `h.get_ldos()` and `h.get_multildos()`
(`kpmtk/ldosmap.py`) reads the diagonal moments of every orbital from the
block recursion, contracted at once with the Jackson-weighted Chebyshev
basis at every energy asked for. The one change to the kernels is that
`coef` may have a second axis: `pair_values` of both backends, the batched
paths and the truncation take a coefficient matrix of shape `(nm,nc)` and
return `nc` contractions of every pair, with a one-axis `coef` giving what
it gave before, so the mean field is untouched (the 379 tests of the LDOS,
KPM, KPM mean-field and DOS suites and of every caller of the LDOS routines
pass).

The radius needs no choice: $2n_{\rm pol}$ moments only need the vector of
an orbital up to step $n_{\rm pol}-1$ with the doubling, so the recursion
on the ball of $n_{\rm pol}-1$ hops around each tile is exact, and it is
the default (`kpm_radius=None`), with a larger radius clamped to it. The
tests hold it to the full recursion to $10^{-12}$ on an island and on a
periodic supercell whose balls cross the cell, and the map to the
expansion of the eigenstates, $\mu_n(i)=\sum_k|\psi_k(i)|^2T_n(E_k/s)$, to
$10^{-12}$ for spinless, Rashba, Nambu and periodic Hamiltonians, the
`operator=` map included, which is the local matrix element
$\mathrm{Re}\,(A\rho)_{ii}$ of `mode="green"` rather than the
eigenstate weighting of `mode="arpack"`.

The light cone in hops is conservative, since the Chebyshev vector has
almost no weight near its edge. On a disordered honeycomb island of 20,000
sites at `npol=100` (scale 3.5), the map at a radius below the light cone
differs from the exact one, relative to its largest value, by

| `kpm_radius` | 99 | 80 | 70 | 60 | 50 | 40 | 30 |
|---|---|---|---|---|---|---|---|
| error | 6e-16 | 1e-11 | 2e-7 | 5e-5 | 9e-4 | 5e-3 | 2e-2 |
| time (s) | 59 | 33 | 26 | 19 | 18 | 13 | 8 |

with the full recursion at 83 s, all on a machine shared with other jobs
(load 4 to 10), so the times are to be read as ratios. How fast the error
falls depends on the velocity of the states in units of the scale, larger
in a chain, so the default stays exact and a smaller radius is the user's
call, converged by comparing two.

The scaling, at `npol=50` (the light cone 49 hops, about 3700 sites in the
bulk of the honeycomb lattice), against the full recursion, on the same
shared machine:

| sites | 20,000 | 45,000 | 80,000 | 125,000 |
|---|---|---|---|---|
| light cone (s) | 9.4 | 28.9 | 38.4 | 50.4 |
| full recursion (s) | 47.8 | 310 | | |

meaning about 0.4 to 0.6 ms per site whatever the size, the spread being
the load of the machine (10 to 15), while the full recursion grows as the
square and would take about 40 minutes at 125,000 sites. The maps agree
with the full recursion to $10^{-15}$ where both were run.

### The local Chern marker, built

`h.get_kpm_chern_marker()` and `mode="kpm"` of `topology.real_space_chern()`
(`topologytk/kpmchern.py`, 13 November 2026) take the local route: the
Bianco-Resta marker of a site, $2\pi\,{\rm Im}[PX_aP,PY_aP]_{\alpha\alpha}$,
from the projector on its ball of `radius` hops, with the positions relative
to the site, so that the error of the expanded projector, which is not
idempotent, is not multiplied by the distance to an origin. Only the rows of
$PX_aP$ and $PY_aP$ of the orbitals of the site enter, so a site costs the
square of its ball, and the entries are those of `get_dm_kpm_sparse` between
sites within $2R$ hops, for compact groups of 4096 sites at a time so that
the memory is that of a group; the recursion and `_step_row` are untouched.
On a Haldane flake of 984 sites ($t_2=0.1$, bulk gap $9t_2=0.9$, the 84 sites within a
quarter of its radius as the bulk, dense marker 0.9997) the largest bulk
error against the dense marker is 0.30, 0.12, 0.049, 0.020, 0.0079 and
0.0012 at radius 2 to 6 and 8, and it is the error of the ball alone: the
exact projector on the same balls gives the same numbers, and the KPM marker
differs from it by 0.39, 0.020, 2.1e-3, 2.6e-4, 4.2e-5 and 1.4e-5 at `npol`
10, 25, 50, 100, 200 and 400, and by 6.8e-3, 7.0e-4 and 3.1e-5 at
`kpm_radius` 2, 4 and 12 (radius 4, `npol=200`), so the default `kpm_radius`
is the radius. A flipped $t_2$ flips every value to roundoff, a sublattice
mass of 0.9 leaves 0.019 and 0.004 in the bulk at radius 4 and 6, and on a
Kane-Mele flake of 432 sites with `operator=sz` (dense 1.993) the error is
0.24, 0.099 and 0.017 at radius 3, 4 and 6. The sum rule is lost: the dense
marker sums to zero over the flake, and the local one, with the exact
projector as with the KPM one, to about 0.85 times the number of sites,
since the edge states are gapless and a ball does not see the compensation
along the edge. The cost was measured on spinless Haldane flakes at radius 3
and `npol=100`, two threads: 1.50, 1.77 and 2.34 ms per site at 2470, 9956
and 39976 sites, of which the recursion is 1.14, 1.25 and 1.68 ms (the
largest one ran beside another job), with no growth of the memory beyond
that of the Hamiltonian. The first version took 1.96 and 4.92 ms per site
at the first two sizes: a dense `intra`, which `g.get_hamiltonian()`
builds by default, cost a pass over its $N^2$ entries in every group of
4096 sites (22 of 38 s at 9956 sites), and the marker now takes one
sparse copy first. The 27 GB seen at $4\times10^4$ sites was the dense
Hamiltonian itself, which needs `is_sparse=True` at that size. The README
bullet and its notebook are not written. The
stochastic route of arXiv:1905.02215, random vectors
on a region with a stochastic error $\sqrt{\xi^d/(R\lvert S\rvert)}$ (oracle
Zenodo 2667604, BSD-2 on top of Kwant, its $\mu_0=1-\arccos(\epsilon)/\pi$
misprinted in the TeX), stays unbuilt: it needs the expanded projector applied to a block of vectors and
returned as vectors, the accumulation $\sum_n c_nV_n$ in `_step_row` instead
of the read on the rows, and with it the Streda formula
$C=(h/e)\,\partial N/\partial B$ from KPM state counts at commensurate fluxes
and Kitaev's formula (cond-mat/0506438) would come almost for free.

### Surveyed and not built

- The Kubo-Bastin conductivity of a disordered sample (arXiv:1410.8140,
  `kwant.kpm.conductivity` as the BSD benchmark; built since, on 6 November
  2026, see `kpm_optical_conductivity.md`):
  the two-index moments $\mathrm{Tr}[v_aT_n(H)v_bT_m(H)]$ from a stochastic
  trace, linear in the sites and quadratic in the number of moments, with
  the velocity $i[H,r]$ that `conductivity.py` already builds. Oracles: the
  k-space `optical_conductivity` of a clean supercell, and $\sigma_{xy}$ of
  a Chern insulator against `get_chern`. The largest of the four.
- The Chebyshev propagator,
  $e^{-iHt}=\sum_n(2-\delta_{n0})(-i)^nJ_n(st)T_n(H/s)$, in place of the
  dense `eigh` of `timeevolution.py`: linear in the sites per time, and the
  mean square displacement of a wavepacket gives the diffusion constant,
  a second route to the conductivity.

## A fractional electron number, found on 28 November 2026, closed on 29 November

Found while making `examples/0d/kpm_scf_benchmark` converge, on the 33-site
honeycomb flake `islands.get_geometry(name="honeycomb", n=2, nedges=3)`
(66 states) with V1=1.0 and the guess `add_sublattice_imbalance(0.2)`. Not
changed; the example now runs at 20 electrons, where the CDW has a gap of
about 0.6 and the two engines agree (energies to 2e-3, charge
disproportion 0.1243 against 0.1246).

1. The two engines count a fractional electron number differently. At
   `filling=0.25` (16.5 electrons) the exact engine holds 16
   (`spectrum.get_fermi_energy_T` takes `int(round(len(es)*filling))`), and
   the KPM loop holds 16.35 (`LaggedFermi` interpolates the integrated DOS
   at 0.25). So at a filling that is not a whole number of states the two
   solve different problems, and the KPM loop cycled at an error of 7e-2.
2. The exact total energy follows the requested filling, not the electrons
   held: the same state (disproportion 0.14258) gives E = -25.677 at
   `filling=0.25` and -25.447 at `filling=16/66`, about half an electron
   times the Fermi level, from `etot += h.fermi*electron_dimension(h)*filling`
   in `densitydensity.densitydensity`.
3. The KPM loop reports convergence 0.16 electrons off the requested charge:
   at `filling=16/66`, `mix=0.2`, `npol=200` it returns `converged=True`
   with a density-matrix trace of 15.84 against 16 (`tol=1e-4`).
4. The KPM loop has a fixed point the exact engine does not keep (same
   settings): E = -25.32, with a fourfold level 9e-4 from the Fermi level,
   held only by the Chebyshev broadening; the exact loop started from it
   goes to its own solution, E = -25.445, 0.13 lower. KPM started from the
   exact solution stays there.

Reproduction of 1 and 3:

    scf = meanfield.Vinteraction_kpm(flake(), V1=1.0, mf=h0, filling=0.25,
            tol=1e-4, mix=0.2, maxiter=300, verbose=0, npol=200,
            load_mf=False, check_convergence=False)
    np.trace(scf.dm[(0,0,0)]).real # 16.35; the exact engine holds 16.0

The decision this needs: what a filling between two whole electron numbers
means in a finite system (round, as the exact engine does, or a fractional
charge at a smeared Fermi level, as the KPM does), and then that both
engines and the total energy use the same rule.

### Decided and closed on 29 November 2026

The maintainer decided that both engines converge to the true fractional
charge: the filling times the number of states, not rounded, with the level
at the Fermi energy partly occupied. What changed, item by item:

1. `spectrum.get_fermi_energy_T` takes `fractional=`: with True it
   targets `len(es)*filling`, not its rounding, so at T>0 the Fermi level
   sits in the level and the Fermi-Dirac weight fills it in part. Only the
   normal-state mean-field loops ask for it: the search of
   `scftk.densitydensity`, the `callback_h` of `scftk.spinspin` and
   `densitymatrix.full_dm_accumulate_sparse_with_fermi`, and the jax
   twins (`densitydensity_jax.mu_for_filling` and the `n_occ_total` of
   both jax engines). Every other caller still rounds: a Nambu h, whose
   charge `BdGFermiLevel` and `ShellFilling` hold (switching it too
   pre-empted the shell, which then never fired, and left the charge 2e-9
   off and the filled density matrix basis dependent at 4e-8), the
   ultracell searches, TDHF and the readouts. A first version that made
   the shared search fractional for every caller failed 13 BdG and
   ultracell shell tests and a TDHF test. The brentq tolerance in mu is
   now `1e-10*T`: the old 1e-12 left about 1e-6 of an electron at T=1e-7.
   T=0 keeps the rounded cut of `filling.get_fermi_energy`, since a step
   cannot hold a fraction. On the flake at filling 0.25 the exact engine
   now holds 16.4999999993 electrons (16.0 before).
   With the Fermi level in a level degenerate by symmetry, the rounding
   splits of about 1e-14 became occupations differing by splitting/(4T),
   1e-8 at T=1e-7: a VJinteraction on the spinful Haldane lattice at
   filling 0.3, nk=8 (76.8 of 256 states) stalled at a residual of 8e-8,
   where the rounded count converged to 8e-10. By the maintainer's
   decision `densitymatrix.group_degenerate_levels` now gives every
   multiplet within 50 T of the Fermi level (levels within 1e-12 of each
   other, over the whole mesh) its mean energy before the weight, in
   `full_dm_accumulate_sparse_with_fermi`, and the same case converges to
   7.8e-10. `Vinteraction`, which finds the Fermi level and the density
   matrix in two diagonalizations, converged at that filling without it
   (1.0e-9, holding 76.8000000005 from a random guess); its
   `full_dm_accumulate_sparse` is not grouped.
   Side effects of the grouping, measured: the VJinteraction loop now
   converges on cases that used to cycle, such as the chain of the exchange
   guide page at filling 0.2, nk=8 (3.2 electrons) and the J1=-6 chain at
   nk=60 (the SzSz loop, which is not grouped, still cycles on both, as the
   guide says), so `tests/scf/test_maxite_default.py` reaches its
   never-converging loop with a tol of 1e-17 instead. And a symmetry the
   rounding noise used to break is now kept: the partly polarized chain of
   `tests/magnon/test_metal.py` (V1=1.5, filling 0.1, nk=200) ends, from a
   guess without a current, in a state whose two levels at +-k_F are
   degenerate and half occupied, 1.3e-5 above the state with a current
   (-0.3666647 against -0.3666777) that the noise used to pick. The step
   occupations of the magnon basis cannot describe the half occupied pair
   (the Goldstone mode moved to 1.1e-2); a current of 1e-3 on the guess
   reaches the lower state exactly, and the test seeds it.
2. The total energy adds `mu*N*filling`, which is now the charge held, so
   item 2 is closed by item 1. The band energy is still the step sum of
   the shifted levels; the partly occupied level lies a few T from the
   Fermi energy, so this misses at most a few T per state of that level.
3. The 0.16 electrons were not the lag of the Fermi level. The KPM density
   matrix took its occupation coefficients from a trapezoid rule on an
   energy grid whose last cell sits on the step at the Fermi level, which
   drops half a cell of the density of states there. With the Fermi level
   in a degenerate shell this is 0.19 electrons of 66, at npol=200 and at
   npol=3200 alike, while the count of the Fermi search (the cumulative
   integral of the reconstructed density of states, renormalized) agreed
   with the analytic Jackson count. Now `_occupation_coefficients` gives
   the coefficients in closed form in theta = arccos(x) for the step, plus
   Gauss-Legendre for f minus the step at a finite T, and the density matrix
   (`_kpm_pair_values`) and the Fermi count (`_moment_count`, used by
   `get_fermi4filling_kpm` and `LaggedFermi.update`) use the same
   coefficients: on one expansion the trace of the density matrix and the
   count agree to 1e-9. `_filling_count` is deleted, and `ne` no longer
   enters the density matrix. The loop also took its last density matrix,
   that of the unmixed mean field, at the lagged Fermi level without
   checking its charge (7.6e-5 per state off at tol=2e-5); it now takes one
   more step on the same mean field when that charge misses the
   tolerance. On the flake the KPM loop at npol=400 holds 16.5003 at
   filling 0.25 and 16.001 at 16/66.
4. Still open: the second KPM fixed point, a broadening artefact. At
   npol=400 the KPM total energy is -25.574 at filling 0.25 against -25.632
   for the exact engine, and -25.340 against -25.451 at 16/66. Diagnosed on
   14 December 2026: these are two stationary points that both engines hold,
   plus a readout error of the dense KPM energy, see "The second fixed point
   of the flake, diagnosed on 14 December 2026" below.

Also seen and not changed: the exact loop on this flake at mix=0.2 stalls
at a residual of 5.0e-6 for both fillings, on the code before the change
as well, so a tol of 1e-6 never converges there. The standalone
`get_fermi4filling_kpm` expands the unshifted H, whose scale differs from
the shifted one; with the Fermi level in a degenerate shell, the density
matrix of the shifted H at that level is up to 0.5 electrons off. The loop
does not see this, because LaggedFermi takes the level from the shifted
expansion itself. A user who calls the function alone and builds a density
matrix at its level does see it. Repaired on 30 November 2026 (f2825722): the
search now moves the level by the Fermi level of the shifted expansion until
that expansion holds the filling to 1e-9 per state, two or three more traces.
On the 66-site flake the miss was 0.40 and 0.51 electrons at filling 0.25
(npol 200 and 400), 0.28 and 0.35 at 16/66 and about 0.2 at filling 0.3, away
from a degenerate shell, and is now below 1e-6
(`tests/scf/test_kpm_fermi_shifted_charge.py`).

A finite T costs more than before in the Fermi search, 2 to 4 s at T=0.05
and npol=800 on one core, against nothing at the default T=1e-7.
User-visible: every KPM density matrix moves by the quadrature error it
had (largest when the Fermi level is in a peak of the density of states).
A normal-state mean field at a filling that is not a whole number of
states moves to the fractional charge, at order 1/(number of states). A
state converged that way and read at T close to zero (a readout, TDHF at
T=0) loses the fraction, since those round. The chain of the exchange page
now converges at nk=12 as well (4.8 electrons), and nk=8 still does not.
Tests: `tests/scf/test_fractional_filling.py`;
`tests/scf/test_kpm_lagged_fermi.py` now also checks the trace of the
returned density matrix. Changed on purpose: the finite-T test of
`get_dm_kpm` (`test_densitydensity_kpm.py`) passed only through the
quadrature error, since the diagonal of the honeycomb island at mu=0 is
1/2 at every T by particle-hole symmetry; it now breaks the symmetry and
checks every entry against Fermi-Dirac exact diagonalization (3e-6 at
T=2, 9e-5 at T=0.2, npol=300). The per-pair reference of the same file
rebuilt the old trapezoid rule; it is now the Jackson-damped step at the
exact eigenvalues, with a fine quadrature in theta, agreeing to 1e-9.
Two tests whose premise was the rounding now ask for a whole count: the
polarized chain at nk=48 (filling 19/96, since 0.2 gives 19.2) and the
T=0 projector of the magnetic ring (filling 5/24, since 0.2 gives 4.8).

### The occupations of the loop, built on 1 December 2026

Decided on 1 December (`open_items.md`, item 16 and the rule that a
consumer of a converged state inherits from it): the readouts, the TDHF,
`set_filling` and the BdG start keep the fraction of the loop. The
mechanism: h carries the filling its loop held, one function rebuilds the
occupations of the loop from it on the mesh of the loop, and every reader
takes its occupations through that function, so a partly filled level
follows the charge and not an energy offset.

- `h.filling` and `h.filling_nk` are set by the normal-state loops at a
  scalar filling with no fixed Fermi level and T>0 (`densitydensity`, the
  two jax engines, the exchange loop of `spinspin` with its KPM route, and
  `densitydensity_kpm`), and by the exact route of `set_filling`. Every
  loop resets them on its start. A loop at T=0 keeps none, since its
  search rounds the count: on the square-lattice Hubbard metal at filling
  0.35 and nk=64 (2867.2 of 8192 states, a star of one spin at zero
  energy) a first version kept the filling there, the last density matrix
  then held 2867.2 while the loop had converged with 2869.536, and the
  energy moved by 4e-4. A Nambu loop, a per-site filling, the ultracell and
  the Kondo loop keep none either.
- `temperaturetk/occupations.py`, `loop_occupations(h,T)`: one pass of
  eigenvalues on `h.filling_nk`, the multiplets within max(50 T, 1e-10) of
  zero grouped at 1e-12, a check that zero energy still holds the charge at
  `h.temperature` (within 1e-12 in energy and 1e-8 electrons per state),
  then the Fermi level of the charge at the T of the reader with three
  Newton steps on the count, and at T=0 the closed form
  theta = (N - N_below)/g. It returns None when nothing would change, so a
  state with every level full or empty is read bit for bit as before.
  After `shift_fermi(0.2)` or `add_onsite` the check fails and h is read at
  zero energy as before.
- The readouts (`full_dm`, `get_filling`) hold the charge at any T. On the
  6-site island at 0.3 and on the 66-state flake at 0.25 the trace of the
  density matrix is N to 1e-10 at the T of the loop, at 1e-10, at 0 and at
  1e-3. Against the code before, a gapped island and a chain metal with a
  whole count give the same density matrix bit for bit; a chain at 10.5 of
  42 states held 0.476 at T=0 and 0.524 at T=1e-3, and holds 0.5. A
  square-lattice metal with a whole count, 60 of 200 states at nk=10, has a
  star partly filled at T=1e-7 and held 0.59911 at T=0; it holds 0.6 now,
  so a metal with a whole count changes too when a level sits at the Fermi
  energy, which the design did not expect.
- The dressed spin response (`chitk/spinchi._site_route_kwargs`,
  `chiAB_q`, `chijax`, `pairchi.pair_chi0`, `pairchijax`) takes the
  occupations of the loop at T>0, the eigenvalues snapped to the
  multiplets. On the island at 0.3, seeds 0 to 3, the summed |Tr Im chi| is
  107.32056 at T=1e-7 and moves by 1.2e-8 to 6.5e-8 under two spin
  rotations and under shifts of h by 1e-15 and 1e-13, 0.14 to 0.28 eps/T
  relative (before: 19 to 93 eps/T, and 1.0e-3 for the shift by 1e-13). At
  T=1e-5 the same changes are 1.6e-10 to 5.1e-10, 0.12 to 0.21 eps/T. Measured
  again on the merged code in the afternoon of 1 December, as the largest change over
  the energies and not the summed one: the shift by 1e-13 moves Tr Im chi by 5.5e-9 to
  4.2e-8, 0.02 to 0.17 eps/T relative to 107.320561, and the two rotations and the
  shift by 1e-15 by 0.02 to 0.12 eps/T, for seeds 0 to 3. The
  bound of `tests/chi/test_spinchi_rotation.py` is now 10 eps/T relative,
  2.4e-6. The floor of about 0.3 eps/T stays; the design reads it as the
  rounding of the Curie term f(1-f)/T of the bare bubble, which the
  dressing cancels, and it is not removed here (a new formalism). The bare
  response (RPA=False) gets no reference and moves by 1e-12 to 4e-11. A T
  given by hand through the public routes now holds the charge: on the
  square Hubbard metal of `test_site_rpa_mean_field_temperature.py` the
  magnon at T=delta=1e-4 is gapless (3.3e-8) where it had a gap.
  `pair_chi0` at T=0 on a partly filled level raises.
- The pair basis (`bsetk/pairbasis.py`, behind the TDHF magnons and the
  excitons) takes step occupations, from the occupations of the loop at
  T=0, and raises on a partly filled level. In `tests/magnon` and
  `tests/bse` one such state is reached (the probe of the design found it
  among 4390 pair bases),
  `test_goldstone_of_a_metallic_ferromagnet` (U=3, 40 electrons on 400
  states, the pair at +-k_F half filled). A current of 1e-3 on the guess,
  which splits the pair in the V1 test, does not survive an onsite U (the
  same half-filled pair). The test now runs at 41 electrons, where the
  occupied set of each spin is closed, and checks the refusal at 40.
  `magnon_bands_tdhf` builds the occupations once for every q.
- The real-space TDHF (`TruncatedTDHF`) takes T=None as the temperature of
  the loop, and the occupations of the loop with `rho="exact"`. It projects
  when rho0 is a projector (every occupation within 1e-12 of 0 or 1), so a
  gapped state gives the operator of before; on the island at 0.3 rho0
  holds 3.6 at the T of the loop and at T=0 and runs without the
  projection, and `project=True` raises. Its Goldstone check is the
  precession in the seed field: L[[G,rho0]] = [[Hs,G],rho0] to 1e-6, at
  both temperatures, and at filling 1/3 on the projector path.
- `set_filling(0.3)` then `get_filling()` gives 0.3 on the island (4/12
  before), and a whole count gives the cut of before bit for bit.
- The BdG start clamps the rounded Fermi level of the normal state to
  within max(20 T, 1e-12) of the level that holds the fraction
  (`spectrum.bdg_start`). The design put the clamp in the has_eh branch
  of `spectrum.get_fermi4filling`, and that form failed in the way the
  design named, with one clamped side enough: on the Nambu island at
  T=1e-7 the compressibility of `BdGFermiLevel` came out 6e5 in place of
  2.3 at filling 0.28 and 3e5 in place of 1.2 at 0.25, since the search at
  filling+df was clamped 20 T above the doublet that also held the one at
  filling-df. The tests passed only because the pairing there is dead and
  the window of the offset closes whatever kappa is. So the fallback of
  the design is built: `BdGFermiLevel` takes `start=`, `shift` uses it,
  and the search and the compressibility are the ones of before (kappa
  2.3 and 1.2 again). The Nambu island with a dead pairing holds 3.6 (and
  3.36 at 0.28) to 1e-10 with the shell fired at T=1e-7, 1e-3 and 1e-2;
  at 0.3 and T=1e-3 it held 4.0 before. On the square lattice with U=-2,
  a live pairing at 153.6 and 158.72 of 512 states, kappa, charge and
  energy are the same with and without the clamp. The Nambu branch of
  `set_filling` uses the same start.
- On the card, `pytest tests -k "gpu or jax"`: 287 passed, 2 skipped. On
  the island at 0.3 the occupations of the loop reach the device routes
  of the dressed response and of `pair_chi0` (checked), the summed trace
  in double precision is 107.3205608891 there against 107.3205608862 on
  the CPU, a rotation moves it by 2.5e-8 on the card, `pair_chi0` agrees
  to 2e-11, and the density matrix, which takes the host route with the
  occupations, holds 3.6 on both.

Left as the design left them: a loop at T=0 keeps rounding; the readout
of a Nambu state reads its filled shell at zero energy as half filled
(since 27 December 2026 not any more for a Nambu Hamiltonian without
pairing that holds a filling, from a normal-state loop or `set_filling`:
its density matrix and its filling take the occupations of the electron
block, `occupations.partly_filled_normal_state`. It stays for a paired
state, for a Nambu loop whose pairing died, and in the responses);
the ultracell searches keep `int(round)`; `pmrkky`, `pmchi`,
`total_energy` (the step band energy, off by at most a few T per state of
the level), `simplexdm`, `qtci`, the triangle of `simplexchi` and
`kernelchern` take no occupations of the loop; and the Curie term of the
dressed response in closed form. Not measured: whether the three metallic
cases of `test_pairchi_gpu` come closer to the CPU with the snap, and
whether a Nambu loop started from the converged normal mean field stays
on it.

### Item 15 and a loop at T=0 under the convergence contract, 1 December 2026

The convergence contract of `mean_field_survey.md` asks the density matrix of every
loop to hold the requested charge to `tol` in total. Two items of this record end in it.

The exact mean field on the 66-state flake (V1=1, mix=0.2, the guess with a sublattice
imbalance of 0.2) still stalls, now measured per site: after 1000 iterations its change
is 3.8e-4 per site at filling 0.25 and 3.0e-5 at 16/66, while its density matrix holds
16.5 and 16.0 electrons exactly. So it raises `MeanFieldConvergenceError` at any `tol`
below the stall, as a loop held by its field and not by the charge
(`tests/scf/test_convergence_contract.py`).

A loop at T=0 kept rounding, and now refuses. Its occupations are steps, so a requested
charge that is not a whole number of states of the mesh is rounded, and with a whole
number a level degenerate at the Fermi energy is split by the rounding of its energies.
On the square lattice with U=2 and nk=8 the exact loops at T=0 hold 0.2909 (spinful
engine) and 0.3066 (density-density engine) for 0.3 at filling 0.15, 19.2 electrons on
the mesh, and 0.5035 and 0.4740 for 0.5 at filling 0.25, 32 electrons. Both are now not
converged with `held_by="zero_temperature"`, and the message asks for T>0, at which the
level is partly occupied and the charge is held (0.3 to 3e-11 at the default T=1e-7).
The T=0 reference of `test_densitydensity_bdg_energy.py` is checked as such. The
readouts at T=0 of a state converged at T>0 keep the occupations of the loop, as built
the same day. Not run: the tests outside `tests/scf` and `tests/ultracell` that run a
mean field at T=0.

### The second fixed point of the flake, diagnosed on 14 December 2026

Item 4 of "Decided and closed on 29 November 2026" is not a fixed point held by the
broadening. The energies it quotes compare two different stationary points of the
mean-field energy, which both engines hold, and the energy of the dense KPM loop had a
readout error on one of them. All the numbers below are for the flake above with V1=1,
the guess `add_sublattice_imbalance(0.2)` and mix=0.2, on 9841460e. The energies of two
fields are compared on one functional, Tr(h0 rho) + Tr(F[rho] rho)/2 with rho the exact
density matrix of the field at T=1e-7, which agrees with the exact engine to 1e-9 in
the density matrix and in the mean field.

**The states.** The guess keeps the threefold symmetry of the flake and the spin
symmetry. A loop that keeps them ends in the symmetric state, which has a fourfold level
at the Fermi energy, an orbital doublet times the spin, with 2 electrons in it at 16/66
and 2.5 at 0.25. This state is a stationary point of the mean-field energy and not its
minimum. The state below it breaks the symmetry.

| filling | symmetric state | broken state | what the broken state does |
|---|---|---|---|
| 16/66 | -25.339499 | -25.451351 | the fourfold level splits by 0.111 up and down, a gap of 0.22, no moment |
| 0.25 | -25.562054 | -25.632806 | one level is left half filled at the Fermi energy, with a moment of 0.5 |

Both engines hold both states.

- The exact engine from the guess converges on the symmetric state, at `tol=1e-6` in
  150 and 172 iterations (16/66 and 0.25) and at `tol=1e-9` in 244 and 284.
- The exact engine from a start that breaks the symmetries, the guess plus a random
  Hermitian matrix of 1e-3, reaches the broken state. At `tol=1e-6` it takes 1445 and
  3353 iterations at mix=0.2, 412 and 1086 at mix=0.6, and 208 and 629 at mix=1.0.
- The KPM engine seeded with the symmetric state stays on it at 200 and 400
  polynomials, and its field is within 2.3e-4 of the exact one at 400.
- The KPM engine seeded with the broken state at 16/66 stays on it. Its field differs
  from the exact one by 3.5e-3, 3.9e-4 and 4.8e-5 at 200, 400 and 800 polynomials, and
  the mean-field energy of its field is 1.1e-5, 1.2e-7 and 1.7e-9 above the exact one.
  At 1600 the exact field satisfies the KPM map to 4.8e-6 per site; the loop took no
  step there, so this is not a fixed point of its own.
- The KPM engine at 400 polynomials from the guess plus the random 1e-3 converges on
  the broken state at 16/66 in 1184 iterations at `tol=1e-5`, with -25.451350.

So the numbers of item 4 are these. At 16/66, -25.340 is the symmetric state and
-25.451 the broken one. At 0.25, -25.574 is the symmetric state read 0.0114 too low,
and -25.632 the broken one. The KPM loop of that table stopped at `tol=1e-3` on the
symmetric state, and the exact loop it was compared with had left it.

**The readout error, repaired.** The dense KPM loop summed the levels of the returned
Hamiltonian below zero. This Hamiltonian is at the Fermi level of the KPM count. The
kernel fills a degenerate level at the Fermi energy to its share by holding it a
fraction of the kernel width away from zero, unless it is half filled. So the sum
counted the level as full or as empty. With 2.5 electrons in the fourfold level it sits
1.45e-2 below zero at 200 polynomials and 7.6e-3 at 400, and the energy was 2.17e-2 and
1.14e-2 too low, falling as 1/npol. At 16/66 the level is half filled, it sits 5e-5
and 5e-6 from zero, and the error was 1e-4 and 1e-5. The energy at a held filling is now the levels
filled from the lowest one to the charge, the last one in part
(`densitydensity_kpm.filled_levels_energy`). On the same states, against the
mean-field energy of the same field:

| state | npol | before | Tr(H rho) of the KPM density matrix | levels filled to the charge |
|---|---|---|---|---|
| 0.25, symmetric | 200 | -2.17e-2 | +4.2e-3 | +1.2e-5 |
| 0.25, symmetric | 400 | -1.14e-2 | +2.7e-4 | -1.2e-5 |
| 16/66, symmetric | 200 | -9.7e-5 | +1.9e-3 | +4.8e-6 |
| 16/66, symmetric | 400 | -9.5e-6 | +2.9e-4 | +9.0e-7 |
| 16/66, broken | 200 | +1.1e-5 | +5.3e-3 | +1.1e-5 |
| 16/66, broken | 400 | -4.1e-6 | +5.6e-4 | -4.1e-6 |
| 16/66, broken | 800 | -5.7e-6 | +6.7e-5 | -5.7e-6 |

Tr(H rho), the energy of the sparse loop, has no such error but it is the energy of
the occupations smeared by the kernel, which is first order in the smearing. The
levels filled to the charge miss by -Tr(F[d] d)/2, with d the KPM density matrix minus
the exact one of the same Hamiltonian, which is second order, and the dense loop
diagonalizes for its energy anyway. With the default call (`tol=1e-5`, 200
polynomials) the two engines now give -25.562018 and -25.562052 at 0.25, and
-25.339486 and -25.339496 at 16/66; the KPM number at 0.25 was -25.583745.
`tests/scf/test_densitydensity_kpm.py` checks it on a 6-site ring with 1.5 electrons
in its degenerate level, whose energy without interaction is -3.5; the code before
gave -3.5085. The same day `get_total_energy_kpm`, the energy of the dense KPM route
of `VJinteraction`, lost its own cut at the Fermi level (finding 53 of
`bug_audit_12.md`); the flake never called it.

**The same rule at a temperature.** A second read found that the first form of this
repair (8230b109), the levels filled at zero temperature whatever the T of the loop,
left the exact engine at a finite T. On the square lattice (spinful, U=0.5, filling
0.3, nk=7, 200 polynomials, `mf="ferro"`) the KPM energy minus the exact one was -2.2e-4
at T=0.05 and -2.1e-4 at T=0.2 before the repair, and +1.9e-3 and +6.4e-3 with it, and
the KPM energy did not move with T. `filled_levels_energy` now takes the T of the loop
and reads the energy as the exact engine does: the levels below mu_T, measured from
mu_T, plus mu_T times the charge, with mu_T the Fermi level that holds the charge at T
on the levels of the returned Hamiltonian (`spectrum.get_fermi_energy_T` with
`fractional=True`). At T=0 mu_T is the level that holds the fraction, and this is the
levels filled to the charge. That case now gives +1.1e-7 and +1.2e-7, and on the state
of the exact engine the rule returns its energy to 2e-16 at T=1e-7, 0.05 and 0.2. The
6-site ring of the test agrees with the exact engine to 1e-12 at T=1e-7, 0.05 and 0.3,
and the test has the case T=0.3, where the energy is -3.666. A fixed `fermi=` and a
Nambu Hamiltonian give the same number as before, bit for bit. At T=1e-7 the numbers
above move by 1e-7, the few T that the rule of the exact engine leaves on a partly
filled level: -25.56201785 for -25.56201777 on the default call at 0.25. Not analysed:
at T=1e-7 that square-lattice case is +3.5e-4, and was -6.4e-4 before any repair.

**What the KPM loop does from the guess.** At `tol=1e-5` and mix=0.2:

| npol | 16/66 | 0.25 |
|---|---|---|
| 200 | converged on the symmetric state, 110 iterations | converged on the symmetric state, 136 iterations |
| 400 | leaves it near iteration 150, 8.2e-5 from rest after 1000, on the broken state (-25.451340), raises | leaves it near iteration 150, 5.0e-4 from rest after 1000, raises |
| 800 | cycles from the start, 17.99 electrons for 16, raises | cycles from the start, 14.04 electrons for 16.5, raises |

At 0.25 and 400 polynomials the loop has no moment after 1000 iterations: its start
has none and it keeps the spin symmetry. The mean-field energy of its field is
-25.6269 then, between the symmetric state and the broken one. This third state, which
breaks the threefold symmetry, has no moment and has a twofold level at the Fermi
energy, appears in four KPM runs of this section, with fields at -25.6252 to -25.6270. The exact
loop was not run on it, so whether it is a stationary point of the exact functional was
not tested.

**The broadening at filling 0.25.** One effect of the broadening is real, and it is the
resolution rule of the guide. In the broken state at 0.25 the half-filled level is 0.048
below the next one, and this splitting carries the moment. At 200 polynomials the kernel
width, pi scale/(2 npol), is 0.049. The KPM engine seeded with the broken state then
loses the moment: it converges in 1231 iterations on a state with no moment, whose
mean-field energy is -25.625160, 7.7e-3 above the broken state. At 400 polynomials, a
width of 0.024, the engine seeded with the broken state stays within 1.8e-5 of it over
600 iterations, and at 800 it converges on it in 190 iterations, with -25.632806.

A continuation in npol can bring the moment back, but only from a start that carries a
remnant of it, and at a cost far above the loop itself. The state of 200 keeps a spin
asymmetry of about 1e-10 in its density matrix, left from the broken state it was
seeded with. The engine at 400 seeded with the state of 200 converges at `tol=1e-5` in
671 iterations on a state at -25.627011, 5.8e-3 above the broken one, with a moment of
0.013 that was still growing. The engine at 800 with mix=0.1 has the moment back at 0.5
after 1000 iterations, its field 2.5e-4 above the broken state and 5.5e-5 from rest,
not converged. From the guess, which has no such remnant, the loop at 400 has no moment
after 1000 iterations, as said above.

**The cycle of the lagged Fermi level, before 17 December 2026.** At 800 polynomials and
mix=0.2 the loop could not hold the symmetric state. Seeded with it, the first residual
was 2.5e-5, and within 25 iterations the residual alternated between 1.49 and 2.46, the
charge errors of a density matrix that holds the fourfold level full or empty: 14.04
electrons for 16.5 on the last iteration. The same loop with the Fermi level found on
every Hamiltonian (the occupations of the KPM engine applied to the exact levels) held
16.5 at every iteration and did not cycle. So the lag drove it: a charge error moves the
Hartree potential, the fourfold level moves across a Fermi level that is one iteration
old, and the count jumps by the level. The kernel width is 0.049, 0.024 and 0.012 at
200, 400 and 800 polynomials, and the loop of 200 and 400 did not cycle at mix=0.2. A
smaller mix stopped it, mix=0.1 and 0.05 seeded with the symmetric state.

**The cycle, repaired on 17 December 2026.** The loop now moves the density matrix of
every iteration to the Fermi level of its own Hamiltonian. We measured the two routes
of the record. In the first one the recursion contracts its moments with a second set
of coefficients, the derivative of the occupation with respect to the Fermi level
(`densitymatrix_kpm._occupation_slope`). So one recursion gives the density matrix and
its derivative, and the trace of the same recursion gives the slope of the count. The
shift that holds the charge is the charge error over that slope, kept within one kernel
width, and the density matrix moves by the shift times its derivative, the first order.
The Hamiltonian and `h.fermi` move with it, so the returned pair is consistent. In the
second route the loop takes one more recursion at the Fermi level of the expansion of
this Hamiltonian when the charge misses `tol`. On the flake seeded with the symmetric
state, mix=0.2 and `tol=1e-5`, the iterations and the recursions of the loop:

| filling | npol | before | first order | second recursion |
|---|---|---|---|---|
| 0.25 | 400 | 42, 45 | 40, 42 | 40, 81 |
| 0.25 | 800 | cycles, 14.04 electrons after 1000 | 8, 10 | 8, 19 |
| 16/66 | 400 | 33, 36 | 33, 35 | 33, 66 |
| 16/66 | 800 | cycles, 17.99 electrons after 1000 | 5, 7 | 5, 9 |

Every converged loop holds 16.5 and 16 electrons to 4e-6. The first order costs at most
a tenth of a recursion (see the timing at 9922 states below), and the second recursion
doubles the cost. But the first order alone fails
when the Hamiltonian moves by more than the kernel width between two iterations, since
the shift is then cut at the width. A 6-site ring with V1=0.5 and 2.5 electrons, 1.5 of
them in its twofold level, started from a zero mean field, shows it. At 800 polynomials
the loop with the first order alone held 2.998 electrons after 300 iterations, as the
loop before (2.9988 at mix=0.2, 2.99994 at mix=0.5). So the loop takes the first order
on every iteration, and the second recursion only when the charge after the first order
still misses `tol` (`LaggedFermi.hold` and `LaggedFermi.move`). Seeded with the
symmetric state of the flake it never takes the second recursion, so the numbers are
those of the first order column. Where it takes it:

| case | npol | iterations | recursions | charge before | charge now |
|---|---|---|---|---|---|
| ring, mix=0.5, `tol=1e-5` | 800 | 34, converged | 44 | 2.99994, raises | 2.5 |
| ring, mix=0.2, `tol=1e-5` | 800 | 73, converged | 87 | 2.9988, raises | 2.5 |
| ring, mix=0.2, `tol=1e-6` | 800 | 300, 1.7e-6 from rest | 313 | 2.9988, raises | 2.5 |
| flake from the guess, 0.25 | 200 | 144, converged | 157 | 16.5 | 16.5 |
| flake from the guess, 16/66 | 200 | 122, converged | 135 | 16 | 16 |
| flake from the guess, 0.25, sparse | 200 | 110, converged | 124 | 16.5 | 16.5 |

The ring at 800 polynomials converges on a state 0.017 below the one the loop at 200
polynomials reaches (-3.25108 against -3.23438), slowly, as on a soft mode; we did not
analyse that state. `VJinteraction` with
`integration="kpm"` uses the same `LaggedFermi` and takes the same steps. Seeded with the
symmetric state of the flake at 800 polynomials it converges in 8 and 5 iterations with
16.5 and 16 electrons, where from the guess the loop before cycled with 14.04 electrons
for 16.5. `tests/scf/test_densitydensity_kpm.py` has the ring at mix=0.5.

Where the loop converged before it gives the same state to the tolerance of the loop.
The default call on the flake from the guess at 200 polynomials and `tol=1e-5` gives
-25.562022 and -25.339493, against -25.562018 and -25.339486 before, with fields
2.3e-5 and 9.8e-6 apart, the distance from rest of a loop on a soft mode. At `tol=1e-8`
the two agree at 16/66 to 1.6e-8 in the field and 1.1e-8 in the energy. At 0.25 and
`tol=1e-8` both loops leave the symmetric state and do not converge in 3000 iterations,
before and now, with energies 8e-9 apart. With the Fermi level in a gap (honeycomb cell
with a sublattice imbalance of 0.5, V1=0.5, nk=6) the energy and the Fermi level are the
same to the last digit at T=1e-7 and T=0.05, in 68 iterations and now 73 recursions.
The square-lattice metal of "The same rule at a temperature" (`mf="ferro"`, U=0.5) gives
the same energy to 2e-9 at T=1e-7 and 8e-9 at T=0.05.

On a sparse island of 9922 states (`islands.get_geometry(name="honeycomb", n=41,
nedges=6)`, which has 10086 sites since 24 December 2026, V1=0.5, filling 0.3, from a zero
mean field, four threads) a
recursion with the derivative took 28 to 32 s and one without it 28 s. Five iterations
took 346 s and 7 recursions before, and 553 s and 9 recursions now, since the first
iterations from a zero field move by more than the kernel width, plus 67 s for the one
diagonalization of the readout, with a peak memory of 1.9 GB against 0.4 GB before. So
below `limits.densedimension` the readout costs about two recursions at the largest
size, and its dense matrix sets the memory of the run.

After a first order that was not cut at the kernel width the charge is held exactly, to
first order, so the second recursion follows only a cut step, and the noise of the trace
in single precision does not trigger it. On a sparse island of 3456 states, V1=0.3, from
a zero mean field, 12 iterations took 16 recursions for a metal in single and in double
precision, and 17 for an insulator in single precision. On the card (jax, D22) the ring
at mix=0.5 converges in 33 and 34 iterations, sparse and dense, with 45 recursions, in
double precision. In single precision, the default there, it holds 2.5 electrons but
comes to rest only to about 2e-5 at 800 polynomials, the floor of float32 above
`tol=1e-5`; the loop before held 2.99994 there in either precision. The flake from the
guess at 200 polynomials converges on the card in single and double precision with 16.5
and 16 electrons on the returned Hamiltonian, where the loop before stopped in single
precision on its charge after 111 and 100 iterations and returned 18 and 14.

From the guess with the symmetries of the flake, which is not a case of the repair, the
loop holds the charge but does not come to rest at 400 and 800 polynomials. At 0.25 it is
1.2e-3 per site from rest after 1000 iterations at both, on the third state of "What the
KPM loop does from the guess", at -25.6257. At 16/66 it is 7.5e-5 and 3.9e-5 from rest,
on the broken state, -25.451341 and -25.451346, which the exact loop also reaches only
after 1445 iterations at this mix. Before, these were 5.0e-4 and the cycle at 0.25, and
8.2e-5 and the cycle at 16/66.

**The readout of the returned Hamiltonian, repaired for the dense loops.** The
Hamiltonian a KPM loop returned was at the Fermi level of the KPM count. With a
degenerate level partly filled this is not the level that holds the charge on the exact
levels: on the symmetric state at 0.25 the fourfold level sat 1.45e-2 and 7.6e-3 below
zero at 200 and 400 polynomials. The loop stores `h.filling`, but the readouts check
that zero energy holds that charge (`temperaturetk/occupations.py`) and read the
Hamiltonian as it is when it does not. So `h.get_density_matrix()` held 18.000000
electrons there, where the loop held 16.5 and the Hamiltonian of the exact loop reads
16.500000. This was the state the default call returns at 0.25, and the root of the
readout error of the energy above.

The dense loops now shift the Hamiltonian they return at a held filling to mu_T, the
Fermi level that holds the charge on its own levels at the temperature of the loop,
where the exact engine leaves its Hamiltonian (`densitydensity_kpm.hold_charge_on_levels`,
one diagonalization; `h.fermi` moves with it). The energy of `Vinteraction_kpm` is read
there, so `filled_levels_energy` of the paragraphs above is gone and the numbers it gave
are the same, bit for bit on the flake at 0.25 and to one unit of the last digit at
16/66. `VJinteraction` with `integration="kpm"` takes the same step after its energy,
which stays Tr(H rho) of the expansion. We chose this over storing the occupations of
the loop on the Hamiltonian for the readers that fill levels: a Hamiltonian whose zero is
the Fermi level of its charge is right for every reader, the bands, the DOS and a gap
included, and it is what the exact engine returns for the same mean field. The charge
that the density matrix of the returned Hamiltonian holds, on the mesh of the loop:

| case | loop | before | after |
|---|---|---|---|
| flake, 0.25, default call, 200 polynomials | 16.5 | 18.000000 | 16.500000 |
| flake, 16/66, default call | 16 | 14.000000 | 16.000000 |
| 6-site ring, spinless, 2.5 electrons, T=1e-7 | 2.5 | 3.000000 | 2.500000 |
| the same at T=0.3 | 2.5 | 2.500558 | 2.500000 |
| `VJinteraction`, spinful 6-site ring, 5 electrons | 5 | 6.000000 | 5.000000 |

`h.get_filling()` gives the same charges. The site densities read from the returned
Hamiltonian on the flake differed from those of the exact loop by up to 4.3e-2 at 0.25
and 5.5e-2 at 16/66, and now by 1.1e-3 and 3.2e-4, the error of the KPM field at 200
polynomials. With the Fermi level in a gap (honeycomb cell
with a sublattice imbalance of 0.5 and V1=0.5, nk=6) the density matrix and the energy
are the same to the last digit, and the zero of the Hamiltonian moves by 2.2e-8, to the
middle of the gap. A fixed `fermi=` and a Nambu Hamiltonian, at a fixed `fermi=` or at a
filling, are bit for bit as before. `h.fermi` on the flake at 0.25 goes from -0.41582 to
-0.43031; the exact loop has -0.42978. The ring test of
`tests/scf/test_densitydensity_kpm.py` asserts the charge of the returned Hamiltonian at
T=1e-7 and at T=0.3.

**The same readout for the sparse loops, before 17 December 2026.** The sparse loops
never diagonalize, so they did not take this step, and their Hamiltonian stayed at the
Fermi level of the KPM count. The density matrix of the Hamiltonian that the sparse
`Vinteraction_kpm` returned for the 6-site ring held 3.000000 electrons for 2.5 (2.500558
at T=0.3), on the flake 18.000000 for 16.5 and 14.000000 for 16, and the one of the sparse
`VJinteraction` on the spinful ring held 6.000000 for 5.

**The readout of the sparse loops, repaired on 17 December 2026.** The sparse loops now
take the step of the dense loops after their energy, whose value does not change
(`densitydensity_kpm.hold_charge_sparse`). When the k-mesh of the loop costs at most one
diagonalization of dimension `limits.densedimension`, the number of k-points times the
cube of the dimension of H(k), the returned Hamiltonian is diagonalized once at every
k-point, one at a time, as in the dense loop. Above it, nothing diagonalizes the whole
matrix, and the Fermi level that holds the charge comes
from a window of levels (`densitydensity_kpm.window_fermi_level`). The idea is that the
count of the last expansion at zero energy is a sum over all the levels, each one
smeared by the kernel with the coefficients of the density matrix. The levels of a
window around zero come from a partial diagonalization (`algebra.partial_eigh`), and
their smeared counts are taken out of the count exactly. What is left is the count of
the levels outside the window. These are steps up to the tails of the kernel, so
rounding it gives the number of levels below the window, and no gap is needed. The
window grows until an estimate of those tails, from the density of states of the same
moments, and the distance of the count from a whole number are both below 0.1, five
times below the half electron at which the rounding fails. The Fermi level is then the
one of the search of the exact engine on the levels of the window plus that number of
levels below it, and the window reaches 36 T beyond it, so that a level outside is full
or empty to rounding.

Measured against a full diagonalization, at T=1e-7, on the trace of the expansion at the
KPM Fermi level of the filling. The islands are spinless honeycomb islands
(`islands.get_geometry(name="honeycomb", n=16 to 60, nedges=6)`), a metal at filling
0.3 plus half an electron, the same with a random onsite energy of width 0.3, an
insulator with a sublattice imbalance of 1 at half filling, and the same with half an
electron more, the Fermi level at the bottom of the upper band:

| system | states | npol | levels in the window | half width, in kernel widths | distance of the count from a whole number | Fermi level minus the exact one | window | full diagonalization |
|---|---|---|---|---|---|---|---|---|
| ring, 2.5 electrons | 6 | 200 | 6, all | | 2e-14 | 5e-16 | 0.01 s | |
| ring, 2.5 electrons, T=0.3 | 6 | 200 | 6, all | | 9e-16 | 1e-15 | 0.01 s | |
| flake, 0.25 | 66 | 200 | 14 | 13.6 | 8e-5 | 3e-16 | 0.02 s | |
| flake, 0.25 | 66 | 800 | 14 | 52.6 | 2e-6 | 2e-16 | 0.01 s | |
| insulator | 1536 | 200 | 12 | 29 | 0 | 0 | 0.33 s | 0.1 s |
| insulator, half an electron more | 1536 | 200 | 25 | 3.1 | 6.2e-2 | 4e-16 | 0.21 s | 0.1 s |
| metal | 1536 | 200 | 91 | 3.3 | 2.8e-2 | 2e-16 | 1.0 s | 0.2 s |
| metal with disorder | 1536 | 200 | 255 | 7.2 | 5e-4 | 8e-16 | 23 s | 0.2 s |
| metal with disorder | 1536 | 800 | 34 | 3.8 | 1.4e-3 | 2e-15 | 0.26 s | 0.1 s |
| insulator, half an electron more | 3456 | 200 | 115 | 5.5 | 5.0e-2 | 1e-15 | 2.1 s | 1.4 s |
| metal with disorder | 3456 | 800 | 63 | 3.3 | 4.5e-3 | 4e-16 | 0.7 s | 1.5 s |
| metal, clean or with disorder | 3456 | 200 | more than 256, not built | | | | 7 to 13 s | 1.5 s |
| metal with disorder | 6144 | 800 | 255 | 7.3 | 2.9e-3 | 4e-16 | 85 s | 10 s |
| insulator | 6144 | 200 | 12 | 29 | 0 | 4e-15 | 22 s | 11 s |
| metal, clean or with disorder | 21600 | 200 | more than 256, not built | | | | 0.02 s | |
| insulator, half an electron more | 21600 | 200 | more than 256, not built | | | | 162 s | |
| insulator | 21600 | 200 | 0 reported, unchecked | 28.9 | 0 | | 546 s | |

The Fermi level of the window is the exact one to rounding in every case it closes. The
estimate of the tails is of the order of the distance from a whole number, 0.8 to 40
times it, so the second check is the one that guards a case where the estimate is low.
Below `limits.densedimension` the full diagonalization costs less, which is why the
window runs only above it. On a k-mesh the window is the same at every k-point. A
honeycomb supercell of 32 sites with a modulated onsite energy, V1=0.3, at nk=4 and
fillings 0.3 and 0.5156, holds the filling on its levels to 1e-10 through both routes,
with the window forced by setting `densedimension` to 10 (240 levels over the 16
k-points), and so does `VJinteraction` on its spinful counterpart. The cost of the window is its number of levels. An insulator
takes about ten at any size, and its partial diagonalization at zero energy, in the
middle of the gap, was the slow part there (the completeness check of `partial_eigh` did
not converge in 200 restarts at 3456 states and warned). A metal whose levels are closer
than the kernel width takes about 9 levels per kernel width per 1000 states at 200
polynomials, so its window grows with the size, and four times fewer at 800. The density
of states of the moments says beforehand when the window would need more than 256 levels
at a k-point (`_WINDOW_MAX_LEVELS`). Then nothing is diagonalized, and the loop raises
`NotImplementedError` with the remedies, more polynomials or a dense Hamiltonian; at
21600 states this was decided in 0.02 s for the metals. The Hamiltonian at the Fermi level
of the KPM count missed the charge on its levels by up to a few electrons, 1040 for 1037.3
at 3456 states, so the maintainer chose on 17 December 2026 to refuse it rather than
return it unmarked. The insulator with half an electron more at 21600 states passed
that prediction, since its density of states is low near the edge of the band, and was
refused only after 162 s of partial diagonalizations, against 1122 s for the trace of its
expansion alone. The insulator at 21600 states closed with its zero where it was, which
holds the charge of an insulator at half filling. But its window reported no level
inside an edge of 29 kernel widths, where the same island at 1536 to 6144 states had 12,
and the completeness check of `partial_eigh` did not converge, so the levels it returned
were not checked. We did not find out why. A level that the window misses far from the
Fermi level ends up in the rounded count of the levels below it, and one near the Fermi
level shows up as a distance of the count from a whole number, so the charge still
holds there, but the window of a large insulator is not tested. Its partial
diagonalization in the middle of the gap also took 546 s, against 422 s for the trace.

The charge that the density matrix of the returned Hamiltonian holds:

| case | loop | before | after |
|---|---|---|---|
| flake, 0.25, sparse, default call | 16.5 | 18.000000 | 16.500000 |
| flake, 16/66, sparse, default call | 16 | 14.000000 | 16.000000 |
| the same flake at 0.25, the window route (`densedimension` set to 10) | 16.5 | 18.000000 | 16.500000 |
| 6-site ring, spinless, 2.5 electrons, V1=1e-6, T=1e-7 | 2.5 | 3.000000 | 2.500000 |
| the same at T=0.3 | 2.5 | 2.500558 | 2.500000 |
| sparse `VJinteraction`, spinful 6-site ring, 5 electrons | 5 | 6.000000 | 5.000000 |

`tests/scf/test_densitydensity_kpm.py` checks the flake through the window route and the
spinful ring, and `tests/scf/test_kpm_lagged_fermi.py` now checks that the levels of the
Hamiltonian of a sparse loop on a metallic island hold the filling at the temperature of
the loop, where it checked the count of its expansion before.

**Left for the maintainer, the large metal.** A metal of more than a few thousand states
at 200 polynomials, whose levels are much closer than the kernel width, keeps its
Hamiltonian at the Fermi level of the KPM count. Its levels below zero then miss the
charge by up to a few electrons, measured on the islands above at the KPM Fermi level:
1040 for 1037.3 on the clean metal of 3456 states, where the levels come in shells, 1037
for 1037.3 with disorder, and 1844 and 1843 for 1843.7 at 6144 states. Nothing in the loop
reports this. The options are to keep it so, to record on the returned SCF object that
the Hamiltonian was not moved, to raise, or to allow a larger window at that cost.

**Item 15, explained.** The exact loop of "Item 15 and a loop at T=0 under the
convergence contract" is slow and not stalled. The broken state is reached along a soft
mode: at mix=0.2 the residual contracts by 0.9977 per iteration at 0.25 and 0.9944 at
16/66. A loop on the map of the exact engine that leaves the symmetric state early is
4.5e-4 and 3.3e-5 from rest after 1000 iterations, close to the 3.8e-4 and 3.0e-5 of
that record, so the loop of the record had left the symmetric state. `tol=1e-6` takes
the 3353 and 1445 iterations above. On 9841460e the exact loop from the guess stays on
the symmetric state instead. Nothing protects that state: the exact loop of
`Vinteraction` does not give the levels of a multiplet one occupation
(`group_degenerate_levels` is in the route of `VJinteraction` only), and the same map
iterated with a plain diagonalization of the whole matrix leaves it within 250
iterations at both fillings. Why the loop of 9841460e stays where the loop of
1 December left was not found.

**On a k-mesh.** A chain with one site per cell, spinless, V1=0.5 and nk=20 has pairs
of levels at +k and -k. The energy of the dense KPM loop minus the one of the exact
engine, before and after the repair of the readout:

| filling | the pair at the Fermi energy | npol=200 before | npol=200 after | npol=400 before | npol=400 after |
|---|---|---|---|---|---|
| 0.325 | 1.5 electrons of 2 | -5.1e-4 | +1.5e-7 | -2.2e-4 | -2.0e-4 |
| 0.300 | 1 of 2 | +5.2e-8 | +1.7e-7 | -8.2e-4 | -8.2e-4 |
| 0.350 | full | 3.9e-12 | 3.9e-12 | -1.6e-13 | -1.6e-13 |

At 400 polynomials the two engines are not in the same state. The mean field of the
KPM loop has an imaginary hopping, 0.0096 and 0.0197, so the pair is split and the state
carries a current, 2.0e-4 and 8.2e-4 below the symmetric state that the exact engine
keeps.
This is the same pair of states as on the flake, a degenerate level at the Fermi energy
and the state that splits it.
