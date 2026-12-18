# The thirteenth sweep: the eigensolver layer, 18 December 2026

This sweep read the layer that every diagonalization of the package goes through:
`algebra.py`, `algebratk/krylov.py`, `algebratk/dacp.py`, `algebratk/chebfilter.py`,
`htk/eigenvectors.py`, the small modules of `algebratk/`, and the call sites of
`algebra.partial_eigh`. 133 modules import `algebra.py`, so a defect here is a defect in
the bands, the mean field, the DOS, the responses and the topology of large cells at once.
Part of the layer was new and had no second reader: `dacp.py` is from 17 December, and
`krylov.py` gained about 290 lines after the twelfth sweep.

Two finders read disjoint files (A: `algebra.py`, `htk/eigenvectors.py` and the helpers;
B: `krylov.py`, `chebfilter.py` and the call sites), the main session read `dacp.py`
(findings M), and a verifier rebuilt every case from its text on the committed source and
computed its own number with its own oracle before reading the number of the finder. All
four ran on Fable. HEAD was 1ff0067c. Every run was on the workstation, on systems of a
few to a few thousand sites, against a dense `numpy.linalg.eigh`, an analytic value or a
second code path. The scripts lived in the session scratchpad and are not kept, so each
case is stated with its inputs.

The findings keep the id of their finder. The wrong numbers come first, then the cost,
then the crashes and the silent misuse. There are 17 findings. The verifier
confirmed A1 to A9, B1, B3 to B5 and M1, found none of them in `krylov_eigensolver.md`,
`bug_audit_12.md` or `open_items.md`, and found B2 on its own before it read it. It
confirmed B6 as well. It stopped before its check of A10, which the main session ran.

With the repairs the whole suite gives 1441 passed and 3 skipped on the workstation.
The 8 tests of the quantics BSE need dmrgpy and were not run there.

## Wrong numbers

### A2. `algebra.eigh` and `algebra.eigvalsh` dropped a small imaginary part

Status: confirmed by the verifier, repaired.

Both wrappers replaced the matrix by its real part when the largest imaginary entry was
below 1e-7, an absolute threshold with no relation to the scale of the matrix. A Hermitian
term that is imaginary in the basis (an exchange along y, a Haldane or Kane-Mele term, a
Peierls phase) was then removed when it was small, while a real term of the same size was
kept. The level that the term splits stayed degenerate, and its states came out real, so
the expectation value of every imaginary operator was exactly zero.

Case: `g = geometry.chain().get_supercell(4)`, `g.dimensionality = 0`,
`h = g.get_hamiltonian(has_spin=True)`, `h.add_exchange([0.,5e-8,0.])`,
`h.get_eigenvectors()`. Measured: `<sy> = 0` for the 8 states and no splitting of the
lowest doublet. With the same field along x: `<sx> = -1, +1` and a splitting of 1.0e-7.
Oracle: `numpy.linalg.eigh`, and the rotation of the spin, which makes the two directions
equivalent. On the 2x2 matrix `1 + b sigma_y` with `b=5e-8` the two levels came out equal.

Repair: the real driver is taken only for a matrix that is exactly real
(`not np.any(m.imag)`), as `_real_stack` of `htk/eigenvectors.py` already does on a
k-mesh, so the 0D route and the k-mesh route now treat the same matrix in the same way.
After the repair the chain gives `<sy> = -1, +1` and a splitting of 1.0e-7, and
`b=1e-12` on the 2x2 matrix gives levels at `1 -+ 1.0e-12`. A matrix whose imaginary part
is rounding only, such as H(k) of the honeycomb lattice at `k=(0.5,0,0)` with 1.2e-16,
now goes to the complex driver, with the same levels and complex vectors. The
verifier measured that no level, projector or residual changes above rounding there
(8e-15 on the levels at n=512), and that the complex driver costs 1.2 to 1.3 times the
real one with vectors and 2 to 3 times without, only at those k-points. A threshold at
rounding, `max|Im m| < 1e-13 max|m|`, would keep the real driver and the real vectors
there; it was not taken, so that the two routes use the same test.
Test: `tests/algebra/test_eigh_small_imaginary_term.py`.

### B1. `partial_eigh` gave a real matrix eigenvectors that were not orthonormal

Status: confirmed by the verifier, repaired.

A real matrix is solved as a complex one, and `_real_vectors` then made the vectors real
level by level, a level being the returned energies within 1e-10 of |m| of each other.
With the shift on a level of several copies the other levels lose precision, which
`krylov_eigensolver.md` records, and the copies of one level come back split by more than
that threshold. Each copy was then made real alone, and two copies could give the same
real vector.

Case: the square lattice 6x6 supercell at Gamma, spinless and real,
`m = kron(C,1)+kron(1,C)` with `C` the ring of 6 sites with hopping -1 (n=36), and
`algebra.partial_eigh(m,15,sigma=-2.0,which="below",solver="block")`. Measured by the
finder: `max|V^T V - 1| = 0.66`, and 269 of 1020 calls above 1e-6 (the shift on each level
of 4 or more copies, the three selections, k from 1 to 34). Oracle: the same calls on
`m.astype(complex)`, orthonormal to 3e-15. The named call of the block solver
has 4k >= n, the case of B2, where the copies of a level come back split by 2e-10 of |m|.
Whether all its failing calls do was not counted; with 4k < n it gave none in 330 calls on
the square 8x8. The default solver is hit too, in
fewer calls: the verifier found 12 of 4252 calls above 1e-6 and 3 above 1e-3 on seven
real matrices. With the shift given exactly none was above 1e-6, so there the hit needs
a shift that is on the level only up to rounding, as a shift taken from a computed
spectrum is. The worst case of the main session is the honeycomb 6x6 supercell at Gamma
(n=72), `algebra.partial_eigh(m,42,sigma=-1.0000000000000009,which="above")`, the shift
on the level of 15 copies: `max|V^T V - 1| = 0.35`. No Hamiltonian of pyqula is hit, since
every H(k) has a complex type; a real matrix of the user through `algebra.partial_eigh` or
`algebra.smalleig` is.

Repair: `_real_vectors` no longer groups by energy. With P the projector on the span of
the complex vectors, the squared singular values of `[Re V, Im V]` are the eigenvalues of
Re P, which commutes with a real m. They come in pairs (1+c)/2 and (1-c)/2, so at least k
of them are above 1/2. The directions with a singular value above 0.5 span a real
invariant space that holds the states wanted, a Rayleigh-Ritz of m in it gives real
orthonormal eigenpairs, and the k wanted are selected again, since that space can hold
more copies of the level that k cuts. On the
square 6x6 and the triangular 4x4, with the shift on every level of 4 or more copies,
1e-9 above one and at 0.37, the three selections and every k, the real vectors of ARPACK
are now orthonormal to 3e-13 in 1086 calls, with the levels of the complex matrix to
2e-10 and residuals at most 1.5 times those of the complex vectors. The Rayleigh-Ritz
also removes the overlaps of 1e-8 to 6e-7 between vectors of different levels, which the
grouping could not. With the shift on each value that `eigvalsh` returns for the largest
level, the three selections and k from n/2 to n-3, the default solver gave 4 of 420 calls
above 1e-6 on the square 8x8 and 19 of 540 on the honeycomb 6x6 as committed, and none
after the repair, with 3.9e-13 as the worst.
Test: `test_a_real_matrix_gets_real_orthonormal_vectors` in
`tests/algebra/test_partial_eigh.py`, the case of the honeycomb 6x6 with the default
solver.

### B2. `solver="block"` returned levels that do not exist

Status: found by finder B and, on its own, by the verifier; repaired.

The basis of the block solver has `max(4k, k+4 block_size)` vectors. When that is the
whole space, `_block_lock` takes every Ritz pair as exact and locks it with no residual
test. With the shift on a degenerate level the operator has eigenvalues of 1e12 over |m|,
the pairs of the other levels are not exact, and the last Rayleigh-Ritz with m returned
values between two levels. `_block` stored the residual in `_stats["block_residual"]` and
never tested it. `krylov_eigensolver.md` said of this solver with the shift on a level
that "none of these is a wrong set: each one raised".

Case: `g = geometry.honeycomb_lattice().get_supercell(3)`,
`h = g.get_hamiltonian(has_spin=False)`,
`h.get_bands(num_bands=8,solver="block",kpath=[[0.,0.,0.]],write=False)`. Measured:
-1.73187, -0.151032, 0, 0, 0, 0, 1.732051, 1.732051. Oracle: `numpy.linalg.eigvalsh` of
H(Gamma), whose 8 levels nearest to zero are 0 (4 copies) and +-1.732051; no level is at
-0.151. The verifier, on the square lattice 6x6 supercell at Gamma (n=36):
`algebra.partial_eigh(m,11,sigma=0.0,which="nearest",solver="block")` gave ten zeros and
0.87713195, with a residual of 2.0 for that state, and with k=10 and "below" it gave -1
and nine zeros, where the ten states are the ten copies of 0. Over 510 calls there, 30
returned a wrong set and 44 raised. Every wrong set that the finder listed has 4k >= n.
The block solver is opt-in, so no default call was hit.

Repair: `partial_eigh` sends `solver="block"` to the dense diagonalization when the basis
would be the whole space, which is also cheaper than a Krylov basis of n vectors. With
it, the ribbon 4x10, the honeycomb 3x3, the square 6x6 and the honeycomb 6x6, with the
shift on each level of 4 or more copies, the three selections and every k, gave no wrong
set in 1899 calls; 238 raised, the limit already recorded, and the largest residual of a
returned state was 1.1e-10 of |m|. On the honeycomb 6x6 (n=72), 255 of the calls have
4k < n: 139 returned the right set and 116 raised. The verifier emulated the same
shortcut on the committed source and found the same, 68 wrong sets before and none
after. `partial_eigh` also raises now when a state returned by the block solver has a
residual above 1e-3 of |m| (`krylov.block_reject`), between the 2e-4 that the solvers
leave in these calls and the 7e-2 and more of the values that are not levels. This closes
the other way into the exact branch of `_block_lock`, a Krylov space that closes with
4k < n, from which no wrong set was seen. A call away from every level passes the guard,
with levels equal to the dense ones to 4e-15.
Test: `test_the_block_solver_with_the_shift_on_a_level_returns_levels` in
`tests/algebra/test_partial_eigh.py`, the case above, compared as |e| since the four
states at distance sqrt(3) can take either sign.

### B3. `total_energy(nbands=...)` took the states nearest to zero, not to `fermi`

Status: confirmed by the verifier, repaired.

With `nbands` the levels came from the `4*nbands` states nearest to zero and were then cut
at `fermi`. For a Fermi energy away from zero those states hold too few of the states
below it, or none, and the sum was made of what was there, with no error.

Case: `g = geometry.chain().get_supercell(40)`, `h = g.get_hamiltonian(has_spin=False)`,
`h.turn_sparse()`, `ks = [[(i+0.5)/10,0,0] for i in range(10)]`,
`spectrum.total_energy(h,nbands=4,kp=ks,fermi=-1.0)`. Measured: -1.518087. Oracle: the
mean over the same k-points of the sum of the 4 highest levels below `fermi`, from
`numpy.linalg.eigvalsh`: -4.981448. `magneticexchange.py` passes `nbands` with `fermi=0`
and was not hit.

Repair: the request is around `fermi`, and it is doubled until it holds `nbands` states
below it or every state. At `fermi=0` the first request is the old one, so the callers
that worked get the same states. Test:
`test_total_energy_of_a_few_bands_follows_the_fermi_energy` in
`tests/parallel/test_total_energy.py`.

### B6. `ldos.ldos_finite` took the states nearest to zero and weighted them at `e`

Status: found by finder B after the deadline of the verifier, repaired.

The routine asked for the `nwf` states nearest to zero and gave each a Lorentzian weight
centred at `e`, so away from zero the LDOS was the tail of states that are not at that
energy. `ldos0d_wf` and `ldos_arpack` pass `sigma=e`. It is the pattern of B3.

Case: `g = geometry.chain().get_supercell(4)`, `h = g.get_hamiltonian(has_spin=False)`,
`ldos.ldos_finite(h,e=1.0,n=10,nwf=4,delta=0.01,write=False)`. Measured: 4.38e-4 summed
over the 40 sites. Oracle: the same weights on the 4 states nearest to `e` from
`numpy.linalg.eigh`, 6.62e-2, 150 times larger. At `e=0` the two agree. No routine of the
package calls it.

Repair: `sigma=e`. Test: `tests/ldos/test_ldos_finite.py` now runs at `e=1`, where the
two sets of states differ, and takes the states nearest to `e` in its reference.

### A1. `h1 + h2` of two different Hilbert spaces was not refused

Status: confirmed by the verifier, repaired.

`hamiltonianalgebra.add` summed the two hopping dictionaries cell by cell and never
compared the two Hamiltonians. When one of them has a 1x1 cell (a spinless chain, square,
triangular or cubic lattice) numpy broadcasts the number into every entry of the other
matrix, the spin-flip ones included.

Case: `h1 = geometry.chain().get_hamiltonian(has_spin=False)`,
`h2 = geometry.chain().get_hamiltonian(has_spin=True)`, `h2.add_exchange([0.,0.,0.5])`,
`h3 = h1+h2`. Measured: `h3.has_spin` is False, the hopping to the next cell is
`[[2,1],[1,2]]`, and the bands at k=0.2 are 0.4411 and 2.0310. Oracle: twice the hopping
with the exchange, 0.7361 and 1.7361. A chain plus a square lattice gave a 1D Hamiltonian
that kept the cells (0,+-1,0) with phase 1. Two cells of 2 and 4 orbitals already raised
in numpy, so only the simplest models were hit.

Repair: `add` raises a `ValueError` that names the two values of `has_spin`, `has_eh`,
`dimensionality` and the shape of the matrices when any of them differs. The three sums
inside the package (`spectrum.pairing_map`, `meanfield.order_parameter`,
`specialhamiltonian.TMDC_MX2`) are between Hamiltonians of the same space. The verifier
noted that `Hamiltonian.add_hamiltonian` sums the two dictionaries directly and does not
pass through `add`. So `multihopping.add_hopping_dict`, which every sum of two sets of
hoppings goes through, the mean-field dictionaries included, also raises a `ValueError`
when the two matrices of one cell differ in shape. Test:
`test_the_sum_of_two_hilbert_spaces_is_refused` in
`tests/hopping/test_add_hamiltonian_directions.py`.

### A9. `h.get_eigenvectors()` diagonalized a non-Hermitian Hamiltonian with `eigh`

Status: confirmed by the verifier, repaired.

The routine never read `h.non_hermitian`. A Hermitian solver reads one triangle and the
real part of the diagonal, so it returned the real spectrum of another matrix and vectors
that are not eigenvectors of H. The other spectral routines take the biorthogonal route or
refuse (`fermisurfacetk/singlefs.py`, `densitymatrix.py`, `filling.py`).

Case: `g = geometry.chain(6)`, `g.dimensionality = 0`,
`h = g.get_hamiltonian(tij=tij,has_spin=False,non_hermitian=True)` with a hopping 0.6 to
the right and 1.4 to the left, `h.get_eigenvectors()`. Measured: +-2.5227, +-1.7458,
+-0.6231, the symmetric chain with the hopping 1.4, with a residual of 0.417. Oracle:
`numpy.linalg.eigvals(h.intra)`, +-1.6515, +-1.1429, +-0.4079, which is
`2 sqrt(0.6*1.4) cos(pi j/7)`.

Repair: `get_eigenvectors` raises a `ValueError` for a Hamiltonian flagged
`non_hermitian`, and names `densitymatrix.biorthogonal_eigenstates` and `h.get_bands()`.
By a grep, `rkky.py`, `chitk/magneticresponse.py`, `interactions/vijkl.py`,
`ldostk/ldosr.py` and `ldostk/atomicmultildos.py` call it without reading the flag, so
they now refuse such a Hamiltonian too, where they returned the numbers of the Hermitian
matrix before. Test: `test_get_eigenvectors_refuses_a_non_hermitian_hamiltonian` in
`tests/nonhermitian/test_nonhermitian_filling.py`.

## Cost

### M1. `solver="dacp"` with the shift outside the spectrum

Status: confirmed by the verifier, repaired.

The solver measures its target window, the resolution of the count of states and the
widening of the window from the shift. With the shift below the Gershgorin interval of the
spectrum (or above it) none of the three saw anything: the window of the smallest radius
is empty, and the next radius, 1.4 times larger, covers the whole spectrum. Next to a
level of many copies at the edge the target was then a sliver, with a filter of very high
degree: the verifier read a window of width 1.3e-6 and a degree of 3.2e7 in the case
below, which is also a risk for the memory.

Case: `m = kron(identity(50), C)` with `C` the ring of 40 sites with hopping 1 (n=2000,
real, the lowest level has 50 copies), and
`algebra.partial_eigh(m,3,sigma=-50.,which="nearest",solver="dacp")`. Measured: 2.5e8
products with the matrix in the first round and no return within 150 s. The same three
states as `which="lowest"`, or with the shift on the lower end of the interval, took 2.9 s
and 4.1e4 products, and `solver="chebyshev"` at `sigma=-50` took 5.3 s. The answers that
did return were right.

Repair: in `dacp.solve` a shift outside the interval is replaced by the nearer end of the
interval, which orders the states in the same way; `partial_eigh` selects with the shift
as given. After it, `nearest` and `above` at -50 and `nearest` and `below` at +50 take
1.3 to 1.5 s and 2.3e4 to 4.1e4 products for k=3, 30 and 130, the same as `lowest`. The
clamp cannot change the states returned. These calls still end in the dense path, as
`lowest` does next to a level of 50 copies, which is the open entry "Few states next to a
dense or degenerate part of the spectrum" of `krylov_eigensolver.md`. The case that stays
in the filter is the open chain of 600 sites, the 5 states nearest to `sigma=-40.`: 2.5e5
products and 2.6 s as committed, 3942 products and 0.28 s after the repair, the cost of
`lowest`, with the levels equal to 2 cos(pi j/601) to 4e-15. Test:
`test_a_shift_below_the_spectrum_gives_the_lowest_states` in
`tests/algebra/test_partial_eigh_dacp.py`, on that chain.

Apart from this, a scan of `solver="dacp"` over 270 calls found no wrong answer: nine
matrices of 900 to 2000 sites (the square lattice with and without a twist, the Hofstadter
lattice with q=8 and q=30, 50 copies of a ring with and without a splitting of 1e-9, the
Lieb lattice with its flat band, a strong impurity, onsite disorder), the five selections,
shifts on a level, between levels and outside the spectrum, and k=3, 30 and 130. Each
returned set was compared with the dense one through the distances to the moved shift, so
that a tie inside a level does not count, and the residuals and the orthonormality were
checked. The four calls that did not return within 150 s are the case above.

## Crashes and silent misuse

All repaired in the same commit, apart from A4, which is under "Left open". None has a
test, since none gives a wrong number with no error to a caller inside the package.

- **B4, `spectrum.selected_bands2d` on a sparse Hamiltonian.** It took the
  `2*max|nindex|` states nearest to zero and then indexed the i-th state above and below
  zero, and nothing makes those states split evenly. The honeycomb 3x3 supercell,
  spinless and sparse, with `nindex=[-1,1]` and `nk=5` raised `IndexError` at Gamma, where
  the 4 copies of the level at zero hold the two nearest states, and with an onsite 0.5,
  a metal. The request is now doubled until each side asked for has its bands
  (`spectrum._states_by_side`), as `kubowindow._sparse_near_fermi` does.
- **B5, `partial_eigh` of a zero matrix.** Its norm gives no scale for the move of the
  shift, so ARPACK raised `ArpackError` and the block solver `ValueError`. The k levels at
  zero with unit vectors are now returned directly.
- **A3, `h.get_eigenvectors(sparse=True)` without `numw`** handed `k=None` to
  `partial_eigh` and raised a `TypeError` from `int(None)`. It now raises a `ValueError`
  that names `numw`.
- **A10, `bandstructure.lowest_bands(operator=...)`** handed its operator to
  `braket_wAw`, which takes a matrix only, so a name or an `Operator` failed in `matmul`.
  It now goes through `h.get_operator` and `op.braket`, as `selected_bands2d` does. On a
  spinful chain of 6 sites with an exchange of 0.3 along z, the name `"sz"` and the
  operator both raised as committed, and now give +-1 for the four states nearest to
  zero, as the dense states do.
- **A6, a list of complex matrices** in `parallel_diagonalization` and `peigvalsh` went
  raw to the numba kernel (`TypingError`), while a list of real ones worked. A list is now
  turned into an array first. In `peigh_bloch` and `peigvalsh_bloch` a generator of
  k-points is now turned into a list before the dispatch to the device.
- **A5, `algebra.arpack_eigh(return_eigenvectors=False)`** returned the eigenvalues in the
  order of ARPACK, and its docstring says ascending. They are now sorted. `krylov._arpack`
  always asks for the vectors, so `partial_eigh` was not hit.
- **A7, `algebra.spectral_gap(e0=...)`** moved the window to `e0` and then split the
  states at zero: 3.8 for a gap of 0.3 around `e0=1.0`. It now splits at `e0`.
- **A8, `algebra.bmat` of one row** returned its first block only. The test is now on one
  row of one block.

## What users see change

- `algebra.eigh` and `algebra.eigvalsh` keep an imaginary part of any size. A level that
  a small imaginary term splits is now split, and its states are polarized. At a k-point
  where H(k) is real up to rounding the eigenvectors are now complex arrays, with the
  same levels.
- `h1 + h2` and `h1 - h2` raise a `ValueError` when the two Hamiltonians differ in
  `has_spin`, `has_eh`, `dimensionality` or the size of their matrices. The sum of two
  `MultiHopping` objects and `h.add_hamiltonian` raise it when the two matrices of a cell
  differ in shape.
- `h.get_eigenvectors()` raises a `ValueError` for a Hamiltonian flagged `non_hermitian`,
  and for `sparse=True` without `numw`. The routines that call it without reading the
  flag (the RKKY coupling, `ldostk/ldosr.py`, `ldostk/atomicmultildos.py`,
  `interactions/vijkl.py`) refuse such a Hamiltonian with it.
- `h.get_total_energy(nbands=...,fermi=...)` with a Fermi energy away from zero gives
  another number, the sum of the `nbands` levels just below it. At `fermi=0` nothing
  changes.
- `ldos.ldos_finite(e=...)` away from zero gives another number, from the states at `e`.
- `algebra.partial_eigh` of a real matrix returns orthonormal real vectors in every
  call. With vectors, its levels come from a last Rayleigh-Ritz with the matrix, so they
  can differ from those without vectors by the precision of the solver, 1e-9 with the
  shift on a level.
- `solver="block"` goes to the dense diagonalization when four times the states asked for
  reach the dimension of the matrix, and raises `PartialDiagonalizationError` when a state
  it would return has a residual above 1e-3 of |m|.
- `solver="dacp"` with the shift outside the spectrum costs as the lowest or the highest
  states do.
- `bandstructure.lowest_bands(operator=...)` takes a name or an `Operator`, and returns
  the real part of the expectation value.
- `algebra.spectral_gap(e0=...)` is the gap around `e0`, `algebra.bmat` of one row keeps
  every block, and `algebra.arpack_eigh` without vectors returns ascending eigenvalues.

## Left open

- **A4, the device route of the k-mesh diagonalization takes a complex k.**
  `htk/bloch.py` refuses a momentum with an imaginary part, and `bloch_sum_batch` on the
  CPU sends a complex k-mesh to that refusal. `htk/eigenvectorsjax.py`, `_bloch_chunks`,
  casts k to a real type, so under `gpu.set_gpu(True)` the same call returns the bands at
  Re k with one `ComplexWarning`. Confirmed by the verifier with jax on the CPU, not on the
  card. No caller passes a complex k-mesh. The repair is the same test at the top of the
  device route. It is left for the GPU work, which entry 11 of `open_items.md` covers.
- **The residual of the vectors with the shift on a level.** With the shift on a level of
  4 or more copies the default solver returns the right set, with the levels off by up to
  3.6e-8 and with vectors whose residual is 4e-5 to 1.9e-4 of |m|, for real and complex
  input alike. `krylov_eigensolver.md` records the 8e-8 on a level under "What is left";
  the residual of the vectors is the new number. An LDOS or an operator weight sees it at
  first order. With the shift 1e-9 above the level the residual is at most 2.8e-7.
- **The block solver outside the whole-space case.** It still raises
  with the shift on a level, in 238 of the 1899 calls of the scan, which
  `krylov_eigensolver.md` records. With 4k < n the scan reached n=72 only; the square
  10x10 and the honeycomb 9x9 did not run inside its time.
- **`solver="dacp"` for a few states next to a level of many copies** still ends in the
  dense path after three rounds, and raises above `algebra.maxsize`. This is the entry
  "Few states next to a dense or degenerate part of the spectrum" of
  `krylov_eigensolver.md`; M1 brought the shift outside the spectrum to that known limit
  and no further.
- **Smaller points, none with a caller inside the package.** `gauss_inverse(test=True)` of
  `algebratk/gaussinv.py` sets `test = False` before reading it. `make_unitary` of
  `algebratk/unitary.py` returns NaN for a matrix with a zero singular value; its one
  caller is `transporttk/unitarize.py`. `algebra.eigh` of a 0x0 matrix raises from numpy.
  A complex64 stack is solved in single precision by `parallel_diagonalization`, whose
  docstring says double only. The `accelerate=True` branch of `algebra.eigh` returns the
  levels of its two blocks unsorted, and nothing sets `algebra.accelerate`.
  `spectrum.lowest_energies` asks for `2n` states without the clamp of `smalleig`.
  `topologytk/occstates.py`: `positive_wf` calls `sorted(es0,wfs0)`, `filter_state` reads
  `wfs[0]` of a set that can be empty, and `occupied_states` with `nocc` and `max_waves`
  together takes the lowest `nocc` of the `max_waves` states just below zero.
  `gap.gap_line` has a bare `except` that gives a gap of 0.0; `bug_audit_2.md` lists it as
  a dead helper.

## Read and found clean

- `algebra.eigh` and `eigvalsh` on Hermitian input: sparse matrices of every format, a
  numpy matrix, a jax array, 1x1, a zero matrix, Hermitian up to 1e-13; all agree with
  numpy to 2e-14, apart from A2. `arpack_eigh` with vectors, `rayleigh_ritz`, `smalleig`,
  `sqrtm`, `spectrum_bottom`, `inv`, `applyinverse`, `direct_sum`, `block_diagonal`,
  `braket_wAw`, `expm`, `det`.
- `algebra.disentangle_manifold` and `get_representation` agree with
  `degenerate_operators.md` for a Hermitian operator. Their rows must be the conjugated
  states, and every caller passes them so.
- `htk/eigenvectors.py`: `hk_matrix_batch` and `bloch_sum_batch` against H(k) point by
  point in 1D, 2D and 3D, to 2e-16. `peigh_bloch` and `peigvalsh_bloch` in pieces against
  one piece. `get_eigenvectors` at one k, on a mesh and with `numw`, also when the cut
  falls inside a degenerate level. The device route with jax on the CPU, apart from A4.
- `algebratk/gaussinv.py` for every block of four, `matrixcrop.py`, `sparsetensor.py`,
  and `2*h`, `h*2`, `h+h`, `h-h`, `1j*h` of `hamiltonianalgebra.py`.
- `krylov.partial_eigh`: the handling of its arguments and the dense branch on n=1, 2, 3
  and small rings, five solvers and five selections. `Selection`, `_select`, the moved
  shift, `_Factorization`, `_arpack` and its doublings, by reading.
- The completeness check. `_missing_state` was given 168 sets with one wanted state
  replaced by the next one (diagonal matrices of 1600 to 2600 sites with levels of 2, 6
  and 12 copies, and the square 40x40, k up to 720). It found the missing state in all of
  them, so the early end of the check gave no false pass.
- `solver="chebyshev"`: 217 calls against the dense set, none wrong and none through the
  dense exit (the square 24x24 real, complex and twisted, levels of 30 copies, the five
  selections, k from 1 to 40). `chebfilter.py`, every function, by reading.
- `solver="dacp"`: the scan of 270 calls of M1, and `dacp.py` by reading.
- The call sites of `partial_eigh` in `bandstructure.py`, `ldos.py`,
  `heterostructures.py`, `kubowindow.py`, `ultracelltk/matrix.py`,
  `scftk/densitydensity_kpm.py` and `topologytk/occstates.py`, apart from B3, B4, B6 and
  A10. The call sites of `algebra.smalleig` and the 30 of `algebra.eigh`.

## Not read

- The call sites of `algebra.inv`, and the bodies of the `algebra.eigh` callers beyond
  the lines after the call. The callers of `smalleig` in `waves.py`, `fermisurface.py`,
  `dos.py`, `qpitk/ldosmap.py` and `gap.py`, and the sites of `krylov.eigs`.
- The default solver against the dense set above n=144, and the last third of the scan of
  the Chebyshev filter (the complex matrix with levels of 30 copies).
- `chebfilterjax.py` and the device route of `htk/eigenvectorsjax.py` on the card. They
  were read, and the second ran with jax on the CPU only.
- Thread safety of the numba kernels under several Python threads, and the keywords
  `v0=` and `check=` of `partial_eigh`, were read only.
- The callers of `get_eigenvectors` that never read `h.non_hermitian` (see A9) were not
  run with a non-Hermitian Hamiltonian.
