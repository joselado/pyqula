# Unfolding across the modes of its consumers

`operator="unfold"` (`unfolding.bloch_projector`) is advertised for every
k-resolved observable, and each of those routines computes its answer in
several modes. This records a check of the operator through every mode, the
repairs it led to, the three pieces built after it (orthonormal ARPACK
eigenvectors, unfolding with the KPM, and the primitive-cell mesh for any
supercell), and the non-Hermitian spectral function in its two definitions.

## What was checked and found right

The oracle was a brute-force sum
$\sum_n \langle n|O(k)|n\rangle\,\delta/((e-E_n)^2+\delta^2)$ with
$O=P^\dagger P$ built as an explicit matrix, against which every consumer was
compared at the same kpoints, on a non-diagonal honeycomb supercell
($M=[[2,1],[0,1]]$) with and without a point defect, spinless, spinful and
Nambu.

- `get_bands`: full diagonalization and `num_bands` (ARPACK), at a generic
  kpoint.
- `get_kdos_bands`: `mode="ED"` and `mode="green"` agree with each other and
  with the oracle to machine precision, for all three Hilbert spaces.
  `mode="KPM"` refused the operator at the time; it now takes it exactly,
  see "Unfolding with the KPM".
- `get_dos(ks=[k])` with `mode="ED"`, which is what the Fermi surface calls.
  `mode="Green"` and `mode="KPM"` refuse the operator.
- `get_fermi_surface` with `backend="qtci"` agrees with the grid to 1e-16.
- The projector itself (phases, replica count, Hermiticity, rank, 1D/2D/3D,
  diagonal and non-diagonal) is pinned in
  `tests/unfolding/test_unfolding_projector.py` and was not re-derived.

## What was repaired

Pinned in `tests/unfolding/test_unfolding_modes.py` and
`tests/fermisurface/test_fermi_surface_normalization.py`, all of which fail
on the unrepaired source except the five that pin behaviour that was already
right.

- **The Fermi surface changed scale with the mode.** Without an operator,
  `mode="eigen"` returns $\sum_n L(e-E_n)$ with no $1/\pi$, and that is what
  the existing tests pin. With an operator, `eigen` and `lowest` go through
  `h.get_dos`, which applies $1/\pi$, and `mode="full"` takes
  $G^R-G^A$, twice $G^R$. So the same unfolded map came out $1/\pi$ times
  the reference in `eigen`, and $2\pi$ times the `eigen` value in `full`.
  `fermi_surface_generator` (behind `get_multi_fermi_surface` and the
  `mode="pm"` QPI) had the same $1/\pi$. Every mode now returns the
  no-operator scale, so no output without an operator moved. The operator
  maps moved by $\pi$, and `mode="full"` by 1/2 in every case.
- **`get_qpi(mode="response")` dropped `operator` and `nunfold` silently**
  and returned the plain supercell QPI. It now raises.
- **`get_qpi(mode="pm")` unfolded any supercell as if it were
  `nunfold` x `nunfold`**, by dividing the reduced kpoints by `nunfold`. It
  now unfolds any supercell, see "The primitive-cell mesh" below.
- **`get_bands(num_bands=N-1)` raised inside scipy**, since `eigsh` hands a
  complex matrix to `eigs`, which needs $k<N-1$. It found this through the
  `lowest` Fermi surface. The clamp is now `>=`, in the Hermitian and the
  non-Hermitian band structure alike. The no-operator branch of the
  `lowest` Fermi surface calls `eigsh` itself, so it now falls back to
  every state at `num_waves>=N-1` too. Otherwise the same call crashed
  or not depending on whether an operator was passed.
- The `lowest` Fermi surface with an operator shifts the Hamiltonian by
  `shift_fermi(-e)` and looks at zero energy. The identity-operator test
  shows that this lands on the same states as the no-operator branch, which
  looks at `sigma=e` directly. So the sign is right, and the over-counting
  that showed up there came from ARPACK alone (next section).

## Orthonormal ARPACK eigenvectors

At the supercell $\Gamma$-equivalent of a 4x4 triangular cell with a defect
(an 8-fold and a 5-fold level) the `num_bands` bands and the `lowest` Fermi
surface over-counted the unfolded weight, up to 1.5 times the full sum, and
the number changed from run to run. It was first read as ARPACK returning
ghost copies. It is not: the returned vectors have full rank (smallest
singular value about 0.2) and residuals of 1e-15, so they are exact
eigenvectors, but their overlap matrix is 0.65-0.83 away from the identity.
The cause is that ARPACK has no complex Hermitian driver, and scipy's
`eigsh` hands every complex matrix to the non-Hermitian `eigs`, whose
eigenvectors inside a degenerate level are some basis of the eigenspace and
not an orthonormal one. Every sum over states (an operator weight, an LDOS
$\sum_n|v_n|^2$, an occupied manifold) then counted a direction several
times.

`algebra.arpack_eigh` wraps `eigsh` with a Rayleigh-Ritz step on the
returned subspace (QR, the projected matrix, a small `eigh`), which makes the
vectors orthonormal without changing the subspace or the eigenvalues, checks
the residuals, and seeds the start vector as `smalleig` already did. Every
site that uses `eigsh` vectors goes through it: bands with `num_bands`,
`smalleig`, `lowest_bands`, `get_eigenvectors`, the ARPACK LDOS routines,
`density.restricted_density`, the occupied states of the topology code, and
the sparse branch of `spectrum` that sorts states by energy. The sites that
only use eigenvalues were left alone, as were the non-Hermitian `eigs`
calls. Pinned in `tests/algebra/test_arpack_eigh.py`, which takes whole
degenerate levels (where the sum over a level is basis independent) and
fails on the old source: the unfolded weight of the 5-fold level came out
13.49 instead of 13.33, and the LDOS of a Kramers-degenerate island was not
even symmetric between the partners of a pair.

What the step cannot do is complete a degenerate level that `num_bands`
cuts: when the $k$ states nearest the energy end inside a level, the subspace
of it that comes back is arbitrary, and so is its weight. The seeded start
vector makes it the same arbitrary one every run.

## Unfolding with the KPM

$O(k)=P^\dagger P$ has rank $n_0$ (the orbitals of the primitive cell), so
$\mathrm{Tr}[O\,\delta(E-H)]=\sum_{\alpha=1}^{n_0}\langle u_\alpha|
\delta(E-H)|u_\alpha\rangle$ with $u_\alpha$ the columns of $P^\dagger$, the
primitive Bloch states (norm squared $N_\mathrm{rep}$ each). That is $n_0$
Chebyshev expansions from deterministic start vectors and no stochastic
trace: the diagonal of the moments between Bloch states,
$\langle\mathbf k,\alpha|T_n(H)|\mathbf k,\beta\rangle$, of Joao, Viana Parente Lopes
and Ferreira (J. Phys. Mater. 5, 045002, arXiv:2110.00574, read from the TeX).
An `Operator` now carries an optional `factor`, a function of $k$
returning $U$ with $O=UU^\dagger$; `bloch_projector` sets it to $P^\dagger$,
a copy keeps it, and a product, multiple or sum drops it (so `unfold*sz` is
refused by the KPM rather than expanded wrongly). `kpm.factored_moments` and
`kpm.factored_dos` run the columns as one batch through
`get_moments_batch`, so the GPU switch reaches them too, and
`get_kdos_bands(mode="KPM")` takes that route for any operator with a
factor. `P` or `frand` with a factored operator raises.

The oracle, in `tests/unfolding/test_unfolding_kpm.py`, is stronger than a
benchmark against another code: the recursion moments equal
$\sum_m w_m T_j(E_m/s)$ from an eigendecomposition to 1e-10, spinless,
spinful and Nambu, and a clean supercell at $k_S=Mk_0$ gives exactly
$N_\mathrm{rep}$ times the primitive cell's own exact KPM trace at $k_0$ for
the diagonal, the $\sqrt3$ and the unequal-vector cells. The first run of
that test failed in the far tails at the 1e-7 level, which turned out to be
the reference using the full-spectrum energy grid where `kdos_bands` uses
its default `ewindow=4`; with the same window the two agree to 1e-9.

The plain KPM kdos was N times smaller than `ED` and `green`, because
`kpm.pdos` averages over unit random vectors, which is the trace divided by
N. It is now multiplied by N, so the three modes return the same trace and
the unfolded result does not depend on the mode. With `P` or `frand` the
vectors are drawn from a subspace of the caller's choosing and the result
stays an average over it. `get_dos(mode="KPM")` still refuses the unfolding
operator: a k-summed unfolded density of states means nothing.

## Unfolding a finite system

`bloch_projector` takes a 0d Hamiltonian, a flake, with the primal geometry
`g0` given explicitly. `get_supercell_map` returns `M = 1` and the map of
`get_flake_map`, which fixes the unknown rigid shift (islands are centered)
from the first atom, trying each primal atom for it, and accepts the first
shift where every atom is a primal atom plus a lattice vector. A per-orbital
global phase and a global replica vector are left free, since
$\sum_\alpha\langle k\alpha|\delta(\omega-H)|k\alpha\rangle$ does not see them.
An optional `envelope=w(r)` multiplies the columns (only for 0d: in a
supercell it would weigh the copies differently). The kpoint is in the
reduced coordinates of `g0`, and `get_unfolded_kpath(g0=g0)` returns the
path of `g0`. Motivated by arXiv:2512.18397, which computes the same
$A(k,\omega)$ on $2^{24}$-site super-moire systems with the moments as MPOs
and the plane waves as a quantum Fourier transform; here the plane waves are
start vectors of the ordinary sparse Chebyshev recursion, the route of the
previous section.

Measured on one core: a 5400-site hexagonal graphene flake, 200 kpoints and
`delta=5e-2`, takes about 25 s per map; 21600 sites, 82 kpoints and 300
moments took 9 s. Through the public API at `delta=5e-2`, a spinless flake
costs 0.11 s per kpoint at 25090 sites and 0.56 s at 101400 sites with the
default `scale=10`, and 0.04 s and 0.19 s with `scale=3.5`, linear in the
size. At that size building the island geometry (`islands.get_geometry`,
191 s) costs more than a whole k-path, and a dense `get_hamiltonian()` asked
for 153 GB, which is why it now switches to sparse above
`limits.densedimension`. Pinned in `tests/unfolding/test_unfolding_flake.py`: the
projector against the supercell builder's record for a shifted finite
supercell (spinless, spinful, Nambu), the zeroth moment with an envelope,
the peaks of a Haldane flake with a sublattice mass at the bands of $k$ and
away from those of $-k$, ED and KPM at $k$ and $-k$ (a sign flip of the phase
fails four tests), the
invariance under a rigid shift and a reordering of the sites, and the
errors for a rotated flake, a finite `g0` and an envelope on a supercell.

Left unbuilt:

- the cost is one Chebyshev recursion per kpoint and primal orbital, so
  a dense $(k,\omega)$ map of a $10^7$-site system is out of reach. The
  paper's route builds the moments once, as MPOs, and samples many kpoints
  from them, which needs the moments of the operator, not of a vector. The
  next decision is whether `qtcitk/` should get an MPO Chebyshev expansion;
  no measurement yet.
- a flake rotated or strained with respect to `g0` raises. Supporting it
  needs either a `g0` rotated by the caller in the same way (not tested)
  or a fit of the lattice to the positions (not built).
- a local spectral function around $r_0$ is an envelope centered at $r_0$,
  with no dedicated keyword.

## The primitive-cell mesh

With `reciprocal=True` a Fermi-surface mesh point is mapped through
`get_k2K`. Since 25 December 2026 (`bug_audit_18.md`) it has one unit for all axes, $2\pi$ over the
shorter of the first two lattice vectors. Before, it normalized each lattice vector
separately, so the point was a Cartesian momentum in units of $2\pi/|\vec A|$ only when
$|\vec A_1|=|\vec A_2|$; the extended-zone unfolded map of a cell like
$M=[[2,1],[0,1]]$ was sheared, and the QPI unfolding worked for
$n\times n$ cells only. `unfolding.get_primal_mesh_map` draws the mesh in the
reciprocal space of the stored primitive geometry, with its own `get_k2K`,
and maps each point with $k_S=Mk_0$, the map `get_unfolded_kpath` uses for
paths. `get_fermi_surface`, `fermi_surface_generator` and so
`get_multi_fermi_surface` take it as `primal_mesh=True`, off by default so
that no existing output moves; turning it on automatically with
`operator="unfold"` was the alternative, and it would have zoomed the
documented `nsuper=n` example out by $n$. The `mode="pm"` QPI now samples
$[0,1]^2$ in primitive reduced coordinates through the same map, and maps
its q-points with the primitive geometry too, since the convolution reads
them in the coordinates of the k-mesh. `nunfold` is read as `get_supercell`
reads a size, `nunfold**2 == |det M|`, so it stays `n` for an $n\times n$
cell and is `np.sqrt(3)` for the $\sqrt3$ one; a supercell built without
`store_primal=True` is refused.

Pinned in `tests/unfolding/test_unfolding_modes.py`: a clean supercell's
unfolded Fermi surface on the primitive mesh is $N_\mathrm{rep}$ times the
primitive one to 1e-10 for the three cells; the $\sqrt3$ QPI is
$N_\mathrm{rep}^2$ times the primitive QPI on the same q-points; and the
$n\times n$ QPI reproduces the numbers recorded from the old
divide-by-`nunfold` implementation to 1e-8.

A float size returns a supercell rotated so that $\vec A_1$ lies along $x$,
and the primitive geometry it stores is rotated with it (150 degrees for
the triangular $\sqrt3$ cell). Reduced coordinates do not see this, but a
Fermi surface drawn with `reciprocal=True` is in that rotated frame, so it
is to be compared with the stored primitive cell's, not with the geometry
the supercell was built from. Separately, `store_primal=True` stores the
primitive copy on the geometry the supercell is built from, so every later
supercell of that same geometry carries it whether it asked or not; this
predates the work here and was left alone.

## User-visible changes

- Fermi surfaces with an operator are $\pi$ times larger in `eigen`,
  `lowest` and `get_multi_fermi_surface`; `mode="full"` is halved with or
  without an operator. Outputs without an operator in the other modes did
  not move.
- `get_kdos_bands(mode="KPM")` without `P` or `frand` is N times larger, the
  trace, as `ED` and `green` return. With `operator="unfold"` it now works,
  exactly, instead of raising.
- `get_bands(num_bands=...)`, `get_eigenvectors(numw=...)`, the ARPACK LDOS
  and the ARPACK occupied states return orthonormal eigenvectors in
  ascending order of energy; sums over a degenerate level changed wherever
  the matrix was complex.
- `get_qpi(mode="response")` raises when given `operator` or `nunfold`;
  `get_qpi(mode="pm",nunfold=...)` needs `store_primal=True` and a
  `nunfold` whose square is the number of primitive cells.
- `get_bands(num_bands=N-1)` and `get_fermi_surface(mode="lowest",
  num_waves=N-1)` fall back to a full diagonalization instead of raising.
- On a non-Hermitian Hamiltonian, `get_kdos_bands(mode="green")` needs
  `biorthogonal=True` and `mode="KPM"` raises; operator weights of the
  default right-eigenvector kdos and bands changed at exactly degenerate
  levels, where they depended on the basis `eig` happened to return.
- `get_dos(mode="KPM")` and `use_kpm=True` no longer write `DOS.OUT` when
  given `write=False`, and `mode="adaptive"` accepts `write=`.
- `get_supercell(store_primal=True)` no longer changes the geometry it is
  called on.

## The two spectral functions of a non-Hermitian Hamiltonian

The `ED` kdos weighed each right eigenvector by $\langle R|O|R\rangle$ with
a Lorentzian of width $\delta$ at $\mathrm{Re}\,E$; the `green` kdos took
$-\mathrm{Im}\,\mathrm{Tr}[O\,G]/\pi$, which is
$\sum_n\langle L_n|O|R_n\rangle/\langle L_n|R_n\rangle$ over poles at the
complex $E_n$. They agreed only for a real spectrum, and disagreed with no
operator at all once $\mathrm{Im}\,E\neq0$. Both are in use. The Green's
function one is the spectral function of an effective non-Hermitian
Hamiltonian of finite-lifetime quasiparticles, $A=-\mathrm{Im}\,\mathrm{Tr}
(G^R-G^A)$ with $G^R=(\omega-H)^{-1}$, Lorentzians at $\mathrm{Re}\,E$ of width
$|\mathrm{Im}\,E|$ (Kozii and Fu, arXiv:1708.05841, Eq. 24). The right-right
and the biorthogonal left-right expectation values are the two conventions
of non-Hermitian quantum mechanics, and which one is physical is argued in
both directions (arXiv:2303.05956 reviews it). The maintainer chose to keep
both, with the right-eigenvector one as the default so that no existing
output moved.

`get_kdos_bands(biorthogonal=True)` is the Green's function one: `mode="ED"`
computes it pole by pole from the eigenstates, the left eigenvectors taken
as the rows of $R^{-1}$ so that they stay biorthonormal to the right ones
inside a degenerate level, and `mode="green"` from the Green's function;
the two agree to 1e-10. `mode="green"` on a non-Hermitian Hamiltonian
raises without the keyword, so that a change of mode never changes the
definition, and `mode="KPM"` raises for any non-Hermitian Hamiltonian.
`get_bands(biorthogonal=True)` returns the complex weights
$(R^{-1}OR)_{nn}$, which add up to $\mathrm{Tr}\,O$ at every kpoint, and
refuses `num_bands` (ARPACK does not return the left vectors);
`get_dos(biorthogonal=True)` sums it over the Brillouin zone. Near an exceptional point $R$ is ill conditioned and the
biorthogonal weights of the coalescing states grow large and cancel.

Writing the Hermitian-limit test turned up a bug in the default: scipy's
`eig` returns some basis of a degenerate level, not an orthonormal one, so
the right-eigenvector weights of a level of weight 4 summed to 4.17 where
the folded bands of a clean supercell meet. `orthonormal_levels` replaces
the vectors of a degenerate level by an orthonormal basis of their span,
only where that basis still consists of eigenvectors, so that an
exceptional point, whose coalescing vectors are nearly parallel, is left
alone. Pinned in `tests/nonhermitian/test_biorthogonal_spectral_function.py`:
ED against green, the uniform-loss chain against the analytic Lorentzians
of width $\delta+\gamma$ (biorthogonal) and $\delta$ (right), the weights
against the trace and against the right ones without loss, and the
refusals.

## Found in passing, and fixed

- `get_dos(write=...)` meant something different in every mode: `"ED"`
  honoured it, `"Green"` popped it, `"KPM"` dropped it and wrote `DOS.OUT`
  anyway, and `"adaptive"` raised `TypeError`, since it forwarded `write=`
  to `get_bands` a second time. `get_dos_general` now takes it as its own
  argument and hands it to each mode; `tests/dos/test_dos_write_every_mode.py`.
- `get_supercell(store_primal=True)` set the primal copy on the geometry
  the supercell was built from, so every later supercell of that geometry
  inherited a primal geometry whether it asked or not. It now builds from a
  copy that carries it, which keeps the rotation of a float-size cell (the
  builders rotate the primal geometry with the cell) and leaves the
  caller's geometry alone; `tests/geometry/test_supercell_bookkeeping.py`.
- The non-Hermitian `get_dos(biorthogonal=True)` refused the keyword at
  first; it now sums the Green's-function spectral function over the same
  k-mesh, with the same default broadening and normalization as the
  right-eigenvector DOS (`nonhermitiantk.dos.dos_biorthogonal`), checked
  against the analytic lifetime-broadened DOS of a lossy chain and against
  the k-average of the biorthogonal kdos.
