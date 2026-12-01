# Magnons beyond the site-basis RPA -- what landed, and what did not

The spin response of an interacting mean field has three implementations
in this repo, and they cover different interactions. This file records
why, what was measured, how the transverse rung of an exchange interaction
was carried into the two pair-basis kernels (the item that was left open
here), and what is still open after it.

## The three routes

`chitk/spinchi.py` -- **site-basis RPA**. Dresses the N x N site-resolved
spin response with a site-separable vertex, `chi@(1-V@chi)^-1`. Works for
metals and insulators alike, needs only a frequency grid, and is exact for
an onsite Hubbard U, where the transverse ladder rung lives on a single
site. The public entry points use it only for an interaction that
couples each site to itself, and hand anything that couples different
sites to the pair basis below (`_use_pair_basis`).

`chitk/pairchi.py` -- **the same ladder in the interaction's pair basis**.
Keeps the frequency scan and the metal support of the site basis and gains
the interaction coverage of the one below, with no collinearity
requirement. See "The pair-basis ladder" below.

`bsetk/spinflip.py` -- **time-dependent Hartree-Fock** in the spin-flip
electron-hole pair basis, i.e. the BSE of `bsetk/` restricted to pairs
whose electron and hole have opposite spin (arXiv:2502.06598 does the same
thing ab initio for the chromium trihalides). Handles any density-density
interaction, onsite or not, and an exchange interaction whose spin
channels the SCF recorded, collinear or not, metallic (metal=True) or
gapped. Needs the same k-mesh the mean field was converged on.

## What the site-basis RPA does and does not miss

`V2K_matrix` extracts the coefficient of `Sz_i Sz_j` from the interaction
matrix, and for a spin-independent `V_ij` that coefficient is **exactly
zero** (`W_uu - W_ud - W_du + W_dd = 0` when all four are equal). So
whatever an extended density-density interaction contributed to the
magnetic order through its Fock term is simply absent from the vertex.

When that contribution is real, the consequence is total. Measured on the
`V1`-only ferromagnetic chain of `tests/scf/test_rpa_nononsite_ferro_chain.py`
(filling 0.1, V1=1.1, no U, converged to a genuine moment mz=-0.133): the
vertex comes out identically zero, the RPA kernel is the identity, and its
smallest eigenvalue at q=0, w=0 is **1.0** where the Goldstone theorem
requires 0. No magnon of any kind.

**But it is not automatic, and the cases where it does not happen are the
common ones.** Measured smallest eigenvalue of `1 - V chi0(q=0,w=0)`, on a
honeycomb Neel mean field with the SCF and the response on the same nk=6
mesh, delta=1e-4:

| interaction | min eigenvalue | verdict |
|---|---|---|
| U=3 | 2.2e-9 | Goldstone intact |
| U=3, V1=0.5 | 3.0e-9 | Goldstone intact |
| J1=3, isotropic | 4.3e-10 | Goldstone intact |
| U=2, J1=1 | 1.1e-9 | Goldstone intact |
| V1=1.1 alone, FM chain | 1.0 | **broken** |

The eigenvalue scales as delta^2 and the null vector is the staggered
transverse pattern `[+1,-1]` in Sx or Sy, i.e. the rotation of the Neel
vector -- it is the Goldstone mode, not an accident. The controls behave:
the same state with the response on a mismatched mesh gives 5.6e-3, at
finite q=0.1 gives 0.10, and a non-magnetic reference with the same vertex
gives 0.50.

Two reasons the vertex can be incomplete and the Ward identity survive
anyway:

- **V1 on a Neel state.** Its Fock term renormalizes the hopping
  spin-INdependently: the two sublattices swap under a spin flip, so both
  spins carry the same bond charge. It never enters the exchange
  splitting, so a vertex without it is still the consistent one. (On a
  ferromagnet the bond charges do differ by spin -- hence the failure
  above. A *saturated* ferromagnet is the exception again: a filled
  majority band has no bond charge at all, so V1 does nothing there, and
  U=10 vs U=10,V1=1 give bit-identical moment and gap.)
- **isotropic exchange J.** `VJinteraction` builds all three channel
  matrices -- `vz = _build_v(J1+J1z,...)`, `vx = _build_v(J1+J1x,...)`,
  `vy = _build_v(J1+J1y,...)` at `scftk/spinspin.py:580` -- and
  `_run_anisotropic_scf` decouples the x and y ones by rotating the
  density matrix into the frame where that axis is the computational z.
  The mean field is therefore the genuine SU(2)-symmetric Hartree-Fock
  state, transverse Fock terms included. And `_full_spin_U` replicates
  the z vertex across all three channels, which is exactly right when the
  three couplings are equal. Vertex and mean field match; Goldstone holds.
  (At finite q the site vertex still misses the Fock rung of the exchange
  bonds, and its magnons differ from the pair-basis ones by a few percent;
  see "At finite q the site-basis RPA is a different number for exchange".)

So the gate in `chitk.spinchi._require_onsite_only_V` is more conservative
than the physics requires -- see the next section.

## What the Goldstone theorem measures

A magnetic mean field without spin-orbit coupling breaks SU(2), so the
exact response has a zero mode at Q=0. TDHF inherits it exactly, provided
the same interaction generates the mean field and the kernel. Measured as
`||M v||` with `v` the spin generator in the pair basis (not as "the
eigenvalue nearest zero" -- that eigenvalue is defective, so it only
converges as the square root of the same error):

| state | interaction | residual |
|---|---|---|
| honeycomb Neel | U=3 | 1.8e-10 |
| honeycomb Neel | U=3, V1=0.5 (5 keys in `h.V`) | 2.0e-10 |
| honeycomb Neel, tilted off the z axis | U=3 | 1.8e-10 |
| fully polarized Hubbard chain | U=10 | 1.7e-16 |
| triangular 120-degree spiral (3x3 cell) | U=8 | 2.9e-9 (at maxerror 1e-9) |

all at SCF `maxerror=1e-10` except where noted. The residual tracks the SCF tolerance
linearly (1.8e-6 / 1.8e-8 / 1.8e-10 at 1e-6 / 1e-8 / 1e-10), i.e. nothing
but the convergence of the mean field contributes to it. The corresponding
eigenvalue sits at 4e-5, the square root, which is why the assertion is on
the generator and not on the spectrum.

Independently of the symmetry argument, the routes agree numerically
where both are valid. On the honeycomb Neel Hubbard state at nk=6 the
acoustic magnon comes out at 0.4917 (q=0.1) and 0.9037 (q=0.2) from both
the site-basis RPA frequency scan and the pair-basis TDHF eigenproblem,
which share no code below the Hamiltonian
(`tests/magnon/test_rpa_crosscheck.py`).

Two things break the Goldstone mode, both documented rather than worked
around:

- **a mismatched k-mesh.** A mean field converged at nk=20 and a magnon
  solved at nk=4 gives a Goldstone gap of 0.38 instead of 1e-5. The Ward
  identity is between a mean field and a kernel on the same mesh.
- **a screened kernel.** See `magnons_screening.md`; that is also why the
  ab initio BSE magnons of arXiv:2502.06598 miss the Goldstone mode by
  1.25 eV and are shifted by hand, while this construction does not need
  to be.

## The gate on non-onsite h.V -- relaxed for exchange (done)

`chitk.spinchi._require_onsite_only_V` used to reject every non-onsite
`h.V`. The measurements above showed that was too broad, and the reason it
could not simply be lifted was that **`h.V` cannot distinguish the cases
that work from the ones that do not**: an isotropic `J1` and an
anisotropic `J1z` leave the *same* z-channel Ising matrix in it
(`vz = _build_v(h1, J1+J1z, ...)`), so replicating that across the three
spin channels is exactly right for the first and wrong for the second,
with nothing on the Hamiltonian to say which one ran.

That is now fixed by recording the information instead of guessing it.
`_run_anisotropic_scf` stores the three exchange channels it already
builds, plus the density-density part, on the converged Hamiltonian as
`h.Vchannels = {"x": vx, "y": vy, "z": vz, "d": vd}` (`h.V` keeps its old
meaning -- other consumers read it -- so this is a second attribute, not a
change to that one). `chitk.spinchi._channel_spin_U` builds the vertex per
channel from it, `_full_spin_U` prefers that route when it is available,
and `_require_onsite_only_V` lets a Hamiltonian through when it is. For an
isotropic interaction the per-channel vertex reproduces the old replicated
one exactly, so nothing that worked before changed.

The per-channel vertex is not only bookkeeping: it is what lets an
easy-axis anisotropy do the physical thing. With `J1=3` fixed and `J1z`
turned up, the q=0 kernel eigenvalue goes 4.3e-10, 3.2e-2, 9.1e-2, 2.5e-1
at `J1z` = 0, 0.1, 0.3, 1.0 -- the continuous symmetry is broken
explicitly, so the Goldstone mode gaps out, by more and more. A replicated
vertex reports the isotropic answer for all four, since `h.V` is identical
in every one of them.

`chitk.spinchi._transverse_spin_K` does the same for the S+/S- ladder,
which lives in the transverse channel and therefore wants the x (=y)
coupling rather than the z one. Those coincide for everything that worked
before; `Kx != Ky` is refused rather than averaged, since S+/S- is then
not an eigen-channel of the interaction at all. The two paths are
cross-checked against each other rather than trusted separately: at q=0.1
on the honeycomb Neel state the ladder's chi_+- peaks at 0.4900 against
the full kernel's acoustic pole at 0.4917 (U=3), and at 1.3300 against
1.3296 (J1=3) -- the 0.005 spacing of the energy grid both are read off.

Both engines record the channels: `scftk/spinspin.py`'s numpy
`_run_anisotropic_scf` and `scftk/vjinteraction_jax.py`'s
`generic_vjinteraction_jax`. They have to, or the same physics would be
accepted through one and refused through the other.

Still refused, deliberately:

- a **non-onsite density-density** interaction, even in the same
  Hamiltonian as an exchange one. Its rung is a Fock term on the
  electron-hole pair index, which no site-separable vertex can carry, and
  whether dropping it matters is a property of the converged state rather
  than of the interaction (it cancels on a Neel state, it is fatal on a
  V1-ordered ferromagnet). `_channel_spin_U` returns None in that case and
  the old gate fires. `chitk/pairchi.py` (below) and the TDHF route are
  the answers there.
- a **hand-built `h.V`** with no `h.Vchannels` alongside it, for the
  original reason: nothing says which interaction it came from.

## The pair-basis ladder (done)

`chitk/pairchi.py` is the third route, and the one that removes the
density-density limitation from the frequency-resolved response rather
than routing around it. The rung
`K_{(ij),(kl)} = -W_{(i up),(j dn)} delta_ik delta_jl` is diagonal in the
PAIR index, so the ladder is summed in the basis of pair operators
`A_P = sum_r c^dag_{i up,r} c_{j dn,r+R}`, one per non-zero entry of the
real-space interaction, and the physical response read off the diagonal
pairs. The cost is set by the interaction's support, not by N^2: only
pairs in it enter the inversion, giving N(z+1) -- linear in N, eight pairs
for a honeycomb cell with a nearest-neighbour V.

One formula covers the two cases that look different in this basis: the
coupling is always the up-down element `W[2i,2j+1]`, which is `V_ij` for
an extended spin-independent interaction and `U` for an onsite Hubbard
one (whose same-spin entries are zero, since n^2 = n for one orbital).
That is what makes the ladder reduce to the familiar chi0/(1-U chi0).

Measured:

| state | interaction | min eigenvalue of 1 + V chi0 at q=0 |
|---|---|---|
| honeycomb Neel | U=3 | 2.2e-9 (both spin channels) |
| honeycomb Neel | U=3, V1=0.5 (8 pairs) | 3.2e-9 |
| metallic V1-ordered chain | V1=1.1, no U | proportional to delta exactly (4.614e-3, -4, -5, -6 at delta 1e-3 ... 1e-6) |

and it agrees with the independent TDHF pair basis to five decimals
(0.49165 at U=3, 0.59492 with V1=0.5, both at q=0.1), and with the
closed-form saturated-ferromagnet dispersion in a METAL to five decimals
(0.00173, 0.01291, 0.07756 at q = 0.02, 0.05, 0.1). No gap is required
anywhere in this route.

No collinearity assumption, and getting there is the instructive part.
The first version restricted the basis to one spin-flip sector, which lets
the Hartree rung be dropped (every pair has a != b there) and works
perfectly for a state with a global spin quantization axis. It leaves a
non-collinear state's Goldstone mode gapped by 0.41, independent of the
broadening -- the two sectors mix, and summing them separately breaks the
SU(2) Ward identity. That is not a contradiction of the Goldstone theorem,
which constrains the EXACT response: an approximation inherits it only if
it is conserving, and that truncation is not.

Two fixes were tried. Rotating the state into a global axis works for
collinear states along any axis and cannot work for a spiral; it is also
where the angle convention of global_spin_rotation bit (a partially
rotated state is neither along z nor detectably wrong, and gapped the mode
by 0.145 for a 54-degree tilt -- rotating the eigenvector SPINOR
COMPONENTS with a matrix written down from the axis avoids the convention
entirely). The real fix is the one in place: keep every spin-orbital pair
and both rungs. The 120-degree triangular spiral then gives 9.4e-8,
9.4e-10, 9.4e-12 at delta 1e-3, 1e-4, 1e-5 -- proportional to delta^2 and
limited by nothing else.

Exchange was the one interaction it did not carry, and it did not say so:
it read the Ising part from h.V and returned a kernel with no Goldstone
mode (smallest eigenvalue 0.288 on the J1=3 Neel honeycomb). The next
section is how that was closed.

## The transverse rung of an exchange interaction (done)

`Jinteraction`/`VJinteraction`'s `J1/J2/J3/Jr` used to be refused by
`bsetk/spinflip.py`'s `check_su2_interaction`, and handled wrongly without
a word by `chitk/pairchi.py`. The reason was entirely on the kernel side.
What `scftk/spinspin.py:_build_v` writes is the `+-1/4` sign pattern of
`Sz_i Sz_j`, a density-density matrix in the spin-orbital basis, so it can
live in `h.V`; the rest of the isotropic interaction,
`J_ij/2 (S+_i S-_j + S-_i S+_j)`, is a spin-flip two-body term with no
density-density form. Solving the Ising part alone put the Q=0 magnon at
1.8895 for J1=3 on the honeycomb Neel state at nk=6 and maxerror 1e-10
(1.81 was the number recorded here before), and at 1.46 on the U=4, J1=1
Neel chain, where zero is required.

### How the rung enters the kernel

The mean field was never the problem. `_run_anisotropic_scf` decouples
`J Sx_i Sx_j` and `J Sy_i Sy_j` by rotating the density matrix into the
frame where that axis is the computational z, applying the density-density
decoupling of the same Ising matrix there and rotating the mean field
back, and it records the three matrices as `h.Vchannels`. So the mean
field is the Hartree-Fock one of

    H_int = sum_c  H_dd[ W_c ; states rotated by R_c ]

with `c` running over the laboratory frame (`h.V`, which holds the z
exchange channel plus the density-density part), the x frame and the y
frame. The TDHF kernel is the derivative of that mean field with respect
to the density matrix, which is linear in the interaction, so it is the
sum of the density-density kernels of the three channels, each built from
the state coefficients rotated into its own frame (`psi -> R_c psi`, with
`R_c` the SCF's own `_AXIS_ROTATION` matrices). Nothing new had to be
derived or jitted: `bsetk/interaction.py:interaction_channels` returns the
list of `(W_c, R_c)`, and `spinflip.masked_blocks` calls
`kernel.exchange_block` and `kernel.direct_block` once per channel with
rotated `el/ho/elA/hoA` arrays. Which rotation takes z into x, and with
which sign, does not matter, since an Ising matrix is quadratic in the spin
operator.

Written in the laboratory frame the rung has two pieces, and it is worth
knowing which one does what, because the plan sketched here before
(a `direct_block`-shaped contraction with the spin flipped) would have
built only the one that does not restore the collinear Goldstone mode. By
the Fierz identity
`J S_i.S_j = (J/2) sum_st c+_is c_it c+_jt c_js - (J/4) n_i n_j`, and the
`s != t` part is the transverse term. Its Hartree piece couples the onsite
spin-flip pair `(i, s->t)` to `(j, t->s)` with `J_ij(Q)/2`: this is the
`J(Q) S+ S-` bubble, it acts inside the collinear spin-flip block, and it
is what puts the Goldstone mode back. Its Fock piece couples
spin-conserving bond pairs and so only matters once the pair basis is not
restricted, for a tilted or non-collinear state. Checked on the U=4, J1=1
chain at Q=1/6: summed over the x and y frames, the `direct_block`
contribution to the spin-flip block has norm 2e-18 and the
`exchange_block` one 0.15.

`chitk/pairchi.py` gets the same construction in its own basis. The pair
operator `A_(a,b) = c+_a c_b` of a rotated frame is `T A` with
`T[(is,jt),(is',jt')] = conj(R[s,s']) R[t,t']` (`pair_rotation`), so a
kernel `K'` built by `ladder_kernel` in that frame is `T^dag K' T` in the
laboratory pair basis, and the channels are summed. The pair basis has to
be closed under the rotation: every site pair a channel touches gets all
four spin combinations, and every onsite block gets all four, since that
is where the Hartree rung of a rotated frame lands
(`_complete_spin_blocks`). For a Hamiltonian with no rotated channel (U, V,
or a VJinteraction with J=0) the basis and the numbers are what they were.

No arXiv reference was used: this is the functional derivative of the
existing mean field rather than a new formalism, and the brute-force
reference below checks it more directly than a paper would.

### Measured

The reference, which shares nothing with the kernel: the Casida matrix of
a Gamma-only ring of N=6 cells of the two-site chain, with
`A_ia,jb = (e_a-e_i) delta + <aj|ib> - <aj|bi>` and
`B_ia,jb = <ab|ij> - <ab|ji>`, the interaction a four-index tensor written
from the Pauli matrices (`U n_up n_dn` on every site and
`sum_a J_a S^a_i S^a_j` on every bond), and the orbitals those of the
converged pyqula mean field on the same ring. Its excitation energies are
the union over the mesh of the TDHF energies at every Q, so what is
compared is the whole spectrum, 144 energies with the charge excitations
included (`channel="all"`). Largest deviation:

| interaction | state | deviation |
|---|---|---|
| U=4, before the change (control) | Neel along z | 5e-11 |
| U=4, V1=0.5, before the change (control) | Neel along z | 9e-11 |
| U=4 | Neel along z / tilted | 2e-10 / 4e-11 |
| U=4, J1=1 | along z / tilted | 4e-10 / 4e-10 |
| J1=3 | along z / tilted | 1e-10 / 4e-11 |
| U=2, J1=1.5, V1=0.3 | along z / tilted | 4e-10 / 9e-10 |
| U=4, J1=1, J1z=0.5 (XXZ), `check_su2=False` | along z | 9e-14 |
| U=4, J1=1, J1x=0.4 (x != y), `check_su2=False` | along z | 2e-11 |
| SzSz J1=3, `check_su2=False` | along z | 6e-14 |
| U=4, J1=1, before the change (Ising kernel only) | along z | 1.46 |

The two controls validate the reference itself against the kernel as it
was. The tilted states are the converged state rotated by
`global_spin_rotation` about a generic axis, which exercises the Fock piece.

Goldstone residual `||M v||/||v||` (TDHF) and smallest eigenvalue of
`1 + K chi0` at q=0 (pair basis), SCF and magnon on the same mesh:

| state | interaction | TDHF | pair basis, delta 1e-3 / 1e-4 |
|---|---|---|---|
| honeycomb Neel, along z and tilted, nk=6, maxerror 1e-10 | J1=3 | 9.7e-11 | 6.3e-8 / 4.1e-10 |
| honeycomb Neel, along z and tilted, nk=6, maxerror 1e-10 | U=3, J1=1 | 6.6e-11 | 7.0e-8 / 5.8e-10 |
| saturated FM chain along z (n2=0), nk=6 | U=10, J1=-1 | 1.8e-17 | 9.1e-5 / 9.1e-6 |
| the same, converged from a guess along (0.3,-0.5,0.8) | U=10, J1=-1 | 6.3e-16 | 9.1e-6 at 1e-4 |
| metallic FM chain along (0.3,0.4,0.5), nk=200, `metal=True` | U=3, J1=-1 | 2.0e-16 | 1.1e-3 / 1.1e-4 |
| triangular 120-degree spiral, 3x3 cell, nk=3 | U=6, J1=1 | 2.0e-10 (2.3e-3 with the rung off) | 2.8e-8 / 2.8e-10 |

The pair-basis column goes as delta^2 on the gapped antiferromagnets and
the spiral, and as delta on the metal and on the saturated ferromagnet,
which is how U and V1 behaved too. The delta^2 law stops at a floor set by
the SCF tolerance: on the J1=3 honeycomb at maxerror 1e-10 the values are
6.35e-6, 6.33e-8, 4.1e-10, 2.2e-10 at delta 1e-2 to 1e-5, and at maxerror
1e-12 the ratio stays at 100 down to delta 1e-4 (6.33e-10); the U=3 state
without exchange does the same (2.2e-9 against 2.6e-9 at delta 1e-4 for
the two tolerances).

Between the two pair-basis routes, the acoustic magnon on the honeycomb
Neel state is 1.3686781 (TDHF) against 1.3686780 (pair) at q=0.1 and
2.5074012 against 2.5074008 at q=0.2 for J1=3, and 0.7551428 against
0.7551427, 1.4317632 against 1.4317631 for U=3, J1=1. The site- and
spin-resolved `get_transverse_spinchi` of the U=2, J1=1.5 chain peaks at
1.3904 at q=1/6 on a 0.005 grid, against 1.39027 from TDHF, for the state
along z and tilted alike.

### At finite q the site-basis RPA is a different number for exchange

The site-basis RPA's per-channel vertex keeps its Goldstone mode for an
isotropic J (the table further up), but at finite q it does not agree with
the two pair-basis routes: 1.3296 against 1.3687 at q=0.1 and 2.4488
against 2.5074 at q=0.2 for J1=3, and 0.7408 against 0.7551, 1.4047
against 1.4318 for U=3, J1=1. The TDHF number is the one the brute-force
reference confirms on the chain. The difference is the Fock rung of the
exchange bonds, which the site vertex has no place for, the same limitation
that makes it drop V1: rebuilding the TDHF kernel with the direct
(`direct_block`) term restricted to onsite blocks in every frame, Hartree
terms untouched, gives 1.329616 and 2.448808 for J1=3 and 0.740740 and
1.404663 for U=3, J1=1, the site-basis RPA numbers to within 3e-5 (its pole
search runs at delta 5e-3). On a Neel state that rung cancels at q=0 and not at
finite q.

The resolution (17 September 2026) was to stop computing that number:
`spinchi_full`, `spinchi_ladder` and `magnon_bands`, and through them
`get_iets_ldos` and `get_qdos_iets`, now sum the ladder in the pair basis
whenever any interaction the Hamiltonian carries (h.V or a recorded
channel) couples two different sites, and keep the site vertex only for a
same-site one, where it is exact for the transverse response. The test is on the matrix elements, not
the lattice-vector keys: an SCF stores every neighbor-shell key even at
zero coupling, and a 0D island keeps all of its bonds under (0,0,0), which
is how a V1=1.5 ferromagnetic six-site island used to pass the old gate
with a vertex that was identically zero. The site-basis keyword arguments
and defaults carry over (energies from -3 to 3, delta=0.1, nk=60, T equal
to delta, which is why `pair_chi0` gained a temperature), `chi_cpugpu="GPU"`
and a Nambu Hamiltonian are refused on that route, and `q=None` averages
the dressed response over the mesh rather than dressing the averaged bare
one. Checked against the site vertex on Hubbard chains: the bare response
agrees to 6e-17 and the dressed transverse blocks to 5e-14 (T=1e-3). The
dressed zz block agrees only when the bare charge-Sz response vanishes:
to 1e-15 on a nonmagnetic doped state, where that response is 4e-9, and
to 2e-5 on the half-filled Neel state, where it is 1e-3, since the pair
kernel couples Sz to the charge fluctuations and a spin-only vertex has no
channel for them. At the default T=delta the site kernel also drops
occupation differences below delta/100, which on a weakly magnetized
doped state moved the zz block by 0.1; that cutoff is not in the pair
basis.

### What is refused, and why

- An Ising bond coupling in `h.V` with no `h.Vchannels`. That is what a
  hand-built exchange matrix or a Hamiltonian that lost its channels looks
  like (`SzSz`, `SxSx` and `SySy` record theirs, see "Still open" below),
  and nothing tells a genuine Ising interaction, whose Ising kernel
  is exactly right and whose gap is real, from the Ising half of an
  isotropic exchange. `check_su2_interaction` refuses it with a message
  naming the cases, and `pairchi` refuses it unless the interaction is
  passed explicitly as `W=`. With `check_su2=False` the TDHF route solves
  the Ising kernel of `h.V`, which the reference confirms is the TDHF of a
  laboratory-frame SzSz (6e-14 above) and which is wrong for SxSx/SySy.
- An anisotropic exchange with recorded channels (`J1x`, `J1y`, `J1z`
  unequal, or `J1z` alone) is refused by `check_su2_interaction` with a
  different message: the kernel carries every channel and its spectrum is
  right (the XXZ and x != y rows), but the symmetry is broken explicitly,
  the gap is real, and there is no Goldstone mode to measure.
  `check_su2=False` computes it. When the x and y channels differ, Sz is
  not conserved and the spin-flip block is not a block of the kernel, so
  `channel="acoustic"` (the `"auto"` of before 1 December 2026) keeps the
  whole pair basis, and `"exchange"` and `"both"` raise.
- `transverse=False` on `magnon_matrix` drops the rotated channels. It is
  only there so the 1.89 gap stays pinned in
  `tests/magnon/test_interaction_guard.py`.

Tests: `tests/magnon/test_exchange_rung.py` (the reference for isotropic,
XXZ, x != y and SzSz; Goldstone on the seeded ferromagnet, the honeycomb
Neel states, the metal and the spiral), `tests/magnon/test_interaction_guard.py`
(rewritten for the narrower refusal), and three new tests in
`tests/chi/test_pair_basis_rpa.py` (Goldstone with delta^2 scaling,
agreement with TDHF, the SzSz refusal).

### Closed on 17 September 2026

- `SzSz`, `SxSx` and `SySy` record their coupling in `h.Vchannels`, as the
  channel of their axis with the other two at zero, which is the layout
  `VJinteraction(J1z=...)` writes. For `SxSx`/`SySy` the Ising matrix is
  the x (or y) channel, read in the frame of `_AXIS_ROTATION` that the SCF
  itself ran in, and `h.V` is set to the laboratory z channel, which is
  zero, since `interaction_channels` reads `h.V` as that channel. They now
  land in the recorded-anisotropy refusal, and with `check_su2=False` the
  whole TDHF spectrum of the three agrees with `VJinteraction(J1z=3)` on
  the two-site chain to 3e-13, and the pair-basis poles agree with it.
- The site-basis RPA's finite-q disagreement for exchange: the site vertex
  is no longer used for it, see "At finite q" above.
- `global_spin_rotation` on a Hamiltonian with recorded channels checks
  whether the rotation leaves the exchange tensor diag(Jx,Jy,Jz) of every
  bond unchanged. It does for an isotropic exchange and for a rotation
  about the axis of a uniaxial one, and the channels are then exact as
  they stand; otherwise it raises, since the rotated tensor has
  Sx_i Sy_j-like cross terms that no x/y/z channel form holds.
  `_rotated_axis_exchange` clears the channels before rotating its result
  back and writes the laboratory-frame ones after.

### Still open

- The two spin-flip channels: built on 1 December 2026 for the TDHF
  magnons and, the same day, for the pair basis of `chitk/pairchi.py`, see
  "The acoustic and the exchange channel" and "The channel of the pair
  basis" below. One thing is left for the maintainer to confirm: the pair
  basis reads the names at positive frequency, and on a grid that goes
  below zero, as its default one, each channel also shows the modes of the
  other one with a minus sign. We left the default grids as they are.
- BdG (Nambu) Hamiltonians are refused by `PairBasis` as before, and now
  also by the spin response when the interaction couples different sites,
  where the site vertex used to give an approximate number. On 1 December
  2026 the maintainer kept this: a routine refuses a case it cannot do
  right, so the TDHF magnons keep refusing a Nambu Hamiltonian.
- The local rotations `align_magnetism` and `generate_spin_spiral` did not
  check the recorded channels. Unlike a global rotation they are not a
  symmetry of even an isotropic exchange between different sites. Settled
  on 1 December 2026: both refuse a Hamiltonian whose x, y or z channel
  couples different sites, or whose onsite channels differ, with the same
  shape of message and the same remedy as the global rotation
  (`rotate_spin.require_no_local_rotation_channels`), and the Hamiltonian
  is left untouched. An onsite isotropic interaction is rotated by the same
  matrix on both of its spins, so it is kept. A Hubbard U is recorded only
  in the density channel "d" (its x, y and z channels are zero matrices),
  so `align_magnetism` and `generate_spin_spiral` on a Hubbard mean field
  still run, and a V1 interaction too. `tests/chi/test_local_rotation_channels.py`.

### The acoustic and the exchange channel (1 December 2026)

The maintainer decided that the TDHF magnons take `channel=`, with
`"acoustic"` by default, `"exchange"` for the gapped mode of a ferrimagnet
and `"both"`. Before, one spin-flip channel came back, the one picked by
the sign of the total Sz, and the other one could not be asked for.

The keyword. `channel=` already existed on `magnon_matrix`, with `"auto"`,
`"spinflip"` and `"all"`, and it said which block of the pair basis is kept.
The new values say the same thing, which spin-flip block is kept, so we
kept one keyword with one registry, `("acoustic", "exchange", "both",
"all")`, and renamed nothing. Three facts decided it against a second
keyword such as `block=`. The two sets of values do not overlap, so no call
is ambiguous. `"all"` is the same in the pair basis of `chitk/pairchi.py`
(`tests/chi/test_pair_magnon_sectors.py` sends it to both routes, and
through `method="rpa"`), so a rename would have spelled "every pair" in two
ways inside `get_magnon_bands`. And `keywords.renamed_keywords` refuses a
keyword by its name, which cannot work while `channel=` stays in use. The
old values are refused: `"auto"` says that it is now `"acoustic"`, the
default, and `"spinflip"` that it was the acoustic channel alone, both with
the list of accepted values. The old `"spinflip"` was the acoustic block
that raised for a non-collinear state; that strict form is gone, and
`"exchange"` and `"both"` are the values that raise there.

What each value does, in `spinflip.magnon_problems`:

- `"acoustic"`: the block whose generator has positive Casida norm, S^-
  for a state polarized up and S^+ for one polarized down, as since 30
  October. For a non-collinear state, or an in-plane exchange anisotropy
  that does not conserve Sz, it keeps the whole pair basis, as `"auto"` did.
  So the default output is unchanged.
- `"exchange"`: the other block. It raises for a non-collinear state and
  for an interaction that does not conserve Sz, since there is no block to
  select, and for a state with no excitation in it, a saturated
  ferromagnet, which has no exchange mode.
- `"both"`: the two blocks as two eigenproblems on the same pair basis, and
  the union of their energies, sorted, from which `n` keeps the lowest. For
  a saturated ferromagnet it is the acoustic block alone.
- `"all"`: the whole pair basis, as before.

`"both"` is two problems and not one Casida matrix on the union of the
masks. The kernel conserves Sz, so the two give the same energies in
principle, but at Q=0 the S^- and S^+ generators would be two zero modes of
opposite Casida norm in one degenerate eigenspace, where the selection of
the excitation branch by the norm is not defined (not measured, since it
was not built). Two dense solves also cost about a quarter of one solve of
twice the size, the cost going as the cube of the size. So `magnon_matrix`, which returns one problem, refuses
`"both"`, and with it `get_goldstone_residual`, `get_magnon_chern` and
`get_magnon_thermal_hall`. `magnon_energies`, `magnon_spectrum` (and so
`by="weight"`) and `magnon_bands_tdhf` take it. In `magnon_spectrum` each
mode has the weight of the generator of its own channel, and the weights
of the two channels are normalized together, so they sum to one.

The weight of the exchange channel needs care at Q=0. There its uniform
generator is the zero mode of negative Casida norm, and it is orthogonal in
the Casida metric to every excitation of nonzero energy, so the exchange
magnon carries none of it (physically, the uniform S^+ of a magnet
polarized up cannot create it). Normalized on its own, as the code did for
one channel, that roundoff became weights of order one, and `by="weight"`
picked a mode by the convergence error of the SCF. So a set of weights
whose sum is below 1e-12 of |v|^2 is returned as zero, and `by="weight"`
sorts stably, so equal weights keep the lowest modes. Normalized together,
a channel with almost no weight does not compete with the Goldstone mode.
Measured on the Lieb ferrimagnet below: the sum of the weights over |v|^2
is 0.701 in the acoustic channel at Q=0 and 3.1e-21 in the exchange one,
which normalized on its own gave 0.876 to the exchange magnon. At Q=(1/6,0)
and (0.2,0.1) the exchange channel has 0.044 and 0.064, against 0.708 and
0.705, and the exchange magnon takes 0.043 and 0.068 of the weight of
`"both"`.

Measured on the Lieb ferrimagnet, U=3 at half filling, nk=6, with a net
spin 1/2 per cell (moments 0.44 on the corner site and -0.72 on the two
edge sites, in units of sigma_z), polarized up and down:

- Q=0: acoustic 0 (the Goldstone mode) and 0.7255; exchange 0.9065, below
  the spin-flip edge of its channel at 1.3198. Q=(0.2,0.1): acoustic 0.2281
  and 0.7305, exchange 1.3741. The same numbers for the two polarizations,
  where `op` and the RPA channel swap.
- The zeros of the site-basis RPA kernel chi0^-1 - U
  (`chitk.kernelchern.spin_rpa_kernel` with `kernel_modes`), in the circular
  channel opposite to the acoustic one, are 0.90649122 and 1.37408383, and
  in the acoustic one 0.72545952, then 0.22813458 and 0.73050188. TDHF gives
  the same to the printed digits. The continuum edge of each kernel is the
  smallest transition of the masks of the matching block.
- At Q=0 the generator of each block is annihilated by its Casida matrix,
  ||Mv||/||v|| = 5.5e-11 in both, since S^+ and S^- both commute with H.
  What separates them is the Casida norm of the generator over |v|^2,
  +0.701 in the acoustic block and -0.701 in the exchange one.
- `"both"` is the sorted union of the two to 0, at every Q of the path.
- The saturated Hubbard chain (U=10) gives the same acoustic magnons
  polarized up and down, `"both"` is that set, and `"exchange"` raises.
- The default output is the one of the code before, run on both: the six
  lowest energies at Q=0 and Q=(0.2,0.1), the Goldstone residual and the
  bands with `by="weight"`, on the Lieb ferrimagnet polarized up and down,
  the Neel honeycomb (U=3) and the saturated chain, printed to eleven
  digits, are the same text.

Not tested: the sign of q. A collinear state with real hoppings has
E(q)=E(-q) in each channel, and the Lieb lattice has inversion too; the
acoustic channel at finite q is checked against the kernel with a
sublattice imbalance in `tests/chi/test_kernel_chern.py`. The Chern number
and the thermal Hall conductivity of the exchange channel run through the
same `magnon_matrix`, but no test reads them.

Tests: `tests/magnon/test_spin_flip_channels.py`, with the old names in
`tests/magnon/test_magnon_option_names.py`.

### The channel of the pair basis (1 December 2026)

The maintainer picked "Same names, acoustic default": the pair basis of
`chitk/pairchi.py`, behind `get_magnon_bands(method="pair")` and behind
`method="rpa"` for an interaction between sites, takes the four values of
the TDHF magnons with the same meaning and the same default. Before, it
took `"auto"`, `"spinflip"` and `"all"`, and its `"auto"` kept both
spin-flip sectors, so the default output changes: a collinear state now
gives the poles of one sector. On the honeycomb Neel state with U=3 and
V1=0.5 at Q=(0.05,0.05) and nk=6, `"both"` gives every sharp pole twice
(0.5284, 1.2798, 1.533 and so on), and `"acoustic"` once.

The names. `pairchi._check_channel` calls `_check_channel` of
`bsetk/spinflip.py`, so the accepted list is the one registry
`spinflip.get_channel_names()`, and `"auto"` and `"spinflip"` are refused
with the same message. `pair_rpa_poles` and `magnon_bands_pair` check it
first, before any work, and `PAIR_CHANNELS` is gone.
`spinchi.magnon_bands` passed `channel="auto"` by default to the pair
route; it now passes `channel=` only when it is given.

Which sector is which. The pair operator c^dag_a c_b changes Sz by -1
when a is down and b up, and at positive frequency the poles of chi0 in
that sector are the excitations the operator creates, so the sector -1 holds
the S^- channel and +1 the S^+ one. `pairchi.spin_flip_sectors` picks the
acoustic sector with the rule of `spinflip.spinflip_channels`: S^- when
the total Sz of the occupied states is positive or zero, S^+ when it is
negative, the same tolerance, and the same swap when the chosen channel
has no excitation. The total Sz is counted from the up and the down block
of H(k), on the k-mesh and at the temperature of the scan. A channel has an
excitation when there are occupied states of the spin it removes and empty
states of the spin it adds. This costs 0.010 s at nk=20 on the honeycomb
Neel state, against 0.121 s for one pole search. Without the block
structure (a non-collinear state, spin-orbit coupling, an interaction that
couples the sectors) `"acoustic"` keeps every pair, as `"auto"` did, and
`"exchange"` and `"both"` raise. `"exchange"` raises for a saturated
ferromagnet, and `"both"` is then the acoustic sector alone, as in TDHF.

Measured on the Lieb ferrimagnet of the TDHF section, nk=6, delta=1e-3,
polarized up and down, with the same numbers for the two polarizations:

- On a grid from 1e-3 to 2, the sharp poles of `"acoustic"` are 0.0 and
  0.7255 at Q=0 and 0.2281 and 0.7305 at Q=(0.2,0.1), those of
  `"exchange"` 0.9065 and 1.6666, and 1.3741, and `"both"` is their union.
  These are every TDHF energy of the channel below 2, the top of the grid,
  to the printed digits, and 1.6666 is a state of the continuum of the
  exchange channel on this mesh, which the scan finds too.
- On a grid from -2 to 2 each sector also has minus the energies of the
  other channel: at Q=0 `"acoustic"` gives -1.6666, -0.9065, 0.0 and
  0.7255, and `"exchange"` -0.7255, -0.0, 0.9065 and 1.6666. So the
  exchange sector has the image of the Goldstone zero at w=0 from below,
  and on a grid that starts above zero it does not show.

The names hold at positive frequency, and this is the point left for the
maintainer to confirm: the default grids of `pair_rpa_poles` (-1 to 1) and
of `method="rpa"` (-3 to 3) go below zero, so with the default
`"acoustic"` a ferrimagnet also returns its exchange magnons with a minus
sign, as the old `"auto"` returned every mode at plus and minus its
energy. We left the grids as they are and wrote it in the docstrings and
in the guide.

The saturated Hubbard chain (U=10, nk=6), polarized up and down, has its
Goldstone zero at Q=0 in both routes, and at q=1/4 a magnon at -0.3923 in
both: at half filling the saturated state is not the mean-field ground
state of the chain. Its exchange sector is empty, so on a grid from -1 to
1 the acoustic sector has this pole alone. A stable gapped ferromagnet
was not found in one try: `VJinteraction` with `mf="ferroZ"` and a
ferromagnetic J1 (J1=-1 to -3, with U=6, 10 or none) converged on the
chain at half filling to a state with no moment and no gap, which TDHF
refuses. Not checked: the stable saturated metallic chain of
`tests/chi/test_pair_basis_rpa.py` and `tests/magnon/test_metal.py` (U=3,
41 electrons on nk=200), where both routes already reproduce the exact
two-body magnon, with each channel name. That test (the pair scan above
zero with `"acoustic"` and `"both"` against TDHF with `metal=True` at
q=0.05, and `"exchange"` refused) was written but not run before the
session closed, so it is not in the suite. The pair test of that chain in
`test_pair_basis_rpa.py` passes with the new default.

Not checked either: `tests/scf/test_rpa_nononsite_ferro_chain.py`,
`tests/filewrite/test_qpath_write.py`, `tests/spinon/test_spinon_bond_rpa.py`
and `tests/documentation`, which call the pair route or hold the guide
snippets, were queued and cancelled at the end of the session. What ran
on D22: `tests/chi` (469 passed), `tests/magnon` (163 passed) and
`tests/topology` (467 passed).

Tests that changed: none relied on the old default in a way that fails.
The tests that compare `method="rpa"` with `method="pair"` (in
`tests/chi/test_exchange_channels_rpa.py` and
`tests/scf/test_rpa_nononsite_ferro_chain.py`) compare two calls with the
same default. `tests/chi/test_pair_magnon_sectors.py` and
`tests/chi/test_pair_basis_rpa.py` compare the pair poles with TDHF as
sets, on antiferromagnets, whose acoustic sector holds every magnon once.
The header of `tests/chi/test_pair_magnon_sectors.py` named the old
`channel="spinflip"` of the TDHF route and was rewritten. New:
`tests/chi/test_pair_tdhf_channels.py` (the two routes on the Lieb
ferrimagnet and on the saturated chain at half filling, the refusal of
`"exchange"` on the chain, the default) and the refusal of the old names by the pair route in
`tests/magnon/test_magnon_option_names.py`.

### Closed on 5 October 2026

- `Jr` at zero distance: kept, as a convention rather than a repair. `Jr`
  and `Vr` both enter as half the sum over ordered pairs of sites,
  `H = 1/2 sum_ij [Vr(r_ij) n_i n_j + Jr(r_ij) S_i.S_j]`, the pair of a
  site with itself included, so `Vr(0)` is an onsite Hubbard `U = Vr(0)`
  and `Jr(0)` an onsite `(Jr(0)/2) S_i.S_i`, which at the mean-field level
  is a Hubbard `U = -3 Jr(0)/4` (each of the three channels gives
  `-Jr(0)/4 n_up n_dn`, and the same-spin entries drop out of
  Hartree-Fock). Skipping r=0 in `Jr` alone would have made the two
  conventions disagree; a bond coupling returns zero at zero distance.
  Measured: `Vr(0)=3` and `Jr(0)=-4` alone each converge to the
  Hamiltonian of `U=3` to 2e-16 on the ferromagnetic chain
  (`tests/scf/test_vr_per_pair.py`); the Casida reference of the ring,
  written with the same diagonal, agrees with the TDHF spectrum of the
  U=2 Neel chain with `Jr` equal to -1 at r=0 and 1.5 at r=1 to 2.2e-9,
  and written without the diagonal differs by 1.54, so the term is in the
  kernel and not only in the mean field; the Goldstone residual of that
  state is 7e-13 (`tests/magnon/test_exchange_rung.py`).
- `q=None` on the site-basis route: `chi_AB_RPA` and `chi_ops_RPA`
  (`chitk/rpa.py`, `_local_rpa_response`) now dress every q of the mesh on
  its own and average afterwards, as the pair basis does, so the two
  local responses of a Hubbard U agree: 3e-13 on every block of the
  half-filled Neel Hubbard chain at nk=6, and 4e-12 on the transverse
  blocks of a doped one (filling 0.35), whose zz block differs by 0.6
  from the charge coupling the site vertex has no channel for. The old
  recipe, the averaged bare response dressed with V(q=0), was off by 18
  against a maximum of 19 on that chain (37 for the S+/S- ladder), since
  the averaged bare response keeps the pole structure of no single q.
  User-visible: the local response of `get_spinchi_full`,
  `get_spinchi_ladder`, `get_iets_ldos` with `nk>1` and
  `get_densitychi_RPA` called without a `q` changes (the charge channel
  by 0.7 against a maximum of 1.3 on the chain with V1=0.6, U=0.5); a 0D
  system and `nk=1` have a single q-point and are unchanged, and so is
  every call at an explicit `q`, which is what all the notebooks and
  examples do. The pole finders (`rpa_kernel_poles`, `get_rpa_kernel_poles`)
  are per-q quantities and keep the old meaning of `q=None`, the kernel
  of the averaged bare response at the Gamma point.
  Test: `tests/chi/test_local_rpa_response.py`.

## Metals (done)

`PairBasis(metal=True)` drops the global band window and decides the
occupied and empty sets per k-point; `spinflip.occupancy_masks` applies
them, separately for the two halves of the Casida matrix (a resonant pair
needs v occupied at k and c empty at k+Q, its antiresonant partner needs v
occupied at k+Q and c empty at k). Nothing downstream needed touching --
the flattened arrays already carry a `kindex` per pair and `kernel.py`
indexes the interaction through it, so a varying number of pairs per
k-point was always fine. The exciton path keeps `metal=False` and is
unaffected; for a gapped reference the filter is a no-op and the answer is
bit-identical either way.

This covers the case neither route could do: a ferromagnet ordered by a
neighbour-shell V1 alone is metallic (so the TDHF route used to refuse it)
and has no site-basis vertex at all (so the RPA gives it no magnon).
Measured Goldstone residual on the V1=1.1 chain at filling 0.1: 2.6e-16.

Validated against an exact reference rather than only a symmetry argument.
For a SATURATED ferromagnet the single-magnon sector is a two-body problem
with a separable interaction, whose dispersion solves
`1 = (U/N) sum_k 1/(dE_k - E)` over the occupied k. The TDHF magnon
reproduces that to five decimals (0.00173, 0.01291, 0.07756 at
q = 0.02, 0.05, 0.1), and with a symmetric occupied set the site-basis RPA
agrees with both to the same five decimals.

Two things are genuinely different in a metal:

- **the magnon is inside the Stoner continuum**, so it is not the lowest
  mode and cannot be read off by energy. `magnon_spectrum` returns the
  spectral weight |<generator|mode>|^2 per mode, and
  `magnon_bands_tdhf(by="weight")` selects branches with it. The weight
  also measures Landau damping directly: 1.00, 0.96, 0.78, 0.44 at
  Q = 0, 0.02, 0.05, 0.1 on the V1=1.5 chain.
- **E(q) is even in q only if the occupied set is**, which on a finite
  mesh is not automatic. With an even number of occupied points around
  k=0 the +q and -q magnons genuinely differ -- 0.02413 against 0.00559 at
  q=0.05 on one such mesh -- and the two routes then disagree because they
  weight the two differently (TDHF resolves +q; the RPA's (Sx,Sy,Sz) block
  mixes them). This looks exactly like a bug in whichever method is
  checked second, and is not one;
  `tests/magnon/test_metal.py` pins both halves of it.

One more trap, unrelated to metals but easiest to hit there: a persistent
exchange seed field on h (as opposed to on the initial mean-field guess)
breaks SU(2) explicitly, and the Goldstone residual then comes out at
exactly the Zeeman gap -- 2e-2 for a 1e-2 seed. That is the right answer,
not a failure.
