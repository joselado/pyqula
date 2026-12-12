# Anderson lattice with Hubbard bands: the slave-rotor mean field

Built on 11 December 2026 for entry 25 of `open_items.md`, requested by a user project: a band structure of the doped chain with the lower and upper
Hubbard bands next to the heavy band. The Kondo lattice mean field holds one f fermion
per moment exactly, so it has neither.

## What is built

`AndersonLatticeHamiltonian(hc)` (`src/pyqula/andersonlattice.py`), the loop in
`scftk/andersonlattice.py`, the rotor in `kondotk/rotor.py` and the spectral functions in
`kondotk/rotorspectrum.py`. It is the single-site mean field of Florens and Georges,
arXiv:cond-mat/0404334 (Phys. Rev. B 70, 035114), Sec. III.A, taken to a lattice:

- f = s e^{-i theta}; the interaction ef n_f + (U/2)(n_f - 1)^2, so ef = eps_d + U/2;
- the spinons hybridize with t conj(X), X = <e^{-i theta}>, one X per orbital, so a
  hybridization V(rc, rm) given as a function is the form factor of the orbital and every
  bond of it is renormalized by the same X;
- each rotor is (U/2) L^2 + h L + A e^{-i theta} + h.c., with A = sum_b conj(t_b)
  sum_s <c^dag_b s>, diagonalized in l = -lmax..lmax with lmax grown until the thermal
  weight on the ends is below 1e-14 (every integer l, not only -1, 0, 1: the constraint is
  on average, and three states cap <cos theta> at 0.707 so U -> 0 would fail);
- the constraint <n_s> = 1 + <L> and a held number of electrons (c and f together) are
  the maximum of a concave function of (lam, mu), solved with the Newton search of the
  Kondo loop plus d<L>/dh of the rotors on the diagonal of the Hessian;
- the grand potential is the spinon bands, the rotor free energies, -lam per orbital and
  the decoupling constant -2 Re(A X); `return_total_energy=True` gives it.

The f Green function is X_m conj(X_m') G_s(k) plus a local part from the rotor
convolution (Eq. rhod of the paper in Lehmann form), which does not depend on k. The
conduction electron couples only to the spinons, so `"cc"` is the one of the spinon
Hamiltonian and does not show the Hubbard bands. The exact relation
G_cc = g_c + g_c t G_f t g_c holds for the coherent part only: built with the full G_f it
gives negative spectral weight at the bare conduction poles, so it was not used.

## What was measured

On the chain with one orbital per site, nk=60, T=1e-2 (`tests/kondolattice/test_andersonlattice.py`
and `examples/kondolattice/anderson_hubbard_bands/main.py`):

- V=0, U=4: two f peaks at -2 and +2 with weight 1/2 each, the exact atomic spectrum.
- U=4, V=0.8: Z=0.101, A_ff integrates to one at every k (0.9996 in a window of +-30 with
  delta=0.02, the tails are 4e-4), the k-independent part holds 0.8988 against 1-Z=0.8992,
  the Hubbard bands peak at +-2.14.
- Z goes to 1 continuously as U -> 0 (0.902 at U=0.05); U=0 is exact, X=1 and no rotor.
- Large U at fixed J: t |X| against the Kondo V with J = 8 t^2/U is 0.787, 0.873, 0.929
  and 0.963 of it at U = 10, 20, 40, 80, so the error halves when U doubles, the 1/U of
  the corrections (A/U)^2 with t ~ sqrt(U). Entry 25 said J = 4 t^2/U; the factor is 8 in
  the convention of the Kondo loop, V = -(J/2) sum_s <c^dag f>, where the Coqblin-Schrieffer
  J equals the J of J S.s for N=2.
- The same with the p-wave form factor, V = t (c_{j+1} - c_{j-1})/sqrt(2), against the
  Kondo loop with that form factor at J=3, nk=100: -0.148, -0.084 and -0.045 at U = 20,
  40, 80. This is the test of the form factor.
- A first-neighbor V on the unit cell and on a supercell of 2: the same Z and the same
  grand potential per site to 1e-15; a global phase of V changes neither.
- The open chain of 10 with the p-wave form factor and `electrons=19`, U=4, t=1.2: mu =
  -0.359, n_f from 0.94 to 1, and Z = 0 on the two end orbitals, which have one neighbor
  and fall below the Kondo threshold at T=1e-2, as the end moments of the Kondo chain.
- A Zeeman field B=0.3 on the atomic orbital: poles at -(U/2+B) and U/2+B, the exact ones.
- Held number against fixed chemical potential: the same state to 5e-9 in Z, and
  dOmega/dmu = -N to 1e-4.
- U=8, V=0.8 at T=1e-2: J = 8t^2/U = 0.64 is below the finite-temperature Kondo threshold,
  X decays and the loop raises, as the Kondo loop does; `mf=(0, 0)` gives the atomic state.

## The second read

A reviewer on Fable re-derived the conventions from the TeX without running anything:
the decoupling, the constraint and h = -lam, the concavity of G and the sign of d<L>/dh
in its Hessian, the Lehmann form of G_f and its split, X = -4 conj(A)/U, J = 8 t^2/U and
the constants of the grand potential are right. What it found, and what was done:

- The rotor basis was centered at l = 0 and grew with |h|/U, so a first Newton step of
  1e8 (V=0, ef=1, where the Hessian is 1e-41) asked for a matrix of 2e16 bytes. The basis
  is now centered at round(-h/U), and the cap raises. The case gives the atomic poles at
  ef - 2 and ef + 2.
- With gamma_c or gamma_f the local part used complex residues and an occupation at the
  real part of the mode, which is not positive. It now uses the levels without width,
  with exact occupations, and gamma_f as the imaginary part of every Hubbard pole; the
  spinon takes the width Z gamma_f, Gamma_eff = Z Gamma of the paper. gamma_f=0.1 keeps the
  sum rule to the Lorentzian tails.
- A hopping of an f orbital in the Hamiltonian before the loop (a Rashba term on the
  fused geometry) was taken bare. It is refused (see "The second read of the night").
- Z of the subtraction came from h.rotor, the mixed X, not from the rotor of the
  transitions; it is |X|^2 of that rotor now.
- The Kondo docs said that the Coqblin-Schrieffer J is not the J of J S.s. For N=2 it is,
  since sum_ab S_ab c^dag_b c_a = 2 S.s; the docstrings and the guide say so now.

## The f hopping

Entry 26 of `open_items.md`, from a user project: a chain with an odd hybridization,
which vanishes at k = 0 and k = pi, has a gap there that comes from the f hopping alone. Built the same night as
the keyword `tff=`, a number for the moments at the smallest distance or a function
tff(ra, rb), Hermitian. The single-site decoupling of f^dag_i f_j =
s^dag_i s_j e^{i theta_i} e^{-i theta_j} gives the spinons tff conj(X_i) X_j and each
rotor a field from the other end. In general every hopping a^dag_i a_j that touches an f
orbital is renormalized by conj(phi_i) phi_j, with phi = X on f and 1 on c, the field of
the rotor m is A_m = sum t_ij <a^dag_i a_j> conj(phi_i) over the hoppings into m, and the
constant -2 Re(A_m X_m) per moment counts every hopping once per rotor at its ends, so the
grand potential did not change form. Measured:

- V=0 and tff=1 on the chain is the single-site rotor of the Hubbard model. At T=0 the
  field of a uniform rotor is A = e_kin conj(X), e_kin = -4/pi, so U_c = 4|e_kin| = 16/pi.
  Z at U/U_c = 0.8, 0.85, 0.9 and 0.95 (nk=400, T=1e-3) is 0.210, 0.161, 0.109 and 0.056,
  and the line through the last two crosses zero at U_c to 0.2%. This is the test of the
  field of the rotors.
- U=0: the bands with tff are the bare ones to 0. dOmega/dmu = -N to 6e-8, and
  dOmega/dtff is the expectation value of the hopping, 2 Re Z <s^dag_0 s_1>, to 3e-9,
  which tests the constant. A hopping written by hand in the Hamiltonian gave the same X
  to 0 in a first version that took it (now refused, see below), and a function that is
  not Hermitian is refused.
- At large U with tff=0.3, t|X| goes to the Kondo V with J = 8 t^2/U as before (-0.172,
  -0.097, -0.052 at U = 20, 40, 80), and the f hopping of the spinons, Z tff, falls as 1/U.
  So a Kondo lattice with a bare spinon hopping is not the large-U limit of this model: there the f hopping is suppressed, and what
  survives is the superexchange 4 tff^2/U, which the single-site rotor does not have.
- In the example, an odd hybridization 0.8 at U=4 with tff=-0.2 opens a gap of
  0.2726 = 4 Z |tff| exactly, with Z=0.341: the splitting is of order Z tff, not tff.
  The sign matters: the gap needs the f hopping opposite to the conduction hopping,
  and with tff=+0.2 the chain is a semimetal, the f level at k=0 above the Fermi
  level and at k=pi below it.

## A field that decays

A loop at half filling and low temperature was seen to stop with the error 1.0 after
20000 iterations. On a periodic chain this happens when T is above the Kondo
threshold: the field decays to X=0 and the error relative to the field goes to 1.
In a finite system the same happens when the spacing of the levels near the Fermi
energy is above the Kondo scale. The loop now names it:
when it stops with every X below DECAY=1e-2 times the largest X of the loop, the error is
held_by "decaying", with a message that says that the hybridized state does not exist at
this T or from this seed, that the loop goes to the atomic limit, which `mf=(0, 0)`
gives, and that a finite system needs its level spacing below the Kondo scale.

## The speed of the loop

Measured on a zigzag ribbon of width 6 with an orbital on every site (24 moments, 96 spin
orbitals, nk=100, U=4, V=0.8, two holes per cell), and on 10 smaller cases:

- The fields X and A were mixed linearly, and the ribbon took 212 to 316 iterations.
  They now go through Anderson acceleration (Walker and Ni), depth 5, with `mix` as its
  damping: 49 iterations, and 10 to 21 for the chains (82, 63, 53, 48, 89 and 635 before;
  635 is a chain with an odd hybridization at mix 0.2). Every case gives the same Z and grand
  potential, to 1e-14 in the energy. Two guards: a secant step can land on X=0, the
  trivial fixed point, which happened on that chain at T=1e-2, where without
  the guard the loop "converged" to X=0; and it can turn the phase of X, a gauge, which
  happened on the doped chain (X = -0.329 from the seed X=1). So for a moment whose X
  moves away from the linear step by more than half of its size, X and A of that moment
  take the linear step, and the other moments keep the accelerated one. A decaying field
  then decays as before and is reported. The guard is per moment because a first version
  that fell back to linear mixing for the whole vector took 632 iterations on an open chain of 10 cells with an odd hybridization, where six of
  ten orbitals decouple; per moment it takes 151.
- The Hessian of the multipliers was 70% of the time, in two einsum calls of
  `scftk.kondolattice.constraint_hessian`, the helper of the Kondo loop too. They are
  matrix products now, and the same to 2e-13 on random levels with a degeneracy. The
  search of the multipliers keeps the last Hessian from one iteration of the loop to the
  next and builds it again only when the error does not fall by half: 14 Hessians in
  place of 113 on the ribbon.
- The search of the multipliers holds them to 1e-2 times the error of the last iteration
  of the loop, from 1e-4 down to 1e-2 tol at the end, in place of 1e-2 tol from the
  start: 467 diagonalizations of the k-mesh on the ribbon in place of about 600, and that open chain of 10 in 11.5 s in place of 19 s, to the same states.
- The ribbon: 240 s (profiled) and 343 s before, 36 s now, in 46 iterations. What is left
  is the diagonalization of the k-mesh at every Newton point, 18 s, and 14 Hessians, 6 s.
- The open p-wave chain of 10, whose end orbitals decay, takes 3.2 s against 2.7 s with
  linear mixing, in 68 iterations against 69: the decay of the end orbitals sets the
  count, and the kept Hessian costs a few more Newton steps.

## The second read of the night

A reviewer on Fable read the commit of the f hopping, the acceleration and the Hessian
without running anything, and re-derived the decoupling: the renormalization
conj(phi_i) phi_j, the direction of the density matrix in A_m, the constant -2 Re(A X)
also with a U=0 neighbor, the kept Hessian (any negative semidefinite matrix gives an
ascent step, so the search reaches the same maximum) and the guards of the acceleration
are right. What it found, and what was done:

- The first version took a hopping of an f orbital written in the Hamiltonian through the
  rotors, in place of the refusal. Then `h.add_rashba(0.2)` on the fused geometry, where
  the f layer is a copy of the lattice at a distance 1, gave the f orbitals a Rashba
  hopping and a vertical hybridization without notice. The refusal is back, with a
  message that names `V`, `tff` and hc; the f hopping comes only through `tff`.
- The Hessian held the <a|n_f,m|b> of all the moments of a block of k-points, about 6 GB
  for 200 moments of a flake. It is now blocked over moments too, three blocks of at most
  2^22 entries, the same to 3e-13 for every size of the blocks.
- A function tff(ra, rb) of a periodic system that is not the same in every cell (it
  passes the check tff(rb, ra) = conj(tff(ra, rb))) gave hoppings of the directions d
  and -d that are not adjoint, and eigh reads one triangle. The loop now checks that the
  hopping of -d is the adjoint of the one of d, and raises otherwise.
- The first neighbors of a number tff were searched in the cells -1, 0, 1, which misses
  them in a skewed cell; the search now covers every cell within the shortest lattice
  vector.
- The message of a decaying field fired on a loop that is only slow towards a small X
  and stops at maxiter. It now also needs an error that did not fall by half in the last
  10 iterations, which holds for a decaying field, whose error relative to the field is
  constant.
- The test of the phase now has an f hopping, so it tests the conjugation of X in the
  field of the f hopping too.

## The width of the Hubbard bands from the golden rule

After the dynamical rotor, the decision went to Fable: build the width of the golden rule
for the Hubbard poles, and not the Hubbard bands in c. Built the same night in
`kondotk/rotorspectrum.py`, `hubbard_widths`. An empty or doubly occupied orbital decays
into the conduction electrons of either spin, so a pole of G_inc at the energy E gets the
half width

    Gamma_m(E) = sum_s (pi/Nk) sum_{k,n} |<n k|v_ms(k)>|^2 P(E - e_nk) ,

with e_nk the bands of the conduction electrons alone (from mu), v_ms(k) the column of
the bare hybridization of the orbital (`h.anderson_bonds`, the form factor included), and
P the delta function of the linear tetrahedron method of `dostk/simplexdos.py`, on a
uniform k-mesh doubled until Gamma, smoothed by a Gaussian of width delta, changes by
less than 1e-3 of its integral. A pole outside the band gets zero, and a finite system
gets zero unless `gamma_c` broadens its conduction electrons; then the width is the exact
resolvent -sum_s Im v^dag (E - H_c + i W_c)^-1 v at each pole. The first version sampled
the bands with a Gaussian of width delta on the mesh: a review on Opus found that
in 2D and 3D it never converges at the default delta=0.02 (the cap of 2^17 points was
hit on the square and honeycomb lattices), and the tetrahedron method converges in 0.6 s
there. The smoothing is needed because the logarithmic van Hove peak of a 2D band moves
with the mesh (0.757, 0.839, 0.757, 0.779, 0.789 at nk = 20 to 320). A second read of the
tetrahedron version found that the density at zero width was sampled at the grid points,
so an exactly flat band, or one narrower than the spacing of the grid, gave no width; it
is now the count of states in a bin around each energy, from the closed-form occupied
fraction of each simplex (`dmtk.simplexdm._step_fraction`), so a flat band is a step,
whole in one bin. The same read found that the mesh started at the nk of the loop and
could reach the cap before any comparison (3D at nk=30), so it starts at 8 per direction;
that the tail of a Lorentzian of gamma_c was cut at 100 gamma_c, so the grid now covers
every pole; and that a finite system diagonalized the two spins together, with exact
doublets in a matrix that is not normal, so it takes one spin block when the spins are
the same. Two tests were added with it: the sum rule, the integral of Gamma is 2 pi
(t0^2 + t1^2) on the chain with the mixed form factor, to 1e-3, and the middle of an
open chain of 200 sites with gamma_c = 0.2 against the periodic chain with the same
gamma_c, the finite resolvent against the tetrahedra, to 2e-3. The bath
of `gamma_f` gives the Hubbard poles 2 gamma_f (it was gamma_f by hand), for the same
reason. No keyword: the width has no parameter. Z, the heavy band, "cc", "cf" and the
coherent part of "ff" do not change.

Measured: on the chain with hopping 1 and t=0.8, Gamma = 0.640, 0.661, 0.739, 0.968 at
E = 0, 0.5, 1, 1.5 against 2t^2/sqrt(4 - E^2) = 0.640, 0.661, 0.739, 0.968 (2.086 against
2.050 at E=1.9, next to the van Hove singularity, where the smoothing acts), and
1.280, 1.239, 1.108, 0.847 against 2t^2 sqrt(1 - E^2/4) for t (c_{j+1} - c_{j-1})/sqrt(2);
zero at E=2.5; a supercell of 2 gives the same. The test takes a chain with a Peierls
phase and the form factor t0 + i t1 (c_{j+1} - c_{j-1})/sqrt(2), where the two k-points of
the shell have different weights, so that a swap of the directions R and -R fails it, as
the second read asked; the transitions with dE = 0, which are not Hubbard excitations,
take no width. The atomic orbital with gamma_f=0.1 and
delta=0.01 has peaks of half width 0.21. An open chain has no width with gamma_c=0. Where the Hubbard bands sit inside the conduction band, the width can be comparable to their
distance from the heavy band. In the example of the guide
the Hubbard bands at +-2.14 are outside the band (+-2), and at 0.2 holes the lower one,
at -1.68 from mu, is below the bottom of the band at -1.47 from mu, so the figure does not
change; in the notebook they are broad below U=2, where they sit inside the band.

What it is not: the width of the peaks of one orbital in the bare band, the
strong-coupling limit of the impurity, valid when Gamma is small against U and smooth
around the pole. The lattice changes the bath at the pole by tens of percent (an
estimate of the decision, not measured), and the shift of the peaks is not in it. Each
pole is a Lorentzian of the width at its center, so the f spectral function integrates
to one with tails outside the band: 0.980 in a window of +-30 at U=2.5, V=1, where the
peaks are at the edge of the band and their widths large.

The tails cross the Fermi level. On a chain with a small Z the integral of A_ff below mu falls a few percent below n_f/2
with the width, and the incoherent f weight near the Fermi level becomes larger than the
one of the heavy band. The
decision went to Fable again, which kept the full Lorentzians: the phase-space argument
gives the decay rate at the pole and not the weight at w, and the tail of the lower
Hubbard band above E_F is addition weight, the admixture of the empty orbital and a
conduction electron in the ground state. To second order in the hybridization
A_f(w) = (Gamma(w)/2 pi)(a^2 + b^2 + ab), a = 1/(w - E_LHB), b = 1/(E_UHB - w), continuous
at E_F. An exact diagonalization of one orbital in a bath of six levels, with Gamma about 0.15 U,
gives the f weight at the two bath levels next to the Fermi level: a^2 + b^2 + ab matches
it to 1% at small v, the two full Lorentzians of the code are 17 and 32% below it, and a
line cut at E_F makes a step of a factor 4 at the Fermi level. So the cut is worse, and the full Lorentzians are 20 to 30% off with no
step. What is given up: the occupied weight of the broadened spectrum is not n_f/2. In
the exact check the true n_f/2 is 0.4893 against 0.4805 of the two Lorentzians, so about half of the occupied weight that the chain loses is real, the valence admixture that the mean
field does not have, and half is the overshoot of the Lorentzians. The tail near E_F is a smooth background, a few times below the peak of the heavy band,
so a comparison near E_F reads heights at the heavy band, not window integrals.  The identity that the poles keep at any
width, sum res = 2(1 - Z) and sum res n_F(E) = (1 - Z) n_f, holds to 1e-7 and is the test. Open: poles in the hybridization function of the bare band, sum_p res_p/(z - E_p -
Delta(z)), whose sum rules are exact and whose tails follow Gamma(w), but whose real part
moves the poles and makes bound states at 1D band edges, of order 1 in the example.

The Hubbard bands in c, not built: with a local f propagator, the coherent pole plus the
Hubbard poles with positive weights, G_cc = [w - H_c(k) - T_k^dag gtilde_f T_k]^-1 is
causal and normalized by construction, and with no Hubbard weight it is the mean field.
But any Hubbard weight gives c a self-energy |t_k|^2 R(0) at low energy, which moves the
heavy band and costs the constraint, and the exact relation then fixes G_ff too, where
the Hubbard levels anticross with the conduction band by 2|t_k| sqrt(r_p), about 1 in
the chain. So it is a different approximation for the whole spectral function, Hubbard-I
plus the coherent pole, and its numbers move with the choices: the peak from 2.575 to
2.30 and the f weight at |w| < 0.5 from 0.094 to 0.127 against Z=0.101 in a one-run check.

## The Kondo loop, accelerated the same way

A finite ring with two Kondo bonds per moment in the Kondo lattice mean field
(`kondo_lattice_mean_field`, filling 0.5, T = 2e-3, mix 0.15) took 7212 iterations, 100 s, and 2161 at mix 0.5. Its
update is linear mixing of x = (V, lam) towards F = (-J A, lam + 4 T (n_f - Q)), so the
acceleration of the slave-rotor loop fits it, and the class moved to
`scftk/fieldacceleration.py`, shared by the two loops. A first version took 5 iterations
on the ring, but 8 tests of `tests/kondolattice` stopped at an error of 1: at a fixed
chemical potential n_f is a Fermi function of lam, which saturates a few T away, and a
secant step out of that window sees no slope and stays at n_f = 0 or 2. So each lam is
kept within T of its linear step (a trust region, `bounds`), and each V within half of
its linear step as in the slave-rotor loop. Against the version before, on 11 cases: the
same V to 1e-8, energies to 1e-11 (3.5e-7 on a square lattice that did not converge in
2000 iterations before and converges in 682 now), and iterations 80 -> 9 on the chain,
763 -> 18 with a complex seed, 62 -> 10 with a form factor, 74 -> 9 on the doped open
chain, 223 -> 139 on the open p-wave chain, 206 -> 16 on a field that decays to a small
value, 7212 -> 138 on the ring (100 s -> about 2 s) and 89 -> 4 on the ring with a held
number. All 70 tests of `tests/kondolattice` pass. A second read on Opus found the
logic right (convergence is judged on the returned state, so no false fixed point is
reported, and depth 0 is the old update bit for bit) and three things that were changed:
the one more step that the loop takes once converged is the linear one again, since an
accelerated step there could lose the convergence; with a held number lam takes its
linear step, which leaves it where the Newton search put it; and the comments. Since
Anderson acceleration converges also to fixed points that are unstable for linear
mixing, the two states of the docstring were run again with and without it: the
periodic chain with J=3 and 0.7 electrons held (mu = -1.325416, the same energy to
1e-10, 65 -> 10 iterations) and the open p-wave chain of 6 at 4 electrons (mu = -1.4100,
a field of 0.173 on the end moments, 982 -> 19 iterations), the same states.

## The chemical potential with decoupled orbitals

`free_placement` of the Kondo loop is carried over: with a held number, the moments
whose spinon hops by less than sqrt(tol) times the largest hopping are taken out of the
count, mu is the exact solution of the count of the other levels with the charge
1 + <L> of the free moments, and their lam moves to where their own levels hold it. It is
kept when it holds the constraints to the tol of the search. On the open p-wave chain
with 19 electrons (end orbitals with X = 1e-11) and on an open chain with half of the
orbitals without V, four seeds of lam give the same mu to 1e-10, at T=1e-2 and 2e-3, as
the version before the change did. The gapped case of the record is the open chain of 6
with V=0 and 12 electrons at T=5e-3, where the conduction electrons put mu in the middle
of their gap, mu=0, and lam=mu: the version before gave mu=0.332 from the seed lam=1,
and the placement gives 0 to 1e-9 from lam=+-1. That is the test.

## The dynamical slave rotor, tried and not built

On the night of 11 December 2026 a prototype on Fable (outside the repository) took the
dynamical slave rotor of arXiv:cond-mat/0206571 (Phys. Rev. B 66, 165111), the large-N,M
integral equations of its Sec. "Integral equations" in real frequency, as the impurity
solver of a DMFT loop for the Anderson chain, with the hybridization onsite, t=0.8, U=4,
T=0.01. The equations, re-derived from the TeX: three points where the appendix differs
from the main text were found, a sign convention of the rotor (the Green function of X^*),
a misprint in the real-frequency spinon self-energy whose first term has a positive
imaginary part, and a charge constraint that misses the first moment of rho_X, so that it
gives n_f = 1/2 + 1/cN in the atomic limit.

What it gave:
- The impurity passes its gates: U -> 0 linearly, the atomic limit (peaks at +-1.998 with
  weight 0.499, and at -1.498 and 2.498 for eps0 = 0.5), the sum rule to 1e-4, the Friedel
  value of the paper (0.9459 against (pi/8) tan(3 pi/8) = 0.9481 for cN=3), and the Mott
  transition of the Bethe lattice between U=2 and U=3.
- On the lattice the Hubbard bands get a width and the conduction electron sees them:
  bands at +-2.71 with FWHM 0.32 for cN=3, +-2.42 for cN=2, about cN Gamma in a flat band,
  and A_cc at k=pi/2 has 0.042 of weight on each side at +-2.70.
- The heavy band is out of reach. The DSR G_d is a convolution of the spinon and rotor
  spectra, so it cannot follow a structure of Delta sharper than the low-energy rotor
  weight, and Sigma_d = w - Delta - 1/G_d inherits the pole of Delta at the hybridization
  gap with the wrong sign: Im Sigma_d > 0 as soon as the gap starts to form. A bath with
  a pole, given once to the solver, gives Im Sigma_d(0) = +1.1 at U=2 to 4. The lattice
  converges and is causal only while the broadening eta keeps the f electron incoherent
  (eta >= 0.02 for cN=3), and A_ff(0) and Im Sigma_d(0) move with eta in every run. The
  same failure at U=2, where the Kondo scale is far above T, shows that it is the method.
- Off half filling at small U the impurity itself is not causal (max Im Sigma_d = +0.004
  to +0.056 at U = 0.5 to 1).
- The cost on a ribbon with 50 f orbitals is the inversion per (k, w), 3 to 17 hours per
  chemical potential on one core.

So it was not integrated: the use case needs the heavy band and the Hubbard bands in one
picture, and the method loses causality where the heavy band forms, with cN moving the
Hubbard bands by 0.3. Two cheaper things for the static code came out of it, the width of
the Hubbard poles from the conduction density of states at their energy (golden rule)
and a local f propagator that gives the Hubbard bands to c; see "What is left".

## What is left

- The width of the Hubbard bands. In this mean field they have the shape of the local
  spinon spectrum, so they are as narrow as the heavy band, while in the Anderson model
  their width is of order pi rho t^2. The paper says so (end of Sec. III.A). The dynamical
  slave rotor gives it but loses the heavy band (see "The dynamical slave rotor, tried
  and not built"); the spatial rotor correlations of Sec. IV of arXiv:cond-mat/0404334
  are not tried. The poles now take the width of the golden rule (see "The width of the
  Hubbard bands from the golden rule"), which is the one of an orbital in the bare band
  and has no shift of the peaks.
- The conduction electron does not see the Hubbard bands; the local f propagator that
  would give them is recorded above and not built.
- The grand potential of a decoupled orbital carries T ln 2 of entropy too much, since
  the spinon has four states for a doublet. This is the mean field, not the code.
- A Zeeman field enters only through the spinons, since the rotor carries the charge; it
  was checked in the atomic limit only, and magnetic order is not built.
