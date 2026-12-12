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
A finite system with one orbital per conduction site does the same at the same T, and
its level spacing does not matter. Rings of 8 to 32 sites with hopping 1, U=4 and an
onsite V, at half filling, were compared with the periodic chain at nk=400, at T=0.2 to
0.005. The rings of 4m+2 sites (10, 14, 18, 30) have a closed shell, a gap of 0.4 to 1.2
at the Fermi energy, and they decay at the same T as the chain and follow its Z. At
V=1 they decay at T=0.2 and give Z=0.1321 to 0.1523 at T=0.1 and 0.2372 to 0.2390
at T=0.005, against 0.1523 and 0.2390 on the chain; at V=1.4 they give 0.4114 to 0.4115
against 0.4115. The rings of 4m sites have a half-filled degenerate pair at the Fermi
energy, and near the threshold they keep a field that the chain does not have: at V=1 and
T=0.2 the rings of 8 and 12 give Z=0.059 and 0.016, and at V=0.6, where the chain decays
down to T=0.005, they give 0.041, 0.021 and 0.013 for 8, 12 and 16 sites. That field
falls with the size, so it is a finite-size effect, and far below the threshold the two
kinds of ring agree with the chain within about 2%. The loop now names the decay:
when it stops with every X below DECAY=1e-2 times the largest X of the loop, the error is
held_by "decaying", with a message that says that the hybridized state does not exist at
this T or from this seed, that the loop goes to the atomic limit, which `mf=(0, 0)`
gives, and that a finite system with one orbital per conduction site decays at the same
T as the periodic one.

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

## The factor 2 of the width and the position of the Hubbard peaks

Both questions went to Fable on 12 December 2026. The answer is to keep the width as it
is and to build no shift of the peaks.

The factor 2. Let us take one orbital in the atomic limit, T much below U and
eps_d < mu < eps_d + U, with Delta = pi rho V^2 the half width at U=0, so the rate of the
golden rule into one spin channel is 2 Delta. The lower peak is the transition from the
singly occupied to the empty orbital. The empty orbital is refilled from the occupied
bath by either spin, at the rate 4 Delta, and the singly occupied one does not decay. The
amplitude decays at half the sum of the rates, so the half width is 2 Delta, and the upper
peak gives the same. `gamma_f` enters as -i gamma_f on the orbital, so it is Delta, and
`hubbard_widths` sums pi rho t^2 over the spin, so it is already 2 Delta. The same
statement, peaks at eps and eps + U with half width 2 Gamma, is in arXiv:1302.3334 (the
section on the single-impurity Anderson model, U > 0), without a derivation. An exact
diagonalization (Lanczos at fixed N and Sz) of one orbital with 16 occupied bath levels,
Delta = 0.015 U, gives a decay of the survival amplitude 2.02 times the one at U=0. In
four more baths the broadened half width of the exact peak is 0.99 to 1.05 of the one of
two channels. In a semicircular band at 2 Delta/U = 0.15 the half width of the exact peak
is 0.54, against 0.53 with two channels and 0.30 with one (broadening 0.1). This holds for
a pole farther from mu than T and than its own width, and it was checked only with a full
bath below the level. Next to the bottom of the band it is not settled: with the level at
-1.5 in the same band and U=3, the exact half width 0.25 is the one of one channel, against
0.20 with two.

The position. To second order the transition energy of one orbital is
E = E0 + c + 2 Lambda(E), with Lambda the real part that goes with the width of the golden
rule and c the energy that the singly occupied orbital gains from its virtual charge
fluctuations, an equation solved for E self-consistently, so it resums beyond second
order. Exact diagonalization confirms it: in a flat window the peaks are -0.4584,
-0.4550, -0.2879 against -0.4590, -0.4555, -0.2878 from the formula and -0.5, -0.5, -0.3
for the atom, and in the semicircular band at 2 Delta/U = 0.15 the exact peak is at -1.08
against the root -1.21 and the atom -0.9, so inside a band the root is good to about 0.1.
On rings of 6 with hopping 1 and onsite V, against exact diagonalization, the mean-field
peaks are 0.2 to 1.0 too close to the Fermi level (U=6, V=1.2: -3.54 against -4.21), and
the root of the formula is within about 0.1 when Z is below 0.08. Three things stop it from being built. The shift cannot be added to the
mean-field poles, since the field A is the condensed part of the same coupling, and it
overshoots by 0.2 to 0.8 (U=6, V=1.2: -4.60 against -4.21). As one pole it jumps where
the line has two features, a bound state below a 1D band edge and a resonance inside the
band (onsite V=0.8 at half filling: from -1.76 to -2.61 between U=3.4 and U=3.6, and at
U=3.6 from -2.61 to -1.82 when delta goes from 0.01 to 0.005), and the
example of the guide sits just past this jump, with 0.66 of the weight in the bound
state. With holes at small U the lower root crosses mu. No rule was found without a
threshold that keeps the pole continuous. What would be buildable is the whole line,
res/(w - E0 - c - S(w)), which is continuous and has both features, but it has no tail
above E_F, which "The width of the Hubbard bands from the golden rule" rejected as a cut.
Section IV of arXiv:cond-mat/0404334 couples the rotors of two sites through the hopping,
and here only `tff` couples the rotors, so it does not address this shift.

Not checked: a level inside a band on the lattice (no scored row is inside it),
finite systems without `gamma_c`, 2D and 3D, finite T, and the width with n_F below one.
A side finding: the loop does not converge for U=6, V=0.8 on the chain at nk=200 and
T=0.01 (error 0.14 after 5000 iterations).

## The dispersive Hubbard band, tried and not built

Entry 27 of `open_items.md` asked for a rotor propagator with a dispersion, after Sec. IV
of arXiv:cond-mat/0404334, and for the f Green function as the product in real space of
the spinon and rotor propagators, which is a convolution in k. A prototype on Fable,
outside the repository, was run on 12 December 2026 against exact diagonalization of
generic clusters. It passes the gates of the entry. On a ring of 6 in k, the static
couplings between the rotors give the Hubbard band a dispersion of the right sign. They
recover 6 to 21% of the span that is missing between k=0 and k=pi. In the spectrum of one
orbital, which the entry was opened for, they change the width by under 0.01, since they
are at most 0.04 to 0.21 against a line width of 1.3 to 1.8. So it was not built.

What Sec. IV is, read in the TeX. It is for the Hubbard model. The hopping couples the
rotors by -J_ij cos(theta_i - theta_j), J_ij = t sum_s <f^dag_i f_j>, and the rotor is
replaced by a field X with <|X|^2> = 1 held on average, the spherical limit. Then
G_X(k, i nu)^-1 = nu^2/U + lam + Q_X eps_k (Eq. GX), with Q_X = sum_s <f^dag_i f_j> and
the atomic poles at +-U/2, and G_d is G_f times G_X in real space (Eq. Gd_hubbard). In 1D
the field does not condense at any U (the text after Eq. uc_dfini), so the equations of
the paper taken as they are give Z = 0 on a chain, meaning no heavy band.

What was computed. The condensate stays the one of the single-site rotor, so X, Z and the
coherent part of G_f are those of the code, and only the connected part of the rotor
propagator is dressed. Write e^{i theta_m} = conj(X_m) + a^dag_m. The hoppings into the
orbital m are a^dag_m O_m + h.c., with

    O_m = sum_j t_mj phi_j sum_s s^dag_m a_j ,

phi = X on an f orbital and 1 on a conduction one. Its mean value is the field of the
rotor, <O_m> = conj(A_m), which is the mean field. To second order the fermions couple
the rotors by

    K(z) = <<Om; Om^dag>>_z = 2 sum_{n,k} (f_n - f_k) g_nk g_nk^dag / (z - e_k + e_n) ,

with Om_m = (O_m, O_m^dag), a Lindhard function of the mean-field bands, g_nk =
(M^m_nk, conj(M^m_kn)), M^m_nk = sum_j t_mj phi_j conj(u_mn) u_jk, and the 2 from the
spin. The f hopping also gives the static coupling tff_ij chi_ij a^dag_i a_j, with
chi_ij = sum_s <s^dag_i s_j>. The rotor propagator is

    G(z) = [D(z)^-1 - lam' - tff chi - K(z)]^-1 ,

a matrix in the orbitals and in (e^{-i theta}, e^{i theta}), since a rotor with a
condensate has anomalous correlations. D is the local connected propagator of the O(2)
rotor in its field, sum_t (p_m - p_n) v_t v_t^dag/(z - E_n + E_m) over its transitions,
v_t = (<m|e^{-i theta}|n>, <m|e^{i theta}|n>). For a free rotor at T to 0 and half
filling, D_11 = U/(z^2 - U^2/4). So G is Eq. GX with lam = U/4 + lam' and
Q_X eps_k = tff chi(q), the coupling of first order: the form of the paper, with the exact
rotor in place of the field. Sec. IV has no term of second order, so K is an addition to
the paper. The multiplier lam', one per orbital, holds the local
weight of the fluctuations at its value without K, which is the sum rule of A_ff. With
the poles z_p and the residues R_p of G_11,

    G_f,ij(w) = X_i conj(X_j) G_s,ij(w)
              + sum_n u_in conj(u_jn) sum_p R_p,ij [n_B(z_p) + 1 - n_F(e_n)]/(w - e_n - z_p) ,

plus the elastic part, which is not dressed. This is the formula of `incoherent_poles`
when lam', tff chi and K are zero. On a finite cluster the
transitions of the rotors and the particle-hole pairs are coupled oscillators, so G is a
sum of poles. When their quadratic form is positive, each residue has the sign of its
pole and A_ff is not negative.

The gates. With K = 0 the prototype gives A_ff of the package to 4e-14 (ring of 6, U=4,
V=1). U=0 has no rotor, so nothing is dressed, by construction; at U=0.5 nothing grows
(width 0.693 to 0.719, exact 0.583). In the atomic limit K = 0 and lam' = 0, and A_ff is
the same to 0, poles at +-2 of weight 1/2 for U=4. A_ff integrates to 1.000000 in every
case, by lam', and its removal weight is n_f/2 when a pole at E is counted with n_F(E).
The Hubbard-model limit was tested with free rotors on rings of 8 and 12 and an imposed
Q_X of 0.2 to 0.6: the poles are sqrt(U (lam + Q_X eps_q)) to 4e-13, their weights
U/(2 w_q) to 6e-14, and lam is the one of Eq. gap. The loop of the paper was not run: in
the single-site loop the spinons of an insulator do not hop, so Q_X = 0 there.

What was measured, on rings of 6 and open chains of 5 to 7 with hopping 1, at U = 3 to 5
and T=0.01, at half filling and with one hole: the onsite hybridization V=1, with and
without tff=-0.3, and the odd form factor (c_{j+1} - c_{j-1})/sqrt(2). The present result
is the one of the code; on a finite cluster without `gamma_c` its Hubbard poles have no
width from the golden rule. Four forms of K were tried.

- The static couplings, tff chi and the part of K at z=0 between different orbitals. They
  are Hermitian, so G is causal. The part of K is at most 0.04 to 0.21 in 15 cases,
  against a rotor gap of 1.6 to 2.7 at U = 3 to 5, and the odd form factor gives the same
  size as the onsite one (0.07 to 0.13). On the ring it grows when Z falls: 0.04 at
  Z=0.74 (U=0.5), 0.065 at Z=0.34 (U=3), 0.106 at Z=0.12 (U=5). In the spectrum of one
  orbital it changes the width by at most 0.008 and the top edge by at most 0.08, and
  tff chi changes the width by 0.005 to 0.009. In k it is a dispersion with the sign of
  the exact one (see the second table).
- The part of K(z) between different orbitals with its frequency dependence is not
  causal: 52 to 100 of 444 to 908 rotor poles are complex, with an imaginary part up to
  0.29 to 0.44, in five cases. Taking the local blocks out of a positive kernel does not
  leave a positive kernel.
- The local blocks of K(z) alone. This is the dynamical rotor of entry 25 with a
  constraint: causal, normalized, and the heavy band stays. The rotor propagator is then
  diagonal in the orbitals, so the weight and the centroid at every k are those of the
  present result, and only the lines get wider.
- The full K(z), causal and normalized. In the spectrum of one orbital it gives the
  numbers of its local blocks (ring of 6, U=5: top edge -1.07 and width 1.61 with the
  local blocks, -1.01 and 1.62 with all), since one orbital is the average over k. In k
  it has the dispersion of the static couplings, somewhat larger, and the wider lines of
  the local blocks. Its soft branch is flat, 0.1754 to 0.1769 on a ring of 26. Its energy
  is set by lam', 0.5 to 0.8, which is the choice of the normalization. Without lam' the
  ring of 6 at U=4 has modes at 2e-4 with a local weight of 7133, and on a ring of 10 the
  quadratic form is not positive. These near-zero modes look like the local gauge mode of
  the slave rotor, which lam' gives a mass. This was not proven. lam' converges with the
  size of the ring (0.5874, 0.6030, 0.6049, 0.60508, 0.60511, 0.60512 for 6 to 26 sites
  at U=4) and is the same at T=0.01 and 0.005.

The removal weight of an interior orbital against the exact one. The top edge is the
energy above which 20% of the removal weight sits, the width is its standard deviation,
the last number is its median. The static couplings are not in the table: their rows are
those of the present result to 0.01 in the centroid and the width, and the edge and the
median, which sit on single poles of a cluster, move by up to 0.13, and by up to 0.16
with tff chi.

                                  exact                    present                  full K(z)
    onsite, ring 6, U=3           -0.52 -1.44 1.08 -0.52   -0.27 -1.90 1.44 -2.15   -0.27 -1.90 1.60 -1.67
    onsite, ring 6, U=5           -0.52 -2.33 1.36 -3.06   -2.71 -2.67 1.31 -2.76   -1.01 -2.67 1.62 -3.34
    onsite, open 7, U=3           -0.46 -1.44 1.09 -0.58   -0.34 -1.91 1.45 -2.07   -0.34 -1.91 1.61 -1.96
    onsite, open 7, U=5           -0.44 -2.31 1.39 -3.08   -2.77 -2.72 1.45 -2.87   -0.94 -2.72 1.74 -3.44
    onsite, open 7, U=3, one hole -0.19 -1.21 0.91 -1.09   -0.11 -1.68 1.43 -1.88   -0.11 -1.69 1.58 -1.64
    onsite, open 7, U=5, one hole -0.88 -2.08 1.05 -2.54   -2.46 -2.42 1.44 -2.51   -0.61 -2.44 1.70 -3.05
    odd, open 6, U=3              -0.42 -1.47 1.05 -1.14   -0.14 -1.90 1.45 -2.03   -0.14 -1.90 1.61 -1.79
    odd, open 6, U=5              -0.50 -2.33 1.35 -3.07   -2.76 -2.72 1.46 -3.00   -0.71 -2.72 1.77 -3.43
    odd, open 6, U=3, one hole    -0.27 -1.18 0.87 -1.08   -0.58 -1.75 1.46 -1.66   -0.37 -1.76 1.61 -1.39
    odd, open 6, U=5, one hole    -0.66 -1.96 1.13 -2.61   -2.29 -2.37 1.56 -2.40   -0.61 -2.41 1.79 -2.85

The full K(z) moves the top edge towards the exact one in six rows, the five at U=5,
where the present edge is in the Hubbard band, and one at U=3, and it moves the median
towards the exact one at U=3. At U=5 the median moves away in four rows of five, the
width grows in every row, and the centroid stays (half filling) or moves away by 0.01 to
0.04 (one hole). The centroid cannot move at half filling on a bipartite cluster. The
first moment of the rotor spectrum, sum_p R_p z_p = U, holds for any lam' and any
coupling, since D^-1 grows as z^2/U while lam', tff chi and K stay bounded. Particle-hole
symmetry gives half of it to each sign, and lam' holds the weight. So no coupling between
the rotors changes the centroid of the removal weight of one orbital. The top edge is a
fragile number in the mean field. At U=5 the coherent share Z is 0.12 to 0.17, below the
20% that defines the edge, so the present edge falls in the Hubbard band in every row at
U=5.

The ring of 6 in k, at half filling: the centroid of the removal weight of f_k at
k = 0, pi/3, 2pi/3 and pi, and the difference between k=0 and k=pi of the centroid and
of the removal weight. All the evidence in k is this one ring of 6 at half filling with
the onsite V. The rows called static are K(0) between different orbitals. With tff, the
full K(z) includes tff chi.

                              centroid at the four k    span of the centroid, of the weight
    U=3, exact                -0.93 -1.09 -2.27 -2.65   1.72  0.48
    U=3, present              -1.44 -1.56 -2.46 -2.65   1.21  0.30
    U=3, static               -1.43 -1.56 -2.47 -2.67   1.24  0.30
    U=3, full K(z)            -1.42 -1.55 -2.50 -2.72   1.31  0.32
    U=5, exact                -1.82 -1.91 -3.02 -3.15   1.33  0.27
    U=5, present              -2.39 -2.43 -2.97 -3.01   0.62  0.11
    U=5, static               -2.34 -2.40 -3.03 -3.10   0.76  0.14
    U=5, full K(z)            -2.30 -2.37 -3.06 -3.17   0.88  0.16
    U=3, tff, exact           -1.29 -1.21 -2.27 -3.01   1.71  0.68
    U=3, tff, present         -1.58 -1.66 -2.77 -3.05   1.47  0.36
    U=3, tff, tff chi         -1.56 -1.65 -2.82 -3.17   1.61  0.39
    U=3, tff, tff chi + K(0)  -1.58 -1.66 -2.78 -3.07   1.49  0.37
    U=3, tff, full K(z)       -1.56 -1.65 -2.81 -3.15   1.58  0.38
    U=5, tff, exact           -1.93 -1.86 -3.15 -3.67   1.74  0.53
    U=5, tff, present         -2.39 -2.46 -3.37 -3.48   1.09  0.20
    U=5, tff, tff chi         -2.32 -2.42 -3.44 -3.65   1.34  0.23
    U=5, tff, tff chi + K(0)  -2.35 -2.43 -3.41 -3.58   1.23  0.22
    U=5, tff, full K(z)       -2.30 -2.40 -3.47 -3.70   1.40  0.25

So the couplings between the rotors give the Hubbard band a dispersion of the right sign.
Without tff, the centroid misses 0.51 of the span between k=0 and k=pi at U=3 and 0.71 at
U=5. K(0) recovers 0.03 and 0.14 of it. With tff, the missing span is 0.25 and 0.65, and
tff chi plus K(0) recovers 0.03 and 0.14. So the static couplings recover 6 to 21% of the
missing span. The coupling tff chi alone recovers 0.14 and 0.24, which is 58% and 38%,
so K(0) works against tff chi when the two are added. The full K(z) recovers 0.10 and
0.26 without tff, 19% and 36%. With tff it recovers 0.12 and 0.31, 47% and 48%.

The widths at every k stay within 0.03 of the present ones with K(0), and within 0.04
with tff chi plus K(0). The full K(z) gives wider lines at every k, 1.33 against 1.09 at
k=pi and U=3, where the exact width is 0.63.

The centroid at each k gets closer to the exact one only at U=5. Without tff, the mean
absolute error over the four k goes from 0.294 to 0.297 at U=3 and from 0.321 to 0.267
at U=5. With tff and tff chi plus K(0), it goes from 0.321 to 0.327 at U=3 (0.352 with
tff chi alone) and from 0.367 to 0.338 at U=5. The reason is a sum rule. The mean over k,
weighted by the removal weight, is the same for every coupling, so a coupling only tilts
the dispersion around a wrong mean. With tff at U=3, tff chi alone passes the exact
centroid at k=pi, -3.17 against -3.01, and tff chi plus K(0) passes it too, at -3.07.

What the exact spectra say. The symptom of the entry is there on the generic chain. On
the open chain of 12 at U=3 (matrix-product states, see below) the removal weight of the
middle orbital starts at -0.45, has 35% above -0.5 and its median at -0.86, so it is one
band from the Fermi level down. The mean field on the same chain has its first 10% above
-0.17, 29% above -0.5 and its median at -2.10: a quasiparticle, then nothing down to the
Hubbard band. At U=5 the exact weight is not one band. It has a peak of 25% at -0.42 to
-0.44, 21% between -0.5 and -2.7, and 52% below -3. The mean field has 13% above -0.5 and
at most 7% between -0.5 and -2.77, the top of its Hubbard band. What is missing at both U
is the weight between the two peaks, and the low-energy peak of the mean field sits 0.2
to 0.3 too close to the Fermi level. The static couplings do not fill that region in
the spectrum of one orbital, and the full K(z) moves a part of the weight there (the
median at U=3 goes from -2.10 to -1.85), with lam' setting where.

For comparison, the local f propagator dressed by the hoppings (see "The width of the
Hubbard bands from the golden rule", the Hubbard bands in c) was put in the same runs:
the width of one orbital goes from 1.44 to 1.31 on the ring of 6 at U=3 and from 1.45 to
1.39 on the open chain of 7 at U=5, and the median stays in the Hubbard band.

Not built. The entry was opened for the spectrum of an interior orbital of an open chain.
There the static couplings change the width by under 0.01, since they are at most 0.04
to 0.21 against a line width of 1.3 to 1.8. The full K(z) changes that spectrum only
through its local blocks. They give a line shape whose low-energy part follows the
multiplier of the normalization. It is closer to the exact one in the top edge and
farther in the width. In k the static couplings tilt the dispersion the right way, 6 to
21% of the missing span, and the centroid at each k gets closer only at U=5. They are
what could be built: a keyword of the spectral function, K at z=0 between different
orbitals plus tff chi, the multiplier lam', and the product of the propagators in real
space. Against it, the gain is small and z=0 is a choice, since the rotor poles are at 1.6
to 2.7, inside the particle-hole energies. The periodic form was not prototyped. It needs
a Lindhard sum and an eigenproblem per q, a multiplier per orbital, and a frequency grid
in place of the poles for a cell with many orbitals. The larger error, the weight between
the two peaks, stays. The local line shape is a decision of entry 25.

Not checked: periodic systems in k (the clusters go to 26 sites for lam' only), 2D and
3D, U above 5, the odd form factor beyond 6 sites and in k, a reference above 7 sites
for the ring in k and for the odd form factor, K at the energy of the rotor pole in place
of z=0, the local blocks of K(z) above 7 sites (their matrix grows as the pairs times
the orbitals), and a bond self-consistent loop as in the paper. The exact ground state
with one hole has a gap of 0.01 to 0.03 to its first excited state, of the order of the
T of the mean field. With the odd form factor at half filling the gaps are 0.019 and
0.013 too. The mean-field runs were made on two versions of the loop while its Hessian
was rewritten, and three cases give the same Z, mu and metrics to 10 digits on both.

The reference with matrix-product states that the entry asks for. The reference was run
with the pure Python backend of dmrgpy, `submode="TASK"`, 150 Krylov vectors and bond
dimensions 64 and 96. Against exact diagonalization of the open chains of 5 and 7 at half
filling it gives the centroid and the width to 1e-4 and the top edge to 5e-4; the median
differs by up to 0.08, the spacing of its poles. The middle orbital of the open chain with the onsite
V=1, at bond dimension 96 (top edge, centroid, width, median):

                          7 sites, exact           10 sites                 12 sites
    U=3                   -0.46 -1.44 1.09 -0.58   -0.45 -1.44 1.09 -0.87   -0.45 -1.44 1.09 -0.86
    U=5                   -0.44 -2.31 1.39 -3.08   -0.43 -2.30 1.40 -3.12   -0.44 -2.30 1.40 -3.11
    U=3, one hole         -0.19 -1.21 0.91 -1.09   -0.18 -1.17 0.96 -1.06   -0.16 -1.15 0.98 -1.05

The mean field on the chain of 12, in the same order, on the committed loop:

                          present                  static                   full K(z)
    U=3                   -0.26 -1.91 1.46 -2.10   -0.26 -1.91 1.46 -2.11   -0.26 -1.91 1.61 -1.85
    U=5                   -2.77 -2.72 1.46 -2.88   -2.78 -2.72 1.46 -2.85   -0.68 -2.72 1.75 -3.43
    U=3, one hole         -0.15 -1.71 1.43 -1.88   -0.15 -1.71 1.43 -1.88   -0.15 -1.72 1.58 -1.62

These are the rows of the chain of 7 to 0.01 in the centroid and the width, except the
width at U=5, which differs by 0.014, and the centroid with one hole, by 0.03. So what
the tables above say holds at the size of the reference. With one hole the mean field keeps
n_f = 0.968 on the middle orbital against 0.927 of the reference.

So the top edge, the centroid and the width of the chain of 7 are those of the longer
chains to 0.01 at half filling and to 0.07 with one hole. The median at U=3 is not: on
the chain of 7 it sits on one large pole. Between the two bond dimensions the edge moves
by at most 1.6e-3 and the centroid and the width by at most 6e-4 at half filling. With one
hole at U=3 the chain of 12 moves n_f from 0.919 to 0.927, the centroid by 0.02 and the
width by 0.017. With one hole at U=5 the chains of 10 and 12 are
not converged (the profile of n_f is not symmetric, by 0.006 to 0.009, and the middle
orbital changes between the two bond dimensions), and on the chain of 7 the top removal
pole is 0.02 too low, so there is no reference for that row above 7 sites.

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

## The spin susceptibility

Entry 28 of `open_items.md`, from a user project: the dynamical spin correlator of this
mean field. Built on 12 December 2026 as `h2.get_moment_spinchi()`, in
`kondotk/spinonchi.py`, with the name of the Kondo lattice method.

In the slave rotor the rotor carries the charge and the spinon the spin, so
S_f = f^dag sigma f/2 = s^dag sigma s/2 exactly. The spin response of the f orbitals, of
the conduction orbitals and the cross terms is then the bubble of the spinon Hamiltonian
h2 of the loop, with the hybridization t conj(X) and the f hopping tff conj(X_a) X_b
already in it, and with no factor X or Z on the vertex. So it is not suppressed by Z, and
an orbital with Z = 0 keeps a free moment. The bubble is the one of `chitk.localspinchi`,
in its sign convention,

    chi_ij(q,w) = 1/Nk sum_k sum_mn (f_m - f_n) <m,k|A_i|n,k+q> <n,k+q|B_j|m,k>
                  / (e_m - e_n - w + i delta) ,

with (A, B) = (S^z, S^z) for `component="zz"` and (S^+, S^-) for `"+-"`, the response of
`KondoLatticeHamiltonian.get_moment_spinchi()`. The static response is negative and the
weight at positive frequency is +Im chi/pi. `orbitals` is "f", "c" or "both" (the f
orbitals first), `site` selects moments, q=None is the local response, and T is the one of
the loop (rule 3), not delta as in `localspinchi`.

The zero-frequency weight. A pair of degenerate levels has f_m = f_n and gives nothing to
the sum, while it holds the Curie term of a free moment. Two levels of the same Bloch
momentum (every pair in 0D, and the pairs (k, k) of a mesh, which enter q = 0) count as
degenerate when both have a width below eta = min(delta, T) and their energies differ by
less than eta: below delta the frequency does not resolve them, below T they are a free
moment. Two levels at different k count only when they agree to 1e-8, as in
`localspinchi`; the others stay in the sum, broadened by delta. The weight is

    C_ij = T/Nk sum_{degenerate pairs} (f_n - f_m)/(e_m - e_n) <m|A_i|n> <n|B_j|m> ,

f(1 - f) <m|A_i|n><n|B_j|m> for an exact degeneracy, defined so that its static response
is exact. By default it is in chi as the Lorentzian -C i delta/(T (i delta - w)), as
`localspinchi` does, and the method returns (energies, chi) like the Kondo one.
`curie=True` returns (energies, chi, C), with C taken out of chi; then chi(0) - C/T is the
isothermal static response of a finite system or at q = 0, up to the smoothing by delta
of the pairs between eta and delta. C is the weight of a free moment in a finite system,
and at q = 0 that of the total spin, which is conserved. The classification is in one
place, the pair loop of the modes, which every route goes through, and `localspinchi` is
used only by the RPA path.

Two versions came before. The first took C from the eigenvalues of the full matrix and
chi from `localspinchi`, with the threshold 1e-8 and a width threshold relative to the
largest width: a Zeeman splitting of 1.02e-8, or gamma_f = 1e-9, put the free moment in
neither chi nor C (chi(0) - C/T = -1.52 against -8.59 for chi^{+-}, -0.76 against -4.30
for chi^zz at delta=0.05). Now the response is continuous in both: -8.591 for chi^{+-} at
every splitting from 0 to 1e-4, and -4.296 at gamma_f = 0, 1e-9 and 1e-6 (delta=0.05;
-4.675, the finite difference of the magnetization, at delta=1e-6). The second applied
eta to every pair, also between different k. On a mesh that is not sound: in the local
response of the doped chain (U=4, V=0.8, 1.8 electrons, T=5e-3) chi_ff^zz(0) jumped by up
to 3% as pairs of different k crossed eta, and chi^{+-}(0) was -5.63 against -3.56 of
`momentchi`. Neither is the isothermal value, -4.2295 for delta -> 0 (converged in nk):
the gap is the smoothing by delta, so the second version was only another smoothing. Now
chi_ff^zz(0) is smooth in delta (0.003 to 0.012) and in T (3e-3 to 8e-3) and equal to
`localspinchi` on the scans, and the local chi^{+-} of the metal equals `momentchi`
(-3.5573). In the local response of a metal C is a weight of order 1/Nk from the mesh,
C/T = 0.55, 0.29, 0.15 at nk = 20, 40, 80 there, and that response is the isothermal one
only with delta well below T and nk large enough that the spacing of the levels at the
Fermi level is below delta.

The widths. `gamma_c` and `gamma_f` are those of `rotor_spectral_function`, a flat bath
under the orbitals, and the spinon takes Z gamma_f. The Green function is then
G(z) = (z - h2 + i W)^-1, the exact one of a flat bath, and the bubble is

    chi_AB(w) = int de f(e) { Tr[rho(e) A G(e - w + i delta) B]
                            + Tr[G^dag(e + w + i delta) A rho(e) B] } ,

rho = i (G - G^dag)/(2 pi), which is the sum above when W = 0. With the modes of
h2 - i W every term is an integral of f(e) over two poles, a difference of
psi(1/2 + i z/(2 pi T)) for z below the real axis and of its conjugate above it (a real
pole is taken just below, as a retarded one), with the trigamma function where the two
poles coincide. A mode with a width above eta has no Curie weight, its moment is a
quasi-elastic peak of width about Z gamma_f. At an exceptional point of h2 - i W, where two
modes coalesce (gamma_c = 2V|X| on one site), the modes are not a basis: chi_ff^zz(0) was
-0.514 against the limit -0.4669. The modes now come with the condition number of the
right vectors, and above 1e6 the bubble is the average of the ones with W (1 + 1e-4) and
W (1 - 1e-4), which is analytic in W: -0.46689187 at the point, as the limit. The cost:
every pair of a mode at k and one at k + q, so Nk at one q and Nk^2 for the local
response, joined in numpy arrays over the mesh; on the square lattice with one site,
0.8 s at nk=20 and 16 s at nk=40, so about 80 s at the default nk=60, with or without
widths (75 minutes before, one call per pair of k-points). A route linear in Nk would
need the local Green functions on a frequency grid fine enough for the widths and delta,
which was not built. The RPA dressing with U'(q) calls `momentchi.moment_spinchi` on h2
with the T of the loop, for chi^{+-} of the f orbitals and without widths, so it keeps the
degenerate pairs of `localspinchi`. It refuses with a ValueError where 1 - U chi^{+-}(q, 0)
has an eigenvalue with a real part that is not positive at a q of the response: on the
chain of 4 with one hole, U' = -0.5 gives -6.83 at the Curie term of the free moment, and
the dressed response there is not the one of this state.

Measured, as prototype checks (open chain of 4 sites with one hole, U=4, V=1,
T=5e-3, unless said otherwise):

- The bubble of the modes with W = 0 against `localspinchi`: 2e-15 for both components
  on the chain of 4 with f, c and cross terms. A pair of one momentum split by less than
  eta = min(delta, T) but more than 1e-8 is in C with its exact static weight here and in
  the Lindhard sum of `localspinchi`, so the two differ there (1e-3 of 0.7 on a cluster of
  two at T=0.05 in a field). The first version agreed to 2e-15 to 5e-14 on the doped periodic chain (U=4,
  V=0.8, 1.8 electrons) at q=None, q=0 and q=0.3.
- chi(0) - C/T against the derivative of the magnetization of every orbital in a Zeeman
  field on every other, by finite differences at fixed mu: 5e-8 of 4.7. This tests C, the
  bubble and the cross terms together.
- With gamma_c=0.2 and gamma_f=0.6 on a cluster of two sites (T=0.05, delta=0.07), the
  digamma form against a quadrature of the integral above on a grid of 1e-3: 2e-5 of 0.29
  (zz) and 4e-5 of 0.58 (+-), the error of the quadrature.
- chi^{+-} = 2 chi^zz and C^{+-} = 2 C^zz to 1e-15.
- U=0: h2 is the bare Hamiltonian to 0 (X=1), and chi with C put back as its Lorentzian
  is `localspinchi.bare_spin_chi` of the bare Hamiltonian to 3e-17.
- The atomic limit, V=0: chi = 0 (2e-15) and C^zz = 1/8 exactly, C^{+-} = 1/4. A free spin
  1/2 has 1/4. The spinon level holds one fermion on average, with the four states of two
  independent spins, so <S_z^2> = (n - 2 n_up n_dn)/4 = 1/8. This is the mean field, the
  same T ln 2 too much of entropy as in "What is left", and it is not patched.
- Large U at fixed J. The Schrieffer-Wolff transformation of the symmetric Anderson model,
  levels at -U/2 and +U/2, gives J S.s with J = 2t^2 (2/U + 2/U) = 8t^2/U and s = c^dag
  sigma c/2, and the Kondo loop, with V = -(J/2) sum_s <c^dag f>, takes this J. So the J
  of the entry is right. At J=2 on the half-filled chain (nk=60, T=1e-2, delta=0.05),
  t|X|/V_K = 0.787, 0.873, 0.929, 0.963 at U = 10, 20, 40, 80, and the relative L2 error
  of chi^{+-} against `get_moment_spinchi()` of the Kondo loop on w in [0, 4] is 1.03,
  0.74, 0.48, 0.29 at q = pi and 0.81, 0.53, 0.32, 0.17 for the local response: the ratio
  of two errors goes from 0.72 to 0.55, to 1/2, so the error is of order 1/U. The response
  is sharp at the edge of the gap 2V, so a field 4% off gives 17 to 29% in chi. With
  `hybridization_scale=t|X|/V_K` the Kondo response is ours to 1e-16 at q = pi and 3e-10
  locally, and the f level is zero in both: the whole difference is the field.
- The local sum rule, int dw Im chi/pi/(1 - e^{-w/T}) + C = <S_z S_z> - <S_z>^2 from the
  density matrix (Wick). On the poles it holds exactly: on the second f orbital of the
  chain of 4, C + the inelastic weight = 0.0177 + 0.1069 = 0.1246, the Wick value. The
  integral of chi with delta=2e-3 on [-12, 12] is 1e-4 to 7e-4 short of it, the
  broadening, since delta is 0.4 T.
- The other spin routes: a Zeeman field along z (S_z conserved), a tilted field and a
  Rashba term in hc (the full spinful matrix), each before the loop. The modes with W = 0
  plus the Curie Lorentzian against `localspinchi`: 7e-15 to 1.4e-13 for both components.
  In the field along z the levels of the two spins split and C^{+-} vanishes.
- The RPA path: chi^{+-} with U' = -0.5 at q = pi on the half-filled chain is
  1/(1/chi - U') to 4e-12. On the chain of 4 with one hole the first version returned a
  response for U' = -0.5, beyond the instability; it now raises, and U' = -0.05 gives
  chi(0) = -35.6 against -8.59 bare.
- A tilted Zeeman field on the periodic chain at q = 0 (U=3, V=1, 1.8 electrons): chi(0) -
  C/T between the f and the conduction orbital against the derivative of the
  magnetization per cell on the same mesh, 3e-9 of 0.71 for zz and 4e-6 of 1.41 for +-,
  built from the responses of S_x and S_y.
- A free moment with a width: chi(0) with gamma_f = 1e-3 and delta = 1e-5 is -4.51 on the
  orbital where chi(0) - C/T without width is -4.68, and C = 0. The rest is the width
  Z gamma_f against T. With delta = Z gamma_f about half of the peak is lost, which the
  docstring says.

The tests (`tests/kondolattice/test_anderson_spinchi.py`, 6.3 s of calls) are the
static response of the chain with one hole against the magnetization, with chi against
`localspinchi` and chi^{+-} = 2 chi^zz in the same case; the periodic chain in a tilted
field at q = 0, the spinful route, the normalization of the mesh and the order of the
indices and of S^+ and S^-; and the widths against the quadrature.

### Against exact diagonalization

The open chain of L sites with hopping 1, an f orbital on every site with the onsite
hybridization V, ef = 0 and 2L - 1 electrons, one hole. The exact reference is a Lanczos
diagonalization of the sector S_z = 1/2 (dimension 3920 at L=4, 1.03e7 at L=7), with the
poles of S_zz(i, w) from 150 Lanczos steps (80 at L=7) on S^z_i|g> minus its ground-state
part, whose weight <g|S^z_i|g>^2 is the elastic one. The ground state is a doublet, and the
first excitation of S_zz is the next doublet. dmrgpy (`submode="TASK"`, maxm=200) gives
the same moments to 1e-10 at L=4 and, at L=6 on the third f orbital, the moment 0.2177,
the first pole 0.0284 and the weight below w=0.5 of 0.0857, all as the exact ones; it took
8.5 minutes for that one orbital, so longer chains were not run. The mean field is at
T=5e-3, with the Curie weight C as the zero-energy weight. Per f orbital, from the end
to the middle, at U=4, V=1:

    L  mean field: C               exact: elastic         total MF / exact     first MF / exact
    4  0.0013 0.0177               0.0003 0.0648          0.125 / 0.19-0.21    0.048 / 0.096
    5  0.0012 0.0087 0.0085        0.0000 0.0213 0.0690   0.125 / 0.19-0.21    0.022 / 0.049
    6  0.0010 0.0074 0.0046        0.0000 0.0037 0.0474   0.125 / 0.19-0.21    0.014 / 0.028
    7  0.0008 0.0062 0.0041 0.0024 0.0000 0.0004 0.0184 0.0590  0.125 / 0.19-0.21  0.011 / 0.017

At U=8, V=1.4 (J = 8V^2/U = 1.96, Z from 0.12 to 0.20) the mean field gives almost the same
C (0.0177 at L=4, 0.0070 and 0.0044 at L=6) and the exact elastic weight is again in the
middle (0.0687 at L=4, 0.0505 on the third orbital at L=6, 0.0042 on the second); the first
excitation is 0.051 against 0.113 at L=4 and 0.016 against 0.035 at L=6. At T=1e-3 the
mean field is the same to the third digit at L=4 and 5, and at L=6 and 7 C moves by 20%
(0.0059 and 0.0043 at L=6) with the profile unchanged, so what follows is not thermal.

Where the mean field is off:

- The total weight of S_zz of an f orbital, <S_z^2> - <S_z>^2, is 0.125 in the mean field
  on every orbital and 0.19 to 0.21 exact at U=4 (0.21 to 0.22 at U=8). The spinon is
  doubly occupied with the probability n_up n_dn, about 1/4, so the mean field has half
  of the local moment. The conduction orbitals are closer, 0.12 against 0.12 to 0.15.
- The free moment of the hole. The exact elastic weight sits in the middle of the chain
  and grows with the distance from the ends; the mean field puts the largest C on the
  second orbital from each end, with the middle lower, from L=6 on. Its sum over the
  orbitals is 4 times below the exact one (0.025 against 0.097 at L=7). A factor 2 is the
  average constraint (1/8 against 1/4 for a free orbital); the rest is that the spinon
  level at the Fermi level has a weight of only 0.2 to 0.4 on the inner f orbitals, and is
  spread over the conduction orbitals too.
- The first spin excitation is the spacing of the spinon levels at the Fermi level, and
  the exact one is 1.6 to 2.6 times larger at every L and at both U: the right scale and
  the right decrease with L, but about half. The exact quartet, S = 3/2, is at 0.31,
  0.26, 0.24, 0.23 for L = 4 to 7, which the mean field does not have.
- What agrees: the weight of the f orbitals below w = 0.5 is of the same size, 0.07
  against 0.07 on the second orbital at L=4 and 0.074 against 0.086 on the third at L=6,
  and at U = 0 and at large U the bubble is exact for its Hamiltonian (see above).

## What is left

- The width of the Hubbard bands. In this mean field they have the shape of the local
  spinon spectrum, so they are as narrow as the heavy band, while in the Anderson model
  their width is of order pi rho t^2. The paper says so (end of Sec. III.A). The dynamical
  slave rotor gives it but loses the heavy band (see "The dynamical slave rotor, tried
  and not built"); the spatial rotor correlations of Sec. IV of arXiv:cond-mat/0404334
  were tried as a rotor propagator with couplings between the orbitals. Their static
  form gives 6 to 21% of the missing dispersion in k on a ring of 6, and it changes the
  width of one orbital by under 0.01 (see "The dispersive Hubbard band, tried and not
  built").
  The poles now take the width of the golden rule (see "The width of the
  Hubbard bands from the golden rule"), with the factor 2 checked, and the peaks have no
  shift, which as one pole is not continuous; the whole line is open (see "The factor 2
  of the width and the position of the Hubbard peaks").
- The conduction electron does not see the Hubbard bands; the local f propagator that
  would give them is recorded above and not built.
- The weight between the quasiparticle and the Hubbard band. At U=3 times the
  hybridization the exact removal weight of an orbital of an open chain is one band from
  -0.45 down, with its median at -0.86. At U=5 it has a peak of 25% at -0.43, 21% between
  -0.5 and -2.7, and 52% below -3. The mean field has a quasiparticle 0.2 to 0.3 closer
  to the Fermi level and then little down to the Hubbard band, at most 7% at U=5 (see
  "The dispersive Hubbard band, tried and not built"). The couplings between the rotors
  do not fill it.
- The Hubbard poles dressed by the local second-order coupling of the rotor with the
  multiplier of the sum rule: causal, normalized, with the heavy band kept, measured in
  the same section and not built, since the top edge gets closer to the exact one and
  the width farther.
- The static couplings between the rotors as a keyword of the spectral function, for the
  dispersion of the Hubbard bands in k: measured on a ring of 6 in the same section, 6 to
  21% of the missing span, and not prototyped for a periodic system.
- The grand potential of a decoupled orbital carries T ln 2 of entropy too much, since
  the spinon has four states for a doublet. This is the mean field, not the code.
- The spin susceptibility has half of the local moment and of the Curie weight of a free
  orbital, since the constraint holds on average, and it puts the free moment of an odd
  chain nearer the ends than the exact one (see "The spin susceptibility"). A projection
  of the spinon level at the Fermi level on its exact number of fermions would give the
  factor 2 of a free orbital; it is not built.
- A Zeeman field enters only through the spinons, since the rotor carries the charge; it
  was checked in the atomic limit only, and magnetic order is not built.
