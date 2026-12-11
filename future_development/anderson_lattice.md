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
  fused geometry) was taken bare. It is refused now.
- Z of the subtraction came from h.rotor, the mixed X, not from the rotor of the
  transitions; it is |X|^2 of that rotor now.
- The Kondo docs said that the Coqblin-Schrieffer J is not the J of J S.s. For N=2 it is,
  since sum_ab S_ab c^dag_b c_a = 2 S.s; the docstrings and the guide say so now.

## What is left

- The width of the Hubbard bands. In this mean field they have the shape of the local
  spinon spectrum, so they are as narrow as the heavy band, while in the Anderson model
  their width is of order pi rho t^2. The paper says so (end of Sec. III.A). The cure is the
  dynamical slave rotor of arXiv:cond-mat/0206571 (Phys. Rev. B 66, 165111), the large-M
  sigma model with integral equations for G_f and G_X in real frequency, or the spatial
  rotor correlations of Sec. IV of arXiv:cond-mat/0404334. Neither is built. The next decision is whether the width matters for a comparison with experiment, where `gamma_f`
  broadens every f level by hand.
- The conduction electron does not see the Hubbard bands. A local f self-energy fitted to
  the rotor G_f (a DMFT-like inversion per energy) would give them to c with a positive
  spectral weight; not built.
- `electrons=` with an orbital that has no hybridization, in a finite system with a
  gap: the direction (lam + x, mu + x) is flat up to exp(-U/2T) and the band tails, so mu
  inside the gap depends on the start, and the Hubbard poles of that orbital, at
  ef - mu +- U/2, move with it. The free-moment placement of the Kondo loop
  (`scftk/kondolattice.py`, `free_placement`) is the model for a repair; not carried over.
- The grand potential of a decoupled orbital carries T ln 2 of entropy too much, since
  the spinon has four states for a doublet. This is the mean field, not the code.
- A Zeeman field enters only through the spinons, since the rotor carries the charge; it
  was checked in the atomic limit only, and magnetic order is not built.
