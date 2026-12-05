# Operators on degenerate levels, 5 December 2026

## What was wrong

Inside a degenerate level the diagonalization returns an arbitrary orthonormal basis, and
`h.get_bands(operator=...)` gave each state its value in that basis. Measured before the
change, at nk=40 on the default k-path:

- spinful honeycomb, no spin-orbit coupling, `operator="sx"`: 100% of the states had
  |sx|<0.99, while each spin doublet holds sx=+1 and sx=-1.
- Kane-Mele (lambda=0.1), `operator="sz"`: 3.75% of the states had |sz|<0.99.
- Kane-Mele, `operator="berry"` at k=(0.3,0.3): a random rotation inside a Kramers doublet
  gave +-1.8, the eigenvalues of P B P give +-4.455.
- zigzag ribbon (width 10), `operator="ipr"`, edge states at E=0: anywhere from 0.32 to 0.99.

For a linear operator a sum over a level (DOS, kdos, Fermi surface, LDOS, vev) is the trace of
P O and was already basis independent. For the IPR even the sum depends on the basis.

## What was decided and built

The maintainer asked that the value be invariant under any U(d) rotation of the level.
`operatortk/degenerate.py`, `resolve(ops,es,ws,k)`:

- A linear operator is diagonalized inside each level: the states become the eigenvectors of
  the Hermitian part of P O P. With several operators the first fixes the basis and each next
  one splits only what is still degenerate. Picked over the level average Tr(PO)/d, which gives
  sx=0 to both states of a spin doublet.
- The Berry curvature operator became linear at a fixed energy, `Operator(...,
  energy_dependent=True)`: its function takes `e=`, and without it uses <w|H|w>. It is
  diagonalized inside the level like any linear operator, and works again in the
  Green's-function modes, where e is the energy of the Green's function (`green.GtimesO`, the
  `mode="full"` Fermi surface). Green against ED on the Haldane model at k=(0.3,0.3): at the
  peak of a band they agree within 1.5% at delta=0.1 and 0.02% at delta=0.01; the integrated
  weight was -6.7 against -8.4 at delta=0.03, -8.1 against -8.7 at delta=0.01. They differ in
  the Lorentzian tails, where B(k,omega) is not B(k,e_n), and agree as delta goes to zero.
- The IPR rotates each level to its maximally localized basis, the maximum over U(d) of
  sum_n sum_i |psi_n(i)|^4 (Pipek-Mezey with one population per component), started from the
  eigenbasis of P D P with a fixed generic diagonal D, so the result depends only on P. Picked
  over the closed form sum_i P_ii^2/d. The two agree when the level splits into states on
  different sites or spins (edge doublets give 1, spin doublets the IPR of one spin). On a
  6-fold level of a 4x4 spinful honeycomb flake the closed form gives 0.126 to all six, the
  localization 0.064, 0.083 and 0.125 twice each; eight random starts reached the same maximum.
  For any basis, avg_n IPR_n <= sum_i P_ii^2/d <= d avg_n IPR_n, checked on 2000 random levels.
- The velocity in 2D and 3D is left alone: on the Kramers doublets of Kane-Mele the projected
  components are proportional to the identity to machine precision, so |<v>| does not depend on
  the basis except at band crossings.

Two energies closer than 1e-8 max(1,|E|max) are one level; two eigenvalues of P O P closer than
1e-8 max(1,|w|max) stay degenerate for the next operator. The routes that apply it:
`bandstructure.get_bands_nd` (so also `get_kdos_bands(mode="ED")`), and the eigen and lowest
modes of the Fermi surface for an operator that is not linear (a sum of a linear one is a
trace, so it is skipped there).

## Still open

- The localization of a level whose maximum is a flat manifold (the 6-fold spinful flake level)
  stops on a relative gain of 1e-10; before that rule the gradient criterion took 3000 steps.
- Also applied, the same day: the LDOS from the eigenstates for an operator that is not linear
  (`ldostk/ldoswaves.py`), so the IPR-weighted LDOS of the zigzag edge level does not depend on
  the basis; and the non-Hermitian band structure. There the right-vector weights use the levels
  that `orthonormal_levels` made orthonormal, and the biorthogonal weights diagonalize the d x d
  matrix L A R of each level, `degenerate.resolve_biorthogonal`, skipping a defective one
  (condition number of its eigenvectors above 1e8). On a spinful honeycomb lattice with gain and
  loss on the two sublattices both give sx=+-1.
- Not applied: `spectrum.ev` per state, which nothing reads state by state.
- The sparse branch of `topologytk.green.berry_operator` builds B(k,e) without a matrix, out of
  inverse Green's functions, so its adjoint, and its Hermitian part, are not available. A value
  of a state does not need it, since Re<w|B|w> is <w|(B+B^dagger)/2|w>, and the projection on a
  level takes the Hermitian part of the d x d matrix. Only the local weights of the LDOS,
  Re[conj(w_a) (B w)_a] on each orbital a, see the non-Hermitian part.
