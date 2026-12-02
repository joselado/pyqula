# Paired parton trial states of the bosonic FCI: assessed, not built

This file records the assessment of 2 December 2026 of Lotrič and Simon,
"Paired Parton Trial States for the Superfluid-Fractional Chern Insulator
Transition", arXiv:2504.20139, Phys. Rev. Lett. 136, 096601. The question was
whether its method belongs in pyqula. The decision of the maintainer was to
record it and build nothing. The TeX of the paper and of its supplement was
read, not the HTML.

## What the paper does

The model is hard-core bosons at half filling of a $C=1$ band, on the
checkerboard and honeycomb lattices. The boson is split into two fermionic
partons, $b(\mathbf r)=f_1(\mathbf r)f_2(\mathbf r)$, which enforces the hard
core. Each parton sees $\pi$ flux per cell, so the parton cell is doubled and
every parton band is twofold degenerate by the projective translations. The
FCI is $(C_1^P,C_2^P)=(1,1)$ and the superfluid is $(1,-1)$, and the
transition is a gap closing of parton 2 at two or four momenta at once.

The trial state is a Pfaffian of a pairing function
$g_{\alpha\beta}(\mathbf x,\mathbf y)$, evaluated with both partons on the
sites of the bosons. Every entry of $g$ compatible with the doubled cell is
a variational parameter, 567 of them for 9 bosons on a $6\times3$ torus. The
energy $\langle H^B\rangle$ of the projected state is minimized by
variational Monte Carlo with Adam, with rank-2 Woodbury updates of the
Pfaffian, at a cost of $O(N^3)$ per step. The overlap with exact
diagonalization is 99% at the flat band and at least 91% across the
transition. The product of two Slater determinants, the state without
pairing, has a good energy in the FCI and a poor one in the superfluid, so
the anomalous correlator $\langle f_1f_2\rangle$ is what the paper adds.

## Why it is not built here

The method that gives these overlaps is a many-body sampler of a projected
wavefunction. pyqula has no Monte Carlo sampler and no exact diagonalization
to validate one, and the shape of the calculation is not the single-particle
or mean-field shape of the package.

The parts that do have the shape of pyqula are not predictive alone, by the
paper's own account:

- The parton BdG mean field with $\pi$ flux and its BdG Chern number,
  $C^{\rm BdG}=2(C_1^P+C_2^P)$ for decoupled partons, so 4 in the FCI and 0
  in the superfluid. The pieces for a given ansatz are in the package (a
  $\pi$-flux supercell with `add_periodic_peierls`, the two flavors as the
  two spins, the pairing $f_1f_2$ as an s-wave term), but it was not tried.
  Two points are unchecked: hoppings that differ for the two flavors,
  $t_{11}\neq t_{22}$, need spin-dependent hoppings, and the Chern number
  of the BdG bands was not tested on such a Hamiltonian.
- The self-consistent mean field of the supplement, section "Self-consistent
  mean-field", which minimizes $\langle H^B\rangle_{\rm MF}$ without the
  projection. At the mean-field level
  $\langle n_B\rangle=\langle n_1\rangle\langle n_2\rangle+|\Delta|^2$, a
  quarter of the bosons in the FCI without pairing, so the loop favours a
  large $|\Delta|$ even where the FCI is the ground state. Dividing by
  $\langle n_B\rangle$ gives a spurious first-order transition. The authors
  fix $|\Delta|=0.4$ by hand, the value that matches the VMC transition on
  the checkerboard model.
- The short-range $U(1)$ parton Hamiltonian of the supplement, section
  "Mean-field parton Hamiltonians for the paired state" (onsite pairing,
  hopping up to second neighbors, 20 parameters). It reproduces most of the
  energies, but its parameters are still fixed by the VMC energy of the
  projected state.

The parton code that exists, `spinon.SpinonHamiltonian`, has the $U(1)$
ansatz only. Its docstring states that a Nambu ansatz with the local
constraint is not built, so even the mean-field part would start from new
infrastructure.

## If it is picked up again

- The Julia code of the paper is public,
  https://github.com/tevz-lotric/VMCpartonTrialWF, but on 2 December 2026
  the repository had no license. It can serve as a benchmark; porting it
  needs the authors' permission.
- The natural home for the sampler is a many-body package, not pyqula. A
  pyqula piece would be the parton mean-field Hamiltonian that feeds the
  pairing function $g$, with its BdG Chern number as the diagnostic.
- The fermionic $\nu=1/3$ generalization has poor overlaps, by the paper's
  own conclusion, so the method is so far specific to the bosonic $\nu=1/2$
  state.
