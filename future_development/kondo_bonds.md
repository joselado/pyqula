# Interactions between different cells: the Kondo bonds and the range of the shells

This file records the work of 14 November 2026. The maintainer asked that
the Kondo lattice mean field, its spectral functions and its RPA work when
the Kondo interaction couples sites of different cells, and that the same
holds everywhere else it is relevant, the electronic mean fields included.

## What exists now

Before this, `KondoLatticeHamiltonian` had one Kondo pair per moment, the
moment and the conduction electron of its own site, and `J` was one number.
Now the coupling is a set of Kondo bonds. A bond `(c, m, R, J_b)` couples
the moment `m` of the cell 0 to the conduction site `c` of the cell `R`, and
is decoupled on its own, with the field
$V_b=-(J_b/2)\sum_a\langle c^\dagger_{c,R,a}f_{m,0,a}\rangle$, the term
$V_bf^\dagger_{m,0}c_{c,R}+\mathrm{h.c.}$ and the constant
$2|V_b|^2/J_b$. The multiplier $\lambda$ stays one per moment.

- `J` is a number (the onsite model, bit for bit the numbers of the code
  before, checked on the chain and on the honeycomb lattice) or a function
  `J(rc, rm)` of the position of the conduction site and of the site of the
  moment, with `rcut` (5.0 for a periodic system, every pair for a finite
  one, as for `Vr`). The function does not have to be symmetric, and bonds
  with $J_b=0$ are dropped. The choice of one keyword over `J1/J2/J3` was
  Fable's: `J1` already means a Heisenberg exchange in the electronic mean
  field, and a number is the function that is nonzero at zero distance.
- `h2.kondo_bonds` lists the bonds, sorted by moment and then by distance,
  and `h2.hybridization` has one field per bond in that order, so its
  shape is one per moment for a number `J`. The seed `mf=(V, lam)` takes
  one V per bond and one lam per moment, or a number for all.
- `_kondo_pairs` stays one per moment: the tip of the cotunneling spectrum,
  the composite fermion and the moment susceptibility are at one site.
  Everything that depends on the bonds is read from the Hamiltonian.
- `kondotk.pairs.scale_hybridization` multiplies every element between a c
  and an f orbital in every direction. Before, it scaled only the intracell
  block of each pair, which would have left an inter-cell bond unscaled.
- The `J=` of `get_composite_spectral_function` and `get_cotunneling_didv`
  takes the same number or function and uses the onsite bond of the moment
  (`pairs.onsite_coupling`); a moment with no onsite coupling raises, and
  `J=None` works for any coupling. The cotunneling amplitude now reads V
  from the matrix element, as the composite amplitude already did, instead
  of indexing `h.hybridization` by position, which would have taken the
  wrong bond.

## Conventions

The matrix `m[d]` of a Hamiltonian couples the orbital `i` of the cell 0 to
the orbital `j` of the cell `d`, and `get_density_matrix` returns
`dm[d][i,j]` $=\langle c^\dagger_{i,0}c_{j,d}\rangle$. So the bond of the
cell `R` is the element `[f, c]` of `m[R]`, its conjugate the element
`[c, f]` of `m[-R]`, and its order parameter the element `[c, f]` of
`dm[-R]`. The Fock term of `densitydensity.get_mf_normal` reads the bond
of `v[d][i,j]` from `dm[-d][j,i]` the same way.

The convergence check of V is now relative to the largest field of all the
bonds, not to each field. A bond whose field vanishes by symmetry (the
first-neighbor bond of a particle-hole symmetric chain with an onsite V)
sits at roundoff, where its own relative change is of order one and would
never converge. A trajectory where every V decays to the trivial solution
together still has a constant residual, which was the reason for the
relative check. For one moment per cell, or a uniform cell, nothing moves;
a non-uniform cell can now stop a few iterations earlier, at the same
tolerance.

Changed on 15 November 2026 (the eighth sweep, `bug_audit_8.md`): with a global residual a
small but genuine field converged only to `maxerror` times the largest field, so each field is
again measured relative to its own size, with a floor that the maintainer chose: a field is
measured against at least a tenth of the largest field, so a field zero by symmetry, or one
smaller than a tenth of the largest, counts as converged once it moves by less than
`maxerror/10` times the largest field. The total energy of the loop is the grand potential at
the smearing T, and the loop stores its T and k-mesh on the result.

## What was measured

`tests/kondolattice/test_kondolattice_bonds.py`, 14 tests, about 25 s:

- A function that is J at zero distance gives the onsite numbers to 1e-12.
- A moment coupled only to the conduction site of the cell R = +1, -1 or
  +2 is the onsite model with the conduction sites relabeled: V, lam, n_f
  and the energy agree to 1e-8, and A_cc, A_FF, g_F and the RPA
  susceptibility of the moments agree to 1e-7, also with
  `hybridization_scale=1.5`. This is what pins R against -R.
- A chain with three bonds of different couplings (onsite 0.8, 1.4 to the
  right, 0.5 to the left), with real fields, and the half-filled chain
  coupled to its neighbors only, with the imaginary fields of the guide:
  every field is the order parameter of the Bloch matrix written by hand
  from the definitions, to 1e-6, and the grand potential of that matrix
  with the constant of each bond is stationary in the real and imaginary
  part of every field (first derivative below 1e-4, second above 1e-2).
  The second chain is what tells V from conj(V) at R != 0.
- The half-filled chain with an onsite (4) and a first-neighbor (0.5)
  coupling, where the neighbor fields vanish by symmetry and decay from a
  seed of 1: the loop stops, with the onsite field of the onsite model and
  the neighbor fields at 6e-7 for `maxerror=1e-5`, a value set by the
  tolerance. It takes 1098 iterations against 35 with a seed of 0 on the
  neighbors; the slow part is lam, which the seed pushes off its
  particle-hole symmetric value and which relaxes with its T-scaled step.
- The chain with onsite and first-neighbor couplings in its primitive cell
  and in a cell of two sites: every bond field, lam and the energy per site
  agree to 1e-7, the local A_cc folds, and the sum of the moment
  susceptibility of the doubled cell gives the primitive one at q=0 and at
  the zone boundary, to 1e-7.
- A finite chain of six sites with onsite and first-neighbor bonds, all
  inside the one cell, against the eigenstates of the whole cluster.

The existing Kondo, tunneling and kernel Chern tests (144, with 10 skipped
by their parametrization) pass unchanged.

Physics found on the way, now in the guide with a figure: on the
half-filled chain with the coupling only to the two neighbors (J=2 each),
the loop gives $V_{\pm1}=\mp0.498i$, so $V(k)=0.995\sin k$, odd in k. It
opens a gap of 1.99 where the conduction band crosses the f-level, at
$k=\pm\pi/2$, and vanishes at $k=0$ and $\pi$, where the f-level stays at
the chemical potential: no full gap. This state needs an odd seed,
`mf=([1j,-1j],[0.0])`. A real symmetric seed (an even V(k), which vanishes at
the crossing) stays in the even solution $V_{\pm1}=0.389$, a saddle whose energy
is 0.19t higher, -1.312 against -1.503 (`bug_audit_18.md`, `guide3-1`).

## The form factor, the fixed chemical potential and the width (11 December 2026)

A calculation of an open Kondo chain whose moments couple only to the two
neighboring conduction sites, with opposite signs and with holes, needed
three things that the bonds above do not give. The maintainer chose the
three options from a pick list on 11 December 2026.

What was measured first, with independent bonds on an open chain of 10
pairs ($J=2$ on each neighbor bond, $T=0.01$). The two fields of a moment
are independent, with a ratio between $-0.35$ and $-2.9$ along the chain,
so the loop does not hold the odd combination: an odd and an even seed end
in the same state. `filling` cannot dope a finite chain: 0.5, 0.475 and
0.45 give the same state, since the chemical potential of the bands
without hybridization is pinned at the flat f level. And at half filling
the field of the end bonds goes to zero.

- **`form_factor=`** of the loop, a function $\phi(r_c,r_m)$. Each moment
  is coupled to one orbital $\psi_m=\sum_b\phi_bc_b$, as an f orbital with
  hoppings $\propto\phi_b$ gives after the Schrieffer-Wolff transformation
  (the p-wave Kondo chain of Alexandrov and Coleman, arXiv:1403.6819, is
  $\psi_m=c_{m+1}-c_{m-1}$). One field per moment,
  $V_m=-(J_m/2)\sum_b\phi^*_b\sum_s\langle c^\dagger_bf_m\rangle$, the
  hopping $V_m\phi_b$ on each bond and the constant $2|V_m|^2/J_m$. `J`
  is then the coupling of the channel, a number or a function read at the
  site of the moment. The scale of $\phi$ counts, since the coupling
  between two sites is $J\phi^*\phi'$. `h2.kondo_form_factor` holds
  $\phi_b$ in the order of `h2.kondo_bonds`, and `h2.hybridization` one
  field per moment. A number `J` without a form factor is the same loop as
  before, to the last digit (1.338448 on the chain with both).
- **`fermi=`** of the loop, a chemical potential held fixed, in place of
  the one of `filling`. The pick list said `mu=`, and the package refuses
  that name for a fixed chemical potential (`scftk/oldnames.py`), so it is
  `fermi=`. The f level follows it through $\lambda$, so it moves the
  conduction band alone. `h2.conduction_occupation` counts the conduction
  electrons of each site.
- **`gamma_c=`, `gamma_f=`** of `get_composite_spectral_function`, a width
  of the orbitals, $G=[z-H(k)+i\Gamma]^{-1}$, from the modes of the
  non-Hermitian matrix (`pairs.open_components`). Not in the loop.
- **The composite fermion of the channel.** With a form factor the
  amplitude of `J=` is $4V_m^*/(3J_m)$ with the field and the coupling of
  the channel (`pairs.pair_hybridization` projects the bond elements on
  $\phi$), and the relation of the equation of motion is
  $G_{cc}=g_c+g_c|\phi(k)|^2(3J'/2)^2G_{FF}g_c$.

What was measured with them. The loop against the gap equation of the
channel at half filling,
$1/J'=\frac1{N_k}\sum_k|\phi(k)|^2/\sqrt{(\epsilon_k/2)^2+V^2|\phi(k)|^2}$:
1.177292 against 1.177342 for the p-wave chain at $J'=1.5$, $T=0.002$,
`nk=400`, the difference being the temperature. The relation of the
equation of motion holds to $10^{-10}$, and the Green functions with a
width agree with the inverse of the matrix to $10^{-13}$. On the open
p-wave chain of 10 sites ($J'=1.5$, $T=0.01$) the field of the two end
moments is zero at half filling and at `fermi=-0.6` (9.17 conduction
electrons), so the end moment is a free spin and its composite fermion has
no weight. Inside the chain $V$ is 1.14 to 1.38 and the weight
$|4V/3J|^2$ is 0.26 to 0.38. The end moment is screened at a lower
temperature (end $V=0.15$ at $T=0.002$) or with twice the coupling on the
two ends ($V=1.16$, weight 0.07). Since the loop is at the smearing $T$,
this is the mean-field version of a Kondo temperature of the end moment
below $T$; it is physics of the model, and a reader of a spectrum has to
know which of the two cases the loop is in.

At weak coupling the finite chain is in another regime, measured at
$J'=0.285$ (the 73 meV over 256 meV of the calculation that asked for
this, with $\phi=\pm1/\sqrt2$). The levels of the open chain of 10 sites
are 0.55 apart around zero, more than the Kondo scale. The loop then
gives a field on some moments only: at $T=0.005$ and half filling
$V=0.165$ on the second moment from each end and zero on the others, and
at `fermi=-0.3` (9.03 conduction electrons) $V=0.166$ there and 0.074 on
the two central moments. More moments get a field as $T$ goes down
(0.02 to 0.09 at $T=0.001$). At $T=0.02$ with `fermi=0` and at
`fermi=-0.45` for every $T$ tried the loop did not converge in $10^5$
iterations with `mix=0.3`; the cause was not searched. So at these
parameters the mean field of the finite chain is a set of moments that
are screened one by one, the answer depends on the smearing, and a
spectrum from it has to be read with that in mind. This was a probe of a
few minutes, not a study.

Tests: `tests/kondolattice/test_kondolattice_form_factor.py` (the gap
equation and the grand potential, the equation of motion of the channel,
the derivative of the grand potential with `fermi` against the number of
electrons on a doped open chain, the width against the inverse of the
matrix). The guide has the section "Kondo coupling with a form factor" on
the pseudofermion page, with a figure, and the example is
`examples/kondolattice/pwave_open_chain`.

## The composite fermion of a site and the held number of electrons (11 December 2026)

The maintainer asked for three of the items that were left: the composite
fermion with bonds, doping by electron number, and the notebook. The
design of the held number was Fable's decision; each commit was read by a
second agent that had the code and not the conclusion, and its findings
were repaired before the commit of the documentation.

**The composite fermion of a site.** With independent bonds, `J=` of
`get_composite_spectral_function` gives the composite of the conduction
site $c$ of the pair, $F_c=\tfrac23\sum_b(J_b/J_c)(\vec\sigma\cdot\vec
S_{m_b})c$, the bonds that touch $c$ weighted by their couplings, and $c$
couples to it with $v=3J_c/4$. In the mean field
$vF_c=\sum_mH(k)[c,f_m]f_m$, read from the Bloch matrix, so the Bloch phase
of every bond enters by itself. A per-bond spectrum would add nothing (the
same curve times $|z_b|^2$), and a composite of the moment, the sum of its
fields, vanishes on the odd chain of the guide. The equation of motion
fixes only the product $vF_c$, so the norm is a convention. The first
version took $J_c=\sum_bJ_b$, and the review showed that it made the weight
depend on bonds that do nothing: on the half-filled chain with onsite
$J=4$ and a neighbor coupling $J_n$ whose field vanishes by symmetry, the
integral of $A_{FF}$ at $k=0.2$ was 0.391 at $J_n=0$, 0.250 at 0.5, 0.695
at $-0.5$, 15642 at $-1.99$ and a ValueError at $-2$. It is now
$J_c=(\sum_bJ_b^2)^{1/2}$, which is $J$ for one bond and does not depend on
the signs: 0.391, 0.379, 0.379, 0.262 and 0.261, exactly
$16/(16+2J_n^2)$ times the onsite weight, with $A_{cc}$ unchanged. For a
single bond with $J<0$ the norm is $|J|$, so $F$ and $cF$ change sign
against the code before; a negative onsite $J$ gives $V=0$ in the loop
anyway. With `h.kondo_bonds` the bonds of a site are those of the loop (a
number `J` raises if one of them is not onsite, a function `J` that is zero
on a bond of the loop raises); the test on nonzero c-f elements is kept for
a Hamiltonian built by hand. The index of `"FF"` and `"cF"` is a conduction
site, and the object is the part of the Green function of that electron
that goes through the moments (its T-matrix); a tip above a moment sees
$f$, so `J=None` or the tunneling spectrum is the one for it. The
cotunneling amplitude still takes the onsite bond, since the tip's virtual
tunneling into the moment does not fix the conduction orbital of a bond.

What was measured. On a chain with $J_{+1}=2.4$ and $J_{-1}=1.6$ and no
onsite coupling the loop gives $V_{-1}=0.100i$ and $V_{+1}=-0.984i$. On a
cell of two sites with couplings that depend on the moment and are
asymmetric in $R$, random complex fields, two bonds with zero field in one
direction only, widths, `hybridization_scale=1.5` and a Zeeman field along
$z$ and $xz$, $cc$, $FF$, $cF$, $Fc$ and $g_F$ agree with the inverse of
$z-H(k)+i\Gamma$, with $v$ written by hand, to $8\times10^{-13}$. The onsite
and form-factor numbers agree with the code before to $2\times10^{-15}$.
Ten mutants (R against $-R$, the moment against the site, J at $+d$, the
conj, a factor 2, the sign, the old norm, the sum of $|J_b|$, a zero-field
bond dropped, no conj on $F^\dagger$) all fail the tests
(`tests/kondolattice/test_composite_fermion_bonds.py`). Not run: $J=$ with
bonds in 2D and 3D, and cells with several conduction sites there.

**The held number of conduction electrons.** `conduction_electrons=` of
the loop holds the number of conduction electrons per unit cell (of the
whole system if it is finite) and finds the chemical potential. The f
fermions are not counted, since the constraint holds one on every moment.
For the fields $V$ of one iteration the Hamiltonian is a free one, so the
$\lambda_m$ and $\mu$ are the maximum of the concave function
$G=\Omega_{\rm band}-Q\sum_m\lambda_m+\mu N$, whose gradient is the
occupations minus their targets and whose Hessian is the static response
of the occupations. A damped Newton iteration finds them for every $V$, and
$V$ alone is iterated, so every iterate holds the number. This is a
gradient descent of the free energy at fixed number in $V$, and an outer
search over `fermi=` runs was not built: $N(\mu)$ of the converged states
has two values in places, the loop at a fixed $\mu$ does not converge at
some $\mu$, and it would cost 10 or more loops where this costs 0.5 to 3.
The result carries `h2.fermi` and `h2.conduction_electrons`, and the total
energy is the free energy $\Omega+\mu N$. It refuses `fermi=` together
with it, $T\le0$ and a number outside the reachable range.

What was measured. The state is the one of `fermi=` at the $\mu$ found:
$\mu$ to $6\times10^{-12}$ and $V$ to $5\times10^{-10}$ at `tol=1e-9` on the
open p-wave chain of 6 moments ($J'=1.5$, $T=0.02$), and to the tolerance
on chains of 10 and 40 moments, a chain with `nk=150`, a square lattice
with a tilted field and a honeycomb 2x2 cell. Seeded with the held state
the `fermi=` loop stops at iteration 0. $dF/dN=-1.325430$ against
$\mu=-1.325416$ on the periodic chain. The gradient and the Hessian agree
with finite differences to $10^{-8}$, also with Kramers pairs and a
degenerate flat block. The time is 0.5 to 3 times that of one loop at a
fixed $\mu$ (228 against 1236 iterations and 0.60 s against 1.09 s on 6
moments, 166 against 930 iterations and 10.2 s against 4.5 s on 40).

Three findings. On the weak chain of 10 moments ($J'=0.285$, $T=0.02$)
the fields live at 9 and 9.5 electrons ($V=0.156$ on the second moment from
each end) and all decay to zero at 8 and 10; this decay is why `fermi=0`
at $T=0.02$ and `fermi=-0.45` did not converge in the section above (max
$|V|$ of $10^{-22}$ after 1000 iterations, a relative residual of order
one). On the chain of 6 moments $\mu$ goes down with the number between
3.9 and 4.02 electrons ($-1.385$, $-1.410$ at 4.0, $-1.428$). The held
state at 4 electrons (end field 0.173) is a minimum of the free energy at
fixed number (Hessian in the fields 0.068 to 1.10), while `fermi=-1.4100`
gives 4.07 electrons with no end field and a lower grand potential (6.16643
against 6.16740); in a lattice this is phase separation, and the held
state is the solution constrained to the cell. And on the periodic chain
(onsite $J=3$, $T=0.02$, 0.7 electrons) $\mu$ grows with the number, but
the `fermi=` loop at that $\mu$ does not converge in 10000 iterations: the
held state is a fixed point of it, and the loop leaves it and cycles with
$n_f$ off by 0.15 to 0.4, from the relaxation of $\lambda$. The oscillation
recorded for a $\mu$ re-solved at every iteration was not reproduced: an
emulation converged slowly, in 1600 to 2800 iterations.

The review of the held number found no wrong number, and six fixes went
into one commit. The first one is $\mu$ inside a gap. On a finite system a
whole number of electrons puts $\mu$ in a gap of the levels, where the
count changes only by tails of order $e^{-\Delta/T}$, so it is held to tol
in a whole window of $\mu$. On the open chain of 6 moments (onsite $J=3$,
6 electrons) the seeds $\lambda=0,\pm1$ gave $\mu=0,\pm0.057$ at $T=0.02$
and $0,\pm0.348$ at $T=0.005$ (tol $10^{-6}$). Now, once the multipliers
hold the occupations, $\mu$ is placed at the exact root of the count at
fixed $\lambda$, with no new diagonalization. The count is the whole number
of levels below $\mu$ plus the tail of the particles above minus the tail
of the holes below, and the two tails are balanced through their
logarithms, so nothing underflows. The spread over the three seeds is
then $6\times10^{-11}$ and $1.6\times10^{-9}$ at $T=0.02$ and $0.005$
(tol $10^{-6}$), and below $4\times10^{-11}$ at tol $10^{-8}$, in the
middle of the gap. What is left is the error of the occupations, below
$10^{-2}$ tol, which moves the levels.

One case still depends on the path of the search. A free moment, whose
field has decayed to zero, has its level pinned at $\mu$, and the two move
together across a gap of the other levels, fixed only by the tails. On
the open p-wave chain of 10 at 8 electrons and $T=2\times10^{-4}$ three
seeds give $\mu$ within $3\times10^{-8}$, and a different order of the
Newton steps moved it by $10^{-5}$. An exact placement needs a rule for
which moments count as free. It was not built in that commit, and the
second review below built it.

The other fixes. The docstrings no longer say that the loop at `fermi=`
gives the held state wherever $\mu$ grows with the number, since on the
periodic chain above it does not converge. The Hessian of the multipliers
is built only at an accepted point that is not converged, and the Bloch
matrices go through in chunks: 7.7 s to 4.7 s for an open p-wave chain of
40 moments, 8.2 s to 7.4 s for a $2\times2$ square cell with 400 k-points,
148 s to 99 s for a $4\times4$ cell, where 171 Hessians became 106 and
still take most of the time. Keeping the Hessian from one iteration of the
loop to the next gave 145 s to 39 s on the $4\times4$ cell, but it moved
the free-moment $\mu$ above by $10^{-5}$, so it was left out. A Newton
search that cannot hold the occupations now stops the loop with the
reason `held_by="multipliers"`, and the message names the cap of Newton
steps, $T$ against the level spacing and the seed. The test adds the
periodic chain (the count from the bands of the returned Hamiltonian, and
$dF/dN=\mu$ to $10^{-4}$, measured $1.4\times10^{-5}$) and the same $\mu$
from two seeds of $\lambda$ inside the gap, which the code before the fix
fails ($0.324$). The loops at `filling=` and `fermi=` are unchanged to the
last digit.

**The second review of the held number.** A second agent read the commit
of the exact $\mu$ and the one of the count per moment, with the code and
not the conclusion. It found one wrong number, with free moments, and
holes in the tests. The fixes went into one commit.

The wrong number. When every field of a moment vanishes, its f level
decouples, sits at $\mu$ and holds one fermion at any $\mu$. Inside a gap
of the other levels $\mu$ and that level move together, the function of
the multipliers changes along that direction only by the tails, and the
search stops where it starts. On the open chain of 6 with 6 electrons and
every field zero (tol $10^{-8}$) the seeds $\lambda=\pm1$ gave
$\mu=\pm0.0028$ at $T=0.02$, $\pm0.330$ at $T=0.005$ and $\mp0.275$ at
$T=2\times10^{-4}$, all returned as converged, where the solution is
$\mu=0$. The exact root at fixed $\lambda$ does not help, since the level
of the free moment is in that count. Now the placement takes the levels of
the free moments out of the count: $\mu$ is the exact root of the count of
the other levels, with one fermion per free moment taken out of the number,
and the $\lambda$ of the free moments go to the exact root of their own
count at that $\mu$, which is $\lambda=\mu$, or the balance of the two
tails for a level split by a Zeeman field.

The criterion of a free moment has two steps. A moment is tried as free
when its largest hopping $|V_b\phi_b|$ is zero or below $\sqrt{\epsilon}$
times the largest one of all the moments, with $\epsilon=10^{-2}$ tol the
tolerance of the search, since a hopping $V$ to a level at a distance $d$
moves a weight $(V/d)^2$ in and out of the moment. The placement is then
kept only when the occupations are held to $\epsilon$ at the new point
with the fields as they are, and otherwise the code does what it did
before. A threshold on $V$ alone does not know $d$, and the test on the
occupations is the one that matters. A rule on the eigenvectors alone was
measured and dropped: with a level of the rest within $10^{-12}$ of the
free level the diagonalization mixes the two, even for a field that is
exactly zero. The change is in the placement and not in the Newton search,
so a case without a free moment runs the same statements as before.

What was measured. The chain of 6 with every field zero gives $\mu=0$ to
$2\times10^{-16}$ from the seeds $\lambda=0,\pm1$ at the three temperatures, and
with a Zeeman field of 0.2 on every site too, where it gave $\pm0.072$
with $\lambda-\mu=\pm0.018$. The unseeded chain of 6 at 4 electrons gives
$-0.84601$, the middle of the gap of the bare chain, where it gave
$-1.0000$, and an unseeded periodic chain gives the $\mu$ of the bare band
to 13 digits with the mesh in one piece or in pieces. On the open p-wave
chain of 10 at 8 electrons and $T=2\times10^{-4}$ the end fields decay to
$4\times10^{-9}$ at tol $10^{-8}$ ($4\times10^{-7}$ and $4\times10^{-6}$
at tol $10^{-6}$ and $10^{-5}$), the placement is kept, and three seeds
give $\mu=-1.0989178359249$ with the same 13 digits, where they gave
$-1.08727734$ with a spread of $10^{-8}$; the three tols agree to
$6\times10^{-11}$. Against the commit before, 12 cases at `filling=` and
`fermi=` are the same to the last bit. Of 40 held cases seeded with a
field, 37 are the same to the last bit, also the ones where the placement
was tried and dropped. The other 3 are open p-wave chains of 6 with
decayed end fields ($4\times10^{-9}$ and $10^{-8}$), where it was kept,
and $\mu$ moves by $4\times10^{-12}$ or less.

What is left of it. For a small field that is not zero the exact solution
is another point of the gap, the one at which the weights that the field
moves in and out of the moment balance. It is not the limit of zero field,
and it is fixed by terms of order $V^2$, which the search resolves only
far above its tolerance. With the end fields of that chain set by hand and
$\epsilon=10^{-10}$, a field of $10^{-7}$ or less is placed as free
(spread of $10^{-15}$ over three seeds), and fields of $10^{-6}$,
$10^{-5}$, $10^{-4}$, $10^{-3}$ and $10^{-2}$ give a spread of 0.1 (the
gap is 0.14), 0.08, $9\times10^{-4}$, $2\times10^{-6}$ and
$2\times10^{-9}$, as before the fix. A field in that window that does not
decay needs fine tuning. A decaying one stops at about 0.4 tol
($4\times10^{-9}$ to $4\times10^{-5}$ for tol $10^{-8}$ to $10^{-4}$), so
the weight that it moves grows as tol squared and $\epsilon$ as tol, and
the room shrinks for a loose tol. At the last search of the loop the
error of the occupations at the placed point is $10^{-12}$ against
$\epsilon=10^{-10}$ at tol $10^{-8}$, $5\times10^{-10}$ to
$5\times10^{-9}$ against $10^{-7}$ at tol $10^{-5}$ (mix 0.3 to 0.03), and
$4\times10^{-9}$ against $10^{-6}$ at tol $10^{-4}$, and three seeds agree
to $10^{-12}$ or better in all of them. At tol $10^{-3}$ it is
$1.2\times10^{-5}$ against $10^{-5}$, the placement is dropped, and $\mu$
is $-1.0872773$, the point of the search.

The $\lambda$ of free moments split by a Zeeman field far above $T$ are
fixed one by one only inside the window of the splitting. The placement
moves them by one common shift, so $\mu$ is the same from every seed and
each $\lambda$ follows its seed: on the chain of 6 with every field zero
and a Zeeman field of 0.2, a seed of $\lambda$ that is not uniform leaves
$\lambda-\mu$ up to 0.17 at $T=2\times10^{-4}$, with one fermion on every
moment.

The other fixes. A search that runs out of steps is now judged by its own
error, the error of the occupations that it reached: below tol the loop
goes on, and at tol or above the loop stops with `held_by="multipliers"`.
The message prints that error (`multipliers_error`) and no longer the
residual of the loop, which could be below tol. On that exit $\mu$ is
still placed at the exact root of the count. The docstrings say that a
number of electrons whole to $10^{-12}$ is taken as whole, and that a
number off by $\delta$ has $\mu$ about $T\ln(g/\delta)$ from the edge of
the gap, so $\mu$ as a function of the number is a step at low $T$.

The tests. The gap test was particle-hole symmetric at a temperature where
the tails do not underflow, so a placement from the nearest level alone
and one without the logarithms passed it. It is replaced by a plaquette
with 2 electrons at $T=10^{-4}$, whose gap has four states below and two
above: $\mu$ is $(T/2)\ln2$ above the middle, held to $10^{-9}$ (measured
$10^{-14}$). Four tests are new: a periodic insulator with the mesh in one
piece and in pieces (a placement from the first piece alone gives 0.0911
in place of 0.0379), the free chain of 6 from two seeds, the Hessian
against finite differences of the gradient (bound $10^{-6}$, measured
$3\times10^{-9}$ with a row of $\mu$ of 1.2 to 7.0), and a search capped
at one step, which must be refused with `held_by="multipliers"`. Of 19
mutants, 18 fail the file: the count
(nearest level, no logarithms, a tail twice, no placement), the pieces of
the mesh (three), the Hessian (the row of $\mu$ dropped, the $\mu\mu$
term times 2, a sign, the diagonal), the free placement (never tried,
$\lambda$ not moved or moved with $\mu$ alone, the number not reduced) and
the refusal (three). One survives, the free placement kept without the
test of the occupations: no test has a moment that is tried and dropped,
and the occupations of such a state are still inside the tol of the loop,
which stops on a larger error. The file takes 28 s on one thread from a
cold start, most of it compilation, and 7 s after it.

Tests: `tests/kondolattice/test_kondolattice_conduction_electrons.py`.
The guide has the held number in the section "Kondo coupling with a form
factor" and the composite of a site in "Kondo coupling between different
sites", and the notebook `14_kondo_lattice.ipynb` has the section "Doping
an open Kondo chain with a form factor": at half filling of the open
p-wave chain of 10 sites ($J'=1.5$, $T=0.01$) the composite fermion has no
weight on the free end moments and a gap of $\pm0.16$; with one hole
$\mu=-0.680$, the hole spreads (0.91 to 0.87 conduction electrons per
site), and a resonance at the chemical potential holds it, with a weight
of 0.09 next to the ends to 0.22 in the center.

## What is left

- The width of the orbitals is not in the loop. A width of the f orbital
  in the self-consistency would need the occupations from the Green
  function of the open system, and it competes with the Kondo field. Not
  built; the maintainer chose the width in the spectrum alone.
- The `fermi=` loop relaxes $\lambda$ with its T-scaled step and does not
  converge at some $\mu$ (the periodic chain above, `fermi=-1.5` on the
  chain of 6 moments, where a mode odd under the mirror grows). The Newton
  search of the held number, on $\lambda$ alone at a fixed $\mu$, would
  cure it. Not built.
- The chemical potential of a held number with a free moment inside a gap
  is fixed since the second review above. What is left is a moment with a
  small field that does not decay and moves a weight above the tolerance
  of the search: inside a gap at low $T$ its $\mu$ depends on the seed, up
  to the width of the gap. A search that resolves terms of order $V^2$
  would need a tolerance far below the one of the loop. A decaying field
  is in that window when tol is loose ($10^{-3}$ on the open p-wave chain
  of 10). Not built.
- The $\lambda$ of each free moment split by a Zeeman field far above $T$
  follows its seed inside the window of the splitting; only their common
  shift is placed. A placement of each one needs the levels of each
  moment told apart when they are degenerate. Not built.
- No test has a moment that is tried as free and dropped, so the test of
  the occupations after the free placement is not pinned (one mutant
  survives).
- `filling=` is ignored next to `fermi=` and next to
  `conduction_electrons=`, without a notice.
- The moment susceptibility and the cotunneling spectrum take a mean field
  with a form factor as it is, through its Bloch Hamiltonian, but no test
  pins them on such a state. The cotunneling amplitude of the f channel
  uses the field of the channel; a tip that tunnels into one conduction
  site and into the channel of a neighboring moment (the interference of
  $c_i$ with $\psi_m$) is not built.
- The Kondo-Heisenberg model is still out of scope, as before.

## The electronic side: the third shell was dropped on small cells

The same day the electronic and spinon routes were checked with
interactions that reach two and three cells, against the same system in a
supercell (scripts kept in the session, not in the repository). Vr and Jr
passed everywhere: `specialhopping.distance_cut_interaction` sizes the
number of cells from the distance. The shells V1/V2/V3 and J1/J2/J3 did
not. Their dense builders called `g.get_hamiltonian(is_multicell=True,
mgenerator=...)` without `nc`, so the multicell builder took its default
`nc=2` and built only the cells two lattice vectors away. Every pair of a
shell further away was dropped, with no warning. On the one-site chain
that is the whole third shell; on a rectangular cell with $a_2=5$ too; and
on the square lattice in the skewed basis $a_2+3a_1$ half of every shell,
V1 included. The square, triangular, honeycomb and kagome lattices and
the chain supercells were complete.

Every route that takes the shells had it, and in each one the V3 or J3
result was exactly the result without that term:

- the mean field: exact diagonalization (spinless 0.24 per site off, the
  spinful VJinteraction 0.98 for V3 and 1.7e-2 for J3), the triangle
  integration, jax, the dense KPM route (the sparse KPM route was right),
  the BdG pairing with an attractive V3;
- the density RPA (`chitk/densitychi.py`), the spin RPA of the pair basis
  (with J3 dropped, `h.V` was onsite only, so the site vertex was used
  without a word), the Bethe-Salpeter density interaction;
- the spinon mean field, bond and Hartree-Fock decoupling, and its RPA.

The six builders (`densitydensity.Vinteraction`, the dense KPM route,
`spinspin._build_v` and `_build_density_v`, `densitychi`, and
`bsetk.interaction.density_interaction`) now go through one function,
`specialhopping.shell_interaction`, which evaluates the shells on every
cell that can hold a pair of the farthest shell with a nonzero coupling
(`specialhopping.cells_within`). The range is set per lattice direction,
the extent of the cell plus the distance in units of the spacing of the
lattice planes, so a long thin supercell does not pay its long side along
the short one. On every geometry where the old builder was complete the
two give the same matrices, and the new one is not slower: 0.008 s
against 2.1 s on a 40 x 1 square stripe (11 directions in both), 0.013 s
against 0.028 s on a 6 x 6 honeycomb supercell, the same on the cubic
lattice and on a slab of six layers. On the one-site chain it adds the two
directions of the third shell.

`tests/scf/test_shell_range.py` (18 tests, about 25 s) holds the shells
against the KD-tree builder of the sparse mean field on seven geometries
(the skewed and rectangular cells included), V3 on the chain against its
cell of three sites, and V3 or J3 against the same coupling given as Vr or
Jr in each route above; all 18 fail on the code before the repair, with a
wrong number. Checked by hand after it and not kept as tests: the magnon
bands of `method="rpa"`, `"pair"` and `"tdhf"`, `get_spinchi_ladder`, the
KPM route of VJinteraction and a 2D rectangular cell, where J3 or V3 now
gives exactly what Jr or Vr gives (1.9e-8 on the 2D cell) and differs from
the run without it. The Goldstone check of the spin RPA is not a test of
the range: it held with J3 dropped too, since the dropped state is
consistent.

Not reached: qtci, a Neel state and a supercell at nonzero Q. Left at
first, since they are neither a mean field nor an RPA: the classical
spin, lattice-gas and Ising models (`add_heisenberg`, `add_interaction`)
took a callable coupling through `get_hamiltonian(tij=Jij)`, whose
single-cell storage in 1D and 2D keeps only the neighboring cells, so a
coupling two cells away on a small cell was dropped there too; a list of
couplings goes through the multicell builder with a range set by the
number of shells and is complete.

Repaired on 15 November 2026, on a design chosen by a Fable agent: a
callable `Jij(r1,r2)` goes through `specialhopping.distance_cut_interaction`,
as the Vr of the mean field, with a new `rcut=None` (every pair of a finite
system, 5.0 for a periodic one) on the three methods, through one helper,
`specialhopping.folded_interaction`, which returns the couplings folded at
k=0. The old builder also made the pairs of a large cell depend on where a
site sits in it (the 3x3 block of cells is not centered on the site), so
the change of range is not a loss: the pairs beyond 5.0 that it kept on a
large cell were not a physical set. Nothing in the package passed a plain
callable. The route is stricter, since a coupling that is not reciprocal,
real and finite raises. `tests/classicalspin/test_coupling_range.py` (10
tests) holds, on the three models, a function against the same shells as a
list on the one-site chain, the energy per site of an alternating state in a
cell of two and of six sites, a uniform local energy on a 6x6 or 4x4 cell,
and every pair of a finite chain; all 10 fail on the code before. The same
night a `HoppingGenerator` (`specialhopping.NNG` and the others), which in 1D
and 2D also landed in the single-cell storage, took the same route:
`specialhopping.generator_within` evaluates its matrix generator on every
cell that holds a pair within `rcut` and drops the pairs beyond it; three
more tests hold `NNG(g,[0,J2])` against the list on the one-site chain, and
the couplings of the finite ladder of
`examples/classicalspin/modulated_ladder` are unchanged. The hoppings built
with `mgenerator` and the default `nc=2`, and more generally with a
function on the single-cell storage, were checked the same night and do
drop couplings on small cells; that is recorded, with a measurement and the
options, in `hopping_range.md`.
