# Composite fermions of a fractional Chern insulator: assessment and plan

This file records the assessment of 2 December 2026 of composite fermion
(CF) methods for the stability of fractional Chern insulators (FCI). The
request was Hu, Ran and Xiao, "Composite Fermion Theory of Fractional Chern
Insulator Stability", arXiv:2508.03915, Phys. Rev. Lett. 136, 066504. Three
more papers were read to see how such a method fits pyqula. The TeX of every
paper was read, not the HTML. The maintainer chose to build two methods in
order: the lattice flux attachment first, then the full-q CF Hamiltonian.

## What exists now: the lattice flux attachment

Built on 2 December 2026 in `compositefermion.py`, with
`h.get_composite_fermion_hamiltonian()`, `h.get_composite_fermion_gap()` and
`h.get_composite_fermion_hall()`. The flux attached per cell is
$-n_{\rm flux}n$ in the field of `add_periodic_peierls`, on a supercell of
$q$ cells along $a_2$, $q$ the denominator of $n$, and
$\sigma_{xy}=C/(1+n_{\rm flux}C)$. The sign comes from the Streda relation,
measured on the Haldane model: one flux quantum through a supercell moves
$C$ states below the gap of a band with the Chern number $C$ of
`h.get_chern()`. The tests (`tests/topology/test_composite_fermion.py`)
check the TKNN number of the filled composite fermion bands against the
Streda count on 24 cells, the mirror image, the Fermi level in the gap and
the Jain values. On 6 or 12 cells the Streda count fails at $\nu=2/3$,
because the edges of the gap of 0.2 move across zero energy with the extra
field.

Comparison with Lu and Santos, on their model with $\tau_1=-0.2$,
$\tau_2=0.1$, $\theta=-2\pi/3$ (in pyqula `tij=[1,-0.1,-0.1]` and
`add_haldane(0.1732)`, lower band $C=+1$). Their quoted gap of 10.53 meV is
the direct gap at K, $6\sqrt3\,0.2007\sin(2\pi/3)=1.806\,|t_0|$; the indirect
gap is 1.579.

- With the flux attached to the particles of the partially filled band
  (`filling=nu/2`, `nflux=2`), all nine Hall conductivities of their table
  come out: 1/3, 2/5, 3/7, 2/3, 3/5 and the fractal 1/5, 2/7, 7/9, 4/5 with
  3/5, 3/7, 5/9, 3/5. The compressible fillings are 1/4, 1/2 and 3/4, as in
  their figure. At $\nu=1/3$ the state goes from $C=1$ to $C=-2$ at
  $\tau_1\approx0.30$, their transition at the higher-order Van Hove
  singularity ($\tau_1=1/3$).
- Their choice is the flux on all the electrons, the density $2-\nu_h$ of
  the two-band model: the text says so, and their closed form at
  $\nu_h=1/2$ has $\Phi=3\Phi_0$ per cell, which is $2(2-\nu_h)$. Done that
  way (the electron model, minus the conjugate of the hole model, at
  `filling=1-nu/2`, `nflux=2`), the table comes out except $\nu=4/5$ (2/5
  instead of 3/5), and there is no transition near $\tau_1=1/3$ at
  $\nu=1/3$. Other things fit this choice better: at $\nu=2/3$ the gap
  closes at $\tau_1=-0.70$ (theirs $-0.74$) and the switch to 1/3 is between
  $-0.06$ and $-0.02$ (theirs $-0.08$), and at $\tau_1=-0.22$ the gaps are
  0.47 at 2/3 and 0.38 at 1/3, the most prominent ones, as they report.
  With the flux on the holes the gaps at $\tau_1=-0.2$ are 1.68 at 1/3, 0.86
  at 2/5, 0.52 at 3/5 and 0.18 at 2/3; these are the same at nk=20 and
  nk=40 to 0.008.
- Neither choice gives the upper boundary at $\nu=2/3$, $\tau_1=0.84$: with
  the flux on the holes the state turns to 4/9 near $\tau_1=0.4$, with the
  flux on the electrons it stays 1/3 to $\tau_1=0.9$. Setting $\tau_2=0$
  does not change this.
- Their closed form at $\nu_h=1/2$, $\tau_2=0$, against the composite
  fermion Hamiltonian at flux 3 per cell (band edges on shifted 60 x 60
  meshes): equal at $\tau_1=0.3$, and the outer edges equal at $-0.2$ and
  0.1, but the inner edges differ by $0.6|\tau_1|$ there (lower band top
  $-0.479$ against $-0.6$ at $\tau_1=-0.2$). The phases of pyqula are the
  straight-line integral of a uniform field. Whether the difference is in
  their closed form or in the mapping of their model is not known; it
  may also be what moves the boundaries above.

## The four papers

- Lu and Santos, arXiv:2406.03530, Phys. Rev. Lett. 133, 186602. Chern-Simons
  flux attachment at mean-field level with uniform density. Each particle
  carries two flux quanta, so the tight-binding band becomes a Hofstadter
  problem with $\Phi/\Phi_0=2n$ per cell, $n$ the density per cell. An
  integer number of CF bands is filled, their TKNN Chern number is $C$, and
  $\sigma_{xy}=C/(2C+1)$ in units of $e^2/h$, from the K-matrix
  $K=\begin{pmatrix}-2p&1\\1&C\end{pmatrix}$ with $Q=(1,0)$. No loop and no
  fitted parameter. They treat a Haldane-like honeycomb model of tMoTe$_2$,
  $(t_0,t_1,t_2)=(-1,-0.2,0.1)$ in units of $|t_0|$, with the flux attached
  to the electrons of the particle-hole transformed model,
  $\Phi/\Phi_0=2(2-\nu_h)$. V(q) does not enter, so the method says which
  plateau appears and not how stable it is.
- Hu, Ran and Xiao, arXiv:2508.03915. The preferred-charge CF Hamiltonian,
  $H=\varepsilon_k+H_0^P$ with
  $H_0^P=-\frac{c^2}{2}\sum_qV_q\langle\psi_{k'},z_v'|\bar\varrho_{e,q}\otimes
  \bar\varrho_{v,q}+{\rm h.c.}|\psi_k,z_v\rangle$, $c^2=2s\nu$, in the space
  of the Bloch states of one band times the vortex lowest-Landau-level states
  on a torus. It is diagonalized once, without fit, and the residual
  interaction $H^P_{\rm int}$ is dropped. Its CF gap reproduces the ED phase
  diagram of tMoTe$_2$ in twist angle and dielectric constant.
- Hu, Xiao and Ran, arXiv:2312.00636, Phys. Rev. B 109, 245125. The
  construction behind the previous one: the magnetic Bloch states from
  Haldane-Rezayi theta functions, the counting of states, a Hartree-Fock
  version with Lagrange multipliers, and the hyperdeterminant projection to
  the electron wavefunction. The hyperdeterminant is needed only for the
  overlaps with ED, not for the CF bands or the CF gap.
- Shi, arXiv:2309.00299, Phys. Rev. Research 6, 023306. The small-q form
  $H=\varepsilon_k+\frac{1}{2m^*}({\rm tr}\,G_k+\Omega_k)+\frac{1}{2m^*}
  (2D-z_v)(2\bar D-\bar z_v)$ from an electron-vortex dipole model. It is
  formal for Chern bands: no model is solved and $m^*$ is free.

None of the four releases code.

## What each level needs, and what it costs

The lattice flux attachment needs only `add_periodic_peierls` on a
supercell: a flux $p/q$ per cell is the integer $p$ through $q$ cells, the
phase goes on every bond, longer neighbors included, and it multiplies
hoppings that are already complex.

The full-q Hamiltonian needs $\varepsilon_k$, $V_q$ and the projected form
factors $\langle u_{[k+q]}|e^{iq\cdot r}|u_k\rangle$ with $q$ also outside
the Brillouin zone. `bsetk/` already builds such form factors with a
screened $V_q$. Three statements are inferred from the papers and not stated
in them:

- the dimension is $\frac{2ps}{2ps+1}N_s^2$, split in blocks of $2psN_s$, one
  per CF momentum, so 27 blocks of 162 at $9\times9$ and $\nu=1/3$;
- the vortex matrix elements are phases fixed by the GMP algebra, so the
  bands need no theta functions;
- a tight-binding band works at all. Both papers treat only continuum
  models (tMoTe$_2$ and a mixed-Landau-level model).

The sum over $q$ is cut by the vortex Gaussian $e^{-(Gl_v)^2/4}$ with
$l_v^2=A_{\rm cell}/(2\pi c^2)$. At $c^2=2/3$ the first reciprocal shell keeps
a weight 0.07 on the triangular lattice and 0.10 on the square lattice. A
tight-binding model has point orbitals, so at that shell it lacks the
orbital form factor. This is the uncontrolled approximation of the full-q
method on a lattice band, at the 10% level.

## Tests without exact diagonalization

For the flux attachment:

- the spectrum repeats under $\Phi\to\Phi+6\Phi_0$ on the honeycomb with
  second neighbors, which fails if a phase on a longer bond is wrong;
- the Streda relation of each gap, against its TKNN number;
- the numbers of Lu and Santos: at $\nu_h=2/3$, $\sigma=2/3$ for
  $-0.74<\tau_1<-0.08$ and $1/3$ for $-0.08<\tau_1<0.84$, and the states
  1/5, 2/7, 7/9, 4/5 with $\sigma$ = 3/5, 3/7, 5/9, 3/5.

For the full-q Hamiltonian:

- the lowest Hofstadter band at low flux, as a Landau-level proxy, must give
  flat CF levels;
- a flat band that satisfies the trace condition must give an exactly flat
  lowest CF band;
- the CF bands repeat $2ps+1$ times inside the CF Brillouin zone.

The mixed-Landau-level model cannot be a reference yet: its prefactor is
$e^{-\pi/2}\sqrt{\pi}V_{10}$ in arXiv:2312.00636 and $e^{+\pi/2}$ in the
supplement of arXiv:2508.03915.

## Left out on purpose

- The small-q Hamiltonian. The regulator is fixed,
  $\lambda^2=(l_e^2+l_v^2)/4$, but its electron half is put in by hand, so
  the expansion is uncontrolled. The authors read $m^*$ from the full-q
  bands.
- The hyperdeterminant projection and the overlaps, which need Monte Carlo
  and ED.
- Murthy and Shankar, Phys. Rev. B 86, 195146, the source of the GMP
  expansion for Chern bands, and two stretches of arXiv:2312.00636 (the
  proof of the Jain limit) were not read.
