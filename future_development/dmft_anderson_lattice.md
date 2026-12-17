# Dynamical mean-field theory for the Anderson lattice: the plan

Written on 12 December 2026. Nothing of this is built and it is not scheduled: the plan
is kept as a record, for the day the method is wanted. It is the plan that an implementer
follows, stage by stage, with the test that closes each stage.

## What is asked, and what we answer

The slave-rotor mean field of `AndersonLatticeHamiltonian` gives the heavy band and the
Hubbard bands together, but three things are missing and stay missing after every repair
that was tried (`anderson_lattice.md`, "What is left"): the width and the shift of the
Hubbard bands, the Hubbard bands as seen by the conduction electron, and the weight
between the quasiparticle and the Hubbard band. All three are in the frequency dependence
of the local self-energy of the f orbital. Single-site dynamical mean-field theory (DMFT)
is the method that keeps exactly this, a self-energy Sigma(w) that is local and fully
dynamical. With the solver chosen below, the Hubbard bands in the conduction electron,
their shift and the weight next to the quasiparticle are what we expect it to repair.
The width of the Hubbard bands is the weak point of that solver, and stage 0 measures
whether it is repaired or not.

Two targets were named:

- the infinite system, with the momentum-resolved spectral function A(k, w): the heavy
  fermion gap together with the lower and upper Hubbard bands, also away from half filling;
- a finite system, such as an open chain of 10 cells: the electron and the spin spectral
  function in real space.

The question was which one is the easiest. The answer is the first one, and the reason
is the impurity solver and not the lattice. The lattice step is the same code for both:

    G(k, w) = [ (w + i eta) - H0(k) - Sigma(w) ]^-1 ,
    G_ii(w) = 1/Nk sum_k G_ii(k, w) ,
    Delta_i(w) = w + i eta - e_i - Sigma_i(w) - 1/G_ii(w) ,

with H0 the non-interacting Hamiltonian of the conduction and the f orbitals, Sigma
diagonal and nonzero only on the f orbitals, e_i the onsite energy of the f orbital i in
H0, and Delta_i the hybridization function, the bath that the orbital i sees. A finite
system is the same formula with no k sum and one impurity per f orbital. What differs is
the bath:

- In the infinite system Delta_i(w) is a continuum. This is the problem that the numerical
  renormalization group (NRG) solves, and the NRG is the solver of the published DMFT
  studies of the doped periodic Anderson model (arXiv:cond-mat/0001357,
  arXiv:cond-mat/0603544, arXiv:1208.5349). There is one impurity per inequivalent f
  orbital. In two dimensions there is no exact method for A(k, w) of the infinite doped
  system to compete with; in one dimension dynamical DMRG gives it (arXiv:2203.14433), and
  that is the comparison of stage 2.
- In an isolated finite system Delta_i(w) is a set of poles, about as many as the system
  has orbitals. The impurity problem of one f orbital of a chain of 10 cells has a bath of
  19 levels or more, so it is as large as the chain itself, and the chain itself is solved
  exactly by matrix-product states (the tables of `anderson_lattice.md`). DMFT buys nothing
  there. It becomes meaningful only when the finite system sits on a substrate, which gives
  every level a width and makes the bath a continuum again.
- The spin spectral function is the hardest of the three. The local one, chi_ii(w), is an
  impurity quantity, but it needs a bosonic operator in the solver. The one between two
  sites, chi_ij(w), needs the vertex corrections of a Bethe-Salpeter equation, and a
  bubble of two DMFT Green functions is not a controlled substitute for it.

So the order of the plan is: the impurity solver, the infinite system, then the finite
system on a substrate as a small step on top, and the spin response is left out with the
reason written down.

## The impurity solver: the NRG of dmrgpy

dmrgpy already has what is needed, in pure NumPy with no matrix-product backend:

- `wilsonchain.wilson_chain(n, Lambda, band, dos=, z=, mesh=)`: the Wilson chain of a bath
  with an arbitrary density of states, with the twist z of the discretization;
- `nrgspectral.fermion_impurity_shell(E, F, ops=, mu=)` and
  `nrgspectral.dense_cluster_blocks(H, cup, cdn, v=)`: an impurity given by its
  eigenstates, one level or a small cluster with one hybridizing orbital;
- `nrgspectral.spectral_poles(start, eps, t, keep=, T=)`: the poles of the spectral function
  of every operator of the shell, with the complete basis of discarded states and the full
  density matrix (arXiv:cond-mat/0607497), at T = 0 and T > 0, with the sum rule exact;
- `nrgspectral.broaden` and `nrgspectral.curve`: the logarithmic broadening and the
  thermal one.

Its tests hold one Anderson level against dense diagonalization to 1e-11 and the unitary
limit A(0) = 1/(pi Gamma) to 1e-4 at `keep=600`. The cost recorded there is 7 to 11 s per
twist at `keep=1000` for a cluster of six orbitals, so one level is seconds per twist.

Why not another solver. Each one was weighed against what stopped the dynamical slave
rotor (`anderson_lattice.md`, "The dynamical slave rotor, tried and not built"): real
frequencies, Im Sigma <= 0 when the bath has a pole at the hybridization gap, causality
away from half filling, and a Kondo scale of order 0.01. The reasons below come from the
abstracts of an arXiv search and from what is generally known, not from papers read in
full, so no paper is cited for them.

- Exact diagonalization with a discrete bath: the spectrum of a bath of about 10 levels is
  a set of poles, so Sigma(w) is a set of spikes that needs a filter, and a small Kondo
  scale needs more levels than a Lanczos code holds. It is the natural solver only for the
  isolated finite system, where it is not needed.
- Matrix-product solvers: baths of tens of levels and a dynamical correlator per
  iteration. One orbital of a chain of 6 took 8.5 minutes in the run of
  `anderson_lattice.md`.
- Iterated perturbation theory: cheap and on the real axis, but away from half filling it
  is an interpolation, and its low-energy scale is not the Kondo one.
- Quantum Monte Carlo: imaginary time, so the Hubbard bands come from an analytic
  continuation, and no code is installed.

What the NRG does not give. The logarithmic mesh resolves an energy w with a width
proportional to w, so the Hubbard bands at U/2 come out broadened by a fraction of U/2.
Their position and weight are right, and their internal structure is lost. The
self-energy route below reduces this, since the lattice Green function is built again from
Sigma, but it does not remove it. This limit is stated in the documentation of the
feature.

dmrgpy is an optional dependency, imported inside the solver, as `pyqula2dmrgpy.py`
already does. The NRG is not ported into pyqula: one source for it.

## Stage 0: the impurity, from Delta(w) to Sigma(w)

A function, in a new subpackage `src/pyqula/dmfttk/`, file `nrgimpurity.py`:

    impurity_self_energy(ws, Delta, ed, U, T=0.0, nz=4, Lambda=2.0, keep=1000, ...)
        -> Sigma(ws), G(ws), n

for the impurity ed n + U n_up n_dn with the retarded hybridization function Delta on the
grid ws, measured from the chemical potential. For the lattice convention
ef n + (U/2)(n - 1)^2 of `AndersonLatticeHamiltonian`, which is
(ef - U/2) n + U n_up n_dn up to a constant, ed = ef - U/2 - mu. So the H0 of the lattice
step carries ef - U/2 on the f orbital, and Sigma holds the Hartree term U n/2, which
cancels it at half filling.

Before any code: fetch the TeX of arXiv:cond-mat/9804224 (the self-energy from a ratio of
correlators), of arXiv:cond-mat/0701105 (the review, the section on DMFT and on the
discretization of a hybridization function that is not flat) and of
arXiv:cond-mat/0001357 (the periodic Anderson model, how the gap and the pole of the bath
are treated), and re-derive every prefactor. Not the HTML. Every paper named in this plan
is known so far from its abstract only; what the steps below say about them is to be
checked there, and a step that the TeX contradicts is changed and the change recorded.

The steps:

1. The bath. Gamma(w) = -Im Delta(w) >= 0, its weight W = int Gamma dw / pi, the normalized
   density of states Gamma/(pi W), and the first hopping tD = sqrt(W). The chain comes from
   `wilson_chain(..., dos=, z=)` and goes to `spectral_poles` with the hoppings
   `[tD, t...]`, the way `impurity_poles` does it for the flat band. On `mesh="mean"` the
   impurity sees the low-energy density of states divided by A_Lambda, and `mesh="zp"` is
   for the flat band only. Whether the factor A_Lambda on tD^2 is enough for a structured
   bath is measured by gate 1. If it is not, the discretization of arXiv:0902.3124 is the
   repair.
2. The pole of the bath. In a Kondo insulator G_ii is real in the gap and crosses zero, so
   Delta_i has a pole there, at the Fermi level in the symmetric case. A logarithmic mesh
   has no interval for a weight at w = 0 inside a gap. So Delta is split as
   a/(w - e_p) + a smooth part, the level e_p becomes a second orbital of the impurity
   cluster (`dense_cluster_blocks` with `v` on the f orbital), and the smooth part goes to
   the Wilson chain, which stops at the scale of the gap edge. In the doped metal Gamma(0)
   is finite and the pole is a peak of finite width away from the Fermi level. Then the
   peak can stay in the mesh, and gate 3 says whether it has to be split off there too.
   This is the point where the dynamical slave rotor failed, so it gets a second read by
   Fable.
3. The operators. Three spectra per run: of d_up, of q = d_up n_dn, and of d_up + q. The
   cross spectral function is A_F = (A_{d+q} - A_d - A_q)/2, real in the real gauge. The
   blocks of the three operators between the four states of the level are written by hand.
   The anticommutator of q is n_dn, which is not a multiple of the identity, so its `norm`
   is `None`, and the sum rule of A_F is the integral <n_dn>.
4. The self-energy. A_d and A_F are averaged over nz twists and broadened with the same
   kernel, G and F follow by Kramers-Kronig, and Sigma(w) = U F(w)/G(w), which holds the
   Hartree term. The ratio cancels most of the broadening error
   (arXiv:cond-mat/9804224).

Gates of stage 0, each one a test in `tests/dmft/` with `pytest.importorskip("dmrgpy")`,
on short chains so that each one runs in seconds:

1. U = 0 with a structured bath (a semicircle, and a band with a gap): the broadened
   spectrum of d equals -Im 1/(w - ed - Delta(w))/pi, to the tolerance that the broadening
   allows. This measures the discretization alone. Sigma = U F/G vanishes at U = 0
   whatever the code does, so it is not asserted.
2. The Hartree term at a small U and away from half filling: Re Sigma at large |w| is
   U n/2, with n the occupation that the same run gives. And the atomic limit,
   Delta -> 0: the two poles at ed and ed + U with the weights 1 - n/2 and n/2.
3. Causality: Im Sigma(w) <= 0 on the whole grid, for a flat bath, for a bath with a gap
   and a pole at the Fermi level, for a bath with a pole away from it, and away from half
   filling. This is the gate that the dynamical slave rotor did not pass.
4. The Fermi liquid at T = 0 in a metallic bath: Im Sigma(0) = 0 and
   A(0) = 1/(pi Gamma(0)), the Friedel sum rule.

Stage 0 ends with two measurements.

- The cost, the seconds per impurity at the `keep` and `nz` that pass the gates.
- The width of a Hubbard peak. One level in a flat bath at U of 10 to 20 Gamma has
  Hubbard peaks of half width 2 Gamma (`anderson_lattice.md`, "The factor 2 of the width
  and the position of the Hubbard peaks"). The width from Sigma is recorded against nz and
  the broadening b. If it does not converge to 2 Gamma at an nz that the loop can afford,
  this file says so, and the width and the top edge of the Hubbard band are taken out of
  what the method is expected to repair. The Hubbard bands in the conduction electron,
  their position and the weight next to the quasiparticle stay.

## Stage 1: the lattice step

File `dmfttk/lattice.py`. The input is the non-interacting Hamiltonian, the list of
correlated orbitals and Sigma on the grid. The output is G_ii(w) and Delta_i(w) per
correlated orbital, and A(k, w) on a k-path.

- One spin block, a paramagnet. A Hamiltonian with a spin-mixing term, with Nambu or
  non-Hermitian is refused through the guards of `check.py` (load `error-conventions`).
- The k sum uses `hk_matrix_batch` and a stacked inversion per frequency. This is the
  expensive step for a large cell, the number of k times the number of frequencies
  inversions.
- The grid is linear over the bands and logarithmic around the Fermi level, down to the
  temperature or the smallest scale of the NRG, since the heavy band is sharp exactly
  where a linear grid is coarse.
- eta and nk are tied: the k sum is converged only when the level spacing of the mesh is
  below eta plus |Im Sigma|. Near the Fermi level of a metal Im Sigma goes to zero, so the
  heavy band needs the finest mesh. The record states which nk converged at which eta.
- Every f orbital of the cell is its own impurity unless `equivalent=` ties them.
- The engine is general, any Hamiltonian with a Hubbard U on a set of orbitals. Only the
  Anderson lattice gets a public method, since a formalism is exposed on demand.

Gate: at Sigma = 0 the local spectral function is that of `get_dos` and A(k, w) has its
maxima on `get_bands`, and Im Delta <= 0.

## Stage 2: the loop and the infinite system

File `src/pyqula/dmft.py` composes the two stages; the public entry is a method of
`AndersonLatticeHamiltonian` with the keywords of its mean field (U, V, ef, tff, rcut,
fermi, electrons, T, nk) and it returns an object with Sigma(w) per orbital, the grid, the
chemical potential, n_f and n_c, the quasiparticle weight Z = 1/(1 - dRe Sigma/dw) at
w = 0, and methods for A(k, w) on a k-path and for the local spectral function, each one
resolved in c and f.

- The loop mixes Sigma linearly and stops on the largest change of Sigma relative to its
  own size, not on an absolute tolerance.
- `fermi=` is built first, the chemical potential held. `electrons=` comes after it, as an
  update of mu between iterations, and it is gated on the same answer as `fermi=` at the
  mu it finds. The Kondo loop showed that a chemical potential searched at every iteration
  next to another slow variable oscillates.
- A loop that does not converge raises `MeanFieldConvergenceError`.

Gates of stage 2:

1. U = 0 away from half filling: the G of the impurity, from the discretized bath, equals
   the lattice G_ii that the bath was made from. This closes the loop of the
   discretization and can fail.
2. The Hubbard model on the Bethe lattice, with the engine and the self-consistency
   Delta = t^2 G: the Mott transition of the NRG, U_c2 = 1.47 W (arXiv:cond-mat/9902290,
   the number to be read from the TeX). This is the benchmark against published numbers.
   No open-source DMFT code is installed here, so there is no code to run against, and the
   record says so.
3. The periodic Anderson model at the parameters of arXiv:cond-mat/0001357: the gap at
   half filling, and a low-energy scale that falls when the conduction band is depleted.
4. Sum rules: the integral of A_ff is 1 per orbital and spin, and n_f from the lattice
   equals n_f of the impurity.
5. Luttinger: in the metal at T = 0, Im Sigma(0) = 0 and the Fermi surface is the large
   one, it counts the conduction and the f electrons.

The measurement that says what the method is worth in one dimension, not a gate: the
chain with the onsite hybridization V = 1 at U = 3 and 5, at half filling and with a small
hole doping, against the middle orbital of the open chain of 12 of `anderson_lattice.md`
("The dispersive Hubbard band, tried and not built"): the top edge, the centroid, the
width and the median of the removal weight. The slave rotor is the third column. What to
expect: the centroid should improve, since it is local, and the weight between the
quasiparticle and the Hubbard band should appear; the width and the top edge only if the
measurement of stage 0 allowed it. This table is the decision point: if single-site DMFT
is not closer to the exact chain than the slave rotor, stages 3 and 4 are not built and
the table is the record. The dispersion of the
Hubbard band in k comes only from the lattice Green function, with no momentum dependence
of Sigma, which in one dimension is uncontrolled. The doped chain of arXiv:2203.14433
(dynamical DMRG, A(k, w) with the in-gap mode) is the picture to compare with.

The record of this stage goes into this file: what converged, at which nk, eta, Lambda,
keep and nz, and the table above with its three columns.

## Stage 3: the finite system on a substrate

The same loop at `dimensionality = 0`, one impurity per f orbital, built only if stage 2
passes its gates.

- A width of the conduction orbitals is required, `gamma_c > 0`, the flat bath of
  `rotor_spectral_function`. Without it the call is refused with a message that says why:
  the bath is a set of poles, the impurity is as large as the system, and exact
  diagonalization or matrix-product states are the tool.
- The cost is N impurities per iteration, which is why the seconds per impurity of stage 0
  matter.
- What is known about its accuracy: on a ring of 6 sites DMFT is quantitative except when
  the coupling to the leads is weak and the connectivity is low (arXiv:1309.3477), and on a
  chain with two correlated sites it agrees with DMRG in some regimes and fails in others
  (arXiv:1204.5111). A chain with a small gamma_c is the weak-coupling and low-connectivity
  case. So the check is the open chain against its matrix-product spectrum broadened by the
  same gamma_c, site by site, and the record says at which gamma_c the two agree.

## Not planned: the spin spectral function

- chi_ii(w), the local one, needs the dynamical correlator of S^z_i in the NRG, with
  commutator weights. The spectra of `nrgspectral` are those of fermionic operators, and
  `nrgthermo` has the static susceptibilities of a Kondo impurity only. This is a request
  to dmrgpy, and it is not started from here.
- chi_ij(w) between two sites needs the local irreducible vertex and a Bethe-Salpeter
  equation. The NRG does not give the vertex in practice.
- For a finite chain the spin spectrum from matrix-product states is exact and already
  runs, and `get_moment_spinchi` is the cheap picture with its known factor 2.

## Stage 4: the documentation

Only after the gates of stage 2: the five surfaces of the `new-feature` skill, with
`user-guide-voice` loaded first. The page states the two limits in specific terms, the
broadening of the Hubbard bands by the logarithmic mesh and the missing momentum
dependence of Sigma.

## How the work is run

- Stages 0 to 3 are executed by Opus, one agent per stage, each with its own run name.
- A second agent that did not write the code reads each stage, with the code and not the
  conclusion. It is Fable for stage 0 (the pole of the bath, the sign of Im Sigma, the
  prefactors of the ratio) and for the comparison of stage 2, and Opus for the rest.
- The NRG needs dmrgpy, which the run machine of the tests does not have. Where these runs
  go is the first thing to settle before stage 0 starts.
- A stage is not started before the gates of the one before pass. A gate that fails after
  one honest repair stops the work and is written here, as the dynamical slave rotor was.
- The tests are the gates of stages 0 and 2 on their cheapest case. The whole of
  `tests/dmft` stays under two minutes.

## What was not verified when this plan was written

- No paper was read in full. The ids were checked against arXiv, the content is from
  abstracts.
- Nothing was run. The cost per impurity is taken from the timings of a six-orbital
  cluster in the records of dmrgpy.
- Three things that the plan uses were not tried in dmrgpy: a structured or gapped `dos=`
  in `wilson_chain` together with `spectral_poles`, an operator with `norm=None` for the
  cross spectral function, and a bath level as a second orbital of the cluster.
- The cluster NRG of dmrgpy is recent, and its capability table still marks a part of the
  NRG as experimental.
