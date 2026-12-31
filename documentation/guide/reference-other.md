# Other classes

## Heterostructure functions and methods

### HT.get_dc_current()
Compute the time-averaged (DC) current through a two-terminal junction at a
bias voltage $V$, with the Floquet-Keldysh formalism. The leads can be
normal or superconducting, also with the pairing on the bonds, and the
junction is built with `heterostructures.build(h1,h2)`, with or without a
central region, or with `h.get_central_heterostructure()`. With superconducting leads this includes
multiple Andreev reflection. See [Quantum transport](transport.md).

Arguments:

- voltage: bias voltage $eV$

Optional arguments:

- nmax=6, nmax_max=None: initial and maximal number of Floquet sidebands. The
  number grows until the current converges to `tol`; a warning is printed
  if `nmax_max` is reached first. The default maximum is 40 at zero
  temperature. At a finite temperature it is larger for a small voltage, so
  that the sidebands reach the thermal quasiparticles above the gap
- tol=1e-3: relative tolerance on the current
- temperature=0.: temperature of the leads
- delta=None: broadening, by default `HT.delta`. It must be much smaller
  than the smallest superconducting gap

Returns the DC current

### HT.get_iv_curve()
`HT.get_dc_current()` for an array of voltages.

Arguments:

- voltages: array of bias voltages

Returns an array of DC currents

### HT.didv_curve() / lp.didv_curve()
The differential conductance $dI/dV$ for an array of energies, the same as
`[ht.didv(energy=e) for e in es]`. It is also available as
`didv(energies=...)`.

Arguments:

- energies: array of bias energies
- any keyword argument of `didv` (`method`, `delta`, `temp`, ...)
- nk=None: number of transverse momenta, for a junction between two 2D leads.
  The $dI/dV$ is the average over the momentum along the interface. By default
  the average is adaptive, with a relative error of 1e-2. With `nk` it is the
  mean over a uniform k-mesh

Returns an array of $dI/dV$ values

Note that `T` means different things on the two classes. On a
`Heterostructure`, `T` is the temperature. On a `LocalProbe`, `T` is the
transparency of the probe, the coupling between probe and sample, and the
temperature is `temp`. A `T=` or a `delta=` given to one call applies only to
that call. `HT.with_delta(delta)`, `lp.with_delta(delta)` and
`lp.with_coupling(T)` return a copy with a new broadening or coupling, to
use in several calls.

### HT.get_kappa()
Compute the exponent ratio $\kappa$, which tells single-particle tunneling
from Andreev reflection (also `LocalProbe.get_kappa()`, see
[Quantum transport](transport.md)).

Optional arguments:

- energy=0.0: energy at which $\kappa$ is computed (returns a number)
- energies: array of energies instead (returns an array); do not give both
- temp=0.: temperature. A finite value averages the conductances over the
  Fermi window
- T: coupling around which the exponent is computed. By default the coupling
  given to `HT.set_coupling(c)`, or 1e-2 if none was given
- delta: broadening. For a 1D lead on a 2D superconductor the default is the
  limit of a small broadening, and a `delta` given here is used as it is

Returns $\kappa$, a number or an array like `energies`

$\kappa$ is the exponent $d\log G/d\log T$ of the conductance with the
coupling $T$, divided by the same exponent with the pairing removed. It is
1 for single-particle tunneling, since $G\propto T$, and 2 for Andreev
reflection, since $G\propto T^2$. Inside a superconducting gap the
broadening `delta` of a `LocalProbe` acts as a finite quasiparticle
lifetime, and it gives a normal conductance $G_N\delta/\Delta$. The Andreev
conductance is $G_N^2/4$ in the tunneling limit, so the plateau at 2 needs
`delta` well below $\Delta G_N/4$ at the smallest coupling, for example
`delta=1e-10` for a gap of 0.1 down to `T=1e-3`. See
`examples/transport/localprobe_kappa_1D` and
`jupyter-notebooks/functionalities/quantum_transport/07_differential_decay_rate.ipynb`.

## SpinModel functions and methods

A `SpinModel` is a classical spin model with energy

$$E = \sum_i \vec b_i \cdot \vec S_i + \sum_{ij} \vec S_i \cdot J_{ij} \cdot \vec S_j ,$$

where $\vec S_i$ is a unit vector with angles $(\theta_i,\phi_i)$,
$\vec b_i$ a magnetic field, and $J_{ij}$ a $3\times3$ exchange tensor. See
[Classical spin models](classical-spins.md).

### sm.add_heisenberg()
Add exchange couplings between neighbor shells. Several calls add up.

Optional arguments:

- Jij=None: list of couplings of each shell, for example `[J1,J2,J3]` for
  first, second and third neighbors. It accepts everything that `tij` of
  `g.get_hamiltonian()` accepts, or a function `Jij(r1,r2)` of two
  positions; `None` is first neighbors with $J=1$
- Jm=[1.,1.,1.]: diagonal weights $(J_x,J_y,J_z)$ multiplying `Jij`; use
  different values for XXZ or Ising anisotropy
- rcut=None: for a function `Jij(r1,r2)` or a `HoppingGenerator`, every
  pair of sites up to this distance is coupled, the periodic images
  included, and none beyond it; `None` is every pair of a finite system and
  5.0 for a periodic one. A site is not coupled with itself, only with its
  periodic images. A list of shells reaches its last shell, and `rcut` with
  a list raises `TypeError`

Modifies `sm` in place, no return value

### sm.add_field()
Add the magnetic field term $\sum_i \vec b_i\cdot\vec S_i$. Several calls add up.

Arguments:

- v: the field, a 3-vector, the same on every site, for example `[0.,0.,1.]`,
  or one 3-vector per site

### sm.add_tensor() / sm.add_tensor_2d()
Add a general coupling tensor $J_{ij}$ given by a function
`fun(r1,r2) -> 3x3 matrix` (see `generating_functions` below).
`add_tensor` only couples sites inside the unit cell. `add_tensor_2d` also
sums the periodic images $i_a\mathbf a_1 + j_a\mathbf a_2$ with
$i_a,j_a$ in `[-ncells,ncells]`. A site is not coupled with itself, only with
its periodic images, so a coupling that is finite at zero distance gives no
onsite anisotropy.

With `vspiral` $=(v_0,v_1)$ the spins form a spiral: the spins of each image
are the ones of the cell, turned around $z$ by the angle
$\pi(v_0 i_a + v_1 j_a)$, counterclockwise when the angle is positive. With a
Dzyaloshinskii-Moriya coupling with $\vec D$ along $z$ the energies of $v$ and
$-v$ are different, and the sign of the best `vspiral` gives the chirality of
the spiral. In `h.generate_spin_spiral()` a positive wavevector turns the
spins clockwise, so the same spiral is `qspiral` $=-(v_0,v_1)/2$ there.

The spiral has the unit cell of the lattice only if the couplings do not change
when all the spins turn around $z$ from one cell to the next. This holds for a
Heisenberg or a `"ZZ"` exchange, for $\vec D$ along $z$ and for a field along
$z$. With $\vec D$ in the plane, an anisotropy in the plane or a field in the
plane it does not hold, and the call raises an error. In that case use a
supercell with the turning spins. All the couplings between cells take the same
`vspiral`, so add the exchange with `add_tensor_2d` too, and not with
`add_heisenberg`.

The energy sums $\vec S_i\cdot J_{ij}\vec S_j$ over both orders of each pair, so
`fun` can give each bond once, or in both orders with $J_{ji}=J_{ij}^T$.

Arguments:

- fun: coupling function, for example one from `generating_functions`

Optional arguments:

- cutoff=None: the largest distance between two coupled sites, so `fun`
  is called only on the pairs within it; `None` calls `fun` on every pair
- ncells=1: number of periodic images on each side, along each lattice
  vector (`add_tensor_2d` only)
- vspiral=[0.,0.]: angles by which the spins turn from one cell to the next
  along $\mathbf a_1$ and $\mathbf a_2$, in units of $\pi$ (`add_tensor_2d`
  only)

Modifies `sm` in place, no return value

### classicalspin.generating_functions()
Return a coupling function `fun(r1,r2) -> 3x3 matrix` of a common type, to
use with `add_tensor` and `add_tensor_2d`.

Optional arguments:

- name="Heisenberg": the type of coupling. `"Heisenberg"` is isotropic
  exchange. `"Linear"` is the tensor $J\,\hat r\hat r/r^3$, with $\hat r$ the
  bond direction. `"RKKYTI"` is the RKKY coupling on the surface of a
  topological insulator,
  $J(\tfrac32\hat r\hat r - 1)/r^3$. `"ZZ"` is Ising, only $S^z_i S^z_j$.
  `"XYZ"` is diagonal with weights `v`. `"DM"` is a Dzyaloshinskii-Moriya
  coupling $\vec D_{ij}\cdot(\vec S_i\times\vec S_j)$, with $\vec D_{ij}$ along $\mathbf r_{ij}\times\vec v$, so `v` plays the
  role of the direction of the intermediate ion (or a function of the bond
  vector)
- J=1.0: strength of the coupling
- v=[0.,0.,1.]: vector used by the type, or a function of the bond vector
- fc=None: function of the distance that multiplies the coupling. By default
  it keeps first neighbors only (`0.9 < d < 1.1`), and for `"Linear"` and
  `"RKKYTI"` it is 1 at every distance
- fdiff=lambda x,y: x-y: how the bond vector is computed from `(r1,r2)`
- fr=None: extra rotation matrix `fr(r1,r2)` applied to the coupling (by
  default the identity)

Returns the coupling function

### sm.minimize_energy()
Find the classical ground state, by minimizing $E$ over the directions
$(\theta_i,\phi_i)$ of all spins from several random starting points. Only
states with the periodicity of the unit cell are found, so a spiral needs a
supercell that fits it.

Optional arguments:

- theta0=None, phi0=None: starting angles. With `None` each try starts from
  random angles, which is what makes `tries` useful. With explicit arrays
  there is one starting point, so one minimization is enough. A collinear
  state can have no torque on the spins and still be a maximum of the energy,
  so the given spins are also slightly tilted, and the lower state is kept
- tries=None: number of minimizations; the one with the lowest energy is
  kept. With `None` it is 30, 10 if `calle` is given, and 1 if both
  starting angles are given
- calle=None: a function `calle(sm) -> float` added to the energy, for
  example a penalty that favors a texture. The state that is kept is the one
  with the lowest sum of the two
- verbose=True: if `False`, the minimum energy is not printed

Sets `sm.theta`, `sm.phi` and `sm.magnetization` to the best result, and
returns `(theta,phi)`

### sm.get_energy() / sm.energy()
The energy $E$ above for the current angles. Returns a number.

### sm.get_local_energy()
The energy of each site: its field term plus half of each exchange term
it belongs to. The values add up to `sm.get_energy()`.

Returns an array over sites

### sm.get_magnetization()
The Cartesian components of the spins,
$\vec S_i = (\sin\theta_i\cos\phi_i,\sin\theta_i\sin\phi_i,\cos\theta_i)$.

Returns `(mx,my,mz)`, arrays over sites

### align.most_perpendicular_vector() / align.most_perp_basis()
(`classicalspintk.align`) Find the direction most perpendicular to a set of
vectors, for example a magnetization, and rotate the vectors so that this
direction is the new $z$ axis. It is a rotation, so the angles between the
vectors and the chirality $\vec S_1\cdot(\vec S_2\times\vec S_3)$ stay the
same. The vectors are then mostly in the new $xy$ plane, which helps to plot
a skyrmion or a spiral as arrows in the plane. See
`examples/classicalspin/perpendicular/main.py`.

Returns the perpendicular unit vector, or (for `most_perp_basis`) the
vectors in the rotated basis

## spinwaves.SpinModel functions and methods

A `spinwaves.SpinModel` is a model of local moments for linear spin waves,

$$H=\frac{1}{2}\sum_{i\neq j}\mathbf S_i^T J_{ij}\mathbf S_j-\sum_i \mathbf h_i\cdot\mathbf S_i ,$$

with each bond counted once, $J>0$ antiferromagnetic and the spin length of
each site in `sm.spins`, 1 by default. It is built with
`sm = spinwaves.SpinModel(g)` on a geometry of any dimension. The Chern
number and the thermal Hall conductivity need a two-dimensional one. See
[Magnons](magnons.md#spin-waves-of-local-moments).

### sm.add_exchange()
Add an exchange coupling. Several calls add up.

Arguments:

- J: a function `J(r1,r2)` of the two positions that returns a number (a
  Heisenberg coupling) or a $3\times3$ tensor, with
  `J(r2,r1)` the transpose of `J(r1,r2)`

Optional arguments:

- rcut=None: every pair of sites up to this distance is coupled, the
  periodic images included; `None` is 3.0

Modifies `sm` in place, no return value

### sm.add_field()
Add the Zeeman term $-\mathbf h\cdot\mathbf S_i$. Several calls add up.

Arguments:

- h: a 3-vector, the same on every site, or one 3-vector per site

Modifies `sm` in place, no return value

### sm.get_magnon_energies()
Return the magnon energies at one momentum, from the linear spin waves
around a classical state.

Optional arguments:

- q=[0.,0.,0.]: the momentum, in units of the reciprocal lattice vectors
- directions=None: the classical state, one 3-vector for every site or one
  per site; `None` is along the field. It must be a stationary state, and
  the spin waves must have no zero mode, otherwise `ValueError` is raised

### sm.get_magnon_chern()
Return the Chern number of a group of magnon bands of the linear spin waves,
with the sign of `h.get_chern()`.

Optional arguments:

- directions=None: as in `sm.get_magnon_energies()`
- bands=(0,), nq=12, shift=(0.,0.), tol=1e-6, full_output=False: as in
  `h.get_magnon_chern()`

### sm.get_magnon_thermal_hall()
Return the thermal Hall conductivity $\kappa_{xy}$ of the magnons of the
linear spin waves, with $k_B=\hbar=1$ and per layer, from every magnon band.

Optional arguments:

- T=1.0: the temperatures, a number or a list
- directions=None: as in `sm.get_magnon_energies()`
- nq=24, shift=(0.,0.): the mesh of $\mathbf k$
- method="derivative": `"derivative"` for the curvature at each point of the
  mesh from the derivatives of the spin-wave Hamiltonian, or `"plaquette"` for
  the Berry fluxes of the plaquettes of the mesh, with an error of a few
  percent at `nq=24`
- tol=1e-6, full_output=False: as in `h.get_magnon_thermal_hall()`

## LatticeGas functions and methods

A `LatticeGas` is a classical lattice gas with occupations $n_i=0,1$ and
energy

$$E = \sum_i \mu_i n_i + \sum_{i\neq j} J_{ij} n_i n_j ,$$

where the sum runs over ordered pairs, so each bond counts twice. See
[Lattice gas models](lattice-gas.md).

### lg.add_interaction()
Add a density-density coupling $J_{ij}$ between neighbor shells. Several
calls add up.

Optional arguments:

- Jij: list of couplings of each shell, for example `[J1,J2,J3]`. A positive
  value is repulsive and a negative one attractive. It accepts everything
  that `tij` of `g.get_hamiltonian()` accepts, or a function `Jij(r1,r2)`
  of two positions
- rcut=None: for a function `Jij(r1,r2)` or a `HoppingGenerator`, every
  pair of sites up to this distance is coupled, the periodic images
  included, and none beyond it; `None` is every pair of a finite system and
  5.0 for a periodic one. A site is not coupled with itself, only with its
  periodic images. A list of shells reaches its last shell, and `rcut` with
  a list raises `TypeError`

Modifies `lg` in place, no return value

### lg.set_filling()
Replace the occupations `lg.den` by a random configuration with a given
filling, for example to start a new anneal.

Arguments:

- filling: fraction of occupied sites (rounded to an integer number of
  sites)

### lg.get_energy()
The energy $E$ above for the current occupations `lg.den`. Returns a
number.

### lg.optimize_energy()
Lower the energy with Metropolis moves at fixed filling. In each step one
to three random pairs of an occupied and an empty site are swapped. The
move is accepted if the energy does not increase, and with probability
$e^{-\Delta E/T}$ otherwise.

Optional arguments:

- temp=0.1: Metropolis temperature $T$. `temp=0` only accepts moves that
  do not increase the energy
- ntries=1e5: number of attempted swaps
- resync_every=1000: every how many attempts the energy is recomputed from
  scratch, to avoid accumulated rounding errors
- patience=None: if given, stop after this many attempts without a new
  lowest energy
- checkpoint_at=None: an integer or a list of integers; a copy of `lg.den`
  after that many attempts is stored in `lg.checkpoints`, a dictionary
  `step -> den`

Sets `lg.den` to the final configuration, and returns the energy after each
attempt

### lg.anneal()
Simulated annealing: `lg.optimize_energy()` at each temperature of a
decreasing list. The lowest-energy configuration of the whole schedule is
kept.

Optional arguments:

- temps=None: temperatures, from high to low; by default 10 temperatures
  on a geometric scale from 2.0 to 0.05
- ntries=1e4: attempts per temperature
- checkpoint_at=None: as in `lg.optimize_energy()`, but counted over the
  whole schedule
- any other keyword of `lg.optimize_energy()`, used at every temperature

Sets `lg.den` to the best configuration, and returns the energies of the
whole schedule

### lg.optimize_energy_multistart()
Run `nstart` independent optimizations from random configurations at the
current filling, and keep the lowest energy. This lowers the chance of
ending in a metastable state. The runs are parallel after
`parallel.set_cores()` (see [Parallelism](parallelism.md)).

Optional arguments:

- nstart=10: number of runs
- any other keyword of `lg.optimize_energy()` (`temp`, `ntries`,
  `patience`...), the same for every run

Sets `lg.den` to the best configuration, and returns its energy

### lg.optimize_grand_canonical()
Metropolis sampling in the grand-canonical ensemble. Single sites are
switched between occupied and empty, so the filling is not fixed and is set
by `lg.mu`, the onsite energy $\mu_i$, which is minus the chemical potential.
So set `lg.mu[:] = -mu` for a chemical potential `mu`. Use it to scan a phase diagram as a
function of the chemical potential, or to sample at a fixed temperature for
`latticegas.get_specific_heat()` and `get_susceptibility()`.

Optional arguments: the same as `lg.optimize_energy()` (`temp`, `ntries`,
`resync_every`, without `patience`), but the default is `temp=1.0`

Sets `lg.den` to the final configuration, and returns `(es, ns)`: the energy
and the number of occupied sites after each attempt

### latticegas.get_specific_heat() / latticegas.get_susceptibility()
Thermodynamic quantities from a trajectory sampled at a fixed temperature
$T$, by `lg.optimize_energy()` or `lg.optimize_grand_canonical()`.
`get_specific_heat(es, temp, burn=0.2)` gives the specific heat
$C=\mathrm{Var}(E)/T^2$ from the energies. `get_susceptibility(ns, temp,
burn=0.2)` gives the compressibility $-dN/d\mu=\mathrm{Var}(N)/T$ from the
number of particles, with $\mu$ the energy of a particle on a site as in $E$,
so a larger $\mu$ empties the sites. It only makes sense in the grand-canonical
case, where $N$ fluctuates. `burn` is the fraction at the start of the trajectory that
is thrown away as thermalization.

### lg.add_tensor()
Add a coupling $J_{ij}=\mathrm{fun}(\mathbf r_i,\mathbf r_j)$ between all
pairs of sites, for interactions beyond neighbor shells, for example a
screened or dipolar $1/r^n$ interaction. The energy sums both orders of each
pair, so it depends only on $J_{ij}+J_{ji}$, and `fun` can give each bond
once or in both orders. Only the pairs with exactly zero coupling are left
out.

Modifies `lg` in place, no return value

### lg.regroup()
Merge repeated pairs from several `add_interaction()` or `add_tensor()`
calls, summing their couplings. The energy does not change, only the
calculation gets faster.

Modifies `lg` in place, no return value

### lg.write() / lg.read()
Write the occupations `lg.den` to a text file, and read them back. `read()`
raises `ValueError` if the number of sites in the file is not `lg.nsites`.

Optional arguments:

- name="DENSITY.OUT": file name

### lg.get_local_energy() / lg.get_local_mu()
`get_local_energy()` gives the energy of each site,
$\mu_i n_i + \sum_j J_{ij} n_i n_j$; the values add up to `lg.get_energy()`.
`get_local_mu()` gives the energy cost of putting a particle on site $i$
with its neighbors as they are, $\mu_i+J_{ii}+2\sum_{k\neq i}J_{ik}n_k$,
where the 2 appears because the energy counts each pair from both of its
sites.

Optional arguments:

- normalize=False: divide the value of each site by the sum of its couplings

Returns an array over sites

### lg.get_correlator()
The density-density correlator of the current occupations, as a function of
the neighbor shell. It shows whether the ground state is ordered. `n=20` is
the number of shells, counted from the shortest distance between two sites of
the supercell; a supercell with fewer distances gives all of them.
`normalized=True` divides by the variance of the occupations.

Returns `(distances, correlators)`

### lg.get_structure_factor()
The structure factor of the current occupations,

$$S(\mathbf q)=\frac{1}{N}\left|\sum_i (n_i-\bar n)\, e^{-i\mathbf q\cdot \mathbf r_i}\right|^2 ,$$

computed on the real positions of the sites. The correlator gives the
length scale of the order, and $S(\mathbf q)$ gives its wavevector. Since
the mean occupation $\bar n$ is subtracted, $S(\mathbf q=0)=0$, so a peak at
another $\mathbf q$ signals order. This is the quantity measured in a
diffraction experiment.

Optional arguments:

- qpath=None: array of $\mathbf q$ vectors. By default a square grid of
  `nq`$\times$`nq` points between $-q_{max}$ and $q_{max}$
- nq=60: points per direction of the default grid
- qmax=None: size of the default grid; by default $2\pi/d$, with $d$ the
  first-neighbor distance

Returns `(qpath, sq)`, the $\mathbf q$ vectors and $S(\mathbf q)$


## LatticeIsing functions and methods

A `LatticeIsing` is a classical Ising model with spins $s_i=\pm1$ and
energy

$$E = -\sum_i b_i s_i - \sum_{i\neq j} J_{ij} s_i s_j ,$$

where the sum runs over ordered pairs, so each bond counts twice, which is
two times the usual convention. See [Ising models](ising.md).

### li.add_interaction()
Add an exchange $J_{ij}$ between neighbor shells. Several calls add up.

Optional arguments:

- Jij: list of couplings of each shell, for example `[J1,J2,J3]`. A
  positive value is ferromagnetic (note the opposite sign to
  `LatticeGas.add_interaction()`). It accepts everything that `tij` of
  `g.get_hamiltonian()` accepts, or a function `Jij(r1,r2)` of two
  positions
- rcut=None: for a function `Jij(r1,r2)` or a `HoppingGenerator`, every
  pair of sites up to this distance is coupled, the periodic images
  included, and none beyond it; `None` is every pair of a finite system and
  5.0 for a periodic one. A site is not coupled with itself, only with its
  periodic images. A list of shells reaches its last shell, and `rcut` with
  a list raises `TypeError`

Modifies `li` in place, no return value

### li.add_field()
Add a magnetic field $b_i$.

Arguments:

- h: a number (the same on every site) or an array with one value per site

Modifies `li` in place, no return value

### li.set_magnetization()
Replace the spins `li.s` by a random configuration with a given
magnetization.

Arguments:

- m=0.0: average magnetization, between -1 and 1 (rounded to an integer
  number of up spins)

### li.get_energy()
The energy $E$ above for the current spins `li.s`. Returns a number.

### li.get_magnetization()
The magnetization per site, $m=\frac{1}{N}\sum_i s_i$, between -1 and 1.

### li.optimize_energy()
Metropolis dynamics with single spin flips. In each step one random spin is
flipped. The flip is accepted if the energy does not increase, and with
probability $e^{-\Delta E/T}$ otherwise. The magnetization is not fixed.

Optional arguments:

- temp=1.0: Metropolis temperature $T$; `temp=0` only accepts flips that do
  not increase the energy
- ntries=1e5: number of attempted flips
- resync_every=1000: every how many attempts the energy is recomputed from
  scratch
- checkpoint_at=None: an integer or a list of integers; a copy of `li.s`
  after that many attempts is stored in `li.checkpoints`

There is no `patience` option, because the trajectory is meant for
`latticegas.get_specific_heat()` and `get_susceptibility()`, and stopping
early would bias them.

Sets `li.s` to the final configuration, and returns `(es, ms)`: the energy
and the total magnetization $\sum_i s_i$ after each attempt

### li.optimize_conserved()
Kawasaki dynamics: in each step a random up spin and a random down spin are
exchanged, so the magnetization is fixed. Raises `ValueError` if `li.s` does
not contain both up and down spins.

Optional arguments: the same as `li.optimize_energy()`, but with default
`temp=0.1`, and also:

- patience=None: if given, stop after this many attempts without a new
  lowest energy

Sets `li.s` to the final configuration, and returns the energy after each
attempt

### li.anneal()
Simulated annealing: `li.optimize_energy()` at each temperature of a
decreasing list, keeping the lowest-energy configuration of the whole
schedule.

Optional arguments:

- temps=None: temperatures from high to low; by default 10 temperatures on
  a geometric scale from 2.0 to 0.05
- ntries=1e4: attempts per temperature
- checkpoint_at=None: as in `li.optimize_energy()`, counted over the whole
  schedule
- any other keyword of `li.optimize_energy()`, used at every temperature

Sets `li.s` to the best configuration, and returns `(es, ms)` for the whole
schedule

### li.optimize_energy_multistart()
Run `nstart` independent optimizations from random spins with the current
magnetization, and keep the lowest energy. Parallel as in
`lg.optimize_energy_multistart()`.

Optional arguments:

- nstart=10: number of runs
- any other keyword of `li.optimize_energy()` (`temp`, `ntries`), the same
  for every run

Sets `li.s` to the best configuration, and returns its energy

### li.get_local_energy() / li.get_local_field()
`get_local_energy()` gives the energy of each site; the values add up to
`li.get_energy()`. `get_local_field()` gives the effective field on each
site, $h^{\mathrm{eff}}_i=b_i+2\sum_{k\neq i} J_{ik}s_k$, so that flipping $s_i$
costs exactly $2s_ih^{\mathrm{eff}}_i$.

Returns an array over sites

### li.get_correlator() / li.get_structure_factor()
The spin-spin correlator and the structure factor of the current spins
`li.s`. The arguments are the same as in `lg.get_correlator()` and
`lg.get_structure_factor()`.

### li.add_tensor() / li.regroup()
The same as `lg.add_tensor()` and `lg.regroup()`.

Modifies `li` in place, no return value

### li.write() / li.read()
Write the spins `li.s` to a text file, and read them back. `read()` takes
the sign of each value, so the spins are exactly $\pm1$, and raises
`ValueError` if the number of sites in the file is not `li.nsites`.

Optional arguments:

- name="SPIN.OUT": file name

## Ultracell functions and methods

An `Ultracell` is a supercell `hs` of a unit cell `h`, solved in the Bloch
states of `h` with energy up to `emax`, and built by
`u = h.get_ultracell(hs,emax=None)`. With `window=(emin,emax)` instead, the
states below `emin` are frozen: full, and with the period of the lattice. At a momentum $\mathbf k_S$ of the
supercell its matrix is

$$
H_{\mathbf q m,\mathbf q'm'} = \delta_{\mathbf q\mathbf q'}\,\delta_{mm'}\,
\varepsilon_m(\mathbf p_{\mathbf q})
+ \langle \mathbf p_{\mathbf q},m|\,\delta H\,|\mathbf p_{\mathbf q'},m'\rangle ,
$$

with $\mathbf p_{\mathbf q}$ the momenta of the unit cell that fold onto
$\mathbf k_S$ and $\delta H$ the modulation. See
[Long-range modulations](ultracell.md).

With the size of the supercell in place of `hs`, as `h.get_supercell()`
takes it, `u = h.get_ultracell([n1,n2],onsite=V,exchange=B,emax=...)`
builds the same ultracell from an onsite potential `V` and an exchange
field `B`, functions of the position as in `hs.add_onsite()` and
`hs.add_exchange()`. Only their Fourier components over the cells are kept,
and the supercell is never built. This ultracell has no `u.get_vev()` and
no `u.get_mean_field_hamiltonian()`.

### u.get_kdos_bands()
The unfolded spectral function along a k-path of the unit cell, per unit
cell. Without a modulation it is `h.get_kdos_bands()` of the unit cell.

Optional arguments:

- kpath: the k-path of the unit cell (generated if not given)
- energies, nk: energies and number of k-points
- delta=None: broadening, by default $0.01\,t$ with $t$ the largest hopping of
  the unit cell
- mode="ED": `"ED"` diagonalizes the ultracell, `"KPM"` uses the kernel
  polynomial method from the states of the momentum of the path, fast for
  an ultracell built from `onsite=` and `exchange=`
- scale=None: with `mode="KPM"`, a bound of the spectrum of the ultracell;
  `None` computes one. The peaks have the half width `delta` at the center of
  the energy range and are narrower toward its edges
- write=True: also write `KDOS_BANDS.OUT`

Returns the position along the k-path, the energy and the spectral weight

### u.get_dos()
The density of states per unit cell.

Optional arguments:

- energies: the energies
- delta=None: broadening; `None` is $0.05\,t$ with $t$ the largest hopping of the
  unit cell, and with `nk` alone the one that this k-mesh resolves
- nk=None: k-mesh of the ultracell, one number or one per direction; `None`
  takes the one that resolves `delta`. For the square lattice this is
  71 k-points per direction in a 2x2 cell and 12 in a 12x12 cell, and it takes
  about 6 s in both. A smaller `nk` is faster and gives a larger broadening
- write=True: also write `DOS.OUT`

Returns the energies and the density of states

### u.get_ldos()
The local density of states on each site of the supercell, with the
normalization of `h.get_ldos()`.

Optional arguments:

- e=0.0: the energy
- delta=None, nk=None: broadening and k-mesh, by default as in `u.get_dos()`
- num_bands=None: only the `num_bands` states nearest `e` at each
  k-point, found with ARPACK; `None` takes every state
- write=True: also write `LDOS.OUT`

Returns `x`, `y` and the value on each site

### u.get_vev()
The expectation value on each site of the supercell, with the Fermi level at
zero energy, as `h.get_vev()`. Without an operator it is the occupation of
each site.

Optional arguments:

- operator=None: a name such as `"sz"`, or a matrix of the supercell
- nk=None: k-mesh of the ultracell, one number or one per direction; `None`
  takes the one of the mean field that gave the state, and without one the
  default of `h.get_vev()` of the supercell

Returns an array over the sites of the supercell. With Nambu an electron
counts once, as in `h.get_vev()`, and `operator="spair"` gives the complex s-wave
pairing on each site

### u.get_harmonics()
The Fourier components over the cells of a quantity $f$ given on the sites of
the supercell,
$f_{\mathbf Q}(s)=\frac1N\sum_{\mathbf R}e^{-i\mathbf Q\cdot\mathbf R}f(\mathbf R,s)$,
with $s$ a site of the unit cell. The phase of $f_{\mathbf Q}$ is measured
from the cell the supercell builder calls $\mathbf R=0$; its modulus does not
depend on it.

Arguments:

- values: one value per site of the supercell

Returns the wavevectors $\mathbf Q$, in reduced coordinates of the unit
cell, and the components, one column per site of the unit cell

### u.get_hk_gen()
The function of a momentum of the ultracell, in reduced coordinates of the
supercell, that returns the ultracell matrix.

### u.get_mean_field_hamiltonian()
The self-consistent mean field of the supercell, with the density matrix,
the Fermi level and the band energy of every iteration computed in the
ultracell states. With every state kept it is the mean field of the
supercell. A Nambu Hamiltonian is cut at $|E|\le E_\mathrm{max}$ on its BdG
states, with `rebuild_basis=True`.

Optional arguments:

- U, V1, V2, V3, Vr, filling, fermi, mf, T, mix, tol, maxiter: as in
  `h.get_mean_field_hamiltonian()`
- J1, J2, J3, Jr: the spin-spin exchange, as in
  `h.get_mean_field_hamiltonian()`, for a spinful Hamiltonian
- nk=1: k-mesh of the ultracell, one number or one per direction
- rebuild_basis=True: rebuild the basis at each iteration from the
  lattice-periodic part of the mean field; `False` keeps the states of the
  clean unit cell, which with a cut miss a uniform order
- return_total_energy=False: also return the total energy

Returns the `Ultracell` of the converged mean-field supercell, and its total
energy with `return_total_energy=True`
