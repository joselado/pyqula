# Hamiltonian functions and methods

The methods `h.add_...()` change `h` in place. The methods `h.get_...()`
return a result and leave `h` unchanged. Energies are in units of the
first-neighbor hopping $t$, and the Fermi energy is at zero energy.

## h.get_bands()
Compute the band structure $\epsilon_n(\mathbf k)$ along a k-path. See
[Band structures and DOS](bands-and-dos.md).

Optional arguments:

- nk=400: number of k-points along the path
- operator: an operator, or a list of operators. For each eigenstate the
  expectation value $\langle \Psi_n(\mathbf k)|A|\Psi_n(\mathbf k)\rangle$ is
  also returned. A list evaluates every operator on the same states, the ones
  its first operator fixes inside a degenerate level
- kpath: the k-path, as a list of k-points in reduced coordinates or as a
  list of high-symmetry labels (`"G"`, `"M"`, `"K"`, `"X"`, `"Y"`, and in
  three dimensions `"Z"`, `"R"`, `"A"`, `"B"`)
- num_bands=None: only the `num_bands` eigenvalues nearest to
  `central_energy` at each k-point, found with a sparse diagonalization, for
  large unit cells. A degenerate level counts once for each of its states.
  `None` takes every band
- central_energy=0.0: the energy around which `num_bands` are taken
- solver=None: how the `num_bands` eigenvalues are found, `"arpack"` (the
  default for a large unit cell), `"dense"` (the default for a small one,
  where the full diagonalization is faster), `"block"`, `"chebyshev"` or
  `"dacp"`, the fastest one for hundreds of states of a large unit cell
- ewindow: a function of the energy that says which bands to keep, for
  example `ewindow=lambda e: abs(e)<0.5`
- eigmode="complex": non-Hermitian Hamiltonians only, which part of the
  complex eigenvalue is returned, `"complex"`, `"real"` or `"imag"` (see
  [Non-Hermitian Hamiltonians](non-hermitian.md))
- biorthogonal=False: non-Hermitian Hamiltonians only, weight each state by
  $\langle L|A|R\rangle/\langle L|R\rangle$ instead of the right eigenvector
  alone
- write=True: also write `BANDS.OUT` and the k-path files (see
  [Output files](files.md))

Without `kpath`, the path is $\Gamma$-M-$\Gamma$ for a square-like 2D
lattice, $\Gamma$-K'-M-K-$\Gamma$ for a triangular-like one, and
$\Gamma$-X-M-$\Gamma$-R for the cubic lattice. On the honeycomb
lattice K' is at $(1/3,1/3)$ and K at $(2/3,2/3)$, in units of the reciprocal
lattice vectors. In a path given by letters K and K' are the same points. M
is $(1/2,0)$ there, another edge center than the one of the default path,
$(1/2,1/2)$, which is `"M3"`. The bands at the two are different when the
Hamiltonian has no threefold rotation.

The points K and K' are the corners of a hexagonal Brillouin zone. The
supercell `[1,2]` of the honeycomb lattice repeats the unit cell differently
along its two directions, so its zone is not a hexagon. There the label `"K"`
raises a `ValueError`, and the default path does not mark K and K'. To follow the path
of the unit cell, build the supercell with `store_primal=True` and use
`g.get_unfolded_kpath()`.

Returns the index of the k-point along the path and the energies, plus one
array per operator if `operator` is given

## h.get_kdos_bands()
Compute the momentum-resolved spectral function along a k-path,

$$A(\mathbf k,\omega) = -\frac{1}{\pi}\,\mathrm{Im}\,\mathrm{Tr}\left[A\,G(\mathbf k,\omega+i\delta)\right],$$

with $A$ the identity or a projection operator. This is what ARPES
measures. See [Spectral functions](spectral-functions.md) and
[Band unfolding](unfolding.md).

Optional arguments:

- kpath: the k-path (generated if not given)
- operator=None: operator that weights the spectral function, for example
  `"unfold"` to unfold the bands of a supercell, or
  `h.get_operator("unfold",g0=g0,envelope=w)` for a finite system cut from
  the lattice of `g0`, with the k-path in the coordinates of `g0`
- energies, delta, nk: energies, broadening $\delta$, by default $0.01\,t$ with
  $t$ the largest hopping, and number of k-points
- mode="ED": `"ED"` (diagonalization), `"green"` (Green's function) or
  `"KPM"` (Chebyshev expansion, for large unit cells)
- frand=None: generator of the random vectors of the KPM trace, only with
  `mode="KPM"`
- scale=None, ntries=10: only with `mode="KPM"`, the largest energy of the
  expansion, which has to hold the whole spectrum, and the number of random
  vectors. By default the scale follows the Hamiltonian, see
  [Kernel polynomial method](kpm.md)
- biorthogonal=False: non-Hermitian Hamiltonians only, use the
  Green's-function spectral function
- write=True: also write `KDOS_BANDS.OUT`

Returns the position along the k-path, the energy and the spectral weight

## h.get_dos()
Compute the density of states

$$\rho(\omega) = \frac{1}{N_k}\sum_{n,\mathbf k}\delta(\omega-\epsilon_n(\mathbf k)),$$

with the delta function broadened by a Lorentzian of width $\delta$. Its
integral over energy is the number of states per unit cell. See
[Band structures and DOS](bands-and-dos.md).

Optional arguments:

- energies: array of energies
- delta=None: broadening. By default $0.05\,t$, with $t$ the largest hopping, and
  with `nk` alone the one that this k-mesh resolves. A broadening smaller than
  the level spacing of the k-mesh shows the mesh, not the physics
- mode="ED": `"ED"`, `"KPM"`, `"adaptive"`, `"Green"` or `"RG"` (see
  [Band structures and DOS](bands-and-dos.md))
- nk=None: k-points per direction, one number or one per direction, `nk=[20,40]`.
  By default the k-mesh that resolves `delta`, at most $10^8$ k-points
- integration="grid": `"grid"` sums over the k-points. `"triangle"` interpolates
  the bands between them, with `nk=100` by default, and it is the choice for a
  small `delta` in 2D or 3D. `"qtci"` is the same integral with bands from a
  tensor cross interpolation
- operator=None: operator the DOS is projected on, a name, a matrix or an
  `Operator`

For a non-Hermitian Hamiltonian only `mode="ED"` exists (see
[Non-Hermitian Hamiltonians](non-hermitian.md)).

Returns energies and DOS

## h.get_gap()
Return the indirect gap, the smallest energy difference between an empty and
an occupied state anywhere in the Brillouin zone. The two states can be at
different k-points. The band edges are found by minimizing over $\mathbf k$,
not on a fixed mesh, so a gap that closes at a generic k-point is found.

Optional arguments:

- ntries=1: number of minimizations; the smallest result is kept

Returns a number. It is zero for a metal or a Dirac semimetal

## h.get_bandwidth()
Return the bottom and the top of the spectrum, `(emin,emax)`. Note that it
returns the two band edges, not their difference.

## h.get_filling()
Return the filling, the fraction of the states below zero energy,

$$\nu = \frac{1}{N N_k}\sum_{n,\mathbf k}\Theta(-\epsilon_n(\mathbf k)),$$

with $N$ the number of states per unit cell. A state exactly at zero energy
counts one half. Half filling is 0.5. Use
`h.set_filling(nu)` to fix a filling, and this method to check it (see
[Building a Hamiltonian](hamiltonian.md)). A level that `h.set_filling()` or
a mean-field calculation left partly filled keeps its occupation, so a
filling of 0.3 of 12 states gives back 0.3, also with `T=0`.
After a mean-field calculation, or `h.set_filling()`, the k-mesh of that
calculation is the default, so this method gives back the filling you asked
for. With `integration="triangle"` or `"qtci"` the states are counted with
the triangles of the calculation, also when it was done at a chemical
potential `fermi`. With another `nk` the k-points are summed. They are
summed too for a supercell of that state and after `h.setup_nambu_spinor()`,
and the filling is then only approximate. Increase `nk` to converge it.

For a Nambu Hamiltonian the spectrum is particle-hole symmetric, so half of
it is always below zero. There the filling is computed from the electron
part of the occupied states, so that with zero pairing it is the filling of
the normal state.
`h.set_filling()` holds this filling also with a pairing. A paired state
without a gap can have a level at zero energy, and this level is filled in part.

Optional arguments:

- nk: k-points per direction, by default the ones of the mean-field
  calculation or of `h.set_filling()`. Without them it depends on the size of
  the cell: 300 for a chain or a square lattice with one orbital per site, 150
  for a honeycomb lattice, and at least 10 for a large cell. It is the same
  default as in `h.set_filling()`

## h.get_total_energy()
Return the total energy of the occupied states,

$$E = \frac{1}{N_k}\sum_{n,\mathbf k}\epsilon_n(\mathbf k)\,\Theta(\epsilon_F-\epsilon_n(\mathbf k)),$$

per unit cell. For a mean-field Hamiltonian this is only the band energy;
the interacting energy, with the double counting removed, is returned by
`h.get_mean_field_hamiltonian(...,return_total_energy=True)`.

After a mean-field calculation with `integration="triangle"` or `"qtci"`, the
energy on its k-mesh is integrated over the triangles too. A tilted supercell
of that state has another k-mesh, and after `h.setup_nambu_spinor()` the
k-points are summed. So to compare their energy with the one of the original
Hamiltonian, sum the same k-points in both, with the keyword `kp`:

```python
from pyqula import geometry
g = geometry.square_lattice()
h = g.get_hamiltonian()
h.add_exchange([0.,0.,0.3])
h = h.get_mean_field_hamiltonian(U=1.,filling=0.3,nk=12,mf="ferro",integration="triangle")
hn = h.copy()
hn.setup_nambu_spinor()
hn.add_swave(0.1) # add a pairing
ks = g.get_kmesh(nk=12) # the same k-points for both
de = hn.get_total_energy(kp=ks) - h.get_total_energy(kp=ks)
```

`de` is the change of the band energy due to the pairing. It goes to zero
with the pairing. For a supercell with $n$ repetitions along a direction, the
same k-points are a mesh with `nk` divided by $n$ along that direction.

Optional arguments:

- nk: k-points per direction, by default the ones of the mean-field
  calculation or of `h.set_filling()`, and the ones of `h.get_filling()`
  without them
- kp: a list of k-points, in units of the reciprocal lattice vectors. The
  energy is then the mean over them, and `nk` is not used
- fermi=0.0: the Fermi energy $\epsilon_F$. Not accepted for a Nambu
  Hamiltonian, because a chemical potential shifts the electron and hole
  parts in opposite directions; use `h.shift_fermi(-mu)` instead
- mode="mesh": sum on a k-mesh; `use_kpm=True` uses a Chebyshev expansion
  instead, for large systems
- mode="integrate": integrate over the Brillouin zone, with refinement of the
  k-points until the absolute or the relative error is below `tol=0.1`. It is
  meant for an insulator, where the integrand is smooth; a metal takes many
  more k-points

For a Nambu Hamiltonian it returns the energy of the electrons, so with
zero pairing it is the energy of the normal state.

## h.get_density_matrix()
Return the density matrix of the occupied states, as a matrix in the basis
of the Hamiltonian. See [Mean-field Hubbard models](mean-field.md).

Note the convention: $\mathrm{dm}_{ij}=\sum_\mathrm{occ}\psi_i^*\psi_j$, the
transpose of the usual $\rho_{ij}=\sum_\mathrm{occ}\psi_i\psi_j^*$. So an
expectation value is `np.trace(dm.T@A)`, not `np.trace(dm@A)`. The two are
the same for a real operator (the density, $\sigma_x$, $\sigma_z$) and
differ by a sign for a purely imaginary one ($\sigma_y$, the valley
operator, a current). It is simpler to use `h.get_vev(operator)`.

After a mean-field calculation with `integration="triangle"` or `"qtci"`, the
density matrix on the k-mesh of the calculation is integrated over its
triangles. Its trace, divided by the number of states, is the filling
you asked for, or the one of the chemical potential `fermi` you gave. With
another `nk` it is the sum over the k-points, as it is for a supercell of
that state and after `h.setup_nambu_spinor()`.

Optional arguments:

- nk: k-points per direction, by default the ones of the mean-field
  calculation or of `h.set_filling()`, and the ones of `h.get_filling()`
  without them

## h.get_ipr()
Return the inverse participation ratio of every eigenstate,

$$\mathrm{IPR}_n = \sum_i \rho_n(i)^2 ,\qquad \rho_n(i)=\sum_\alpha |\psi_{n}(i\alpha)|^2 ,$$

as `(energies,ipr)`. Here $\rho_n(i)$ is the density of the state on site $i$,
and $\alpha$ runs over the two spins, and over electron and hole for a Nambu
Hamiltonian. So the IPR does not depend on the direction of the spin.

A state spread over $N$ sites has
$\mathrm{IPR}\sim 1/N$, and a state on a single site has
$\mathrm{IPR}\sim 1$, so it tells localized from extended states, for
example in Anderson localization or for in-gap bound states.

For a periodic Hamiltonian you get every state of the k-mesh, one k-point after
the other. A Bloch state is normalized in the unit cell, so its IPR tells how
localized the state is inside the cell. In a crystal of $M$ cells the IPR of the
same state is $M$ times smaller. To color the bands with the IPR, use the IPR
operator (see [Operators](operators.md)).

Optional arguments:

- nk: k-points per direction, by default the ones of the mean-field
  calculation, and 10 without it

## h.get_vev() / h.get_single_vev() / h.get_several_vev()
Ground-state expectation values of operators, summed over the occupied
states.

- `h.get_vev(operator=...)` returns one number per site, the
  expectation value of `operator` on each site, for example `"sz"` for a
  magnetization map. Without `operator` it returns the occupation of each
  site
- `h.get_single_vev(A)` returns one number, $\langle A\rangle$ summed over
  the whole system
- `h.get_several_vev([A,B,...])` returns $\langle A\rangle$,
  $\langle B\rangle$, ... with a single diagonalization

The numbers are real for a Hermitian operator, like `"sz"`. They are complex
for an operator that is not Hermitian, like the pairing `"spair"`.

An operator that depends on $\mathbf k$, like `"unfold"`, is applied inside
the sum over the Brillouin zone, so `h.get_vev(operator="unfold")` gives the
unfolded weight on each site:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # primitive geometry
gs = g.get_supercell(2,store_primal=True) # supercell, keeping the primitive cell
h = gs.get_hamiltonian(has_spin=False)
h.add_onsite(lambda r: 100.0 if sum((r-gs.r[0])**2)<1e-2 else 0.0) # a vacancy
d = h.get_vev(operator="unfold") # unfolded weight on each site
```

For a Nambu Hamiltonian a normal observable is counted once, so with zero
pairing the result is the one of the normal Hamiltonian. A pairing operator
like `"spair"` gives the anomalous expectation value, the local s-wave
pairing amplitude, per site with
`h.get_vev("spair")` and summed with `h.get_single_vev("spair")`. This
amplitude is complex, with the phase of the superconducting order. Only its
modulus and the phase differences between sites have a physical meaning, so
use `np.abs(h.get_vev("spair"))` for a map of the pairing.

Optional arguments:

- nk: k-points per direction, by default the ones of the mean-field
  calculation. Without one, also after `h.set_filling()`, it is the one of
  `h.get_filling()`, and at least 30

## h.get_magnetization()
The magnetization of each site, as an `(nsites,3)` array. There are two
quantities with this name, chosen by `mode`:

- `mode="vev"` (default): the spin expectation value of each site,
  $(\langle \sigma_x\rangle,\langle \sigma_y\rangle,\langle \sigma_z\rangle)$,
  summed over the occupied states. It needs a k-mesh, given by `nk` or the
  one remembered from a self-consistent calculation. In a metal at zero
  temperature it changes in steps of order $1/n_k$, so use a fine mesh to
  compare weakly polarized states
- `mode="field"`: the magnetic term written in the Hamiltonian, the
  coefficients of $\sigma_{x,y,z}$ on each site. After a mean-field
  calculation this is the exchange field, proportional to the moment

Note the sign: `h.add_zeeman()` and `h.add_exchange()` add
$+\vec B\cdot\vec\sigma$, so the electrons lower their energy with the spin
against $\vec B$, and the moment is antiparallel to the field:

```python
from pyqula import geometry
h = geometry.chain().get_hamiltonian()
h.add_exchange([0.,0.,0.5])
h.get_magnetization(nk=40)         # the moment: [0,0,-0.15], against the field
h.get_magnetization(mode="field")  # [0,0,0.5], the field you put in
```

Optional arguments:

- mode="vev": `"vev"` or `"field"`
- other keywords (for example `nk`) are passed to `h.get_vev()` with
  `mode="vev"`


## h.get_topological_invariant()
Return the topological invariant of the occupied bands that fits the
dimension and the symmetry of the Hamiltonian:

- 1D: the $Z_2$ invariant ($\pm1$) of a time-reversal symmetric
  superconductor (class DIII), and otherwise the Berry (Zak) phase
- 2D: the $Z_2$ invariant if the Hamiltonian is spinful and time-reversal
  symmetric (also a BdG Hamiltonian), and otherwise the Chern number
- 3D: the strong and weak $Z_2$ indices `(nu0, (nu1, nu2, nu3))`, each 0 or
  1, if it is spinful and time-reversal symmetric, and otherwise the Chern
  vector `(C1, C2, C3)`

The keywords are the ones of that invariant: `nk` for a Chern number in 2D
and a Berry phase, `nk` and `nt` for the $Z_2$ in 2D and for both in 3D.

A 0D Hamiltonian raises `ValueError`, and so does a system where the occupied
bands touch the ones above them, such as a Weyl semimetal in 3D. See
[Topological invariants](topological-invariants.md).


## h.add_soc()
Add the Kane-Mele spin-orbit coupling, the same as `h.add_kane_mele()`.

Arguments:

- t: strength of the spin-orbit coupling


## h.add_zeeman()
Add a Zeeman field $\sum_i \vec B_i\cdot\vec\sigma$ (see
[Building a Hamiltonian](hamiltonian.md)).

Arguments:

- zeeman: the field $\vec B$, as a number (meaning $(0,0,B_z)$), a 3-vector,
  one vector per site, or a function of the position


## h.add_rashba()
Add the Rashba spin-orbit coupling between first neighbors,

$$H_R = i\lambda_R\sum_{\langle ij\rangle} c^\dagger_i\,
\hat z\cdot(\mathbf r_{ij}\times\vec\sigma)\, c_j ,$$

with $\mathbf r_{ij}$ the bond vector. It comes from a field perpendicular
to the plane, which breaks the mirror symmetry $z\to-z$.

Arguments:

- c: the Rashba coupling $\lambda_R$, a number, an array with one value per
  site, or a function of the position. A bond takes the average of the values
  of its two sites, or the function at its middle

The first neighbors are the sites at distance 1. A geometry without any such
pair, for example one with its lengths in Å, raises `ValueError`. So does a
strained lattice, made with `g.add_strain()`, where a site has bonds of
length 1 and other bonds of a different length: only a part of them would get
the coupling. For a strained system use `h.add_strain()`, which changes the
hoppings and leaves the positions as they are.

## h.add_onsite()

Add an onsite energy $\sum_i \mu_i c^\dagger_i c_i$ (see
[Building a Hamiltonian](hamiltonian.md)).

Arguments:

- fermi: the onsite energy, a number, an array with one value per site, or
  a function of the position


## h.add_sublattice_imbalance()
Add a staggered onsite energy, $+m$ on one sublattice and $-m$ on the other,

$$H_m = m\sum_i \tau_i\, c^\dagger_i c_i ,\qquad \tau_i=\pm1 .$$

In the honeycomb lattice this opens a gap $2m$ at the Dirac points, as in
boron nitride.

Arguments:

- mass: the imbalance $m$, a number or a function of the position

The geometry needs a sublattice with two values. A chain, a square lattice
or a kagome lattice raise `ValueError`. For a bipartite lattice without
sublattice you can use `g = g.get_supercell(2)` and then
`g.get_sublattice()`; otherwise write the potential with `h.add_onsite(f)`.


## h.add_antiferromagnetism()
Add a staggered exchange field: a Neel pattern $\pm m\,\sigma_z$ on two
sublattices, and a 120-degree pattern on the three sublattices of the kagome
lattice. On the pyrochlore lattice the field of each site points to the center
of its tetrahedron for a positive value.

Arguments:

- mass: the exchange field, a number, a list with one number per site, or a
  function of the position

The geometry needs a sublattice; without one it raises `ValueError`.

## h.add_haldane()
Add the Haldane term, an imaginary second-neighbor hopping,

$$H_H = i t\sum_{\langle\langle ij\rangle\rangle}\nu_{ij}\, c^\dagger_i c_j ,
\qquad \nu_{ij} = (\mathbf d_1\times\mathbf d_2)_z ,$$

where $\mathbf d_1$ and $\mathbf d_2$ are the two first-neighbor bonds that
go from $i$ to $j$. In the honeycomb lattice $\nu_{ij}=\pm\sqrt3/2$, the
sign given by the direction of the turn. When two sites have several common
neighbors, $\nu_{ij}$ is the average over these paths: on the honeycomb and
kagome lattices there is one path, and on the triangular and square
lattices the two paths cancel, so the term is zero there. The sum runs
over every pair of sites with a common first neighbor. On the kagome lattice
two corners of a triangle share the third one, so the first-neighbor bonds
also take an imaginary part, of size $t\sqrt3/2$.

The first neighbors are the sites at distance 1, as in `h.add_rashba()`, and
the same geometries raise `ValueError`.

The term breaks time-reversal symmetry. On the honeycomb lattice it opens a
gap of $9t$ at both Dirac points, and the result is a Chern insulator
with $C=\pm1$ (see
[Topological invariants](topological-invariants.md)).

Arguments

- t: the prefactor $t$ of the formula above, a number, an array with one
  value per site, or a function of the position. With an array each bond takes
  the average of the values of its two sites. On the honeycomb lattice the
  imaginary second-neighbor hopping is $t\sqrt3/2$, so a model with an
  imaginary hopping $t'$ takes $t=2t'/\sqrt3$. A function is read at the middle of each bond, with the
  positions of the unit cell. A bond that leaves the cell is read once, on
  the side of the next cell

## h.add_modified_haldane() / h.add_antihaldane()
The same hopping as `h.add_haldane()`, but with an extra sign $\tau_i$
between the two sublattices. The two valleys get opposite masses and the
Chern number is zero: it is a valley Hall insulator instead of a Chern
insulator. The two names are the same method. The sign needs a lattice with
two sublattices, as the honeycomb lattice; otherwise, as on the triangular
and kagome lattices, it raises `ValueError`.

Arguments

- t: the second-neighbor hopping, given as in `h.add_haldane()`

## h.add_kane_mele()
Add the Kane-Mele spin-orbit coupling, the Haldane hopping with opposite
sign for the two spins,

$$H_{KM} = i t\sum_{\langle\langle ij\rangle\rangle}\nu_{ij}\, c^\dagger_i \sigma_z c_j .$$

The sum runs over the same pairs of sites as in `h.add_haldane()`, so on the
kagome lattice it includes the first neighbors.

The coupling keeps time-reversal symmetry, and the honeycomb lattice
becomes a quantum spin Hall insulator, with gap $9t$ and $Z_2=1$. A spinless Hamiltonian is
made spinful first.

Arguments

- t: the spin-orbit coupling $t$, given as in `h.add_haldane()`

## h.add_anti_kane_mele()
The Kane-Mele term with the extra sublattice sign $\tau_i$, in the same way
as `h.add_modified_haldane()` is related to `h.add_haldane()`. It also needs
a lattice with two sublattices.

Arguments

- t: the second-neighbor hopping, given as in `h.add_haldane()`

## h.add_kekule() / h.add_chiral_kekule()
Add a Kekule modulation of the first-neighbor hoppings of the honeycomb
lattice, with a period of three bonds. It couples the two Dirac points,
which are folded to $\Gamma$, and opens a gap. `add_kekule(t)` takes the
amplitude of the modulation. `add_chiral_kekule(t1=...,t2=...)` adds the
chiral version, with two independent amplitudes. The layer can be buckled, with
the two sublattices at different heights, up to 0.4 bond lengths. A lattice
with no hexagons raises an error.

## h.add_valley_exchange()
Add a valley exchange field $\vec v\cdot\vec\tau$, with
$\vec\tau=(\tau_x,\tau_y,\tau_z)$ the valley Pauli matrices. It is the
analog of `h.add_exchange()` for the valley pseudospin (see
[Operators](operators.md)).

Arguments

- v = (vx,vy,vz): the valley field

For a periodic Hamiltonian the in-plane components couple the two valleys,
so the unit cell must contain both: a supercell of the honeycomb lattice
with a size multiple of 3. Otherwise it raises `ValueError`. A finite flake
works always.

## h.add_peierls() / h.add_orbital_magnetic_field()
Add an out-of-plane magnetic field as a Peierls phase on every hopping,
$t_{ij}\to t_{ij}e^{i\phi_{ij}}$ (see
[Building a Hamiltonian](hamiltonian.md)). The two names are the same
method.

Add the field after the hopping terms, since the phase goes on the hoppings
that are already in the Hamiltonian. After the field, `h.add_rashba()`,
`h.add_kane_mele()`, `h.add_haldane()`, `h.add_kekule()`,
`h.add_valley_exchange()` and their variants raise `ValueError`, because
their hoppings would have no phase and the flux would be wrong. Onsite
energies and exchange fields can be added before or after, and a hopping term
of amplitude zero is accepted too.

Arguments

- mag_field: the field $B$, as the flux through a unit area in units of the
  flux quantum. In the Landau gauge the phase on a bond is
  $\phi_{ij}=2\pi B\,y\,\Delta x$, with $y$ the center of the bond and
  $\Delta x$ its length along $x$. It can also be a function of the
  position, `lambda r: ...`, a non-uniform field $B(\mathbf r)$ for which
  the vector potential is built (see
  [Building a Hamiltonian](hamiltonian.md))

Optional arguments

- gauge="Landau": `"Landau"` or `"symmetric"`, for a constant field only
- dr=None: for a non-uniform field, the spacing of the grid on which $B$ is
  integrated, by default a tenth of the shortest bond. The flux through a
  plaquette is right up to corrections of order `dr` squared

A non-uniform field is taken in the plane $z=0$ and acts in the same way on
every layer. In a ribbon it must be periodic along the ribbon. In a periodic
two-dimensional cell it must be periodic in the cell, with an integer number
of flux quanta through the cell. Otherwise the method raises a `ValueError`.

In the Landau gauge, the default, the phase is right for any field in an
island and in a ribbon along $x$. In a periodic two-dimensional system the
gauge must be the same in every cell, so a bond
translated by a lattice vector $\mathbf a$ must keep its phase. This happens
only if $B\,a_y\,\Delta x$ is an integer, with $a_y$ the $y$ component of
$\mathbf a$, for every bond and for both lattice vectors. This condition is
stronger than an integer number of flux quanta through the cell. For an
$L\times L$ supercell of the square lattice it means a total flux that is a
multiple of $L$, and for an $N\times N$ supercell of the primitive honeycomb
cell a multiple of $6N$. When the condition fails, the method raises a
`ValueError`, because the Bloch Hamiltonian would not be Hermitian, or the
plaquettes at the boundary of the cell would have the wrong flux. The same
check is made in the symmetric gauge. Build the supercell first, and choose
`mag_field` so that the condition holds, or use `h.add_periodic_peierls()`,
which is right for any integer number of flux quanta through the cell.

A Hamiltonian with pairing raises `NotImplementedError`: a Cooper pair has
charge $2e$, so the pairing term picks up a different phase, and a field in
a superconductor means vortices. Add the field to the normal Hamiltonian
first, and then the pairing.

## h.add_periodic_peierls()
Add an out-of-plane magnetic field to a periodic two-dimensional
Hamiltonian, with an integer number of flux quanta through the unit cell.
The gauge is periodic for any pair of lattice vectors, so every plaquette
has the same flux, also at the boundary of the cell (see
[Building a Hamiltonian](hamiltonian.md)). The field points in the same
direction as with `h.add_peierls(nphi/A)`, with $A$ the area of the cell.
As for `h.add_peierls()`, add it after the hopping terms.

Arguments

- nphi: the number of flux quanta $N_\phi$ through the unit cell, an
  integer. A negative value is the opposite field

A non-integer `nphi`, or a Hamiltonian that is not two-dimensional, raises
`ValueError`. A Hamiltonian with pairing raises `NotImplementedError`, as for
`h.add_peierls()`. A spinful, a Nambu or a sparse Hamiltonian works in the
same way as with `h.add_peierls()`.

## h.add_inplane_bfield()
Add an in-plane magnetic field, as a Peierls phase that depends on the
out-of-plane coordinate. It matters for a multilayer, where an in-plane
field gives a flux between the layers.
As for `h.add_peierls()`, add it after the hopping terms.

Optional arguments

- b=0.0: the field, in flux quanta per unit area, as in `h.add_peierls()`
- phi=0.0: in-plane direction of the field, in units of $\pi$

Only for 0D, 1D and 2D systems

## h.add_strain()
Change the hoppings according to a strain field. In graphene a
non-uniform strain acts as a pseudo-magnetic field, with opposite sign in
the two valleys. Only the hoppings between different positions change. The
onsite energies, the exchange fields and the onsite pairing stay as they are,
so you can add them before or after the strain.

Arguments

- sr: function that gives the factor of each hopping. What it takes depends
  on `mode`

Optional arguments

- mode="scalar": `"scalar"` multiplies each hopping by `sr(r)`, with `r` the
  middle of the bond, as in `h.add_haldane()`; `"directional"` by `sr(dr)`,
  with `dr` the vector along the bond, for anisotropic strain;
  `"non_uniform"` by `sr(r,dr)`, for a strain that depends on both

## h.add_crystal_field()
Add a crystal field: an onsite energy that depends on the neighbors of each
site, so that sites with fewer or farther neighbors (at an edge, next to a
vacancy, or in different stackings of a bilayer) get a different energy.

Arguments

- v: strength of the crystal field, real unless the Hamiltonian is
  non-Hermitian. The average is removed, so `v` sets the
  spread of the onsite energies, not their offset

Optional arguments

- rcut=6.0: cutoff distance of the sum over neighbors

## h.global_spin_rotation()
Rotate the spin of every site by the same angle about one axis. The exchange
fields, the spin-orbit coupling and the d-vector of a pairing all rotate
together, so the energies do not change.

Optional arguments

- vector=[0.,0.,1.]: the axis of the rotation
- angle=0.0: the angle in units of $\pi$, clockwise when you look from the tip
  of `vector`. With `vector=[0,0,1]` and `angle=0.5` a field along $x$ ends
  along $-y$

Needs a spinful Hamiltonian

## h.generate_spin_spiral()
Rotate the spin quantization axis from cell to cell, with a wavevector
$\mathbf q$, to describe a spin spiral in the unit cell of the lattice
(generalized Bloch theorem). It is used as a starting point for a spiral
mean-field calculation, and to compute the energy of a spiral as a function
of $\mathbf q$ (see [Exchange interactions](exchange.md)).

Optional arguments

- vector=[0.,0.,1.]: the axis around which the spins rotate
- qspiral=[1.,0.,0.]: the wavevector $\mathbf q$ of the spiral, in reduced
  coordinates. The spins turn by $2\pi\,\mathbf q\cdot\mathbf R$ between two
  cells, so `[1/3,0,0]` closes after three cells. For a positive $\mathbf q$
  they turn clockwise, seen from the tip of `vector`. The `vspiral` of
  [`sm.add_tensor_2d()`](reference-other.md#smadd_tensor-smadd_tensor_2d)
  turns counterclockwise, so with `vector` along $z$ the same spiral is
  $\mathbf q=-$`vspiral`$/2$
- fractional=True: the spins turn from site to site inside the cell too. With
  `False` all the sites of a cell turn together

An exchange field turns with the spiral. Every hopping has to be the same
after a spin rotation around `vector`. A Rashba coupling is not, unless it
conserves the spin along `vector`, and then the call raises an error. In that
case use a supercell with the turning field

Needs a spinful Hamiltonian with periodic directions

## h.get_supercell()
The same Hamiltonian written on a larger cell, with every term of `h` (spin-orbit
coupling, exchange fields, complex hoppings, pairing) copied to each cell.

Arguments

- nsuper: a number or one number per direction multiplies the lattice vectors.
  A 3x3 integer matrix $M$ gives a general supercell, with lattice vectors
  $\mathbf a'_i=\sum_j M_{ij}\mathbf a_j$, for example `[[2,1,0],[-1,1,0],[0,0,1]]`
  for the $\sqrt3\times\sqrt3$ cell of the honeycomb lattice. On a lattice of
  dimension $d$ a $d\times d$ matrix is the same, `[[2,1],[-1,1]]` here.
  In 2D a non-integer number, `np.sqrt(7)`, gives the cell of 7 unit cells,
  with the same lengths and angle as the cell of `g.get_supercell(np.sqrt(7))`

At a momentum $\mathbf k_S$ of the supercell the bands are those of `h` at the
$|\det M|$ momenta $M^{-1}(\mathbf k_S+\mathbf q)$ that fold onto it.

Returns a new Hamiltonian, stored sparse

## h.set_finite_system()
Cut a finite piece of the lattice, and take it as a 0D Hamiltonian. You can use
it to see the edge states and the corner states of an island. Every term of
`h` is kept, and so is the interaction of a mean-field Hamiltonian.

Optional arguments

- n=1: the number of unit cells, one number or one per direction
- periodic=False: with `False` the edges are open, and the hoppings that leave
  the piece are removed. With `True` the piece closes on itself, and its
  energies are those of the crystal on the k-mesh of `n` points per direction

Returns a new Hamiltonian

## h.get_1dh()
Write a 2D or a 3D Hamiltonian as a chain, at a fixed momentum along the other
directions. In 2D the chain runs along $\mathbf a_2$, and its Bloch Hamiltonian
is $H_{k_1}(k)=H(k_1,k)$. In 3D it runs along $\mathbf a_3$, with
$H_{k_1k_2}(k)=H(k_1,k_2,k)$. The bands of all the chains together are the
bands of the crystal.

Optional arguments

- k=0.0: the fixed momentum in reduced coordinates, $k_1$ in 2D and
  `[k1,k2]` in 3D

The hoppings must reach the first-neighbor cells only. The interaction of a
mean-field Hamiltonian is not kept, because it couples electrons with different
$k_1$. Returns a new Hamiltonian

## h.get_ultracell()
Solve a supercell of this unit cell, with a modulation added to it, in the
Bloch states of the unit cell (the ultra long-range method). Returns an
`Ultracell`, whose methods are on [Other classes](reference-other.md). See
[Long-range modulations](ultracell.md).

Arguments:

- hs: the supercell, built with `h.get_supercell()` and modified with the
  usual methods. It can be along any integer matrix $M$, and it must keep
  every site

Optional arguments:

- emax=None: keep the states of the unit cell with energy up to `emax`;
  `None` keeps all of them, and the result is the supercell exactly
- rebuild_basis=False: with `True`, take at each momentum the states of the
  lattice-periodic part of `hs` instead of those of the unit cell, as many
  as the cut keeps

## h.add_pairing()
Add a superconducting pairing term with a given symmetry. The Hamiltonian
becomes a Bogoliubov-de Gennes (BdG) Hamiltonian if it is not already (see
[Superconductivity](superconductivity.md)).

Optional arguments

- delta=0.0: pairing amplitude $\Delta$, a number or a function of the
  position
- mode="swave": the symmetry of the pairing, for example `"swave"`,
  `"extended_swave"`, `"triplet"`, `"pwave"`, `"chiral_pwave"`, `"dx2y2"`,
  `"dxy"`, `"nodal_dwave"`, `"chiral_dwave"`, `"nodal_fwave"`,
  `"chiral_fwave"`, `"chiral_gwave"`. An unknown name raises `ValueError`
  with the list of all accepted ones. It can also be a function of two
  positions that returns the $2\times2$ pairing matrix $D(\mathbf r_1,\mathbf r_2)$.
  This function must respect the Fermi antisymmetry,
  $D(\mathbf r_1,\mathbf r_2)=\sigma_y D(\mathbf r_2,\mathbf r_1)^T\sigma_y$,
  meaning that the singlet part is even and the triplet part odd under
  exchange of the two positions; otherwise it raises `ValueError`
- d=[0.,0.,1.]: the d-vector of a triplet pairing, a 3-vector or a function
  of the position. It is only for a named `mode`: with a function `mode`,
  which already gives the spin matrix, it raises `TypeError`
- rcut=None: for a function `mode`, the distance the pairing reaches; a
  pair of sites farther than `rcut` has no pairing. `None` is 5.0 in a
  periodic system and every pair in a finite one. With a named `mode` it
  raises `TypeError`

A pairing between first neighbors joins the sites at distance 1. A geometry
without any such pair, for example one with its lengths in Å, raises
`ValueError`, and so does a strained lattice where only some of the bonds of a
site have length 1.

A `delta` or `d` that depends on the position must have the periodicity of
the lattice, otherwise it raises `ValueError`. A modulated pairing is built
on a supercell that fits the modulation. In a 0D system any function works.

## h.setup_nambu_spinor()
Write the Hamiltonian in the Nambu (electron-hole) basis, with zero pairing.
This is needed before any superconducting calculation on a normal
Hamiltonian, for example a mean field with a pairing channel. It is the
same as `h.add_swave(0.0)`. A Nambu Hamiltonian is always spinful, so a
spinless Hamiltonian is made spinful first. Changes `h` in place

## h.turn_nambu()
Add the electron-hole degree of freedom without pairing, making a spinless
Hamiltonian spinful first. Normally `h.setup_nambu_spinor()` is the one to
use. Changes `h` in place

## h.turn_spinful()
Add the spin degree of freedom to a spinless Hamiltonian; every matrix is
multiplied by the identity in spin space. Changes `h` in place, and does
nothing if `h` is already spinful

## h.remove_spin()
Keep one spin block and remove the other, which gives a spinless
Hamiltonian.

Optional arguments

- channel="up": the block that is kept, `"up"` or `"dn"`

The part of the Hamiltonian that mixes the two spins is dropped, so this is
only meaningful when $s_z$ is conserved. With spin-orbit coupling or
non-collinear magnetism the result is a different model.

## h.turn_multicell()
Store the hoppings as a dictionary indexed by the lattice vector between
the cells, which allows hoppings beyond the neighboring cells. Changes `h`
in place.
`h.get_no_multicell()` returns a copy in the other form when possible

## h.get_hk_gen()
Return the Bloch Hamiltonian as a function of $\mathbf k$,

$$H(\mathbf k)=\sum_{\mathbf R} t(\mathbf R)\, e^{2\pi i\,\mathbf k\cdot\mathbf R},$$

with $\mathbf k$ in reduced coordinates (in units of the reciprocal lattice
vectors), $t(\mathbf R)$ the hopping matrix between cells separated by
$\mathbf R$, and no positions of the sites inside the cell in the phase. For
example `h.get_hk_gen()([0.3,0.,0.])` is $H(\mathbf k)$ at
$\mathbf k=0.3\,\mathbf b_1$.

## h.get_gf()
Return the Green's function of the infinite system at one energy,

$$G(\omega)=\frac{1}{N_k}\sum_{\mathbf k}\left[\omega+i\delta-H(\mathbf k)\right]^{-1},$$

as a matrix in the basis of the unit cell.

Optional arguments

- energy=0.0: the energy $\omega$
- delta=None: the imaginary part $\delta$, by default $10^{-5}t$ with $t$ the
  largest hopping
- mode="adaptive": how the integral over $\mathbf k$ is done, `"adaptive"`
  (with error control), `"full"` (a fixed mesh of `nk` points per direction),
  `"renormalization"` (in 2D, a fixed mesh along the first direction only) or
  `"triangle"` (tetrahedra, the one for 3D)
- nk=100: the k-mesh of the three modes with a fixed mesh, one number or one
  per direction
- gtype="bulk": `"bulk"` or `"surface"` Green's function

$-\mathrm{Im}\,\mathrm{Tr}\,G/\pi$ is the density of states, which is what
`h.get_dos(mode="Green")` computes

## h.get_hopping_dict()
Return the hoppings as a dictionary `{(n1,n2,n3): matrix}`, indexed by the
lattice vector between the two cells, with `(0,0,0)` the hopping inside the
cell. It is used to give an interaction with a range beyond one cell to the
response functions (see
[Interactions beyond onsite](spin-response.md#interactions-beyond-onsite)), and
to look at or change the hoppings directly. `h.get_multihopping()` returns
the same as a `MultiHopping` object, which can be added and multiplied by
numbers, and `h.set_multihopping()` writes it back. The hopping to the cell
$-\mathbf R$ has to be the adjoint of the hopping to $\mathbf R$, so change the
two together. If they do not match, a `ValueError` is raised, unless the
Hamiltonian was built with `non_hermitian=True`

## h.get_rkky()
Compute the RKKY interaction between two magnetic impurities, the effective
exchange $J_{ij}$ mediated by the electrons of `h` (see
[Charge response and RKKY](charge-response.md)).

Optional arguments

- mode="pm": `"pm"` adds two local exchange fields along $z$ to the
  Hamiltonian and takes the total energy for the four signs of the fields,
  $J = -(E_{\uparrow\uparrow}-E_{\uparrow\downarrow}-E_{\downarrow\uparrow}+E_{\downarrow\downarrow})/(8\,\delta J^2)$,
  with $\delta J$ the strength of the two fields, at fixed filling. For a
  magnetic host or a host with spin-orbit coupling it is the coupling of the
  $z$ components of the two moments. The fields repeat in every cell, so in a
  metal check that $J$ does not change in a larger supercell. `"LR"` uses
  linear response, $J_{ij}\propto\chi_{ij}(\omega=0)$, which is faster for
  many separations. It needs a host that is the same for the two spins, and a
  magnetic host or one with spin-orbit coupling raises `NotImplementedError`
- for `mode="pm"`: `ri`, `rj` the positions of the two impurities
  (required), each on a site of the unit cell of `h`, `nk=10`, `dj=None` the
  strength of the local exchange fields, 0.1 of the largest hopping by default.
  With several orbitals at one position the field acts on all of them. Give
  the site indices `ii`, `jj` in place of `ri`, `rj` to take one orbital.
  Take a supercell for two sites further apart than the unit cell
- for `mode="LR"`: `ii=0` the site in the cell at the lattice vector
  `R=[0,0,0]`, `jj=0` the site in the cell at the origin, `nk=100`, `T=None`
  the temperature of the electrons, by default $0.05\,t$ with $t$ the largest
  hopping. The coupling decays beyond about
  $v_F/(\pi T)$, and the sum over the mesh converges when `nk` is a few times $v_F/T$

`rkky.rkky_map(h,n=...)` computes it for many separations. On a bipartite
lattice at half filling it is ferromagnetic between sites of the same
sublattice and antiferromagnetic between different sublattices.

## h.get_ldos()
Compute the local density of states at one energy,

$$\rho_i(\omega) = -\frac{1}{\pi}\,\mathrm{Im}\, G_{ii}(\omega+i\delta),$$

on every site. This is what STM measures. See
[Local density of states](ldos.md).

Optional arguments:

- e: the energy $\omega$ (`energy` is also accepted)
- delta=None: broadening $\delta$, by default $0.001\,t$ in 0D and 1D,
  $0.05\,t$ in 2D and $0.17\,t$ in 3D, with $t$ the largest hopping, and
  the one that the k-mesh resolves when you give `nk`. With `mode="KPM"` it is
  the energy resolution, with `npol=200` polynomials by default
- nk=None: number of k-points per direction. It asks for the sum over that
  k-mesh when `mode` is not given
- operator=None: operator the LDOS is projected on, a name, a matrix or an
  `Operator`
- nrep=5: number of copies of the unit cell per direction in the returned
  arrays, `nrep=1` gives one cell. With `projection="TB"` the points are the
  sites of the crystal, and the middle cell is `h.geometry`
- mode=None: `"green"` (Green's function), `"arpack"` (diagonalization on a
  k-mesh) or `"KPM"` (Chebyshev expansion of each
  site, for large systems, see
  [Kernel polynomial method](kpm.md)). By default the Green's function in 1D,
  and in 2D and 3D the sum over a k-mesh, with a number of k-points that
  follows the hoppings and the shape of the cell. For a `delta` below the default one it is the
  Green's function in 2D, and `integration="triangle"` in 3D. The k-mesh is
  also taken when you give `nk`, `ks` or `num_bands`, for an operator that
  depends on k, and for a non-Hermitian Hamiltonian
- integration=None: how the k-mesh is summed, `"grid"`, `"triangle"` (linear
  interpolation of the bands) or `"qtci"` (2D only). The last two lose weight at an
  energy where two bands touch at points or along lines, such as a Dirac point
- num_bands=None: compute only this many states around `e`. The tails of the
  other states are missing, so `delta` has to be small
- npol, kpm_radius, scale, kpm_prec: only for `mode="KPM"`, the number of
  polynomials, the radius in hops around each site (`None` for the exact
  result), the energy window of the spectrum, and the precision
- projection="TB": `"TB"` (one value per site), `"TBRS"` (interpolated in
  real space) or `"atomic"` (with atomic orbitals)
- eigmode=None: non-Hermitian Hamiltonians only, the part of the complex
  eigenvalue compared with `e`, `"real"`, `"imag"` or `"complex"`. By default
  `"real"` for a real `e`, where the sum over the sites of one cell is `h.get_dos()` and
  not $-\mathrm{Im}\,\mathrm{Tr}\,G/\pi$, and `"complex"` for a complex one
  (see [Non-Hermitian Hamiltonians](non-hermitian.md))

Returns the x position, the y position and the LDOS

## h.get_multildos()
Compute the LDOS at many energies. Returns `(x,y,energies,ldos)`, with
`ldos` one row per energy. It also writes one file per energy in the folder
`MULTILDOS/`, with the total DOS in `MULTILDOS/DOS.OUT`, unless
`write=False`. The maps and the DOS have the same normalization as
`h.get_ldos()` and `h.get_dos()`.

Optional arguments:

- energies=linspace(-1,1,100): the energies
- delta=None: broadening, by default $0.01\,t$ in 0D and 1D, $0.05\,t$ in 2D
  and $0.17\,t$ in 3D, and the one that the k-mesh resolves when you give `nk`
- nk=None: k-points per direction, by default as in `h.get_ldos()`
- mode=None: `"diagonalization"`, `"green"` or `"KPM"`, with the options of
  `h.get_ldos()` in that mode. The default is chosen as in `h.get_ldos()`
- operator=None: operator the LDOS is projected on
- num_bands=None: for a very large sparse system, compute only about this
  many states per k-point, the ones closest to the middle of `energies`.
  The Lorentzian tails of the states more than 10 `delta` away can be
  missing, as in `h.get_multi_fermi_surface()`
- projection="TB": `"TB"` or `"atomic"`. An atomic map is drawn in the plane
  $z=0$, and the value at a point does not depend on the window that is drawn.
  When all the sites are in this plane, the integral of the map over one unit
  cell is the DOS. With sites out of the plane and in 3D, the map is a cut of a
  density normalized in the volume, which decays with the height of the sites. In
  a crystal the default broadening of these maps is $0.25\,t$, and $0.5\,t$ in 3D, and
  the default k-mesh is the one that resolves it
- verbose=True: with `False` nothing is printed

## h.get_chi()
Compute a non-interacting response function between two operators $A$ and
$B$ (density-density by default), $\chi_{AB}(\mathbf q,\omega)$, the
linear response of $\langle A\rangle$ to a perturbation $B$ with momentum
$\mathbf q$ and frequency $\omega$. It is the Lindhard sum over pairs of
states $|n\mathbf k\rangle$ and $|m\mathbf k+\mathbf q\rangle$, each pair
weighted by the difference of their Fermi occupations and by the matrix
elements of $A$ and $B$, with a pole at the energy difference of the pair,
broadened by $\delta$. At $\omega>0$ the occupied state is the one at
$\mathbf k+\mathbf q$, so $\chi(\mathbf q,\omega)$ shows the excitations of
momentum $-\mathbf q$. The result is the response of one site, averaged over
the sites of the unit cell.
See [Charge response and RKKY](charge-response.md).

Optional arguments:

- q=None: the momentum transfer. With `None` the response is averaged over
  all $\mathbf q$ of the mesh, the local response; use `q=[0.,0.,0.]` for
  the uniform response
- A=None, B=None: the two operators (by default the charge response: the
  identity, or $\tau_z$ with a factor $1/2$ for a Nambu Hamiltonian)
- energies, delta, nk: energies, broadening ($0.1\,t$ by default, with $t$ the
  largest hopping) and k-points per direction (60 by default). The default
  energies go from $-3t$ to $3t$. When $t$ is much smaller than another term,
  such as a Zeeman field, they miss its excitations, so give `energies`
- mode="trace": the average over the sites. `"matrix"` returns the response
  between every two sites, one matrix per energy, and `"diagonal"` the one of
  each site to itself
- broadening="lorentzian": `"lorentzian"` puts $\omega-i\delta$ in every
  denominator; `"mermin"` is Mermin's conserving form, with the exact static
  limit at any `delta`, for a density that `h` conserves (see
  [Charge response and RKKY](charge-response.md))

Returns energies and the response function. A non-Hermitian Hamiltonian
raises `NotImplementedError`.

## h.get_kpm_chi()
Compute the response function $\chi_{AB}(\mathbf q,\omega)$ of the total
operators $A$ and $B$ of a large sparse Hamiltonian from a Chebyshev
expansion, without diagonalizing. It is the formula of `h.get_chi()`, with
the same sign, for the operators summed over all the sites of the unit
cell, so it is the response of the whole cell and not the average of one
site. See [Response of a large system](charge-response.md#response-of-a-large-system).

Optional arguments:

- energies=None: the frequencies $\omega$
- A=None, B=None: the two operators, a name of `h.get_operator()`, an
  operator or a matrix of the unit cell (by default the identity)
- q=None: the momentum transfer, by default zero
- nk=1: k-points per direction
- delta=None: the half width of the line of one transition, by default
  $0.1\,t$ with $t$ the largest hopping. It sets the
  number of polynomials
- T=None: temperature, by default equal to `delta`
- kernel="jackson": `"jackson"`, a Gaussian line, or `"lorentz"`, a
  Lorentzian line
- ntries=10, trace=None, seed=None: the random vectors, or
  `trace="exact"` for every basis vector, the default for a system with at
  most `ntries` orbitals
- return_error=False: also return the statistical error

Returns `(energies,chi)`, with `chi` complex of shape `(nw,)`. Nambu
and non-Hermitian Hamiltonians raise `NotImplementedError`.

## h.get_spinchi_ladder()
Compute the transverse spin susceptibility $\chi_{+-}(\mathbf q,\omega)$,
dressed in the random phase approximation (RPA) with the Hubbard $U$ of a
mean-field Hamiltonian,

$$\chi^{RPA} = \chi_0\,(1-U\chi_0)^{-1} .$$

Here $S^\pm=S_x\pm iS_y$ are defined with respect to the $z$ axis. When the
magnetic moments do not point along $z$, or with a spin-orbit coupling that
flips the spin, $S^\pm$ also couples to $S_z$ and to the charge. The response
is then dressed with all of them together, as in `h.get_spinchi_full()`.

Its poles are the magnons, the spin waves that inelastic neutron scattering
and spin-polarized STM measure. The poles at $\omega>0$ of the response at
$\mathbf q$ are the magnons of momentum $-\mathbf q$, as in `h.get_chi()`. See
[Spin and charge response in the RPA](spin-response.md).

Optional arguments:

- q=None, energies, delta: as in `h.get_chi()`. With `q=None` each
  $\mathbf q$ is dressed and then averaged, which gives the local response
- nk=None: the k-mesh. With `RPA=True` it is the one of the mean-field
  calculation that gave `h`, and a different `nk` raises `ValueError`, since
  the state is self-consistent only on that mesh. With `RPA=False`, or for an
  `h` that does not come from a mean-field calculation, 60 as in `h.get_chi()`
- RPA=True: dress the response with the RPA; `False` gives the bare one. An
  interaction between different sites is treated in the pair basis of
  `h.get_transverse_spinchi()`
- T=None: temperature of the occupations. With `RPA=True`, by default the
  temperature of the mean-field calculation that gave `h`, so that the
  Goldstone mode stays at zero energy, also in a metal. With `RPA=False`, or
  for an `h` that does not come from a mean-field calculation, equal to
  `delta`
- mode="matrix": the response between every two sites. `"diagonal"` returns
  the one of each site to itself, and `"trace"` the average over the sites
- chi_prec=None: precision of the sum, `"single"` or `"double"`. By default
  single on the GPU and double on the CPU (see [GPU](gpu.md))

## h.get_spinchi_full()
Compute the spin susceptibility of the three spin components,
$\chi_{ab}(\mathbf q,\omega)$ with $a,b=x,y,z$ on every site, dressed in
the RPA with the Hubbard $U$ of a mean-field Hamiltonian. See
[Spin and charge response in the RPA](spin-response.md).

Optional arguments:

- q=None, energies, delta, nk=None, RPA=True, T=None, chi_prec=None: as in
  `h.get_spinchi_ladder()`
- mode="matrix": as in `h.get_spinchi_ladder()`. Here `"diagonal"` has the
  three spin components of every site, and `"trace"` is the average over all
  of them

Returns `(energies,chi)`, with `chi` one $3N\times3N$ matrix per frequency
for $N$ sites, in the order $(S_x,S_y,S_z)$ and then the site. At
$\omega>0$ the response at $\mathbf q$ shows the excitations of momentum
$-\mathbf q$, as in `h.get_chi()`. With a
Hubbard $U$ the spin is dressed together with the charge, four operators
per site, and for a Nambu Hamiltonian also with the onsite pairing, six
operators per site. The spin block is returned. This is
the derivative of the mean-field calculation that gave `h`. A calculation
with `fermi=` gives the response at a fixed chemical potential. A
calculation at a fixed filling, the default, gives the same for
$\mathbf q\neq0$, and at $\mathbf q=0$ the response with the number of
electrons held, $\chi_{ab}-\chi_{an}\chi_{nb}/\chi_{nn}$ (see
[Spin and charge response in the RPA](spin-response.md#fixed-filling-or-fixed-chemical-potential)).
A Nambu Hamiltonian with an
interaction between sites raises `NotImplementedError`, and so does a
superconductor whose mean-field calculation did not sum over every state of
the k-mesh: `integration="triangle"` or `"kpm"`, or an ultracell with an
energy cut.

## h.get_rpa_kernel_poles()
Compute the poles of the RPA kernel $1-V(\mathbf q)\chi(\mathbf q,\omega)$,
the frequencies of the collective modes or of the instabilities of the
interacting system.

Optional arguments:

- V=None (required): the interaction. A matrix for an onsite interaction,
  or a dictionary `{(n1,n2,n3): matrix}` (or a `MultiHopping`) for an
  interaction between cells, which is Fourier transformed to
  $V(\mathbf q)$
- A=None, B=None, q=None, energies, delta, nk: as in `h.get_chi()`, with the
  default energies and `delta` in units of the largest hopping. A pole
  belongs to one $\mathbf q$, so with `q=None` the kernel is built at
  $\mathbf q=0$ from the averaged response. The scan
  always starts at zero or below, so poles below the first frequency are
  returned too. The spacing of the grid has to resolve them

Returns an `(npoles,2)` array, one row per collective mode, sorted by
frequency: the frequency of the pole and its imaginary part. A small
imaginary part means a sharp mode. The poles at $\omega>0$ are the modes
of momentum $-\mathbf q$. A superconducting Nambu Hamiltonian
raises `NotImplementedError`: the kernel of one operator has no vertex for
the pairing and misses the phase mode.

## h.get_magnon_bands()
Compute the magnon bands of a magnetic mean-field state along a q-path.
See [Magnons](magnons.md).

Optional arguments:

- method="rpa": `"rpa"`, `"pair"` or `"tdhf"`. `"rpa"` takes the poles of
  the RPA spin response; it works for metals and insulators and needs a
  grid of frequencies. A longitudinal mode that moves the charge more than
  the spin is left to `h.get_plasmon_bands()`. `"pair"` keeps the pair index of the interaction,
  for density-density or exchange interactions between different sites.
  `"tdhf"` solves the time-dependent Hartree-Fock (electron-hole pair)
  eigenvalue problem; it needs no frequency grid, has an exact Goldstone
  mode, and needs a gapped state (or `metal=True`)
- qpath=None: the q-path, the default path of the geometry, a list of
  high-symmetry labels, or a list of vectors in reduced coordinates
- nq=None: with a list of vectors, the number of points of the path through
  them, so `qpath=[[0,0,0],[0.5,0,0]], nq=26` is 26 points from 0 to 1/2;
  without it the vectors are the q-points themselves. For the default or a
  labeled path, the density of points, 20 when not given
- energies, delta, nk: as in `h.get_spinchi_ladder()`, for `method="rpa"`;
  `nk` is the k-mesh of the mean-field calculation. By default the energies
  go up to 3 times the largest hopping, and `delta` is 0.1 times it (0.01
  times for `method="pair"`). When the hopping is much smaller than another
  term, such as a Zeeman field, give both. Modes above the last energy are not
  returned. The scan
  always starts at zero or below, so modes below the first frequency are
  returned too. The spacing of the grid has to resolve them
- T=None: for `method="rpa"` and `"pair"`, the temperature of the
  occupations, by default the temperature of the mean-field calculation that
  gave `h`, as in `h.get_spinchi_ladder()`
- nk, n, V: for `method="tdhf"`, the k-mesh (by default the one of the
  mean-field calculation, and a different one raises `ValueError`), the
  number of branches per q-point, and an interaction instead of `h.V`
- channel="acoustic": for `method="tdhf"` and `"pair"`, and for `"rpa"`
  with an interaction between sites, the spin-flip channel. `"acoustic"`
  has the Goldstone mode, `"exchange"` is the other one, with the gapped
  exchange mode of a ferrimagnet, `"both"` gives the two together, sorted
  by energy at each q-point, and `"all"` keeps every electron-hole pair. For
  a canted or spiral state `"acoustic"` keeps every pair, and `"exchange"`
  and `"both"` raise `ValueError`. With `"pair"` the names hold for positive
  frequencies, and below zero each channel shows the other one with a minus sign

Returns `(qs,ws,gammas)` for `method="rpa"`: the index of the q-point along
the path, the frequency of the pole and its imaginary part. The magnon at
$\mathbf q$ moves an electron from $\mathbf k$ to $\mathbf k+\mathbf q$, for the
three methods. With
`method="tdhf"` it returns `(qs,es)`, with `es` the magnon energy; an
imaginary part means that the mean-field state is unstable. A
superconducting Nambu Hamiltonian raises `NotImplementedError`; its spin
response is `h.get_spinchi_full()`.

## h.get_transverse_spinchi()
Compute the RPA spin response in the basis of the pairs of sites of the
interaction, instead of single sites. This allows a density-density
interaction between neighbors and an exchange interaction, which the
site-basis RPA cannot include. It works for metals and for non-collinear
states, and gives the full spin- and site-resolved $\chi(\omega)$.

Optional arguments:

- W=None: the interaction, by default the one of the mean-field calculation
- q=None, energies, delta: as in `h.get_chi()`. With `q=None` each
  $\mathbf q$ is dressed and then averaged, which gives the local response
- nk=None: the k-mesh, by default the one of the mean-field calculation that
  gave `h`, and 20 for any other `h`. A different `nk` raises `ValueError`
- T=None: temperature of the occupations, by default the temperature of the
  mean-field calculation that gave `h`, so that the Goldstone mode stays at
  zero energy, and a step ($T=0$) for any other `h`
- component=None: a pair of spin indices `(a,b)` to return only that block
- chi_prec=None: precision of the sum, as in `h.get_spinchi_ladder()`; on the
  CPU only `"double"`

Returns `(energies,chi)`, with `chi` a $3N\times3N$ matrix per frequency,
ordered as $(S_x,S_y,S_z)\times$ site. At $\omega>0$ the response at
$\mathbf q$ shows the excitations of momentum $-\mathbf q$, so the magnon that
`h.get_magnon_bands()` gives at $\mathbf q$ is in the response at
$-\mathbf q$. As `h.get_spinchi_full()`, it follows
the mean-field calculation: at a fixed filling the number of electrons is
held at $\mathbf q=0$.

## h.get_magnon_energies()
Return the magnon energies at one momentum `q`, from the spin-flip channel
of the time-dependent Hartree-Fock (Bethe-Salpeter) equation. Same arguments
as `h.get_magnon_bands(method="tdhf")`, with `q=[qx,qy,qz]` instead of the
q-path, as `sm.get_magnon_energies(q=...)` of a spin model. A large imaginary
part means that the mean-field state is unstable
against that excitation.

## h.get_goldstone_residual()
Return how far a magnetic mean-field state is from having a zero-energy
magnon at $Q=0$, as required by the Goldstone theorem without spin-orbit
coupling. It is $\|Mv\|/\|v\|$, with $M$ the time-dependent Hartree-Fock
matrix and $v$ a uniform rotation of all spins. It is proportional to the
convergence error of the mean field, so check it before trusting a magnon
dispersion.

Optional arguments:

- nk=None, V=None, channel="acoustic": as in `h.get_magnon_energies()`, one
  channel at a time, so `"both"` raises `ValueError`. `nk` is the k-mesh of
  the mean-field calculation, and 10 for an `h` that does not come from one
- relative=True: divide by the largest transition energy, to compare models
  with different bandwidths

## h.get_magnon_chern()
Return the Chern number of a group of magnon bands of time-dependent
Hartree-Fock, from the Berry fluxes of the magnon states through the
plaquettes of a mesh of $\mathbf Q$, with the sign of `h.get_chern()`. Call
it on a two-dimensional magnetic mean-field state; the magnons take the k-mesh of the mean-field calculation.
See [Magnons](magnons.md#chern-number-of-a-magnon-band).

Optional arguments:

- bands=(0,): the group of bands, counted from the lowest magnon, a
  contiguous list; a degenerate group goes in whole
- nq=12: the points of the mesh of $\mathbf Q$ along each reciprocal
  lattice vector
- shift=(0.,0.): the offset of the mesh, in units of the reciprocal lattice
  vectors; a magnet with no gap at $Q=0$ and no net moment needs one
- tol=1e-6: the smallest overlap of the states at two neighboring points of
  the mesh that is accepted
- full_output=False: return the record below instead of the number
- nk=None, V=None, channel="acoustic", nv, nc, check_su2, metal: as in
  `h.get_magnon_energies()`, one channel at a time, so `"both"` raises
  `ValueError`
- metric=None: the inner product of the overlaps, `None` (Euclidean) or
  `"casida"`; the integer does not depend on it

Returns a float, an integer up to roundoff. With `full_output=True` it
returns a record with the fields `chern`; `fluxes`, the Berry flux of each
plaquette, an `(nq,nq)` array; `max_flux`, the largest flux in modulus, where
for one band a value close to $\pi$ means that `nq` has to grow; `qs`, the
points of the
mesh, `(nq,nq,3)`; `energies`, the energies of the group at `qs`,
`(nq,nq,n)`; `gap`, the smallest distance to the other magnons on the mesh;
`bound`, the smallest distance of the top of the group below the Stoner
continuum; and `min_overlap`.

It raises `ValueError` when the group touches another magnon at a point of
the mesh, when the states at two neighboring points are almost orthogonal,
when the mean-field state is unstable (a complex or a negative magnon
energy), when `bands` is not contiguous, and when the Hamiltonian is not
two-dimensional. A spinon mean field converged with `decoupling="bond"`
raises `NotImplementedError`.

## h.get_magnon_thermal_hall()
Return the thermal Hall conductivity $\kappa_{xy}$ of the magnons of
time-dependent Hartree-Fock, at the temperatures `T`, with $k_B=\hbar=1$
and per layer. The Berry curvature is taken with the metric
$\mathrm{diag}(1,-1)$ of the bosons, with each magnon at the center of its
electron-hole pair. Call it on a two-dimensional magnetic mean-field state;
the magnons take the k-mesh of the mean-field calculation. See
[Magnons](magnons.md#thermal-hall-conductivity-of-magnons).

Optional arguments:

- T=1.0: the temperatures, a number or a list
- bands=None: the magnon bands, counted from the lowest one of one spin-flip
  channel, a contiguous list; `None` is every band below the Stoner continuum
  on the whole mesh, in the two channels
- nq=24: the points of the mesh of $\mathbf Q$ along each reciprocal
  lattice vector. The error falls as $1/n_q^2$, and it is 1 to 3% at `nq=24`
- shift=(0.,0.): the offset of the mesh, in units of the reciprocal lattice
  vectors
- convention="center": where the pair sits, `"center"`, `"electron"`,
  `"hole"`, or `"cell"` (every orbital at the origin of its cell, the
  convention of the fluxes of `h.get_magnon_chern()`)
- metric="casida": the inner product of the Berry curvature, `"casida"` or
  `"euclidean"`
- tol=1e-6: the smallest overlap of the states at two neighboring points of
  the mesh that is accepted
- full_output=False: return the record below instead of the numbers
- channel=None: the spin-flip channel. `None` is the sum of the two,
  `"both"`, when `bands` is not given, and `"acoustic"` when it is, which
  leaves out the other half of the magnons of an antiferromagnet. `"acoustic"`
  and `"exchange"` give the part of one channel. A state that is not collinear
  has no such channels, and all its magnons enter
- nk=None, V=None: as in `h.get_magnon_energies()`. `nk` is the k-mesh of
  the mean-field calculation, and 10 for an `h` that does not come from one

Returns $\kappa_{xy}$, a float for one temperature and an array for a list.
With `full_output=True` it returns a record with the fields `T`, `kappa`,
`kappa_T` ($\kappa_{xy}/T$), `bands`, `channels` (the channel of each band,
`"acoustic"`, `"exchange"`, or `"all"` for a state that is not collinear),
`chern` (one per band), `fluxes` (`(nb,nq,nq)`), `energies` (`(nb,nq,nq)`),
`qs`, `gap` (the smallest distance between two bands of one channel on the
mesh), `bound` (the smallest distance below the Stoner continuum) and `edge`, the weight of the magnons at the
largest electron-hole separation that the mesh `nk` allows, which must be
small. It raises `ValueError` when two bands of one channel touch at a point of
the mesh, when `bands` is given with `channel="both"`, for a temperature that
is not positive and for an unknown convention. A spinon mean field converged
with `decoupling="bond"` raises `NotImplementedError`, as for
`h.get_magnon_chern()`.

## h.get_densitychi_RPA()
Compute the RPA charge response

$$\chi^{RPA}(\mathbf q,\omega) = \chi_0\,[1-V(\mathbf q)\chi_0]^{-1}$$

for a density-density interaction with onsite $U$, first, second and third
neighbor $V_1,V_2,V_3$ and a general $V(r)$. The interaction is the one of
the mean-field calculation that gave `h`, when there is one. Its poles are
plasmons or charge-density-wave instabilities.

Optional arguments:

- V1=None, V2=None, V3=None, U=None, Vr=None: the interaction, as in
  `h.get_mean_field_hamiltonian()`. By default the one of the mean-field
  calculation that gave `h`, with the Fock term of an interaction between
  sites, and no interaction for any other `h`. A `U` different from the
  one of the mean-field calculation raises `ValueError`, and so does another
  interaction between sites when that calculation had one. A nonzero `U` on a
  spinless Hamiltonian, where it has no meaning, raises it too
- V1, V2, V3 and Vr can also be given for an `h` whose mean-field
  calculation had only a Hubbard $U$, or for an `h` from no mean-field
  calculation. They then enter with their Hartree term only
- T=None: temperature of the occupations. With the interaction of a
  mean-field calculation, the temperature of that calculation; otherwise
  equal to `delta`
- rcut=None: range of `Vr`, every pair of sites closer than `rcut`, a site
  with itself included; `None` means 5 in a periodic system and all pairs in
  a finite one
- q=None, energies, delta: as in `h.get_chi()`
- nk=None: the k-mesh. With the interaction of the mean-field calculation it
  is the k-mesh of that calculation, and a different `nk` raises
  `ValueError`; otherwise 60, as in `h.get_chi()`
- mode="matrix": as in `h.get_spinchi_ladder()`

Returns `(energies,chi)`, with `chi` one $N\times N$ matrix per frequency
for $N$ sites. At $\omega>0$ the response at $\mathbf q$ shows the excitations
of momentum $-\mathbf q$, so the plasmon that `h.get_plasmon_bands()` gives at
$\mathbf q$ is in the response at $-\mathbf q$. In a spinful Hamiltonian an
onsite $U$ dresses the charge together with the spin, four operators per site, and the charge block is
returned (see
[Spin and charge response in the RPA](spin-response.md#spin-and-charge-respond-together)).
For a Nambu Hamiltonian the onsite pairing enters too, six operators per
site (see
[Spin and charge response in the RPA](spin-response.md#charge-and-spin-response-of-a-superconductor)).
For a superconductor this response conserves the charge, and `V1`, `V2`,
`V3` or `Vr` raise `NotImplementedError`, as does a superconductor
converged with `integration="triangle"` or `"kpm"`. A Nambu Hamiltonian from
a mean-field calculation with an interaction between sites raises
`NotImplementedError` too. For an `h` from a mean-field
calculation at a fixed filling, the default, the total charge does not
respond at $\mathbf q=0$: the result is zero for one site per cell (see
[Spin and charge response in the RPA](spin-response.md#fixed-filling-or-fixed-chemical-potential)).
The compressibility needs a calculation with `fermi=`, or a small
$\mathbf q$.

## h.get_plasmon_bands()
Compute the plasmon bands, the poles of the RPA charge response along a
q-path. The charge analog of `h.get_magnon_bands()`.

Optional arguments:

- V1=None, V2=None, V3=None, U=None, Vr=None: the interaction, as in
  `h.get_densitychi_RPA()`
- qpath=None, nq=None, energies, delta, nk: as in `h.get_magnon_bands()`

Returns `(qs,ws,gammas)`, as `h.get_magnon_bands()`. The plasmon at
$\mathbf q$ moves electrons from $\mathbf k$ to $\mathbf k+\mathbf q$. In a magnet a
longitudinal mode that moves the spin more than the charge is left to
`h.get_magnon_bands()`, with `channel="all"` for an interaction between
sites. A superconducting Nambu Hamiltonian raises `NotImplementedError`;
its charge response is `h.get_densitychi_RPA()`.

## h.get_bse()
Solve the Bethe-Salpeter equation for excitons, the bound electron-hole
pairs, on top of a mean-field Hamiltonian, and return a `BSE` object. In
the basis of transitions $v\mathbf k\to c\mathbf k+\mathbf Q$,

$$(\epsilon_{c\mathbf k+\mathbf Q}-\epsilon_{v\mathbf k})A_{vc\mathbf k}
+\sum_{v'c'\mathbf k'}K_{vc\mathbf k,v'c'\mathbf k'}A_{v'c'\mathbf k'} = E_X A_{vc\mathbf k},$$

with $K$ the direct (attractive) minus the exchange (repulsive) kernel. The
excitons below the band gap are the peaks of optical absorption. See
[Excitons](excitons.md).

Optional arguments:

- V=None: the electron-hole interaction. `None` uses the one of the
  mean-field calculation, an exchange `J1` included; with an exchange,
  `screening` and `solver="qtt"` are refused. A term that changes the
  occupied states, added to `h` after the mean-field calculation, is refused
  too, so add it before. Otherwise a dictionary
  `{(n1,n2,n3): matrix}`, or a matrix for an onsite interaction, with the
  convention $H=\frac{1}{2}\sum_{ij,\mathbf d} W_{ij}(\mathbf d)n_i n_j$.
  The sum counts each bond from its two ends, so write $V_1$ in both
  directions, or $2V_1$ in only one;
  `bsetk.interaction.density_interaction` builds one from `U`, `V1`, `V2`,
  `V3`, `Vr`
- Q=None: total momentum $\mathbf Q$ of the exciton, by default zero
- nk=None: k-points per direction. With the interaction of the mean field
  (`V=None`) it is by default the k-mesh of that mean field, where the
  Goldstone mode of a magnet is at zero energy. Otherwise it is 10, and 16
  for `solver="qtt"`. The matrix has $n_v n_c N_k$ rows, so in 2D the time
  grows as `nk` to the sixth power. For the honeycomb lattice with spin it is
  2.5 s at `nk=10` and 2 minutes at `nk=20`, and `nk=24` is above `max_memory`.
  After a mean field with a large `nk`, give a smaller one here
- nv=None, nc=None: only the `nv` highest valence and `nc` lowest
  conduction bands; `None` takes all
- kernel="full": `"full"`, `"direct"` (only the attraction), `"exchange"`
  (only the exchange, which is the RPA) or `"none"` (free transitions)
- tda=False: Tamm-Dancoff approximation, keeping only the resonant block
- max_memory=2.0: stop, with an error, if the matrix needs more than this
  many GB
- screening=None: the interaction in the direct term. `None` uses the bare
  one, which is time-dependent Hartree-Fock. `"rpa"` uses the static RPA
  screened interaction $W=\varepsilon^{-1}v$ from the bands of `h`.
  `"crpa"` does the same without the transitions inside the `nv`/`nc`
  window. A `ScreenedInteraction` uses one computed before. The exchange
  term always uses the bare interaction. A fitted Hubbard $U$ is already
  screened and should not be screened again
- nkW=None: k-mesh for the screening, by default `nk`; it must be a
  multiple of `nk`
- channel="charge": `"charge"` builds the dielectric matrix on the sites and
  keeps spin rotation symmetry; `"orbital"` uses the full spin-orbital
  matrix. They are the same for a spinless Hamiltonian
- solver="dense": `"dense"` diagonalizes the full matrix, and is the only
  one without the Tamm-Dancoff approximation. `"iterative"` finds the lowest
  excitons without building the matrix, for large k-meshes. `"qtt"` uses a
  tensor-network compression, with a cost that grows as $\log N_k$. The last
  two need `tda=True` (see [Excitons](excitons.md))
- neig=None: number of excitons for `solver="iterative"` (4 by default);
  `"qtt"` only gives one
- gauge="auto": fixes the arbitrary phase of the Bloch states, needed by
  `solver="qtt"`. It does not change any energy

`solver="qtt"` also takes `tolerance` (default `1e-6`), `maxbonddim`,
`maxdim`, `nsweep`, `cutoff`, `coarse_nk` and `unfolding`.

The `BSE` object has `energies`, `amplitudes` (the resonant amplitudes
$A_{vc}(\mathbf k)$), `amplitudesY` (the antiresonant ones, zero with
`tda`), `pairs` (the label `(ik,iv,ic)` of each transition), and the
methods `get_energies(n)`, `get_binding_energies(n)` and
`get_lowest_transition()`. With `solver="iterative"` and `"qtt"`, ask for
enough excitons with `neig`, since a larger `n` in these methods raises
`ValueError`. The last method gives the lowest free transition, from which
binding energies are measured.

## h.get_exciton_energies()
Return the exciton energies $E_X$, sorted. Same arguments as `h.get_bse()`,
and `n=None` to keep only the `n` lowest. With `solver="iterative"`, `n` is
also the number of excitons it computes when `neig` is not given.

## h.get_exciton_binding_energies()
Return the binding energies of the excitons, the lowest free transition
minus $E_X$. A positive value means a bound exciton. Same arguments as
`h.get_exciton_energies()`.

## h.get_exciton_states()
Return `(energies,amplitudes)` of the excitons, with the amplitudes
$A_{vc}(\mathbf k)$ indexed by the transition, whose label `(ik,iv,ic)` is
in `pairs.labels` of the `BSE` object. Same arguments as
`h.get_exciton_energies()`.

## h.get_exciton_bands()
Return the exciton band structure $E_X(\mathbf Q)$, one Bethe-Salpeter
calculation per q-point along a path.

Optional arguments:

- qpath=None, nq=None: the q-path and its number of points, as in
  `h.get_magnon_bands()`
- n=None: keep only the `n` lowest excitons at each q-point
- V, nk, nv, nc, kernel, tda, max_memory, screening, nkW: as in
  `h.get_bse()`

Returns `(qs,es)`: the index of the q-point along the path and the exciton
energy. The energy is complex at a q-point where the mean-field state is
unstable. Note that `nv` and `nc` must not cut a degenerate group of bands
(a spinful Hamiltonian without spin-orbit coupling or magnetism needs even
`nv` and `nc`); otherwise a warning is printed.

## h.get_exciton_chern()
Return the Chern number of a group of exciton bands of the Bethe-Salpeter
equation, from the Berry fluxes of the exciton states through the plaquettes
of a mesh of $\mathbf Q$, with the sign of `h.get_chern()`. Call it on a
two-dimensional mean-field state. See
[Excitons](excitons.md#chern-number-of-an-exciton-band).

Optional arguments:

- bands=(0,): the group of bands, counted from the lowest exciton of
  positive energy, a contiguous list
- nq=12, shift=(0.,0.), tol=1e-6, full_output=False: as in
  `h.get_magnon_chern()`
- V=None, nk=None, nv=None, nc=None, kernel="full", tda=False, screening,
  max_memory: as in `h.get_bse()`; only the dense solver
- metric=None: as in `h.get_magnon_chern()`; the integer does not depend on
  it

Returns a float, or with `full_output=True` the record of
`h.get_magnon_chern()`, where `bound` is the distance below the lowest
electron-hole transition. It raises `ValueError` in the cases of
`h.get_magnon_chern()`, also when an exciton binds below zero energy or has
a negative norm, and `NotImplementedError` for `solver="iterative"` and
`solver="qtt"`.

## h.get_exciton_kdos_bands()
Return the exciton density of states $A(\mathbf Q,\omega)$ along a q-path,
the exciton bands as a spectral function, optionally projected with an
operator on the electron or on the hole. It uses a Chebyshev expansion of
the Tamm-Dancoff BSE, so it works on k-meshes where `h.get_exciton_bands()`
is too expensive.

Optional arguments:

- qpath=None, nq=None: the q-path and its number of points, as in
  `h.get_exciton_bands()`
- energies=None: the energy grid, by default 200 points over the spectrum
- delta=None: the broadening, by default $0.05\,t$ with $t$ the largest hopping.
  The cost grows as one over `delta`
- operator=None: an operator as in `h.get_bands(operator=...)`, for example
  `"sublatticeA"` or `"Sz"`
- particle="electron": the particle the operator acts on, `"electron"` or
  `"hole"`
- ntries=20, seed=0: the random vectors of the trace; it is exact once
  `ntries` reaches the number of pairs
- method="kpm": `"kpm"` for the Chebyshev expansion, `"dense"` for the full
  diagonalization
- V, nk, nv, nc, kernel, screening, nkW, channel: as in `h.get_bse()`

Returns `(qs,es,ds)`, flat arrays as in `h.get_kdos_bands()`: the index of
the q-point along the path, the energy and the spectral weight per unit
cell.

## h.get_exciton_structure_factor()
Return the excitonic dynamical structure factor $S(\mathbf Q,\omega)$ along
a q-path, the response to a density fluctuation at momentum $\mathbf Q$
measured by EELS and inelastic x-ray scattering. Dark excitons do not
appear in it.

Optional arguments: qpath, nq, energies, delta, method, V, nk, nv, nc,
kernel, screening, nkW and channel, as in `h.get_exciton_kdos_bands()`.

Returns `(qs,es,ss)`, flat arrays as in `h.get_kdos_bands()`.

## h.get_screened_interaction()
Return the static RPA screened interaction
$W(\mathbf q)=\varepsilon^{-1}(\mathbf q)v(\mathbf q)$, with
$\varepsilon = 1 - v\chi_0$ built from the bands of `h`, as a
`ScreenedInteraction` object.

Optional arguments:

- V=None: the bare interaction $v$, as `V` in `h.get_bse()`. `None` uses
  `h.V`; note that a fitted Hubbard $U$ is already screened
- nk=None: k-mesh for the sum over $\mathbf k$ and for the grid of
  $\mathbf q$, by default as in `h.get_bse()`
- screening="rpa": `"rpa"` (all transitions screen) or `"crpa"` (the
  transitions in `exclude` do not)
- exclude=None: `(vbands,cbands)` that do not screen, needed by `"crpa"`
- channel="charge": `"charge"` or `"orbital"`, as in `h.get_bse()`
- chi_prec=None: precision of $\chi_0$, `"single"` or `"double"`; by default
  single on the GPU and double on the CPU

The object has `qs`, `Wq`, `chi0`, `bare`, `epsmin` (the smallest
eigenvalue of $\varepsilon$ on the mesh), `.at(q)` for the value at a
q-point and `.get_dict()` for the interaction in real space. If an
eigenvalue of $\varepsilon(\mathbf q)$ reaches zero it raises an error: the
mean-field state has a charge or spin instability at that wavevector.

## h.get_polarizability()
Return `(qs,chi0)`, the static polarizability $\chi_0(\mathbf q)$ on the
k-mesh, in the spin-orbital basis, with shape `(nq,norb,norb)`. Takes `nk`,
`exclude` and `chi_prec` as `h.get_screened_interaction()`.

## h.get_fermi_surface()
Compute the spectral weight $\pi A(\mathbf k,\omega)$ on a 2D k-mesh at one
energy, with $A$ the spectral function of `h.get_kdos_bands()`. A state at the
energy $\omega$ gives $1/\delta$. At $\omega=0$ it is the Fermi surface, as
seen by ARPES. See
[Spectral functions](spectral-functions.md).

Optional arguments:

- e=0.0: the energy $\omega$, or a list of energies; with a list the weight
  has one column per energy
- nk=50: k-points per direction, or a pair `(nx,ny)`
- delta: broadening, by default $6t/n_k$ with $n_k$ the smaller of the two and $t$
  the largest hopping
- operator=None: operator that weights the spectral function, for example
  `"sz"`, `"valley"` or `"unfold"`
- mode="eigen": diagonalize every $H_{\mathbf k}$. A non-Hermitian Hamiltonian
  needs `"full"`, which gives $-\mathrm{Im}\,\mathrm{Tr}\,G$ (see
  [Non-Hermitian Hamiltonians](non-hermitian.md#the-two-spectral-functions-of-a-non-hermitian-hamiltonian))
- primal_mesh=False: use the Brillouin zone of the primitive cell, for a
  supercell built with `store_primal=True`; this is the mesh of an unfolded
  Fermi surface (see [Band unfolding](unfolding.md#unfolded-fermi-surface))

Returns kx, ky and the spectral weight

## h.get_multi_fermi_surface()
Compute the Fermi surface at many energies, and write one file per energy in
the folder `MULTIFERMISURFACE/`. The weight is $\pi A(\mathbf k,\omega)$, as in
`h.get_fermi_surface()`. The density of states is `h.get_dos()`.

Optional arguments:

- energies=[0.0]: the energies
- delta=None: broadening, by default $0.01\,t$ with $t$ the largest hopping
- nk: k-points per direction, by default $6t/\delta$
- operator, primal_mesh: as in `h.get_fermi_surface()`
- full_bz=False: use a periodic k-mesh that covers the Brillouin zone once.
  The mean of the weight over the k-points, divided by $\pi$, is then the
  density of states
- numw=None: compute only about this many states per k-point, the ones
  closest to the middle of `energies`, for a very large sparse system
  without an operator. The Lorentzian tails of the states more than 10
  `delta` away can be missing: up to 6% of the weight for a flat density of
  states, and more in a gap or at a Dirac point

## h.get_surface_kdos()
Compute the spectral function at the surface and in the bulk of a
semi-infinite system, from the surface Green's function. The surface states
of a topological insulator appear here as bands inside the bulk gap. See
[Spectral functions](spectral-functions.md).

Optional arguments:

- kpath: the k-path (generated if not given)
- energies, delta: energies and broadening
- operator: an operator that weights the spectral function, as `"sz"` for a
  spin-resolved one

Returns k, energy, surface spectral weight and bulk spectral weight; also
writes `KDOS.OUT`. For a two-dimensional crystal k is the momentum along the
edge, the first component of each k-point. For a three-dimensional one it is
the position along the k-path, from 0 to 1, as in `h.get_kdos_bands()`.

## h.get_qpi()
Compute the quasiparticle interference pattern, the Fourier transform of
the LDOS modulation around a defect, as measured by Fourier-transform STM
(2D systems only). See [Quasiparticle interference](qpi.md). Returns
`(q,energies,qpi)`, with `qpi` one row per energy and one column per
wavevector, and also writes the maps to `MULTIQPI/` and the DOS per unit
cell to `DOS.OUT`.

Optional arguments:

- energies, nk: as above
- delta=None: broadening, by default $0.1\,t$ with $t$ the largest hopping
- mode="response": `"pm"` computes the autocorrelation of the
  momentum-resolved spectral function, the QPI of a real scatterer;
  `"response"` uses a joint density of states of the clean bands, and does
  not accept a superconductor;
  `"tmatrix"` computes a single impurity in the infinite system
  with the T-matrix, and `"born"` the same impurity to first order
- nsuper=2: number of Brillouin zones of the wavevectors per direction,
  centered at zero (for Cartesian ones, the window in units of
  $2\pi/a$)
- operator=None: weight of the spectral function in `"pm"`. For a
  superconductor the default is the electron part, and `"unfold"` also takes
  only the electron part. Any other operator is used as it is given, so multiply it with
  `h.get_operator("electron")` to leave out the holes
- reciprocal=True: Cartesian wavevectors for `"pm"` and `"response"`, in units
  of $2\pi/a$ with $a$ the length of the shorter lattice vector; with
  `False`, and always for `"tmatrix"` and
  `"born"`, they are in units of the reciprocal lattice vectors
- impurity=None: the impurity of `"tmatrix"` and `"born"`, a number (onsite
  potential on the first site of the cell), one onsite potential per site,
  or a matrix with the dimension of the cell
- nunfold=1: unfold the QPI of a supercell to the Brillouin zone of the
  primitive cell, given as the linear size of the supercell (`np.sqrt(3)`
  for the $\sqrt3\times\sqrt3$ one)
- write=True: with `False` no file is written
- verbose=None: with `False` nothing is printed, with `True` the k-points
  of `"pm"` are printed too

## h.get_qpi_impurity()
Compute the quasiparticle interference with real impurities: they are put
in a supercell, the LDOS is computed in real space, and it is Fourier
transformed (2D systems only). Returns `(r,ldos_r,q,qpi_q)`, with the
positions `r` in the lattice of `h.geometry`. For a superconductor the LDOS is
the electron part, as in `h.get_qpi(mode="tmatrix")`, while `h.get_ldos()`
takes the whole Nambu site by default.

Optional arguments:

- nsuper=10: size of the supercell (a number or `(n1,n2)`)
- impurities=[]: list of dictionaries, each
  `{"position"|"index": ..., "onsite": v}` or
  `{"position"|"index": ..., "vacancy": True}`, with a real `v`. The
  impurity goes to the site closest to `position`, and a vacancy is an onsite
  potential of $10^5$ times the largest hopping, or of `"strength"` if given.
  For an impurity with gain or loss use `h.get_qpi(mode="tmatrix")`
- energies=0.0, nk: as above
- delta=None: broadening, by default $0.05\,t$ with $t$ the largest hopping
- write=True, output_folder="QPI_IMPURITY": also write the maps to files

## h.get_spin_splitting_density()
Compute the spin splitting of a collinear magnet as a function of energy.
Each pair of spin-up and spin-down bands contributes its squared splitting
$(\epsilon_{n\uparrow}-\epsilon_{n\downarrow})^2$, broadened by a
Lorentzian at the mean energy of the pair, so the integral over energy is
the squared splitting summed over bands and averaged over the Brillouin
zone. The bands are paired in order of energy in the cell given, as in
`h.get_average_spin_splitting()`, so use the primitive magnetic cell. It is
the quantity that shows an altermagnet, spin-split bands without net
magnetization. Returns `(energies,values)`. See
[Altermagnets](altermagnets.md).

Optional arguments:

- energies: the energies (by default 400 points from -3 to 3)
- delta=None: broadening, by default $0.05\,t$ with $t$ the largest hopping,
  or the one that the k-mesh resolves when you give `nk`
- nk=None: k-points per direction, by default as many as the broadening needs
- tol=1e-7: largest spin-mixing matrix element accepted; above it the
  method raises an error, since the spin splitting is not defined with
  spin-orbit coupling or non-collinear order

## h.get_average_spin_splitting()
Return one number: the spin splitting of a typical band, averaged over the
bands and over the Brillouin zone. At each k-point the spin-up and the
spin-down bands are paired in order of energy, in the unit cell given. A
splitting that is the same for every state, as the one of a uniform Zeeman
field, gives the same number in every cell. For an altermagnet use the
primitive magnetic cell: in a supercell the folded bands are paired with
others that are closer in energy, so the number can only be equal or lower.

Optional arguments:

- nk=20: k-points per direction
- tol=1e-7: as above

Use `h.get_spin_splitting_vs_energy()` to get the largest splitting instead
of the typical one.

## h.get_spin_splitting_vs_energy()
Compute the largest spin splitting $|\epsilon_{n\uparrow}-\epsilon_{n\downarrow}|$
over the Brillouin zone, as a function of the mean energy of the pair.
Returns `(energies,values)`, in the same form as
`h.get_spin_splitting_density()`.

Optional arguments:

- nk=100: k-points per direction
- energies=None: centers of the energy bins; otherwise `nbins` points from
  `emin` to `emax`
- nbins=400, emin=None, emax=None: used without `energies`; by default the
  range of the energies found
- tol=1e-7: as above

Empty bins are `0.0`.

## h.get_spin_chern()
Return the spin Chern number $(C_+-C_-)/2$ of a two-dimensional spinful
insulator. The occupied states are split by the sign of the projected spin
$P s_z P$, so the result stays quantized when $s_z$ is not conserved, for
example with Rashba coupling. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- operator="sz": the spin component, a name, a matrix or an `Operator`
- nk=40: k-points per direction
- write=True: with `False` nothing is written to `CHERN.OUT` and
  `BERRY_CURVATURE.OUT`

It raises `ValueError` if the projected spin has no gap, the system is a
metal, or two bands touch at the Fermi energy, as at the Dirac points of
graphene.

## h.get_bott_index()
Return the Bott index of the states below zero energy of a two-dimensional
periodic supercell, taken at $k=0$,

$$B = \frac{1}{2\pi}\,{\rm Im}\,{\rm Tr}\log\left(VUV^\dagger U^\dagger\right),
\qquad U = Pe^{2\pi iX}P,\quad V = Pe^{2\pi iY}P,$$

with $X$ and $Y$ the fractional coordinates along the two lattice vectors.
It is the Chern number of a disordered or amorphous sample when the
supercell is larger than the localization length. It is an integer also for
a too small supercell and for a gapless system, so check that it does not
change with the size. Its sign follows the order of the lattice vectors, as
for `h.get_chern()`. See
[Topology in real space](real-space-topology.md).

Optional arguments:
- tol=1e-8: the smallest distance of an energy level to zero that is
  accepted

It raises `ValueError` if the Hamiltonian is not two dimensional or has a
level at zero energy.

## h.get_kpm_chern_marker()
Return the local Chern marker of every site of a finite flake, at a cost
linear in the number of sites,

$$C_a = \frac{2\pi}{A_a}\sum_{\alpha\in a}{\rm Im}\left[PX_aP,PY_aP\right]_{\alpha\alpha},$$

with $P$ the projector on the states below zero energy from a Chebyshev
expansion, $X_a$ and $Y_a$ the positions measured from the site $a$, every
matrix restricted to the sites within `radius` hops of $a$, and $A_a$ the
area of the site. Deep in the bulk of an insulator it tends to the marker
of `topology.real_space_chern()`, exponentially with the radius. The same
marker is `topology.real_space_chern(h,mode="kpm")`. Returns the positions
and the marker. See [Topology in real space](real-space-topology.md).

Optional arguments:
- radius=6: the sites around each site that enter its marker, in hops of
  the Hamiltonian
- npol=200: the number of Chebyshev polynomials of the projector
- kpm_radius=None: the hops around each orbital kept in the Chebyshev
  recursion, equal to `radius` if None
- operator=None: weight the marker with an operator, as for
  `topology.real_space_chern()`, with each site as the origin of the
  positions
- scale=None: the bound of the spectrum, estimated if None; a given one
  has to exceed the spectral radius by more than 1%

It raises `ValueError` if the Hamiltonian is not zero dimensional, or if a
given `scale` is within 1% of the spectral radius. A large flake should be
built with `g.get_hamiltonian(is_sparse=True)`.

## h.get_multipole_chiral_number()
Return the multipole chiral number of a two-dimensional chiral-symmetric
sample, a supercell of $L_x\times L_y$ unit cells,

$$N_{xy} = \frac{1}{2\pi i}\,{\rm Tr}\log\left(\bar Q_A\bar Q_B^\dagger\right),
\qquad \bar Q_s = U_s^\dagger Q_s U_s ,$$

with $U_s$ the states of the sublattice $s$ from the singular value
decomposition of the block of the Hamiltonian between A and B, and $Q_s$ the
phase $e^{-2\pi i xy/L_xL_y}$ of the unit cell $(x,y)$, counted from a corner
of the sample, on the sublattice $s$. It is an integer for any sample, and
in a sample larger than the localization length of the corner modes it is
the number of zero modes at each corner of the open flake, on A at the
corner $(0,0)$ when it is positive. Returns a float, not rounded. See
[Topology in real space](real-space-topology.md).

Arguments:
- cells: the number of unit cells $(L_x,L_y)$ of the sample, as in
  `h.get_supercell(cells)`, at least 4 each; required

Optional arguments:
- chiral=None: the chiral operator, a matrix, a name or an operator acting
  inside each unit cell; the default is the sublattice of the geometry,
  with the first orbital on A
- boundary="periodic": the sample closed into a torus; "open" takes the
  open flake
- tol=1e-8: on the torus, the smallest distance to zero of an energy level
  that is accepted; a closing at a momentum the torus does not sample is
  not detected

It raises `ValueError` if the Hamiltonian is not two dimensional, if the
sample has fewer than 4 unit cells along a direction, if the chiral operator
does not anticommute with it, if a unit cell has more states on one
sublattice than on the other, and on the torus if a level is at zero energy,
and `TypeError` if the chiral operator is a plain function.

## h.get_spin_bott_index()
Return the spin Bott index $(B_+-B_-)/2$ of a two-dimensional spinful
periodic supercell at $k=0$, with the occupied states split by the sign of
$P s_z P$ and $B_\pm$ the Bott index of each half. It is the spin Chern
number of a disordered sample, and its parity is the $Z_2$ invariant. See
[Topology in real space](real-space-topology.md).

Optional arguments:
- operator="sz": the spin component, a name, a matrix or an `Operator`
- tol=1e-8: the smallest distance to zero of an energy level and of an
  eigenvalue of $P s_z P$ that is accepted

It raises `ValueError` if the Hamiltonian is spinless, not two dimensional,
or has a level at zero energy, or if an eigenvalue of $P s_z P$ is within
`tol` of zero. The result can be a half-integer when $B_++B_-$ is odd, which
needs broken time reversal.

## h.get_mirror_chern()
Return the mirror Chern number $(C_{+i}-C_{-i})/2$ of a two-dimensional
insulator with the mirror symmetry $z\to -z$, with $C_{\pm i}$ the Chern
numbers of the two mirror sectors. The mirror is found from the geometry and
the Hamiltonian; without it the method raises `ValueError`, as it
does for a metal or for two bands that touch at the Fermi energy.

Optional arguments:
- nk=40: k-points per direction

## h.get_winding_number()
Return the winding number of a one-dimensional Hamiltonian with chiral
symmetry,

$$W = \frac{1}{2\pi i}\int dk\,\partial_k \log\det q(k),$$

with $q(k)$ the off-diagonal block of $H(k)$ in the basis where the chiral
operator is diagonal. It is the number of zero modes at each end of an open
chain. It raises `NotImplementedError` for a non-Hermitian Hamiltonian, and
`GapClosedError` when the gap closes. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- chiral=None: the chiral operator, a name, a matrix or an `Operator`; by
  default the sublattice operator of a normal Hamiltonian and
  $\sigma_y\tau_y$ on each site of a Nambu one. It raises `ValueError` if it
  does not anticommute with the Hamiltonian
- nk=200: k-points in the Brillouin zone

## h.get_quadrupole_moment()
Return the quadrupole moment $q_{xy}$, 0 or 1/2, of a two-dimensional
insulator with the mirrors $M_x$ and $M_y$ and two occupied bands, from the
nested Wilson loop. Another number of occupied bands raises `ValueError`, and
so do occupied bands that touch the ones above them. A value 1/2 means corner charges $\pm e/2$, a higher-order topological
insulator. See [Topological invariants](topological-invariants.md).

Optional arguments:
- nk=40: k-points per direction
- nocc=None: number of occupied bands, counted from the lowest; by default
  the bands below zero energy
- tol=1e-4: smallest distance of the Wannier bands from 0 and 1/2; below it
  the Wannier gap is closed and the method raises `ValueError`

## h.get_wannier_sector_polarization()
Return the polarization of one sector of the Wannier bands, along the
direction perpendicular to the first Wilson loop, from the nested Wilson
loop. It is given modulo 1, in $[-1/4,3/4)$, so that 0 and 1/2 are not at
the edge of the interval.

Optional arguments:
- loop=0: direction of the first Wilson loop
- sector="+": the Wannier bands with $0<\nu<1/2$, or `"-"` for
  $-1/2<\nu<0$
- gauge="lattice": all orbitals at the origin of the cell, or `"atomic"`,
  each orbital at its position. With `"atomic"` the centers $\nu$ of the
  sectors are measured from the mean position of the orbitals, and the result
  from the origin of the coordinates. The sites have to be written in one
  compact cell, so that this mean position is the center of the mirrors
- nk=40, nocc=None, tol=1e-4: as in `h.get_quadrupole_moment()`

## h.get_symmetry_eigenvalues(op,k)
Return the eigenvalues of the point-group operation `op` on the occupied
states at the momentum `k`, sorted by their phase. `op` comes from
`topology.rotation_operation(n,center)` or
`topology.inversion_operation(center)`, and `k` has to be one of
`topology.invariant_momenta(h,op)`. For a spinful Hamiltonian a rotation
acts on the spin too, so $C_n$ has eigenvalues with $\lambda^n=-1$. The
method raises `ValueError` when `op` is not a symmetry, when `op` moves `k`,
and when the gap closes at `k`. A mean-field Hamiltonian keeps `op` only
up to the error of the loop, and there the gap at `k` has to be larger than
twice the term that breaks `op`. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- nocc=None: number of occupied bands, counted from the lowest; by default
  the bands below zero energy

## h.get_chern_mod_n()
Return the Chern number modulo $n$, an integer between 0 and $n-1$, of a
two-dimensional insulator with a $C_n$ rotation about the $z$ axis, from the
rotation eigenvalues of the occupied bands at the rotation-invariant
momenta. A Chern number $-1$ gives $n-1$. The sign is the one of
`h.get_chern()`, so it changes when $\vec a_1$ and $\vec a_2$ are exchanged.
It raises `ValueError` when the occupied bands touch the ones above them. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- n=None: 2, 3, 4 or 6; by default the largest one that is a symmetry
- center=(0,0,0): a point of the rotation axis
- nocc=None: as in `h.get_symmetry_eigenvalues()`

## h.get_corner_charge()
Return the fractional charge at each corner of a $C_n$-symmetric flake of a
spinless two-dimensional insulator with time reversal and zero polarization,
in units of $|e|$ and modulo 1, from the rotation eigenvalues of the
occupied bands. It is the total charge of the electrons and the ions. The
method raises `ValueError` when the polarization is not zero, or when the
occupied bands touch the ones above them. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- n=None: 2, 4 or 6; by default the largest one that is a symmetry. For
  $n=2$ the result is the charge of each half of the flake
- center=(0,0,0): the center of the unit cell from which the flake is built
- nocc=None: as in `h.get_symmetry_eigenvalues()`

## h.get_z4_indicator()
Return the $Z_4$ indicator of a three-dimensional insulator with inversion,
from the parities of the occupied states at the eight time-reversal-invariant
momenta: $\kappa_1=\frac14\sum_K(n_K^+-n_K^-)$ modulo 4 for a spinful
Hamiltonian with time reversal, and $z_4=\frac12\sum_K(n_K^+-n_K^-)$ modulo 4
otherwise. $\kappa_1=2$ with zero $Z_2$ indices is a second-order topological
insulator, and $z_4=2$ with a zero Chern vector is an axion insulator. It
raises `ValueError` when the occupied bands touch the ones above them. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- center=None: the inversion center, found automatically by default. With a
  nonzero weak index $\kappa_1$ depends on it: moving it by $\vec a_i/2$
  changes $\kappa_1$ by $2\nu_i$ modulo 4
- nocc=None: as in `h.get_symmetry_eigenvalues()`

## h.get_parity_z2()
Return the $Z_2$ invariant of an insulator with time reversal and inversion,
from the inversion eigenvalues at the time-reversal-invariant momenta: $\nu$,
0 or 1, in two dimensions, and the strong and weak indices
$(\nu_0,(\nu_1,\nu_2,\nu_3))$ in three. It
raises `ValueError` when the occupied bands touch the ones above them. See
[Topological invariants](topological-invariants.md).

Optional arguments:
- center=None: the inversion center; by default it is searched among the
  midpoints of the first site and its images
- nocc=None: as in `h.get_symmetry_eigenvalues()`

## h.get_composite_fermion_hall()
Return the Hall conductivity, in units of $e^2/h$, of the composite fermion
state of a two-dimensional band at a fractional filling. Each electron
carries `nflux` flux quanta, the composite fermions fill an integer number
of the subbands of the band in this field, and with $C$ their Chern number
the result is $\sigma_{xy}=C/(1+n_{\rm flux}C)$. The flux and $C$ are taken
with respect to the $z$ axis, so exchanging $\vec a_1$ and $\vec a_2$ does not
change the result. It is `nan` when the gap of the composite fermions is
closed. See
[Fractional filling of a Chern band](topological-invariants.md#fractional-filling-of-a-chern-band-composite-fermions).

Arguments:
- filling: the fraction of all the states that is occupied, a number or a
  `Fraction`
- nflux=2: the flux quanta attached to each electron, an even number; 2 when
  the carriers see a band with $C=1$ (the electrons of a $C=1$ band, the
  holes of a $C=-1$ band), $-2$ in the opposite case
- nk=20: the k-mesh of the supercell of the composite fermions, `nk` x `nk`,
  for the Chern number. The edges of the gap are searched over $\mathbf k$
  starting from this mesh, so a gap that closes between its points is found
- gaptol=1e-6: the gap below which the state counts as gapless

## h.get_composite_fermion_gap()
Return the gap of the composite fermions above their filled bands, in the
energy units of the Hamiltonian, at the filling and `nflux` of
`h.get_composite_fermion_hall()`. A negative value means that the bands
overlap. In this mean-field picture it is the energy to add one composite
fermion. Optional argument: nk=20, as above.

## h.get_composite_fermion_hamiltonian()
Return the Hamiltonian of the composite fermions at the filling and `nflux`
of `h.get_composite_fermion_hall()`. It is a supercell of $q$ cells, $q$ the
denominator of the number of electrons per cell, in a uniform field of
$n_{\rm flux}$ flux quanta per electron. The Fermi energy is at zero, in the
middle of the gap above the filled bands, so `get_bands()` gives their
Hofstadter spectrum and `get_chern()` their Chern number. Optional argument:
nk=20, the k-mesh from which the edges of the gap are searched.

## h.get_chern()
Return the Chern number of the occupied bands,

$$C = \frac{1}{2\pi}\int_{BZ} \Omega(\mathbf k)\, d^2k ,$$

with $\Omega$ the Berry curvature. It is the quantized Hall conductivity
$\sigma_{xy} = C\,e^2/h$, and the number of chiral edge states. It raises
`GapClosedError`, a kind of `ValueError`, when the occupied bands touch the
ones above them. See [Topological invariants](topological-invariants.md).

Optional arguments:
- nk: k-points per direction, 10 with `integration="grid"`, more in a
  metal without an operator (150 for the honeycomb lattice, 300 for the
  square lattice), and 20 with `integration="qtci"`; with
  `integration="wannier"`, k-points along each Wilson loop, 30 by default
- integration="grid": how the integral is done. `"grid"` sums the Berry
  curvature on an `nk` x `nk` mesh; for a gapped system without an
  operator the result is an integer. `"qtci"` does the sum with tensor cross interpolation, with
  `nk` rounded up to a power of two and the curvature computed at a part of
  the k-points; it is useful with an operator and a small gap.
  `"wannier"` counts the winding of the hybrid Wannier centers
- nt=100: for `integration="wannier"`, the number of momenta in the other
  direction; close to a gap closing, check the result with a larger `nk`
  and `nt`
- nocc=None: for `integration="wannier"`, the number of occupied bands; by
  default the bands below zero energy
- operator=None: an operator that restricts the Berry curvature, as in
  `h.get_berry_curvature()`
- write=True: also write the Chern number to `CHERN.OUT` and the Berry
  curvature to `BERRY_CURVATURE.OUT`

It raises `GapClosedError` when the occupied bands touch the
ones above them at a point, as in graphene or in a nodal superconductor, and
when a flat band is at the Fermi energy. With an operator it raises only when
the operator is not zero on the states that touch. So a layer with a gap has
its Chern number, projected on that layer, also next to a decoupled layer
without a gap. In a
metal it returns a number that is not quantized. With the default mesh this
number is 1 to 10% too small for a Haldane model and for a Rashba ferromagnet.
In a supercell the error is larger, 40% in a 3x3 cell, and `mode="Green"` gives
it within 1% there.
In a metal with several sites per cell and a low symmetry it also depends on
the choice of the cell, for any mesh. For the Hall conductivity of a metal use
`h.get_anomalous_hall_conductivity()`.

## h.get_anomalous_hall_conductivity()
Return the intrinsic Hall conductivity of a two- or three-dimensional
metal or insulator, the Berry curvature integrated over the Fermi sea, in
units of $e^2/h$ in 2D,

$$\sigma_{xy} = \frac{1}{2\pi}\sum_n\int_{BZ} f(E_n(\mathbf k)-\mu)\,\Omega_n(\mathbf k)\, d^2k .$$

Inside a gap it is the Chern number of `h.get_chern()`. In 3D the integral
runs over the 3D zone with $1/(2\pi)^2$ in front, and the result is in
units of $e^2/h$ per unit length; a stack of Chern layers with spacing $c$
gives $C/c$. See [Topological invariants](topological-invariants.md).

Optional arguments:
- fermi=0.: the Fermi energy $\mu$, a number or an array, which then gives
  an array
- T=0.: the temperature of the Fermi function
- nk=100: k-points per direction. In a Weyl semimetal the error is a few
  percent at `nk=100`, and it goes up and down with `nk`
- integration="triangle": `"triangle"` integrates the Fermi step exactly in
  each triangle of the mesh and converges as $1/n_k^2$ in a metal;
  `"grid"` sums the Fermi function on the mesh points, which in a metal
  needs a mesh spacing below $T$
- bloechl=None: add the Bloechl correction to the triangle weights, on by
  default; it lowers the error at a given `nk`
- degeneracy_tol=1e-6: bands closer than this, in units of the hopping,
  count as one degenerate multiplet
- direction="xy": the plane of $\sigma_{ab}$, `"xy"`, `"yz"` or `"zx"`
  (a reversed pair flips the sign). In 2D only `"xy"` and `"yx"` exist, and
  $x$ and $y$ are in the plane of the lattice, also for a layer that is
  tilted in space

It raises `ValueError` if the Hamiltonian is not two or three dimensional, and
`NotImplementedError` for a Nambu or a non-Hermitian Hamiltonian.

## h.get_berry_curvature()
Return the Berry curvature of the occupied bands,

$$\Omega(\mathbf k) = i\sum_{n\in\mathrm{occ}}\left(\langle\partial_{k_x}u_n|\partial_{k_y}u_n\rangle - \langle\partial_{k_y}u_n|\partial_{k_x}u_n\rangle\right),$$

as a map over the Brillouin zone, `(kx,ky,berry)`, three flat arrays. This
is the curvature that `h.get_chern()` integrates.

In two dimensions the map covers a whole number of Brillouin zones, and the curvature
is per unit area of the reduced zone, whose area is one. Each value is the
Berry flux through a small plaquette around the k-point, divided by its area,
and the plaquettes fill the window. So the Chern number of an insulator is
`np.mean(berry)/(2*np.pi)`, the same as `h.get_chern()`. With `mode="Green"`
or with an operator each value is the curvature at the k-point, and the mean
is the integral when `nk` resolves the curvature. In a metal the mean
converges slowly with `nk`. There use `h.get_anomalous_hall_conductivity()`.

Optional arguments:

- nk=100: k-points per direction (the map has `nk*nk` points, and
  `berry.reshape(nk,nk)` has `kx` along the first index)
- reciprocal=True: `kx,ky` in Cartesian coordinates, in units of $2\pi/a$
  with $a$ the length of the shorter lattice vector, to plot a hexagonal
  Brillouin zone without distortion. The map covers a rectangle centered at
  $\Gamma$ made of whole zones: one zone for a square lattice, a square of
  side $|\mathbf b_1|$; two zones for a hexagonal lattice, of sides
  $|\mathbf b_1|$ and $\sqrt{3}|\mathbf b_1|$. A lattice without such a
  rectangle (an oblique one) gets the parallelogram of its two reciprocal
  lattice vectors, one zone, whose points are not on a rectangular grid.
  With `reciprocal=False`, `kx,ky` are reduced coordinates from $-1$ to $1$,
  four zones
- mode="Wilson": `"Wilson"` uses the Fukui-Hatsugai-Suzuki plaquettes;
  `"Green"` uses the Green's-function Kubo formula, and is used
  automatically with `operator`
- operator=None: weight the curvature with an operator, for example
  `"valley"` for the valley-resolved curvature (see [Operators](operators.md)).
  The Bloch phases are then taken from the positions of the sites, so the
  map does not depend on which cell each site is assigned to. Without an
  operator every orbital is at the origin of its cell, so the two maps differ
  at each k-point
- nsuper=1: number of copies of the window in each direction
- kpath: compute along a k-path instead of on a 2D mesh; for a curvature
  to plot next to the bands, `h.get_berry_curvature_path()` is simpler
- delta=None: for `mode="Green"`, the energy that keeps the curvature finite
  where an occupied and an empty band touch. It enters at the k-points whose
  direct gap is below `10*delta`. By default it is 0.001 times the largest
  hopping between two sites, which is $t$ in most models. A non-Hermitian
  Hamiltonian does not use it, and raises an error at a k-point where the
  gap closes
- window=None: `[emin,emax]`, take the states with an energy inside this
  window instead of the ones below zero. It needs `mode="Wilson"` without an
  operator. With a small gap it needs a large `nk`, otherwise the mean is not
  the Chern number
- write=True: also write the map to `BERRY_MAP.OUT`

## h.get_berry_curvature_path()
Return the Berry curvature of the occupied bands along a k-path, the same
$\Omega(\mathbf k)$ as `h.get_berry_curvature()`, as `(index,berry)`: the
index of each k-point of the path and the curvature there. It is the
curvature to plot under a band structure, where its peaks show the k-points
of small gaps.

Optional arguments:

- kpath=None: the k-path, a list of k-points or of high-symmetry labels; by
  default the k-path of `h.get_bands()`
- nk=600: number of k-points of the path
- reciprocal=False: with `True`, the k-points of `kpath` are Cartesian, in
  the coordinates of `h.get_berry_curvature()`, instead of reduced
- dk=0.01: side of the plaquette of the Wilson loop, in reduced coordinates
- mode="Wilson", operator=None, delta=None, window=None: as in
  `h.get_berry_curvature()`
- write=True: also write the k-points and the curvature to
  `BERRY_CURVATURE.OUT`

## h.get_quantum_geometric_tensor()
Return the quantum geometric tensor of a set of bands $S$ at one k-point,

$$Q_{\mu\nu}(\mathbf k) = \sum_{n\in S}\langle\partial_\mu u_n|\left(1-P_S\right)|\partial_\nu u_n\rangle ,$$

with $P_S$ the projector on the bands. Its real part is the quantum metric
and its imaginary part is $-\Omega/2$, with $\Omega$ the Berry curvature.
See [Quantum geometry](quantum-geometry.md).

Optional arguments:
- k=[0.,0.,0.]: the k-point
- occ_idxs=None: the band indices of $S$; by default the bands with
  $E<0$, as in `h.get_chern()`
- non_abelian=False: with `True`, return the full tensor in the orbital
  basis, $\sum_{m,n\in S}|u_m\rangle Q^{mn}\langle u_n|$, a matrix for each
  pair of directions, which does not depend on the choice of basis inside a
  degenerate subspace
- degeneracy_tol=1e-8: if a band of $S$ is degenerate with a band outside
  it within this tolerance, the method raises `ValueError`
- gauge="atomic": `"atomic"` uses the positions of the orbitals in the
  Bloch phase, the physical quantum geometry; `"lattice"` puts every orbital
  at the origin of its cell
- coordinates="reduced": derivatives along the reduced momenta, or
  `"cartesian"` along $k_x$, $k_y$, $k_z$

## h.get_quantum_metric()
Return the quantum metric $g_{\mu\nu}=\mathrm{Re}\,Q_{\mu\nu}$, with the same
arguments as `h.get_quantum_geometric_tensor()`.

## h.get_dvector_non_unitarity()
Return the non-unitarity vector of a triplet superconductor,
$\vec q = i(\vec d \times \vec d^*)$, on each site, for a BdG Hamiltonian
(see [Superconductivity](superconductivity.md)). It is real, zero for a
unitary state, and otherwise is the spin of the Cooper pairs: parallel to
the magnetization in a ferromagnetic triplet superconductor, and along $+z$
for pure $\Delta_{\uparrow\uparrow}$ pairing.

The average over $\mathbf k$ is computed as a sum over the bonds, so it is
exact and it needs no k-mesh.

Returns an array of shape (number of sites, 3).

## h.write_non_unitarity()
Write $\vec q$ as a map in real space to `NON_UNITARITY_MAP.OUT`, with
columns $(x,y,z,q_x,q_y,q_z)$.

Optional arguments

- nrep = 2: number of copies of the unit cell in each direction

## h.get_average_dvector()
Return the squared components $(|d_x|^2,|d_y|^2,|d_z|^2)$ of the d-vector of
a BdG Hamiltonian, averaged over $\mathbf k$. The average is exact, with no
k-mesh.

Optional arguments

- spatial_sum = True: average over the sites, returning one 3-vector
- non_unitarity = False: average instead the squared components of the matrix
  $Q_{ij}(\mathbf k)=i\sum_l \vec d_{il}\times\vec d^*_{jl}$ between the sites
  of the cell, which is $\vec q(\mathbf k)$ for one site per cell. The result
  is the same in a supercell. It only says whether the state is non-unitary,
  not the direction; use `h.get_dvector_non_unitarity()` for the vector.

## h.get_superfluid_weight()
Return the superfluid weight tensor $D_s^{ab}$ of a BdG Hamiltonian in one,
two or three dimensions, the response of the supercurrent to a phase
gradient,

$$D_s^{ab} = \frac{\partial^2\Omega(\mathbf A)}{\partial A_a\,\partial A_b}\Big|_{\mathbf A=0},$$

with $\Omega$ the grand potential and $\mathbf A$ a vector potential. It sets
the London penetration depth, $\lambda^{-2}\propto D_s$. See
[Superconductivity](superconductivity.md).

Optional arguments:

- nk=None: k-points per direction. By default the k-mesh of the mean-field
  calculation that gave `h`, and 20 for any other `h`
- T=None: temperature. By default the one of the mean-field calculation that
  gave `h`, and 0 for any other `h`. A mean-field temperature of $10^{-4}$ times
  the largest hopping or below counts as 0
- mode="kubo": `"kubo"` uses the multiband Kubo formula, and
  `"finite_difference"` the numerical second derivative of the grand
  potential
- gauge="atomic": `"atomic"` uses the full bond vector in the phase (the
  physical Peierls substitution), `"lattice"` only the lattice vector
- decompose=False: with `True`, return a dictionary with `"total"`,
  `"conventional"`, `"geometric"`, `"delta"` and `"gauge"`; the conventional
  part comes from the band dispersion and the geometric part from the
  quantum metric

Returns a `(dim,dim)` array, or a dictionary with `decompose=True`.
`decompose=True` raises `ValueError` when the decomposition is not defined
(the pairing is not uniform and onsite, or there is no time-reversal
symmetry), and with `mode="finite_difference"`. Its `"total"` is the sum of
the two parts, and differs from the result without `decompose` by the error
of the k-mesh.

## h.get_bkt_temperature()
Return the Berezinskii-Kosterlitz-Thouless temperature of a 2D BdG
Hamiltonian, from the Nelson-Kosterlitz condition
$T_{\rm BKT} = (\pi/8)D_s(T_{\rm BKT})$, with $|\Delta|$ kept fixed. Arguments
`nk=None`, `tmax=None`, `tol=1e-6`, `maxiter=60`, `maxexpand=20`, `memory=2`
and `gauge`.
By default `nk` is the k-mesh of the mean-field calculation that gave `h`, and
20 for any other `h`. $|\Delta|$ is the one stored in `h`, so converge `h` at low
temperature first.
`tmax` is the upper end of the search, $(\pi/8)D_s(0)$ by default; it is
doubled up to `maxexpand` times if needed, and if no crossing is found the
method raises `ValueError`. `memory` is the memory in GB used to keep the
k-points between temperatures. A smaller value gives the same result, only
slower. Returns a number, or 0 when $D_s(0)=0$. A state with a negative $D_s$ is
unstable against a twist of the phase. The method raises `ValueError` for it,
and also when the k-mesh is too coarse, for example for a small pairing. An
unstable state can still give a number on a coarse k-mesh, so compare it with a
larger `nk`.

## h.get_nonlinear_drude_conductivity()
Compute the $l$-th order nonlinear Drude conductivity
$\sigma^{x^{l_1}y^{l_2};b}$ of a collinear magnet, the current along $b$
of order $E^l$ in the electric field, for spin $s$,

$$\sigma_s^{x^{l_1}y^{l_2};b} = (-e/\hbar)^{l+1}\prod_{p=1}^{l}\frac{1}{1/\tau-ip\omega}
\int\frac{d^Dk}{(2\pi)^D}\, f^{(0)}_s\,
\frac{\partial^{l+1}\epsilon_s}{\partial k_x^{l_1}\partial k_y^{l_2}\partial k_b},$$

with $l=l_1+l_2$, $f^{(0)}_s$ the Fermi function and $\epsilon_s$ the bands of
spin $s$. The lowest order that is not zero
gives the wave index of an altermagnet ($d$: 1, $f$: 2, $g$: 3, $i$: 5; a
$p$-wave magnet has none, and $l=0$ is always zero). Spin must be
conserved. See [Altermagnets](altermagnets.md).

Optional arguments

- field = "x": one character per power of the electric field, for example
  "yyyyy" for the fifth-order response to $E_y$
- current = "x": direction of the current
- channel = "spin": "spin", "charge", "up" or "dn"
- nk = 100: k-points per direction
- T = None: temperature of the occupations, $0.05\,t$ by default, with $t$ the largest
  hopping
- fermi = 0.0: chemical potential
- tau = 1.0: relaxation time $\tau$; at $\omega=0$ the $l$-th order scales
  as $\tau^l$
- omega = 0.0: frequency of the field, which enters as
  $\prod_{p=1}^{l}1/(1/\tau - ip\omega)$; for a real field
  $\mathrm{Re}\,E e^{-i\omega t}$ the current at the harmonic $l\omega$ is
  $2^{1-l}\,\mathrm{Re}[\sigma E^l e^{-il\omega t}]$, and for a static field
  it is $\sigma E^l$
- degeneracy_tol = 1e-8: relative band spacing below which bands are taken
  as degenerate

Returns a complex number. Around a Dirac point the integrand of order $l$
grows as $q^{1-l}$ close to it, so for $l$ larger than the dimension $D$ the
integral does not converge once the temperature reaches the point. A line of
touchings in 3D counts as $D=2$. When more than 1% of such an order comes from
there, it is computed again with `nk+1` and `nk+2`. A change above 10% raises
`ValueError`, and one between 1% and 10% gives a warning. A larger `nk` helps
when the integral has a limit, and a lower `T` takes the weight of the point
away. A small gap that the k-mesh does not resolve can pass without a warning

## h.get_nonlinear_drude_components()
All components of the $l$-th order nonlinear Drude conductivity, as a
dictionary `{"x^l1 y^l2;b": value}`. It uses one k-mesh for all components,
so it is faster than separate calls. In 3D, or when a lattice vector has a
component along $z$, the keys are
`{"x^l1 y^l2 z^l3;b": value}`, with the fields and the current along $x$,
$y$ and $z$.

## h.get_nonlinear_drude_orders()
For each order $l = 0$ to `lmax`, the largest
$|\sigma^{x^{l_1}y^{l_2};b}|$ over the components of that order, and over
those with $z$ too when `h.get_nonlinear_drude_components()` gives them. The
lowest $l$ with a nonzero value is the wave index.

Optional arguments

- lmax = 6: highest order
- every optional argument of `h.get_nonlinear_drude_conductivity()`

Returns a list of numbers. An order that changes by more than 10% with `nk` (see
`h.get_nonlinear_drude_conductivity()`) is NaN, with a warning

## h.get_optical_conductivity()
Compute the optical conductivity tensor $\sigma_{ab}(\omega)$ with the
Kubo-Greenwood formula, with an intraband (Drude) and an interband part.
$\mathrm{Re}\,\sigma_{aa}$ is the optical absorption, and the DC limit of
$\sigma_{xy}$ is the Hall conductivity. See
[Optical conductivity](optical-conductivity.md).

Optional arguments:

- energies=None: the frequencies $\omega$, by default 100 values from
  0 to $4t$ with $t$ the largest hopping
- nk=None: k-points per direction, by default 100 in 1D, 58 in 2D and 28 in 3D
- T=None: temperature (by default equal to `delta`)
- delta=None: broadening $\eta$, by default $0.1\,t$ with $t$ the largest hopping
- intraband=True, interband=True: include each of the two parts
- component=None: for example `"xy"`, to return only that component
- degeneracy_tol=1e-6: relative tolerance to treat two bands as degenerate
- integration="grid": `"grid"` sums over the k-mesh; `"triangle"` integrates
  the resolvent exactly over the triangles of the mesh (tetrahedra in 3D),
  for a broadening below the mesh resolution; `"qtci"` does the same on a $2^R\times2^R$ mesh built
  from a quantics tensor cross interpolation, 2D only. See
  [Small broadening](optical-conductivity.md#small-broadening). `"kpm"`
  expands the absorption in Chebyshev polynomials and takes the reactive
  part from its Kramers-Kronig transform, at a cost linear in the number of
  orbitals, for a large supercell or flake. See
  [Large systems](optical-conductivity.md#large-systems)
- tolerance=1e-6: relative accuracy of the interpolation, only for `"qtci"`

With `integration="kpm"` the defaults change to `nk=1`, and the keywords are
`delta` (the half width of the line of one transition, which sets the number
of polynomials), `kernel="jackson"` or `"lorentz"`, `ntries=10` random
vectors, `trace="stochastic"` or `"exact"`, `seed=None`, `fermi=0.`,
`return_error=False` to also return the statistical error,
`reactive=True`, which with `False` returns only the absorptive part,
`memory=2.`, the memory in GB for the stored Chebyshev vectors (on a GPU,
for the arrays on the card), and `kpm_prec=None`, double precision, or
`"single"` on a GPU (`gpu.set_gpu(True)`), which is faster. It does not
separate the intraband and interband parts.

Returns `(energies,sigma)`, with `sigma` complex of shape `(nw,3,3)`, or
`(nw,)` with `component`. The unit is $e^2/\hbar$ times $a^{2-d}$ in $d$
dimensions, so $e^2/h$ is $1/(2\pi)$ in 2D. Nambu Hamiltonians, and
`"qtci"` in 3D, raise `NotImplementedError`.

## h.get_dc_conductivity()
Compute the DC conductivity tensor $\sigma_{ab}$ of a large sparse
Hamiltonian from a Chebyshev expansion, without diagonalizing. The default
is the Kubo-Bastin formula, which keeps the Fermi sea, so in the gap of a
Chern insulator $2\pi\sigma_{xy}=-C$. `mode="singleshot"` is the
Kubo-Greenwood formula, at zero temperature by default,
$\sigma_{aa}=\frac{1}{\pi V}{\rm Tr}[v_a{\rm Im}G\,v_a{\rm Im}G]$ with
$G=(E_F+i\delta/2-H)^{-1}$, for the longitudinal conductivity at a small
broadening. See [Large systems](optical-conductivity.md#large-systems).

Optional arguments:

- fermi=0.: the Fermi level, or an array of them at almost no extra cost
- mode="bastin": `"bastin"` or `"singleshot"`
- nk=1: k-points per direction
- T=None: temperature, by default equal to `delta`, and zero for
  `"singleshot"`
- delta=None: the half width of the line of one transition, by default
  $0.1\,t$ with $t$ the largest hopping. It sets the
  resolution. When the hopping is much smaller than another term, such as a
  Zeeman field, give `delta`, since the default asks for many polynomials
- kernel=None: `"jackson"` by default, or `"lorentz"`, the kernel of the Hall
  part, `"bastin"` only. The longitudinal part does not depend on it, and a
  clean metal gives the Drude value $D/\delta$ in both modes. For the Lorentz
  kernel `lorentz_lambda`, 3 by default, has to be at least 1.705
- ntries=10, trace=None, seed=None: the random vectors, or
  `trace="exact"` for every basis vector, the default for a system with at
  most `ntries` orbitals
- component=None: for example `"xy"` to return only that component;
  `"singleshot"` gives only `"xx"`, `"yy"` and `"zz"`
- return_error=False: also return the statistical error
- kpm_prec=None: double precision; on a GPU (`gpu.set_gpu(True)`)
  `"single"` is faster and moves $\sigma_{xy}$ by about $10^{-5}e^2/\hbar$;
  `"singleshot"` runs on the CPU in double precision

Returns a real array of shape `(3,3)`, or `(len(fermi),3,3)` for an array of
Fermi levels, in the units of `h.get_optical_conductivity()`. With
`"singleshot"` the off-diagonal entries are NaN.

## h.get_dielectric_function()
Compute the relative dielectric tensor from the optical conductivity,
$\varepsilon_{ab}(\omega)=\varepsilon_\infty\delta_{ab}+i\sigma_{ab}(\omega)/(\varepsilon_0\omega)$,
with the symmetric interband part of the band modes divided by $\omega+i\eta$ so that
an insulator has a finite static constant at $\omega=0$.
${\rm Im}\,\varepsilon_{aa}$ is the absorption and ${\rm Re}\,\varepsilon_{aa}$
the dispersion. See
[Dielectric function](optical-conductivity.md#dielectric-function).

Optional arguments:

- energies=None: the frequencies $\omega$; $\omega=0$ is accepted for an
  insulator in the band modes only, and with an anomalous Hall conductivity
  only for a `component` that has no Hall part, such as `"xx"`
- thickness=None: the effective thickness of a 2D layer in units of the
  geometry, required in 2D
- length_unit=1.0: the length unit of the geometry in Angstrom
- energy_unit=1.0: the energy unit of the Hamiltonian in eV
- eps_inf=1.0: the background $\varepsilon_\infty$ of the bands not in the model
- component=None: for example `"xx"`, to return only that component
- return_error=False: also return the statistical error, with
  `integration="kpm"` only

Every other keyword goes to `h.get_optical_conductivity()`, so `integration`
selects the band modes or `"kpm"`. Returns `(energies,epsilon)`, with
`epsilon` complex and dimensionless, of shape `(nw,3,3)` or `(nw,)` with
`component`. It is defined in 2D and 3D only.

## h.get_orbital_magnetization()
Compute the total orbital magnetization of a finite flake,
$M_z={\rm Tr}[f(H)\,m_z]$ with $m_z=-\frac{1}{2}(\mathbf r\times\mathbf v)_z$,
for electrons, from the eigenstates or from a Chebyshev expansion, whose cost
is linear in the number of sites. In the bulk gap of a Chern insulator $dM_z/dE_F=CA/(2\pi)$, with $A$
the area of the flake. See
[Orbital magnetization of a flake](real-space-topology.md#orbital-magnetization-of-a-flake).

Optional arguments:

- fermi=0.: the Fermi level, or an array of them
- T=0.: temperature
- mode=None: `"ED"`, the eigenstates, or `"kpm"`, the Chebyshev expansion. By
  default `"ED"` up to 3000 orbitals, and `"kpm"` above or when a keyword of
  the expansion is given
- delta=None: the resolution of the expansion, well below the gap and $T$. By
  default 0.01 times the largest hopping
- ntries=10, trace=None, seed=None: the random vectors, or
  `trace="exact"` for every basis vector, the default for a system with at
  most `ntries` orbitals
- volume=None: divide by this volume, for example the area; by default the
  total moment
- return_error=False: also return the statistical error

Returns a float, or an array for an array of Fermi levels. A periodic or a
Nambu Hamiltonian raises `NotImplementedError`.

## h.get_shg_conductivity()
Compute the second-harmonic conductivity $\sigma_{abc}(2\omega;\omega,\omega)$,
the current at $2\omega$ driven by a field at $\omega$,
$J_a(2\omega)=\sigma_{abc}E_b(\omega)E_c(\omega)$, symmetric in $b$ and $c$.
It is zero in a crystal with inversion symmetry. See
[Second-harmonic generation](optical-conductivity.md#second-harmonic-generation).

Optional arguments:

- energies=None: the fundamental frequencies $\omega$, by default 100 values
  from 0 to $4t$ with $t$ the largest hopping
- nk=None: k-points per direction, by default 100 in 1D, 58 in 2D and 28 in 3D
- T=None: temperature (by default equal to `delta`)
- delta=None: broadening $\eta$ of each frequency, by default $0.1\,t$
  with $t$ the largest hopping
- components=None: one component such as `"xxx"`, a list of them, or all 27
- gauge="velocity": `"velocity"`, or `"length"` as a check for an insulator
  at `T=0` with no degenerate bands
- degeneracy_tol=1e-6: relative tolerance to treat two bands as degenerate in
  the length gauge

Returns `(energies,sigma)`, with `sigma` a complex array of length `nw` for one
component and a dictionary of such arrays for a list. The unit is
$e^3a^{3-d}/(\hbar t)$. Nambu Hamiltonians raise `NotImplementedError`, and
so does `integration="triangle"` or `"qtci"` in 3D.

## h.get_shg_susceptibility()
Return the second-harmonic susceptibility
$\chi_{abc}=i\sigma_{abc}/(2(\omega+i\eta)\epsilon_0)$ in SI units, nm$^2$/V
for a 2D system (the sheet susceptibility). Arguments `length_unit=1.0`, the
length unit of the geometry in Å, `energy_unit=1.0`, the energy unit of the
Hamiltonian in eV, and every argument of `h.get_shg_conductivity()`. Returns
`(energies,chi)` in the same layout.

## h.get_nonlinear_conductivity()
Compute the $n$-th order conductivity $\sigma_{ba_1\dots a_n}(\omega_1,\dots,\omega_n)$,
the current at $\omega_1+\dots+\omega_n$ driven by $n$ fields, at any order
and in 1D, 2D and 3D. Every field frequency carries the broadening $\delta$,
written $\delta$ here because $\eta$ is the injection rate below.
At `energies=[0.]` it is the static response with this broadening, not the
relaxation-time result of `h.get_nonlinear_dc_conductivity()`. See
[Any order and any frequency](nonlinear-response.md#any-order-and-any-frequency).

Optional arguments:

- order=2: the order $n$
- energies=None: the frequencies $\omega$, by default 100 values from
  0 to $4t$ with $t$ the largest hopping
- frequencies=None: the multipliers $c_j$ of the field frequencies,
  $\omega_j=c_j\omega$; `None` is all ones (the $n$-th harmonic), `(1,-1)` the
  rectified current, `(1,2)` a sum frequency
- nk=None: k-points per direction, by default 100 in 1D, 58 in 2D and 28 in
  3D. At low frequency the mesh error goes as
  $1/\delta^n$, so converge it again for each `delta`
- T=None: temperature (by default equal to `delta`)
- delta=None: broadening $\delta$ of each frequency, by default $0.1\,t$
  with $t$ the largest hopping
- components=None: strings of $n+1$ labels, the current first, such as
  `"xyy"` or `"xxyy"`, a list of them, or all $3^{n+1}$
- prec="double": `"single"` on the GPU (`gpu.set_gpu(True)`), meaningful only
  when every field frequency is larger than `delta`

Returns `(energies,sigma)`, with `sigma` a complex array of length `nw` for one
component and a dictionary of such arrays for a list. The unit is
$e^{n+1}a^{n+1-d}/(\hbar t^{n-1})$. Nambu Hamiltonians raise
`NotImplementedError`.

## h.get_nonlinear_susceptibility()
Return the $n$-th order susceptibility $\chi^{(n)}=\sigma^{(n)}/(-i\Omega\epsilon_0)$
in SI units, with $\Omega$ the sum of the field frequencies, in
nm$^{n+2-d}$/V$^{n-1}$. Arguments `order=2`, `length_unit=1.0` (the length
unit of the geometry in Å), `energy_unit=1.0` (the energy unit of the
Hamiltonian in eV), and every argument of `h.get_nonlinear_conductivity()`.
Returns `(energies,chi)` in the same layout.

## h.get_nonlinear_dc_conductivity()
Compute the dc nonlinear conductivity of a metal in the relaxation-time
approximation, $J_a=\sigma_{abc}E_bE_c$, as the nonlinear Drude term
($\tau^2$), the Berry curvature dipole term ($\tau$) and the quantum-metric
term ($\tau^0$); at third order, $J_a=\sigma_{abcd}E_bE_cE_d$, the nonlinear
Drude term ($\tau^3$) and the Berry connection polarizability term ($\tau$).
See [Nonlinear transport of a metal](nonlinear-response.md#nonlinear-transport-of-a-metal).

Optional arguments:

- order=2: 2 or 3
- term="all": `"all"` gives every term and their sum `"total"`; or one of
  `"drude"`, `"bcd"`, `"qmd"`, `"qmd_hall"`, `"qmd_disp"`, `"qmd_intra"` at
  second order, `"drude"`, `"bcp"` at third
- tau=1.0: relaxation time $\tau$, in units of $\hbar/t$
- qmd="shibata": convention of the quantum-metric term, `"shibata"`, `"gao"`
  or `"kaplan"`
- channel="charge": `"charge"`, or `"spin"`, `"up"`, `"dn"` for a Hamiltonian
  that conserves spin (second order only)
- nk=100: k-points per direction
- T=None: temperature, $0.05\,t$ by default, with $t$ the largest hopping; a given
  value must be positive
- components=None: one component such as `"xyy"` (or `"xxyy"` at third
  order), a list of them, or every component along the Cartesian axes of the
  lattice vectors: $x$ and $y$ for a layer in the $xy$ plane, $y$ for a chain
  along $y$
- degeneracy_tol=1e-6: relative band spacing below which bands are taken as
  degenerate

Returns a number for one component and a dictionary of numbers for a list;
with `term="all"`, a dictionary of these, one per term. The unit is
$e^{n+1}a^{n+1-d}/(\hbar t^{n-1})$.

## h.get_berry_curvature_dipole()
Return the Berry curvature dipole $D_a$, the Fermi-surface average of the
band velocity times the Berry curvature, behind the nonlinear Hall effect of
a metal with time reversal. For a layer in the $xy$ plane, an array
$[D_x,D_y]$ in units of $a$, with
$\sigma_{xyy}=\tau D_y$ and $\sigma_{yxx}=-\tau D_x$; in 3D a $3\times3$ array
$D_{ab}$ with the curvature as a pseudovector. Arguments `nk=100`, `T=None`
($0.05\,t$),
`channel="charge"` and `degeneracy_tol=1e-6`, as in
`h.get_nonlinear_dc_conductivity()`. See
[The Berry curvature dipole](nonlinear-response.md#the-berry-curvature-dipole).

## h.get_shift_current()
Compute the shift-current conductivity $\sigma^{\rm shift}_{abc}(\omega)$ of the
bulk photovoltaic effect, the dc current
$J_a=\frac12\sigma^{\rm shift}_{abc}E_{0b}E^*_{0c}$ under light that stays finite
when the broadening goes to zero. It is the rectified conductivity
$\sigma_{abc}(0;\omega,-\omega)$ minus the injection pole
$\eta_{abc}/\delta$, with $\delta$ the broadening `delta` of the calculation, see
[Photocurrents](nonlinear-response.md#photocurrents). Arguments
`energies=None`, `nk=None`, `T=None`, `delta=None`, `components=None` and
`prec="double"`, as in `h.get_nonlinear_conductivity()`. Returns
`(energies,sigma)` in the same layout, in units of $e^3a^{3-d}/(\hbar t)$.

## h.get_injection_current()
Compute the injection rate $\eta_{abc}(\omega)$ of the bulk photovoltaic
effect, $dJ_a/dt=\eta_{abc}E_{0b}E^*_{0c}$, with each transition broadened
into a Lorentzian of width `delta`. $\eta$ is complex: its real part is the
injection under linearly polarized light, zero with time reversal, and its
imaginary part the injection under circularly polarized light. Arguments
`energies=None`, `nk=None`, `T=None`, `delta=None` and `components=None`, with the
defaults of `h.get_nonlinear_conductivity()`. Returns
`(energies,eta)` in the layout of `h.get_nonlinear_conductivity()`, in units
of $e^3a^{3-d}/\hbar^2$.

## h.get_excitonic_optical_conductivity()
Compute the optical conductivity $\sigma_{ab}(\omega)$ of an insulator with
the electron-hole interaction, from the Bethe-Salpeter equation in the
Tamm-Dancoff approximation. A bright exciton is a peak at its energy. See
[Excitonic effects](excitons.md#excitonic-effects).

Optional arguments:

- energies=None: the frequencies $\omega$
- nk=20: k-points per direction. This is a coarse mesh: without interaction its
  error is 20 to 30% of the maximum at the default `delta`, and about 5% at
  `nk=40`, so increase it until the result does not change
- delta=None: broadening $\eta$, by default $0.1\,t$ with $t$ the largest hopping
- component=None: for example `"xx"`, to return only that component
- method="dense": `"dense"` diagonalizes the Bethe-Salpeter matrix,
  `"kpm"` sums over the excitons with a Chebyshev expansion and gives the
  same result at a cost linear in the number of k-points, for fine meshes
- kpm_prec="double": with `method="kpm"` on the GPU (`gpu.set_gpu(True)`),
  `"single"` is faster and changes the result by up to $5\times10^{-5}$ of its maximum
- scissor=0.: energy added to every electron-hole pair, with the dipoles
  kept at the bands, to correct the gap of the model
- V, nv, nc, kernel, screening, gauge: options of the Bethe-Salpeter
  equation, as in `h.get_bse()`

Returns `(energies,sigma)` as `h.get_optical_conductivity()`.

## h.get_excitonic_shg_conductivity()
Compute the second-harmonic conductivity $\sigma_{abc}(2\omega;\omega,\omega)$
with excitons, from the Bethe-Salpeter equation in the Tamm-Dancoff
approximation. Arguments `energies`, `nk`, `delta`, `components`, `method`,
`kpm_prec` and `scissor` as in `h.get_excitonic_optical_conductivity()`, and the options of the
Bethe-Salpeter equation. Returns the same as
`h.get_shg_conductivity()`.

## h.get_excitonic_shg_susceptibility()
Return the second-harmonic susceptibility with excitons in SI units,
nm$^2$/V in 2D. Arguments `length_unit`, `energy_unit` and those of
`h.get_excitonic_shg_conductivity()`.

## h.get_drude_weight()
Return the Drude weight tensor, the weight of the intraband
$\delta(\omega)$ peak of $\mathrm{Re}\,\sigma(\omega)$. It is the sum-rule
weight minus the interband weight. Arguments `nk=None` (200 k-points per
direction in 1D, 40 in 2D and 3D), `T=None` ($0.05\,t$),
`degeneracy_tol=1e-6`. A small pocket, or two bands that almost touch at the
Fermi energy, need a larger `nk`.
Returns a real symmetric `(3,3)` array.

## h.get_sum_rule_weight()
Return the diamagnetic weight $W$ of the optical f-sum rule,
$\int \mathrm{Re}\,\sigma_{aa}(\omega)\,d\omega = \pi W_{aa}$. Arguments
`nk=None` and `T=None`, with the defaults of the Drude weight. Returns a
real symmetric `(3,3)` array.

## h.get_entanglement_entropy()
Return the entanglement entropy of a region $A$ of the ground state,

$$S = -\sum_n\left[\zeta_n\log\zeta_n + (1-\zeta_n)\log(1-\zeta_n)\right],$$

with $\zeta_n$ the eigenvalues of the correlation matrix
$C_{ij}=\langle c^\dagger_i c_j\rangle$ restricted to $A$. See
[Entanglement](entanglement.md).

Optional arguments:

- region=None: the region, a list of different site indices, a boolean mask
  with one entry per site, a function of the position, or a fraction of the
  cells; `None` takes half of the system
- nsuper=10: number of unit cells in the ring that is cut (periodic
  Hamiltonians)
- direction=None: lattice direction perpendicular to the cut, by default
  the last periodic one
- kpar=None: momentum parallel to the cut, a number in 2D and a pair in 3D,
  in the order of the lattice vectors; with `None` the entropy is averaged
  over `nk` momenta along each direction
- nk=20: number of momenta of that average along each direction
- fermi=0.0: the states with $E<$ `fermi` are occupied (must be 0 for BdG)

Returns a number. A state exactly at the Fermi energy raises an error,
since the ground state is then not unique.

## h.get_entanglement_spectrum()
Return the eigenvalues of the entanglement Hamiltonian,
$\xi_n = \ln[(1-\zeta_n)/\zeta_n]$, of a region. Same arguments as
`h.get_entanglement_entropy()` (with `nk=41` by default).

Returns a sorted array of $\xi_n$ for a 0D or 1D Hamiltonian or a single
`kpar`. For a 2D Hamiltonian with `kpar=None` it returns `(ks,xis)`, with
`xis` of shape `(nk,nA)`, the Li-Haldane entanglement spectrum as a function
of the parallel momentum. In a topological phase it shows the same spectral
flow as the edge states. For a 3D Hamiltonian `ks` has shape `(nk*nk,2)` and
`xis` has shape `(nk*nk,nA)`, one row per momentum.

## h.get_wannier_hamiltonian()
Build maximally localized Wannier functions for a set of bands, and return
the tight-binding Hamiltonian in this basis. See
[Wannierization](wannierization.md).

Arguments:

- bands = [a,b]: first and last band (counted from 0, both included)

Optional arguments:

- nk=12: k-points per direction. A mesh much denser along one direction than
  along another one is refused when the spread has no minimum on it
- cutoff=None: energy below which a hopping is dropped (the hopping inside the
  cell is always kept). `None` takes $10^{-6}$ of the width of the
  widest band, and at most `1e-6`. With `0.0` the bands are reproduced exactly
- trial_vectors=None: matrix of size (orbitals, Wannier functions) with the
  orbitals from which the minimization starts, by default the orbitals of the
  model where the bands have most weight. It also starts from four mixtures of
  them with fixed random functions, and the smallest spread is kept
- num_iter=None: maximum number of iterations of each minimization, one per
  starting point; if it does not converge, a warning is printed. `None` is 200, and 1000 with
  `symmetric_functions=True` or `functional="quartic"`
- auto_split_clusters=False: `True` also Wannierizes each group of bands
  separated by a gap alone, and keeps this result if its energies between the
  points of the mesh are better. The `trial_vectors` of a BdG Hamiltonian are
  shared between the groups in electron-hole pairs
- cluster_rel_tol=0.1: smallest gap between two such groups, as a fraction of
  the energy range of the bands
- symmetries=None: `"auto"` to find and impose the point group, or a list of
  `symmetrytk.pointgroup.SymmetryOperation`. An operation that the Hamiltonian
  does not have to about $10^{-6}$ raises `ValueError`
- symmetric_functions=False: `True` imposes the symmetries on the Wannier
  functions themselves, and not only on the Hamiltonian. The group can then
  contain `symmetrytk.pointgroup.time_reversal_operation()`. Raises
  `ValueError` when the bands do not allow such functions
- target_centres=None: positions, an array `(n,3)`, of symmetric functions, one
  $s$-like orbital each (its two spins in a spinful model), instead of
  `trial_vectors`
- functional="spread": quantity that is minimized, the spread or `"quartic"`,
  the quartic spread $Q_4$, which grows with the number of k-points when the
  topology does not allow localized functions with the symmetry. It can also
  grow because of the start, so compute the invariant to know the phase
- num_starts=5: starting points tried when the trial functions are orthogonal
  to the bands at some k-point
- num_wann=None: number of Wannier functions. `None` uses the whole set of
  bands, which is then reproduced exactly. A smaller number uses the
  Souza-Marzari-Vanderbilt disentanglement, and then only the frozen window
  is reproduced exactly. A value outside `1..len(bands)` raises `ValueError`
- dis_win_min, dis_win_max=None: outer energy window, the states that can
  enter the Wannier functions at each k-point
- dis_froz_min, dis_froz_max=None: frozen window, whose states are
  reproduced exactly. `dis_froz_max` alone is enough; `dis_froz_min` alone
  raises `ValueError`
- dis_num_iter=200: maximum number of iterations of the disentanglement; if
  it does not converge, a warning is printed

A `dis_*` argument without a smaller `num_wann` raises `ValueError`, and so
does an outer window without enough states at some k-point.
For a BdG Hamiltonian the bands must contain both partners of every pair,
`a+b` equal to the number of bands minus one.
Disentanglement with a BdG Hamiltonian, with `auto_split_clusters=True`, or
with `symmetries=` and `symmetric_functions=False` raises
`NotImplementedError`. So do `symmetric_functions=True` and
`functional="quartic"` with a BdG Hamiltonian or with
`auto_split_clusters=True`.

Returns a new, smaller Hamiltonian. `.wannier_centres`, `.wannier_spreads`
and `.wannier_spread_total` give the centers and spreads of the Wannier
functions, and `.wannier_num_wann` and `.wannier_disentanglement_window`
what was used (the window is `None` without disentanglement).
`.wannier_interpolation_error` is the largest error of the bands halfway
between the mesh points (`None` with disentanglement), and a warning is given
when it is large. With `symmetric_functions=True` or `functional="quartic"`
there are also `.wannier_quartic_spread`, `.wannier_converged`,
`.wannier_symmetry_error` (error of the symmetry constraint) and
`.wannier_smallest_overlap` (smallest overlap between neighboring k-points, a
small one means that `nk` is too small, and it gives a warning, as a phase of
the overlap close to $\pi$ does)

## h.get_szsz_mean_field_hamiltonian()
Self-consistent Hartree-Fock mean field of an Ising exchange interaction
$\sum_{ij} J_{ij} S^z_iS^z_j$ (see [Exchange interactions](exchange.md)).
$J>0$ is antiferromagnetic and $J<0$ ferromagnetic.

Optional arguments:

- J1, J2, J3 = 0.: first, second and third neighbor couplings
- Jr=None: a coupling as a function of the distance, as `Vr` in
  `h.get_mean_field_hamiltonian()`; `Jr(0)` is an onsite term
  $J_r(0)S^z_iS^z_i/2$, so a coupling between bonds must be zero at zero
  distance
- filling, mf, nk, tol, mix, constraints: as in
  `h.get_mean_field_hamiltonian()`
- return_total_energy=False: also return the total energy

It also works for BdG Hamiltonians, with both the normal and the pairing
channels.

Returns the self-consistent Hamiltonian (it raises an error if the loop does not converge)

## h.get_sxsx_mean_field_hamiltonian() / h.get_sysy_mean_field_hamiltonian()
The same as `h.get_szsz_mean_field_hamiltonian()`, for an $S^x_iS^x_j$ or
$S^y_iS^y_j$ interaction. Also works for BdG Hamiltonians.

## h.get_exchange_mean_field_hamiltonian()
Self-consistent mean field of an anisotropic exchange
$\sum_{ij}\left(J^x_{ij} S^x_iS^x_j + J^y_{ij}S^y_iS^y_j + J^z_{ij}S^z_iS^z_j\right)$.

Optional arguments:

- J1x, J2x, J3x, J1y, J2y, J3y, J1z, J2z, J3z = 0.: first, second and third
  neighbor couplings for each spin component
- Jxr, Jyr, Jzr=None: couplings as a function of the distance, one per
  component
- mf, filling, nk, tol, mix, constraints: as above

It also works for BdG Hamiltonians, with the normal and the pairing
channels. An exchange interaction can give superconductivity: for example
an antiferromagnetic $J$ alone, started from a random guess, can converge to
a superconducting state.

Returns the self-consistent Hamiltonian (it raises an error if the loop does not converge)

## h.get_combined_mean_field_hamiltonian()
Self-consistent mean field of density-density interactions (onsite $U$,
neighbor $V_1$, $V_2$, $V_3$, and $V_r$) together with a Heisenberg
exchange $\sum_{ij}J_{ij}\vec S_i\cdot\vec S_j$. See
[Mean-field Hubbard models](mean-field.md),
[Exchange interactions](exchange.md) and, for the convergence of the loop,
[Convergence and large systems](mean-field-convergence.md).

Optional arguments:

- U, V1, V2, V3, Vr: as in `h.get_mean_field_hamiltonian()`
- J1, J2, J3 = 0.: Heisenberg exchange for the first, second and third
  neighbors
- Jr=None: an exchange $J_r(\mathbf r_1,\mathbf r_2)$ as a function of the
  positions, as `Vr`. A site with itself is included, so `Jr(0)` is an
  onsite term $J_r(0)\,\vec S_i\cdot\vec S_i/2$, which at the mean-field
  level is a Hubbard $U=-3J_r(0)/4$; an exchange between bonds must be zero
  at zero distance. `Vr` and `Jr` must give the same number from the two
  ends of a pair, so a modulation must have the period of the unit cell
- rcut=None: range of `Vr` and `Jr`, every pair of sites closer than
  `rcut`, a site with itself included (`Vr(0)` is an onsite $U=V_r(0)$);
  `None` means 5 in a periodic system and all pairs in a finite one
- J1x, J1y, J1z = 0.: anisotropic correction to $J_1$, only for first
  neighbors (the first-neighbor $J_z$ is $J_1+J_{1z}$)
- mf, filling, nk, tol, mix, constraints: as above
- integration="ed": the density matrix of each iteration is computed by
  exact diagonalization. `"kpm"` uses a Chebyshev (KPM) expansion instead,
  for systems too large to diagonalize. With `is_sparse=True` in
  `g.get_hamiltonian()` the memory grows linearly with the number of sites.
  A Nambu Hamiltonian also works, sparse or dense, and a dense one comes back dense. With
  `"kpm"`: `scale` is the energy window (found automatically if not given;
  if given, it must exceed the spectral radius by more than 1%, or it raises
  `ValueError`), `npol` the number of Chebyshev moments, `ne` the number of
  energies in the occupied window, `cores` the number of numba threads of
  the recursion during the call, and `kpm_radius`
  the number of hops around each site that are kept (`None` for the whole
  system). A finite `kpm_radius` makes the time linear in the number of
  sites, and it is accurate for a gapped state or at finite temperature
  (see [Kernel polynomial method](kpm.md))
- collinear=False: with `True` every spin is taken along $z$ and each spin
  is diagonalized alone, which is faster for a large cell. The loop then
  cannot find a canted or a spin-flop state, and a term that flips the spin
  raises `ValueError`. Only for a normal (non-BdG) Hamiltonian with
  `integration="ed"` (see [Mean-field Hubbard models](mean-field.md))
- `use_jax=True, solver=...`: find the self-consistent solution with a
  nonlinear solver instead of simple mixing. `"newton"` is the default and
  `"error_gradient"` the most robust. They can stop before `tol`, and
  then the method raises an error as for any calculation that does not
  converge. Only for a normal (non-BdG) Hamiltonian, with exact
  diagonalization and without `constraints`:

```python
from pyqula import geometry
h = geometry.chain().get_hamiltonian()
hmf = h.get_combined_mean_field_hamiltonian(U=4.0,J1=-0.5,filling=0.5,
        use_jax=True,solver="newton") # JAX-derivative-based SCF solver
```

For a BdG Hamiltonian all the channels include the normal and the pairing
terms, so an exchange alone can give superconductivity and not only
magnetism (see [Exchange interactions](exchange.md)).

Returns the self-consistent Hamiltonian (it raises an error if the loop does not converge)

`filling` can also be an array with one value per site, with the same
meaning as the number (the fraction of the two states of the site that is
occupied). Then $\langle n_i\rangle=$ `filling[i]` is imposed on each site,
with one Lagrange multiplier (a local chemical potential) per site found in
the same self-consistent loop. The converged potentials are in the `fermi`
attribute of the result. If the mean field or the constraint does not
converge, the method raises an error. Only for a normal (non-BdG) Hamiltonian with
`fermi=None`, with `integration="ed"` or `"kpm"`. `SpinonHamiltonian` uses this to impose
exactly one fermion per site.

## SpinonHamiltonian(g)
Abrikosov pseudofermion mean-field Hamiltonian of a spin-1/2 Heisenberg
model on the geometry `g`. Each spin is written as
$\vec S_i = \frac12 f^\dagger_i\vec\sigma f_i$ with one fermion per site, and
the exchange is decoupled in the hopping (RVB) and magnetic channels. See
[Spinon mean field](pseudofermions.md). It is imported with
`from pyqula.spinon import SpinonHamiltonian`; it has no bare hopping, and
the couplings are given to `h.get_mean_field_hamiltonian()` as `J1`, `J2`,
`J3`, `Jr`, `J1x`, `J1y`, `J1z`.

- `h.get_mean_field_hamiltonian(J1=...,nk=...,...)`: the same arguments as
  `h.get_combined_mean_field_hamiltonian()`, except `filling`, since there
  is always exactly one fermion per site. To restart from a result `h2`, call
  it on `h` with `mf=h2`; the call on `h2` raises an error, since its
  hoppings are already the mean field. Returns the self-consistent
  Hamiltonian (it raises an error if the loop does not converge), with two more attributes:
  - `h2.local_occupation`: $\langle n_i\rangle$ on each site (between 0 and
    2, it should be 1.0)
  - `h2.constraint_lambda`: the Lagrange multiplier of each site (a local
    chemical potential)
- decoupling="hartree-fock": `"hartree-fock"` decouples the exchange in the
  hopping and magnetic channels. `"bond"` keeps the hopping channel alone,
  with $|t_{ij}|=J_{ij}|\chi_{ij}|/2$ and no magnetic mean field, the mean
  field of arXiv:2503.13831. It takes an isotropic exchange (`J1`, `J2`,
  `J3`, `Jr`) and `integration="ed"`
- ansatz=None: with `decoupling="bond"`, a hopping pattern (a Hamiltonian or
  a dictionary of hopping matrices) that the loop holds. Each hopping keeps
  the phase of the ansatz, and a hopping that is zero there stays zero
- hold="phases": `"phases"` leaves the amplitude of each hopping of the
  ansatz free. `"pattern"` holds the relative amplitudes too,
  $t_{ij}=c\,J_{ij}P_{ij}$ with $P_{ij}$ the ansatz and one amplitude $c$
- weiss=None: with `decoupling="bond"`, add the Weiss field
  $\sum_j J_{ij}\langle\vec S_j\rangle$ to the mean field. `None` means
  `True` with a Zeeman field and `False` without one
- gutzwiller=1.0: a factor that multiplies the exchange, in the mean field
  and in the spin response
- `Jr`: a function `Jr(r1,r2)` of the two positions, the exchange of any
  bond. A bond must have the same exchange seen from its two ends,
  $J_r(\mathbf r_i,\mathbf r_j+\mathbf R)=J_r(\mathbf r_j,\mathbf r_i-\mathbf R)$
  for every lattice vector $\mathbf R$, otherwise the call raises an error.
  So a modulation of the exchange is written with the fractional
  coordinates of the cell
- return_total_energy=False: with `decoupling="bond"`, the energy is the
  bond functional at the converged hoppings, the hopping energy plus
  $2|t_{ij}|^2/(gJ_{ij})$ for each bond, with $g$ the `gutzwiller` factor.
  It is stationary in the hoppings, so the energies of two hopping
  patterns on the same exchange can be compared. It is not available with a Weiss field or
  a Zeeman field
- `h2.get_spinchi_full(q=...,energies=...,delta=...,nk=...,RPA=True)`: the
  spin response, as `h.get_spinchi_full()`. After `decoupling="bond"`,
  `RPA=True` dresses the free spinon response $\chi_0$ with the exchange,
  $\chi=\chi_0[1+J(\vec q)\chi_0]^{-1}$, and `RPA=False` returns $\chi_0$.
  After `decoupling="bond"`, both use `T=delta` when `T` is not given: this
  mean field has no magnetic order, so it has no Goldstone mode to protect.
  With `RPA=True` the k-mesh is by default the one of the mean-field
  calculation, and another `nk` can be given
- `h2.get_rpa_stiffness(q,nk=None,delta=1e-3,T=None)`: after
  `decoupling="bond"`, the smallest eigenvalue of the static kernel
  $1+J(\vec q)\chi_0(\vec q,0)$. It is 1 without exchange and negative when
  the spin liquid is unstable to magnetic order with wavevector `q`. The
  k-mesh is by default the one of the mean-field calculation
- `h2.get_kondo_spectrum(energies,site=None,Jrho_s=-0.05,T=0.01,omega0=1.0,Gamma0=1e-5,order=3,nk=None)`:
  tunneling spectrum of a tip above a site, the steps of the spin flips of
  the spinons (`order=2`) plus the Kondo logarithm of the exchange
  $J\rho_s$ with the substrate (`order=3`), arXiv:1505.04430. Returns
  `(energies,dIdV)`, one row per site, or one array for a single `site`. A
  zero-bias peak needs a spinon level at the Fermi energy. It takes the
  k-mesh of the mean-field loop, and a different `nk` raises `ValueError`

## KondoLatticeHamiltonian(hc)
Abrikosov pseudofermion (Read-Newns) mean-field Hamiltonian of a Kondo
lattice, built from the conduction-electron Hamiltonian `hc`. A localized
$f$ site, with no bare hopping, is added next to each conduction site, and
the Kondo coupling $J\,\vec s_i\cdot\vec S_i$ is decoupled in a hybridization
$V_i$ between $c$ and $f$ electrons. A finite $V_i$ is the Kondo (heavy
Fermi liquid) state. See [Kondo and Anderson lattices](kondo-lattice.md).
It is imported with `from pyqula.kondolattice import KondoLatticeHamiltonian`,
and $J$ is given to `h.get_mean_field_hamiltonian()` as `J`.

- `h.get_mean_field_hamiltonian(J=...,filling=...,mf=(V,lam),nk=...,rcut=None,form_factor=None,fermi=None,conduction_electrons=None,...)`:
  finds the hybridization and the Lagrange multiplier of the constraint
  self-consistently. `J` is a number for an onsite coupling, or a function
  `J(rc,rm)` of the position of a conduction site and of the site of a
  moment, for a coupling between different sites and different cells, up
  to the distance `rcut`. With `form_factor`, a function $\phi(rc,rm)$,
  each moment is coupled to one combination $\psi=\sum\phi\,c$ of
  conduction orbitals with one field, and `J` is the coupling of that
  channel. `fermi` is a chemical potential held fixed in the loop, instead
  of the one that `filling` gives. `conduction_electrons` is a number of
  conduction electrons per unit cell (of the whole system if it is finite)
  held in the loop, which then finds the chemical potential; it needs
  `T>0` and cannot go with `fermi`. `T` is by default 0.02 of the largest
  hopping. To restart from a result `h2`, call
  it on `h` with `mf=(h2.hybridization,h2.constraint_lambda)`; the call on
  `h2` raises an error, since its hoppings already hold these fields.
  Returns the self-consistent Hamiltonian (it raises an error if the loop
  does not converge), with these attributes:
  - `h2.local_occupation`: $\langle n_f\rangle$ on each localized site (it
    should be 1.0)
  - `h2.kondo_bonds`: the Kondo bonds `(c,m,R,J)`, the conduction site `c`
    of the cell `R` coupled with `J` to the moment `m` of the cell 0; one
    onsite bond per moment for a number `J`
  - `h2.hybridization`: $V$ on each bond, in the order of `h2.kondo_bonds`,
    or $V$ of each moment with a form factor
  - `h2.kondo_form_factor`: the amplitude $\phi$ of each bond with a form
    factor, in the order of `h2.kondo_bonds`, and `None` without one
  - `h2.conduction_occupation`: number of conduction electrons on each site
  - `h2.conduction_electrons`, `h2.fermi`: the number of conduction
    electrons per unit cell, and the chemical potential of the loop
  - `h2.constraint_lambda`: the Lagrange multiplier of each site
- `h2.get_cotunneling_didv(energies=None,tc=1.0,tf=1.0,J=None,nk=None,delta=None,T=None,site=None,return_parts=False)`:
  tunneling spectrum $t_c^2N_{cc}+t_f^2N_{ff}+2t_ct_fN_{cf}$ of a tip that
  tunnels into the conduction electron and into the f fermion of a site.
  Returns `(energies,dIdV)`, one row per Kondo site, and the three terms
  with `return_parts=True`. With `J` the f amplitude is $2t_fV_j^*/J$,
  with the onsite bond of the site.
- `h2.get_composite_spectral_function(kpath=None,energies=None,delta=None,J=None,hybridization_scale=1.0,site=None,green=False,nk=100,gamma_c=0.0,gamma_f=0.0)`:
  spectral functions along a k-path of the conduction electron $c$ and of
  the composite fermion $F=\tfrac23(\vec\sigma\cdot\vec S)c$, an electron
  together with a spin flip, arXiv:2302.09701. Returns `(ks,energies,A)`,
  where `A` is a dictionary with `"cc"`, `"FF"`, `"cF"` and the Green
  function `"gF"` of the composite fermion without hybridization. In the
  mean field $F$ is the f fermion, or with `J` the composite of the
  conduction site, $\tfrac{4}{3J_c}\sum_b V_b^*e^{-ikR_b}f_b$, summed over
  the bonds of the site with $J_c=(\sum_bJ_b^2)^{1/2}$, which is
  $(4V^*/3J)f$ for an onsite coupling. The index of `"FF"` and `"cF"` is
  then a conduction site; for a tip above a moment use `J=None`.
  `hybridization_scale` multiplies $V$ of every bond, 1.5 in that work.
  With a form factor $F=\tfrac23(\vec\sigma\cdot\vec S)\psi$, with
  the field and the coupling of the channel. `gamma_c` and `gamma_f` are
  widths of the conduction and of the f orbitals, $-i\Gamma$ in the
  Hamiltonian of the Green function.
  It works in any
  dimensionality; a finite system has one k-point
- `h2.get_moment_spinchi(q=None,energies=None,U=None,nk=60,delta=None,T=None,hybridization_scale=1.0)`:
  transverse spin susceptibility of the local moments, the product of two
  f propagators, arXiv:2302.09701. `U` is a residual interaction $U'(q)$,
  a number, a matrix or a function of `q`, dressed as
  $\chi_{\rm RPA}=1/(1/\chi-U')$. It raises an error when
  $1-U'\chi(q,0)$ is not positive, for $\chi$ or for $2\chi^{zz}$, where the
  mean field is unstable. For the static response of a metal take `delta`
  well below `T`. The default energies go from 0 to $4t$, with $t$ the
  largest hopping of the conduction electrons. Returns
  `(energies,chi)`, one matrix between the moments of the unit cell per
  energy. The spectral weight at positive frequency is the imaginary part.
  It works in any dimensionality; a finite system ignores `q`

## AndersonLatticeHamiltonian(hc)
Slave-rotor mean-field Hamiltonian of an Anderson lattice with a finite
repulsion $U$ on the localized orbitals, built from the conduction-electron
Hamiltonian `hc` with one f orbital on every site. The f electron is a
spinon times a rotor, $f=s\,e^{-i\theta}$, arXiv:cond-mat/0404334, so the f
spectral function has the heavy band with the weight $Z=|\langle
e^{-i\theta}\rangle|^2$ and two Hubbard bands. See
[Kondo and Anderson lattices](kondo-lattice.md). It is imported with
`from pyqula.andersonlattice import AndersonLatticeHamiltonian`.

- `h.get_mean_field_hamiltonian(U=1.0,V=1.0,ef=0.0,tff=0.0,rcut=None,fermi=None,electrons=None,mf=None,nk=8,mix=0.5,tol=1e-6,maxiter=1000,T=None)`:
  solves the spinons and the rotors self-consistently. The interaction is
  $\epsilon_fn_f+\frac U2(n_f-1)^2$, so `ef=0` is particle-hole symmetric.
  `V` is a number for the onsite hybridization, or a function `V(rc,rm)`
  of the position of a conduction site and of the orbital, up to `rcut`.
  `tff` is the hopping between f orbitals, a number for first neighbors or
  a function `tff(ra,rb)`; the spinons hop with $Zt^{ff}$.
  `fermi` holds the chemical potential (zero by default), and `electrons`
  the number of electrons per unit cell, conduction and f together.
  `T` is the temperature, by default $10^{-2}$ of the largest hopping.
  To restart from a result `h2`, call it on `h` with
  `mf=(h2.rotor,h2.constraint_lambda)`; the call on `h2` raises an error,
  since `h2` already holds the chemical potential and the multipliers.
  Returns the self-consistent Hamiltonian (it raises an error if the loop
  does not converge), with these attributes:
  - `h2.rotor`: $X=\langle e^{-i\theta}\rangle$ of every f orbital
  - `h2.quasiparticle_weight`: $Z=|X|^2$ of every f orbital
  - `h2.f_occupation`: the electrons in every f orbital
  - `h2.electrons`, `h2.conduction_electrons`, `h2.fermi`: the electrons
    per unit cell with and without the f ones, and the chemical potential
  - `h2.constraint_lambda`, `h2.rotor_coupling`: the Lagrange multiplier
    and the coupling of the rotor of every orbital
  - `h2.anderson_bonds`: the hybridization bonds `(c,m,R,t)`
- `h2.get_composite_spectral_function(kpath=None,energies=None,delta=None,site=None,green=False,nk=100,gamma_c=0.0,gamma_f=0.0)`:
  spectral functions along a k-path. Returns `(ks,energies,A)`, where `A`
  is a dictionary with `"cc"` for the conduction electron, `"ff"` for the
  f electron, `"ff_incoherent"` for its Hubbard bands, the same at every
  k, and `"cf"`. It works in any dimensionality; a finite system has one
  k-point
- `h2.get_moment_spinchi(q=None,energies=None,component="+-",orbitals="f",site=None,U=None,nk=60,delta=None,T=None,gamma_c=0.0,gamma_f=0.0,curie=False)`:
  dynamical spin susceptibility, the bubble of the spinons and the
  conduction electrons. The spin of the f orbital is the spin of its
  spinon, so it is not suppressed by $Z$. `component` is `"+-"`, with
  $S^+$ on the first index as in the Kondo lattice, or `"zz"`; `orbitals`
  is `"f"`, `"c"` or `"both"`, the f orbitals first. `T` is the
  temperature of the loop by default, not `delta` as in the Kondo
  lattice, and there is no `hybridization_scale`. The default energies are
  the ones of the Kondo lattice. `gamma_c`, `gamma_f`
  are the widths of `get_composite_spectral_function`, the spinon taking
  $Z\gamma_f$. `U` is the residual interaction of the Kondo lattice, for
  `"+-"` of the f orbitals only, and it raises an error where
  $1-U\chi(q,0)$ is not positive. Returns `(energies,chi)`, one matrix per
  energy, with the weight of a free moment as a peak of width `delta` at zero
  frequency. $\chi(0)$ is the isothermal static response for any `delta`.
  With `curie=True` it returns `(energies,chi,C)`, with `chi` the response
  broadened by `delta` alone and $C$ the Curie weight that it misses; the
  static response is then $\chi(0)-C/T$. It works in any dimensionality; a
  finite system ignores `q`

## GrapheneGeometry(g)
A `Geometry` for graphene multilayers `g` (bilayer, twisted bilayer,
twisted trilayer...), with a method `.relax()` (see
[Twisted bilayer relaxation](relaxation.md)). It is imported with
`from pyqula.graphenetk.geometry import GrapheneGeometry`. `g` must have
`has_sublattice=True`, otherwise it raises `ValueError`.

- `g.relax(maxiter=500,verbose=False,layer_pairs=None,gsfe_coeffs=...,elastic_coeffs=...)`:
  minimizes the stacking energy between layers (the generalized stacking
  fault energy, GSFE) plus the elastic energy inside each layer, with
  respect to in-plane displacements, and returns a new relaxed
  `GrapheneGeometry`. `layer_pairs` gives the pairs of layers (ordered by
  $z$) with a stacking energy, by default all neighboring pairs;
  `gsfe_coeffs` and `elastic_coeffs` replace the graphene parameters.
  `g` has to be the rigid lattice, with every bond of length 1, so a relaxed
  geometry given again raises `ValueError`, as a single layer does. A ribbon
  or a finite island raises `NotImplementedError`. A relaxation that does not
  reach the minimum in `maxiter` iterations raises
  `RelaxationConvergenceError`, which is imported with
  `from pyqula.graphenetk.relax import RelaxationConvergenceError`, and a
  larger `maxiter` solves it.

## GrapheneHamiltonian(geometry)
A Hamiltonian for a graphene multilayer `geometry` (usually a
`GrapheneGeometry`, relaxed or not; see
[Twisted bilayer relaxation](relaxation.md)). It is imported with
`from pyqula.graphenetk.hamiltonian import GrapheneHamiltonian`. The
hoppings decay with the distance, as in
`specialhopping.twisted_matrix` (`ti=0.12,lambi=8.0,lamb=12.0,dl=3.0`, the
same as `specialhamiltonian.twisted_bilayer_graphene`), so the relaxed
positions change the electronic structure. `mgenerator=...` gives another
hopping function.

## h.get_central_heterostructure()
Build a two-terminal `Heterostructure` with `h`, a finite (0D) Hamiltonian,
as the central region, connected to two semi-infinite chains at sites `i`
and `j` (see [Quantum transport](transport.md)).

Optional arguments:

- i=0, j=None: the sites where the leads are attached (counted from 0); by
  default `j` is the last site
- left=None, right=None: the Hamiltonians of the leads; by default a
  spinless `geometry.chain()`. Add pairing (`add_swave`) to one of them, or
  to `h`, for a normal-superconductor junction. Only one of `h`, `left` and
  `right` can have pairing

Returns a `Heterostructure`, so `didv`, `get_dos`, `get_kappa` and the
other methods work. `landauer` raises `NotImplementedError` when there is
pairing; use `didv` then. A central region that is not 0D raises
`NotImplementedError`.
