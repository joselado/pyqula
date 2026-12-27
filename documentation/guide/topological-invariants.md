# Topological invariants

A topological insulator has a gap in the bulk and states at the edges that
no perturbation can remove, as long as the gap stays open. A topological
invariant is an integer computed from the occupied bands over the whole
Brillouin zone. An integer cannot change continuously, so the only way to
change it is to close the gap. This is why the edge states it counts are
protected. In this page we see the Chern number, the $Z_2$ invariant, the
spin and mirror Chern numbers, the quadrupole moment, the three-dimensional
$Z_2$ indices and the one-dimensional invariants.

## Chern number

The Chern number is the invariant of a two-dimensional insulator with broken
time-reversal symmetry. It is computed with `h.get_chern()`. For the occupied
Bloch states $|u_n(\mathbf k)\rangle$, the Berry connection is
$\mathbf A(\mathbf k) = i\sum_n \langle u_n|\nabla_{\mathbf k} u_n\rangle$,
the Berry curvature is $\Omega(\mathbf k) = \partial_{k_x}A_y -
\partial_{k_y}A_x$, and the Chern number is

$$
C = \frac{1}{2\pi} \int_{\rm BZ} \Omega (\mathbf k)\, d^2 \mathbf k ,
$$

the total Berry flux of the occupied bands through the Brillouin zone, in
units of $2\pi$. The occupied bands are those with energy below zero, the
Fermi energy. $C$ is an integer. It is the Hall conductivity of the
insulator in units of $e^2/h$, and it is the number of chiral states that
cross the gap at each edge, so it is measured in a Hall experiment.

We take the Haldane model: a honeycomb lattice with a complex
second-neighbor hopping, which breaks time-reversal symmetry and opens a
topological gap at the Dirac points.

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_haldane(0.05) # Add Haldane coupling
C = h.get_chern() # Chern number
```

The result is $C=2$. The Hamiltonian is spinful by default, and the Haldane
term is the same for both spins, so each spin gives one. The same model with
`has_spin=False` gives $C=1$.

![Berry curvature of the Haldane model over the Brillouin zone, with the zone drawn as a hexagon.](img/topology_chern.png#only-light)
![Berry curvature of the Haldane model over the Brillouin zone, with the zone drawn as a hexagon.](img/topology_chern-dark.png#only-dark)

The map is the Berry curvature $\Omega(\mathbf k)$ of this snippet, computed
with `h.get_berry_curvature(nk=100)`. It covers a rectangle of momenta
centered at $\Gamma$, from $-0.577$ to $0.577$ in $k_x$ and from $-1$ to $1$
in $k_y$, and this rectangle holds exactly two Brillouin zones. The curvature
is periodic, so the figure shows the map repeated once along $k_x$, with one
zone drawn as the gray hexagon. The curvature is in the units of the
reduced Brillouin zone, whose area is one. It is concentrated at the six
corners of the zone, the K and K' points, where the gap is smallest, from
$-0.225$ to $0.225$. Its peak is about $610$, so the color scale is cut at
$200$ to show the tails. The curvature has the same sign at K and at K', so
the two valleys add up instead of cancelling. These sharp peaks are what the
k-mesh has to resolve.

Each point of the map is the Berry flux through a small plaquette around it,
divided by the area of the plaquette. The plaquettes fill the rectangle, a
whole number of zones, so the Chern number comes back from the map as the mean
of the curvature divided by $2\pi$. Here
`np.mean(b)/(2*np.pi)` is $2.000$, the same as `h.get_chern()`. The window
is chosen in the same way for every two-dimensional lattice. For a square
lattice it is one zone, a square of side $|\mathbf b_1|$, and for a
hexagonal lattice it is the rectangle of two zones of the figure, of sides
$|\mathbf b_1|$ and $\sqrt{3}|\mathbf b_1|$. A lattice without such a
rectangle, for example an oblique one, gets the parallelogram spanned by its
two reciprocal lattice vectors, one zone, and then the points of the map are
not on a rectangular grid. With `reciprocal=False` the map uses the reduced
momenta from $-1$ to $1$, four zones, and the mean gives the Chern number
too.

??? example "Code of this figure (documentation/figures/topology_chern.py)"

    ```python
    --8<-- "topology_chern.py"
    ```

The integral is a sum over a k-mesh of `nk` points per direction, ten by
default. The default sum counts the Berry phase around each small plaquette
of the mesh, so it gives an integer at every `nk`. Close to a gap closing,
the curvature is sharply peaked near the gap minimum, and a coarse mesh can
give a wrong integer. A plaquette is therefore divided when its flux is large,
when the occupied states at two neighboring corners are very different, or
when the gap between an occupied and an empty band has a small minimum inside
it. The minima of the gap are searched between the points of the mesh. This
corrects most of the coarse meshes, but it is not a proof. For a new model,
check that the integer does not change with `nk`.

The Chern number needs a gap between the occupied bands and the ones above
them. In graphene the bands touch at the K points, and in a nodal
superconductor at the nodes, so there is no Chern number, and the call raises
`GapClosedError`. The same happens with a flat band exactly at the Fermi energy,
which is neither occupied nor empty. In a sweep through a topological
transition, catch this error with `try` and `except` to skip the point where
the gap closes. It is a kind of `ValueError`, and it is imported with
`from pyqula.topology import GapClosedError`. In a metal the Fermi energy cuts a band.
The number is then the Berry curvature of the occupied states, and it is not
quantized.

Keywords:

- `nk`: number of k-points per direction of the mesh.
- `operator`: weight the curvature with an operator, for example a spin or a
  valley. This gives a spin or a valley Chern number (see
  [Operators](operators.md)).
- `integration`: how the integral is done, `"grid"` (default), `"qtci"` or
  `"wannier"`, explained below.

`h.get_berry_curvature()` returns the curvature $\Omega(\mathbf k)$ itself,
as a map over the Brillouin zone. `h.get_berry_curvature_path()` returns it
along a k-path, by default the k-path of `h.get_bands()`, so that the peaks of the
curvature can be put next to the band structure.

See `examples/2d/chern/main.py` (a Chern insulator from Rashba coupling and
an exchange field), `examples/2d/haldane_model/main.py` and
`examples/2d/valley_chern/main.py` for runnable scripts, and
`jupyter-notebooks/functionalities/topological_characterization/01_chern_z2.ipynb`
and `02_operator_resolved_chern.ipynb` for the curvature maps.

### Edge states of a Chern insulator

The Chern number counts the chiral states at the edge. The direct way to see
them is the surface spectral function of a semi-infinite system (see
[Spectral functions](spectral-functions.md#surface-spectral-function)): a
half-plane, periodic along the edge and infinite away from it. The momentum
along the edge is still a good quantum number, and the states localized at
the edge appear as branches that cross the bulk gap. This is what ARPES sees on a surface, and what STM sees
as in-gap density of states at an edge. For the Haldane model we use
`h.get_surface_kdos()`:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_haldane(0.05) # Add Haldane coupling
(k,e,ds,db) = h.get_surface_kdos() # surface spectral function
```

`k`, `e`, `ds` and `db` are flat arrays, with one entry per pair of momentum
and energy: the momentum along the edge, the energy, the spectral weight at
the surface and the spectral weight in the bulk. By default the call uses a
hundred energies between $-1$ and $1$, as many momenta between 0 and 1, and a
broadening `delta=0.01`. It also writes the four columns to `KDOS.OUT`, with
the index of the momentum, counted from 1, in place of the momentum. If you
plot the surface weight as a function of momentum and energy, you see the chiral edge states crossing the
gap, one for each unit of the Chern number. They are absent from the bulk
weight: inside the gap the bulk weight is almost zero and the surface weight
is not.

![Surface and bulk spectral functions of the Haldane model as a function of the momentum along the edge and of the energy.](img/realspace_surface.png#only-light)
![Surface and bulk spectral functions of the Haldane model as a function of the momentum along the edge and of the energy.](img/realspace_surface-dark.png#only-dark)

The figure shows the four arrays of the snippet, reshaped to $100$ momenta
times $100$ energies: the surface weight on the left and the bulk weight on
the right, with the same color scale, cut at the 99th percentile of the
surface weight. The bulk weight shows the gap, from $-0.225$ to $0.225$, at
the momenta $1/3$ and $2/3$, the projections of K and K'. In the surface
weight one chiral branch crosses the gap, from $-0.225$ at momentum $1/3$ to
$0.225$ at momentum $2/3$, through zero energy at momentum $1/2$. The two
spins give the same branch, on top of each other, so this one line carries
the two units of $C=2$.

??? example "Code of this figure (documentation/figures/realspace_surface.py)"

    ```python
    --8<-- "realspace_surface.py"
    ```

The arguments `energies`, `delta`, `kpath` and `operator` are described in
[Spectral functions](spectral-functions.md#surface-spectral-function),
together with the quantum spin Hall case. See
`examples/readme_examples/chern_surface_states/main.py` and
`examples/2d/kdos_edge/main.py` for scripts that make the plot.

### Adaptive integration with tensor cross interpolation

When the gap is small, the Berry curvature is a sharp peak in reciprocal
space. For a Dirac cone with mass $m$ and velocity $v$ the width of the peak
is $m/v$, so the k-mesh must be finer than this width. Most of the k-points
are then far from the peak, where the curvature is almost zero.

With `integration="qtci"`, we do the same sum over a mesh of
$2^R\times 2^R$ k-points,

$$C = \frac{1}{2\pi}\,\frac{1}{4^R}\sum_{\mathbf k} \Omega(\mathbf k) ,$$

with $\Omega$ per unit area of the reduced zone, but we compute the
curvature only at a part of the k-points. The other values come
from a tensor cross interpolation, which takes more points where the
curvature changes fast. `nk` is rounded up to $2^R$. This is useful for the
curvature weighted with an operator, whose integral is not an integer. An
example is the valley Chern number of the honeycomb lattice with a small
sublattice imbalance:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_sublattice_imbalance(0.02) # small gap at the two valleys
C = h.get_chern(operator="valley",integration="qtci",nk=512)
```

This gives $C=0.975$, the sum over the full mesh of $512\times 512$
k-points, from less than one tenth of them. The value is close to one, but it
is not exactly one. The reason for this is that the eigenvalue of the valley
operator is $1$ at $K$ and $-1$ at $K'$, but it changes with $\mathbf k$ away
from them. With `nk=128` you would get 0.85, because that mesh does not
resolve the peaks. The interpolation cannot repair a mesh that is too coarse,
so increase `nk` until the result does not change.

- `nk`: up to `nk=32`, which includes the default `nk=20`, every k-point is
  computed and there is no interpolation.
- `tolerance=1e-3`: bound on the error of $C$ from the interpolation.

For the imbalance 0.05 or larger the default grid is faster. For the
Chern number without an operator, use the default grid. In a gapped system it
gives an integer on any mesh. A small gap concentrates the flux of a
Dirac point, close to $\pi$, in one square of the mesh. This square is
divided: a Haldane coupling of $0.002$, a gap of $0.018t$, gives $C=2$.

Tensor cross interpolation can also replace the k-mesh sum of the density
matrix in a mean-field calculation (see [Mean-field Hubbard models](mean-field.md)):

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian()
hscf,e = h.get_mean_field_hamiltonian(U=2.0,filling=0.5,mf="antiferro",
        nk=8,tol=1e-4,return_total_energy=True,integration="qtci")
```

For an insulator, `"qtci"` and the k-mesh sum agree. For a metal, the
density matrix has a step at the Fermi surface, and a quadrature rule
converges slowly on a step. For an attractive $U=-2$ on the square lattice
at `filling=0.3`, the pairing gap is 10% too large at `nk=8` and within 3%
at `nk=16`. This mode works for two-dimensional Hamiltonians only, and in
two dimensions it is not cheaper than the k-mesh sum. See
`examples/2d/chern_qtci/main.py` and `examples/2d/mean_field_qtci/main.py`.

### Winding of the hybrid Wannier centers

With `integration="wannier"`, the Chern number is obtained without the
Berry curvature. We fix the momentum $k_2$ along the second reciprocal
direction. The system is then a one-dimensional chain along the first
direction. For this chain we compute the Wilson loop of the occupied bands,
the product of the overlaps $\langle u_n(\mathbf k)|u_m(\mathbf k+\delta
\mathbf k)\rangle$ around the closed loop in $k_1$. The phases of its
eigenvalues are the positions of the hybrid Wannier centers: the centers of
charge of states that are localized along the first direction and extended
along the second. When $k_2$ goes once around the Brillouin zone, the sum of
the centers moves by $-C$ lattice constants, with $C$ the Chern number of
`h.get_chern()`. So for $C=2$ the centers move by two lattice constants
towards negative positions. The Chern number is the charge pumped across the
unit cell in one cycle, and its sign is the direction of the pumping.

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_haldane(0.05) # Add Haldane coupling
C = h.get_chern(integration="wannier") # winding of the hybrid Wannier centers
```

The result is $C=2$, as with the grid. The winding is always an integer. The
sum of the centers moves between two consecutive values of $k_2$ by the Berry
flux through the strip between the two loops. The result is the right integer
if the flux of each state through each square of the mesh is below $\pi$. The
squares are divided with the same criterion as in the default sum.
There are `nt` values of $k_2$ (100 by default) and `nk` k-points along each
Wilson loop (30 by default). For the Dirac points of this model a coarse mesh is
enough: with a Haldane coupling of $0.02$, `nk=10` and `nt=10` give 2 already.

The flow of the centers, the curve one plots to see the pumping, is returned
by `topology.z2_wannier_centers(h,full=True)`. Its first row is $k_2$, and
there is one row per occupied band after it, each center given as the phase
$2\pi x$ of its fractional coordinate $x$ along the loop.

- `loop`, `pump`: the two reciprocal directions, of the Wilson loop and of
  the pumping.
- `gauge="atomic"`: put each orbital at its real position in the cell,
  instead of at the origin of the cell. The windings do not change, but the
  centers move to where the charge really is. Use it when the positions
  themselves matter, for example for a polarization.

![Flow of the hybrid Wannier center of the Haldane model as the momentum k2 goes once around the Brillouin zone.](img/topology_wannier.png#only-light)
![Flow of the hybrid Wannier center of the Haldane model as the momentum k2 goes once around the Brillouin zone.](img/topology_wannier-dark.png#only-dark)

The figure shows this flow for the Haldane model of the snippet, with the
center written as $x_1$, in units of the lattice constant. The two spins have
the same center, so the two rows lie on top of each other. At $k_2=0$ the
center is at $0$. It moves slowly, then fast near $k_2=1/3$, where the gap is
smallest, and reaches the border of the cell, $x_1=-1/2$, at $k_2=1/2$. It
comes back in at $+1/2$ and goes back to $0$ at $k_2=1$. So in one cycle each
spin moves by one lattice constant towards negative $x_1$. The two spins
together move by $-2$ lattice constants, so $C=2$.
The plot repeats the center at $x_1\pm1$, so that the line is continuous
across the border of the cell.

??? example "Code of this figure (documentation/figures/topology_wannier.py)"

    ```python
    --8<-- "topology_wannier.py"
    ```

See `examples/2d/wannier_centers/main.py` for a script that plots the flow.

### Hall conductivity of a metal

The Chern number is the Hall conductivity when the Fermi energy is in a gap.
When the Fermi energy is inside a band, the Hall conductivity is not
quantized any more, and it is the integral of the Berry curvature over the
Fermi sea, the occupied part of the Brillouin zone,

$$
\sigma_{xy} = \frac{e^2}{h}\,\frac{1}{2\pi} \sum_n \int_{\rm BZ}
f(E_n(\mathbf k)-\mu)\, \Omega_n(\mathbf k)\, d^2 \mathbf k .
$$

Here $f$ is the Fermi function at the Fermi energy $\mu$ and temperature
$T$, and $\Omega_n$ is the Berry curvature of band $n$. This is the
intrinsic anomalous Hall conductivity of a ferromagnetic metal, which is
measured in a Hall experiment at zero magnetic field. It is computed with
`h.get_anomalous_hall_conductivity()`, in units of $e^2/h$. Inside a gap it
gives the Chern number of `h.get_chern()`.

The Berry curvature of each band is computed from the velocity operator,
with every orbital at its real position in the cell. In a metal this
matters: the curvature in a different choice of positions differs by a term
that vanishes over a full band, but not over a Fermi sea.

We take the Haldane model with a staggered onsite energy. It is a Chern
insulator with $C=1$, with a gap from $-0.25$ to $0.25$, and we move the
Fermi energy across the gap and into the bands.

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # honeycomb lattice
h = g.get_hamiltonian(has_spin=False) # spinless Hamiltonian
h.add_haldane(0.1) # Haldane coupling
h.add_sublattice_imbalance(0.2) # staggered onsite energy
fermis = np.linspace(-1.,1.,9) # Fermi energies
s = h.get_anomalous_hall_conductivity(fermi=fermis,nk=100,T=1e-3)
```

Inside the gap, at $\mu=0$, the result is $1.000$, the Chern number. Once the
Fermi energy enters a band, $\sigma_{xy}$ goes down: $0.718$ at
$\mu=\pm 0.5$, $0.520$ at $\pm 0.75$ and $0.264$ at $\pm 1$. The two bands
carry opposite curvature, so filling part of the upper band, or emptying
part of the lower one, removes part of the Hall response. The result is the
same at $\pm\mu$ for this model.

In a metal the Fermi step cuts the k-mesh. The default integration
interpolates the bands and the curvature linearly inside each triangle of
the mesh and integrates the step exactly, so the error goes as $1/n_k^2$ at
any temperature, $T=0$ included. With `integration="grid"` the Fermi
function is summed on the mesh points, and in a metal this only converges
when the energy spacing of the mesh is below $T$. At $T=10^{-3}$ the
triangle gives $\sigma_{xy}$ to $10^{-3}$ at `nk=64`, while the grid needs
`nk=192` or more. In a gap that the mesh resolves both give the same
number. When a gap or a Fermi pocket is smaller than the spacing of the mesh,
the result is not an integer and there is a warning: increase `nk`.

Keywords:

- `fermi`: the Fermi energy, a number or an array; the mesh is diagonalized
  once for all of them.
- `T`: the temperature, 0 by default.
- `nk`: number of k-points per direction, 100 by default.
- `integration`: `"triangle"` (default) or `"grid"`.
- `direction`: the plane of the Hall response in 3D, `"xy"` by default.

Two bands that cross inside the Fermi sea are fine. A crossing exactly at
the Fermi energy needs a finer mesh, because the curvature of the two bands
is peaked there with opposite signs.

The same method works for a three-dimensional crystal. There the integral
runs over the 3D Brillouin zone,

$$
\sigma_{xy} = \frac{e^2}{h}\,\frac{1}{(2\pi)^2} \sum_n \int_{\rm BZ}
f(E_n(\mathbf k)-\mu)\, \Omega^z_n(\mathbf k)\, d^3 \mathbf k ,
$$

and $\sigma_{xy}$ is a bulk conductivity, in units of $e^2/h$ per unit
length. For a stack of decoupled Chern layers with spacing $c$ it is $C/c$.
The plane is chosen with `direction`: `"xy"` (the default) uses
$\Omega^z$, `"yz"` uses $\Omega^x$ and `"zx"` uses $\Omega^y$. The
triangles of the mesh become tetrahedra, six per cube, and the error still
goes as $1/n_k^2$.

See `examples/2d/anomalous_hall/main.py` for a script that plots
$\sigma_{xy}$ against the Fermi energy.

### Chern number of collective modes

The collective modes of a mean-field state have bands too, and a band of
modes separated from the others has a Chern number, with the state of the
mode at each momentum in place of the Bloch state and the plaquette sum and
the sign of `h.get_chern()`. pyqula computes it for a magnon band with
`h.get_magnon_chern()`, see
[Chern number of a magnon band](magnons.md#chern-number-of-a-magnon-band),
for an exciton band with `h.get_exciton_chern()`, see
[Chern number of an exciton band](excitons.md#chern-number-of-an-exciton-band),
and for the magnon of the local moments of a Kondo lattice with
`h2.get_moment_magnon_chern()`, see
[Chern number of the magnon of the moments](kondo-lattice.md#chern-number-of-the-magnon-of-the-moments).
In the three cases the integer is the Chern number only when the band is
isolated from the other modes and from the electron-hole continuum over the
whole Brillouin zone.

### Fractional filling of a Chern band: composite fermions

A Chern band at fractional filling $\nu$ is a metal for free electrons. With
interactions it can become a fractional Chern insulator, the lattice
version of the fractional quantum Hall state. Its Hall conductivity is a
fraction of $e^2/h$. This is what transport measures in twisted MoTe$_2$ at
$\nu=2/3$, without a magnetic field. The question is which fractions a
given band allows.

Let us see how flux attachment answers it at the mean-field level. We
attach $2$ flux quanta to each electron. The new particle, the electron
with its flux, is what is called a composite fermion. At a density of $n$
electrons per unit cell, and with the density uniform, the composite
fermions see the band in a uniform field of $2n$ flux quanta per cell. The
attached field points against the Berry curvature of the band, so it
partly cancels it. In this field the band splits into subbands, as in the
Hofstadter problem. When the composite fermions fill an integer number of
subbands, they form an insulator with a Chern number $C$. The electron
density then follows from the Streda relation, $dn/d\phi=C$, together with
the attached field. As a result the Hall conductivity of the electrons is

$$
\sigma_{xy} = \frac{e^2}{h}\,\frac{C}{1+2C}.
$$

For $C=1$ this gives $1/3$, for $C=2$ it gives $2/5$, and for $C=-2$ it gives
$2/3$. These are the fractions of the Jain sequence, the same as in a Landau
level. On a lattice the subbands are not Landau levels, so other values of
$C$ also appear. They give fractional Chern insulators with
$\sigma_{xy}\neq\nu$.

For concreteness we take the honeycomb model of Lu and Santos for the two
valence bands of twisted MoTe$_2$. It has a first-neighbor hopping $1$, a
complex second-neighbor hopping $0.2\,e^{\pm 2\pi i/3}$ and a third-neighbor
hopping $-0.1$. The gap between the two bands is $1.80$, at the K points.
The upper band has $C=-1$, and it holds a fraction $\nu$ of holes. So the
filling of the two bands is $1-\nu/2$, and the flux is attached to all the
electrons, $2-\nu$ per cell. Note that on the honeycomb lattice
`h.add_haldane(t)` gives an imaginary second-neighbor hopping $t\sqrt3/2$.
So `add_haldane(0.2)` is the imaginary part of $0.2\,e^{\pm 2\pi i/3}$.

```python
import numpy as np
from fractions import Fraction
from pyqula import geometry
g = geometry.honeycomb_lattice() # honeycomb lattice
h = g.get_hamiltonian(has_spin=False,tij=[1.,-0.1,-0.1]) # up to third neighbors
h.add_haldane(0.2) # imaginary second-neighbor hopping 0.2*sin(2pi/3)
for nu in [Fraction(1,3),Fraction(2,5),Fraction(2,3),Fraction(1,5)]:
    s = h.get_composite_fermion_hall(1-nu/2,nflux=2) # in units of e^2/h
    print(nu,s)
```

The result is $\sigma_{xy}=1/3$, $2/5$ and $2/3$ at $\nu=1/3$, $2/5$ and
$2/3$, the Jain states. At $\nu=1/5$ the composite fermions fill subbands
with $C=-3$, and the result is $3/5$. This is a state of the fractal spectrum
of the lattice, and it has no analog in a Landau level. When the gap of the
composite fermions is closed, the state is compressible and the method
returns `nan`. For this model it happens at $\nu=1/6$, $1/4$, $1/2$, $3/4$
and $5/6$. The largest gaps are at $\nu=1/3$ and $2/3$, $1.13$ and $0.84$
in units of the hopping. As a reference, these Hall conductivities are the
ones of Lu and Santos, and so are the second-neighbor hoppings where the
state at $\nu=2/3$ changes from $2/3$ to $1/3$.

`h.get_composite_fermion_hamiltonian()` returns the Hamiltonian of the
composite fermions. It is defined on a supercell of $q$ cells, with $q$ the
denominator of the density, and the Fermi energy is in the middle of their
gap. Its band structure is the Hofstadter spectrum of the composite
fermions. Its gap, the energy to add one composite fermion, is the natural
measure of how stable the state is in this picture.

Note what this calculation leaves out. The density and the field are
uniform, the fluctuations of the attached field are neglected, and the
interaction strength does not enter. So it says which fractions a band
allows, but not whether the interaction stabilizes them, and the gap of the
composite fermions is in units of the hopping, not of the interaction.

Keywords:

- `filling`: the fraction of all the states that is occupied, as in
  `h.set_filling()`. The flux is attached to all these electrons, those of
  filled bands below included. Pass a `Fraction` for a denominator above
  1000.
- `nflux`: the flux quanta attached to each electron, an even number, 2 by
  default. Use `nflux=2` when the carriers see a band with $C=1$, the
  electrons of a $C=1$ band or, as above, the holes of a $C=-1$ band, and
  `nflux=-2` in the opposite case. The formula is then
  $C/(1+n_{\rm flux}C)$.
- `nk`: the k-mesh of the supercell, `nk` x `nk`, 20 by default. The Chern
  number is computed on it, and the edges of the gap are searched over
  $\mathbf k$ starting from it.

See `examples/2d/composite_fermion_fci/main.py` for a script that scans the
filling and plots the gap of the composite fermions.

### Chern number from the Green's function

With a self-energy there are no Bloch states, but the Chern number is still
defined by the Green's function

$$
G^{-1}(z,\mathbf k) = z - H(\mathbf k) - \Sigma(z,\mathbf k) .
$$

At a real energy $E$ inside a gap, $G^{-1}(E,\mathbf k)$ is a Hermitian
matrix. Its eigenvectors with a positive eigenvalue span the occupied space,
and the Chern number of this space is the invariant of the interacting
insulator (Wang and Zhang, arXiv:1203.1028). In other words, the occupied
states are those of the topological Hamiltonian
$h_t(\mathbf k) = -G^{-1}(E,\mathbf k)$ with a negative energy. We compute it
with the plaquette sum, so the result is an integer on every k-mesh.

A second route is the winding of $G^{-1}$ over a window of energies
$[w_a,w_b]$,

$$
C = -\frac{1}{24\pi^2}\oint d\omega \int d^2\mathbf k\;
\epsilon^{\mu\nu\rho}\,
{\rm Tr}\left[G\partial_\mu G^{-1}\, G\partial_\nu G^{-1}\, G\partial_\rho G^{-1}\right],
$$

where $\omega$ runs counterclockwise on a closed contour around the window,
the indices run over $(\omega,k_1,k_2)$ in this order, and the sign makes
$C$ the Chern number of `h.get_chern()` for $G^{-1}=z-H$. It counts the
poles of $G$ inside the window with the Chern number of their states, and
the zeros of $G$ with the opposite sign. A zero of $G$ is a pole of the
self-energy. On a finite k-mesh this number is not an integer, and it
converges to one as the mesh grows. When the window starts below every pole
and zero and ends at $E$, it converges to the integer of the topological
Hamiltonian.

We take the Haldane model with one bath level per site, at the energy
$\epsilon_b=0.1$, coupled with $V=0.6$. The self-energy is
$\Sigma(z)=V^2/(z-\epsilon_b)$.

```python
import numpy as np
from pyqula import geometry
from pyqula.topologytk import greenwinding
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_haldane(0.2) # Chern insulator, C=1
h.add_onsite(0.05)
eb, V = 0.1, 0.6 # one bath level per site, at eb, coupled with V
def sigma(z,k): return V**2/(z-eb)*np.identity(2) # self-energy
ginv, dginv = greenwinding.hamiltonian_ginv(h,selfenergy=sigma)
for E in [-0.675,0.098,0.825]: # energies in the gaps of G
    C = greenwinding.topological_hamiltonian_chern(ginv,E,batched=True)
    W = greenwinding.window_chern(ginv,[-3.6,E],batched=True,nq=12)
    print(E,C,W)
```

The bath doubles the number of bands, and the four bands of $G$ have the
Chern numbers $1,-1,1,-1$ from the bottom. The topological Hamiltonian gives
$1$, $0$ and $1$ at the three energies, and the winding gives the same
numbers within $2\times10^{-5}$. The zero of $G$ at $\epsilon_b$ is below the
last energy, and it adds nothing, because its states are the whole space,
which has no Chern number.

The same works for a part of a system. If we keep only the orbitals $A$,
the rest $B$ acts as a self-energy,

$$
G_{AA}^{-1}(z,\mathbf k) = z - H_{AA} - H_{AB}\,(z-H_{BB})^{-1}H_{BA} .
$$

The bands of $H_{BB}$ are poles of this self-energy, so they are zeros of
$G_{AA}$. A window then gives the Chern number of the bands of $H$ inside it
minus the Chern number of the bands of $H_{BB}$ inside it. This holds as long
as no band of $H$ loses all its weight on $A$, and no band of $H_{BB}$
decouples from $A$, at some momentum. An example with the conduction
electrons of a Kondo lattice is in
[Kondo and Anderson lattices](kondo-lattice.md#chern-number-of-the-heavy-bands).

- `hamiltonian_ginv(h,selfenergy=None)`: returns $z-H-\Sigma$ and its
  derivative in $z$. `selfenergy(z,k)` returns a matrix.
- `projected_ginv(h,orbitals)`: returns $G_{AA}^{-1}$ and its derivative, for
  the orbitals $A$ given as indices of the rows of the Bloch Hamiltonian,
  spin included.
- `topological_hamiltonian_chern(ginv,E,nq=12)`: the integer at the energy
  `E`. It must be in a gap of $G$ and away from the poles of $\Sigma$.
- `window_chern(ginv,[wa,wb],nq=10,nz=12)`: the winding over the window, with
  `nz` points on each side of the contour. Both ends must be in gaps.
  `chunk` evaluates the contour in parts, which lowers the memory for a
  large unit cell.

See `examples/2d/green_function_chern/main.py` for a runnable script.

## Z2 invariant

With time-reversal symmetry the Chern number is zero. The invariant that
remains is the $Z_2$ index. It has two values: trivial, or quantum spin Hall
insulator, with a helical pair of states at each edge. We compute it for the
Kane-Mele model, a honeycomb lattice with intrinsic spin-orbit coupling,
with `topology.z2_invariant()`:

```python
from pyqula import geometry
from pyqula import kdos
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_soc(0.05) # Add spin-orbit coupling
from pyqula import topology
z2 = topology.z2_invariant(h) # Z2 invariant
```

The result is a parity: $-1$ for a topological insulator and $+1$ for a
trivial one. Here it is $-1$. The honeycomb lattice gapped by a sublattice
imbalance instead gives $+1$. The invariant is the parity of the number of
helical pairs at each edge. An odd number of Kramers pairs crossing the gap
cannot be removed by any perturbation that keeps time-reversal symmetry, but
an even number can. Two helical pairs can hybridize and open a gap.

It is computed from the flow of the hybrid Wannier centers over half of the
Brillouin zone, from $k_2=0$ to $k_2=1/2$, the two time-reversal invariant
lines. On this half, the Kramers partners either switch or come back to
themselves, and the parity of the number of times the centers cross a fixed
line tells which. The keywords are `nk` momenta along the loop and `nt`
pumping steps, 60 each by default. `h.add_soc()` is the same term as
`h.add_kane_mele()`.

The invariant is defined only for a gapped system. At a transition the gap
closes at a point, and the call raises `ValueError`. Close to a transition the
gap is small and the centers move fast. The squares of the mesh are then
divided as in `h.get_chern()`, and you can check that the sign does not change
with `nk` and `nt`.

The invariant counts Kramers pairs, so it needs spin and time-reversal
symmetry. For a spinless Hamiltonian, or with a magnetic order, there are no
Kramers pairs and the parity means nothing. Then the call raises `ValueError`,
and you can compute the Chern number, or the spin Chern number of the
section below. A Wannier Hamiltonian, or one read from a file, does not say
if its orbitals have spin, so the call raises too. If you know that its bands
are Kramers pairs, the $Z_2$ invariant is the parity of
`topology.wannier_winding(h,full=False)`, even for a trivial insulator and
odd for a topological one.

![Flow of the hybrid Wannier centers over half of the Brillouin zone, for the Kane-Mele model and for a trivial insulator.](img/topology_z2.png#only-light)
![Flow of the hybrid Wannier centers over half of the Brillouin zone, for the Kane-Mele model and for a trivial insulator.](img/topology_z2-dark.png#only-dark)

On the left is the flow of the Kane-Mele model of the snippet. On the right
is the same lattice with a sublattice imbalance of $0.2$ instead of the
spin-orbit coupling, a trivial insulator. In the Kane-Mele model the two
Kramers partners start together at $x_1=0$ for $k_2=0$. They separate, and at
$k_2=1/2$ they arrive at $x_1=+1/2$ and $x_1=-1/2$, which is the same point of
the periodic cell. So each partner ends with a new partner: they have
switched. In the trivial insulator the pair starts at $x_1=0.008$ and ends at
$x_1=0.40$, still together. A horizontal line at any $x_1$ is crossed once by
the Kane-Mele flow, and an even number of times, zero or two, by the trivial
one. This parity is the invariant.

??? example "Code of this figure (documentation/figures/topology_z2.py)"

    ```python
    --8<-- "topology_z2.py"
    ```

`h.get_topological_invariant()` chooses the invariant for you. In two
dimensions it returns the $Z_2$ invariant when the Hamiltonian is spinful and
time-reversal symmetric, and the Chern number otherwise. A spinless crystal
has no Kramers pairs, so it gets the Chern number. In one dimension it
returns the Berry phase, and in three dimensions the indices of the section
on three dimensions below.

### Time-reversal symmetric superconductors

The same index classifies a superconductor with time-reversal symmetry, a
class DIII superconductor. Here it is the parity of the number of helical
pairs of Majorana states at each edge, in-gap states that a tunneling probe
at the edge would see. For a Bogoliubov-de Gennes (BdG) Hamiltonian, the
invariant is computed from the negative-energy states. Time-reversal symmetry
is checked up to a global phase of the pairing, since a uniform phase of the
order parameter is only a gauge choice.

We take a helical p-wave superconductor on the square lattice. Spin up pairs
as $p_x-ip_y$ and spin down as $p_x+ip_y$, so the two spins have opposite
Chern numbers, and time reversal exchanges them.

```python
import numpy as np
from pyqula import geometry
g = geometry.square_lattice() # square lattice, band between -4 and 4
h = g.get_hamiltonian() # spinful first-neighbor Hamiltonian
h.add_onsite(2.0) # chemical potential at -2, above the band bottom
def helical(r1,r2): # helical p-wave pairing, d-vector along the bond
    dr = r1-r2 # bond vector
    if abs(dr.dot(dr)-1.)>1e-4: return np.zeros((2,2)) # first neighbors only
    return 1j*np.array([[0.,dr[0]-1j*dr[1]],[dr[0]+1j*dr[1],0.]]) # i d.sigma
h.add_pairing(mode=helical,delta=0.3) # add the pairing, h is now a BdG Hamiltonian
z2 = h.get_topological_invariant() # Z2 invariant of the superconductor
```

The result is $-1$ when the chemical potential is inside the band. It is $+1$
when the chemical potential is below the band bottom, with
`h.add_onsite(5.0)` instead of $2$, because then there is no Fermi surface to
pair. At half filling, `h.add_onsite(0.0)`, the Fermi surface goes through
the $X$ points, where this pairing is zero, so the gap closes and the
invariant is not defined.

Two remarks. First, the Kane-Mele insulator above gives $+1$ once a small
s-wave pairing is added, `h.add_swave(0.01)`, although its normal state gives
$-1$. The Nambu doubling contains its helical edge twice, and the pairing
gaps the two copies, so a quantum spin Hall insulator with s-wave pairing is
a trivial superconductor. Second, the Chern number of each spin cannot be
obtained with `h.get_chern(operator="sz")` in the helical superconductor. For
a Nambu Hamiltonian `"sz"` is the operator $\sigma_z\tau_0$, which this
pairing does not conserve, and the weighted curvature integrates to zero. The
operator that separates the two decoupled sectors is $\sigma_z\tau_z$,
`Operator(np.diag([1.,-1.,-1.,1.]))`, and with it the weighted Chern number
is $C_\uparrow-C_\downarrow=-2$.

See `examples/2d/z2_helical_superconductor/main.py` for the invariant across
the band, and `examples/2d/z2_kane_mele/main.py` and
`examples/2d/z2_transition/main.py` (a transition driven by a sublattice
imbalance) for the insulator.

## Spin Chern number and mirror Chern number

The $Z_2$ invariant needs time-reversal symmetry, and it is only a parity.
Two other invariants count the helical pairs themselves, and they also exist
when time reversal is broken: `h.get_spin_chern()` and
`h.get_mirror_chern()`. Both are built in the same way. At every k-point, the
occupied states are divided into two halves, by the sign of an operator
projected on them. Each half has its own Chern number.

The simplest case is the spin. When $s_z$ is conserved, the two halves are
the two spin sectors, and the spin Chern number is

$$
C_s = \frac{C_+ - C_-}{2} ,
$$

half the difference of their Chern numbers. It counts the helical pairs at
each edge, where the two spins move in opposite directions. When $s_z$ is not
conserved, for example with a Rashba coupling, the two halves are the
eigenstates of $P s_z P$, with $P$ the projector on the occupied states.
$C_s$ is still an integer as long as the spectrum of $P s_z P$ has a gap
around zero, and the code checks this. With time-reversal symmetry, the
parity of $C_s$ is the $Z_2$ invariant.

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_kane_mele(0.1) # Add spin-orbit coupling
h.add_rashba(0.1) # Add Rashba coupling, so that the spin is not conserved
Cs = h.get_spin_chern() # spin Chern number
```

The result is $C_s=1$. Note that `topology.spin_chern` is a different
quantity: the integral of the Berry curvature weighted by $s_z$. It is
$C_\uparrow-C_\downarrow=2C_s$ when $s_z$ is conserved, and it is not an
integer here (2.097 with `nk=24`).

The mirror Chern number divides the occupied states by the eigenvalues
$\pm i$ of the mirror $z\to -z$, which maps every momentum of a
two-dimensional system to itself:

$$
C_M = \frac{C_{+i}-C_{-i}}{2} .
$$

It is the invariant of a topological crystalline insulator, where the mirror,
not time reversal, protects the edge states. The mirror is found from the
geometry and the Hamiltonian, and the call raises an error when there is no
mirror, for example with the Rashba coupling above, which breaks it.

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_kane_mele(0.1) # Add spin-orbit coupling
h.add_exchange([0.,0.,0.3]) # out-of-plane exchange: breaks time reversal, keeps the mirror
CM = h.get_mirror_chern() # mirror Chern number
```

The result is $C_M=-1$. For a single layer the mirror is $-i\sigma_z$, so
$C_M=-C_s$. It stays quantized with an out-of-plane exchange field, which
keeps the mirror but breaks time reversal, so here the $Z_2$ invariant is not
even defined. For two coupled layers, the AA bilayer
`specialhamiltonian.multilayer_graphene(l=[0,0])` with the same spin-orbit
coupling, we find $C_s=2$ with a trivial $Z_2$ invariant (two copies of the
quantum spin Hall state), and $C_M=0$, because the two mirror sectors have
opposite Chern numbers.

- `nk`: number of k-points per direction of the mesh, 40 by default, for
  both calls.

See `examples/2d/spin_mirror_chern/main.py` for the two invariants as the
Rashba coupling and the exchange field grow, and
`jupyter-notebooks/functionalities/topological_characterization/08_spin_mirror_chern.ipynb`.

## Quadrupole moment and the nested Wilson loop

A quadrupole insulator is a two-dimensional insulator with zero polarization
and zero Chern number, but with a zero mode at each corner of a flake. STM
would see these as peaks in the local density of states at the corners only.
Its invariant is the quadrupole moment, computed with
`h.get_quadrupole_moment()`.

The construction uses the hybrid Wannier centers of the previous sections.
The Wilson loop along $\vec b_1$ gives, at each momentum $k_2$, the centers
$\nu_1(k_2)$, the positions along $\vec a_1$ of the occupied states. Suppose
these Wannier bands form two groups separated by a gap, one with
$0<\nu_1<1/2$ and one with $-1/2<\nu_1<0$. Each group is a sector of
electrons on one side of the unit cell along $\vec a_1$. Now we ask where
the electrons of one sector are along $\vec a_2$. The answer is a second
Wilson loop, along $\vec b_2$, over the states of this sector only. This is
called the nested Wilson loop. The phase of its determinant, averaged over
$k_1$, is the polarization of the sector along $\vec a_2$, written
$p_2^{\nu_1^\pm}$. With a mirror symmetry along each direction, each of
these polarizations is $0$ or $1/2$, and the quadrupole moment is

$$
q_{xy} = p_2^{\nu_1^-}p_1^{\nu_2^-} + p_2^{\nu_1^+}p_1^{\nu_2^+} \mod 1 .
$$

So $q_{xy}=1/2$ when the Wannier sectors are displaced by half a lattice
constant along both directions, and $0$ otherwise. We take the
Benalcazar-Bernevig-Hughes model: a square lattice with flux $\pi$ through
each plaquette, four sites per unit cell, hopping $1-\delta$ inside the cell
and $1+\delta$ between cells.

```python
from pyqula import specialhamiltonian
h = specialhamiltonian.square_2OTI(delta=0.3) # quadrupole insulator, four sites per cell with pi flux
q = h.get_quadrupole_moment() # quadrupole moment from the nested Wilson loops
p = h.get_wannier_sector_polarization(loop=0,sector="+") # polarization along a2 of one Wannier sector
```

The result is $q_{xy}=1/2$, and each of the four sector polarizations is
$1/2$. With the stronger hopping inside the cell, `delta=-0.3`, all of them
are $0$, a trivial insulator. This is the dimerization of the
Su-Schrieffer-Heeger chain, along both directions at the same time. An open
flake of the first model has a zero mode at each corner, and the second has
none. When the two directions are dimerized differently, only one pair of
sector polarizations is $1/2$, and $q_{xy}=0$.

The formula holds for two occupied bands, one Wannier band in each sector.
With more bands the polarization of a sector is a sum over its bands, and the
product of two sums mixes different electrons. So the call raises
`ValueError` when the number of occupied bands is not two. There are two
other routes. When the Hamiltonian splits into decoupled blocks with two
occupied bands each, for example the two spins, compute $q_{xy}$ of each
block and add them modulo one. When the Hamiltonian has a chiral symmetry,
use the [multipole chiral number](real-space-topology.md#multipole-chiral-number-of-a-higher-order-insulator)
of a supercell, which works for any number of bands. With the two mirrors, an
odd number corresponds to $q_{xy}=1/2$ and an even one to $q_{xy}=0$.

This invariant can change without closing the bulk gap: it can change by
closing the gap between the Wannier bands instead. For `delta=-1.0` the
plaquettes are decoupled, every Wannier center is at $0$, and the two sectors
cannot be separated. The call raises an error when a Wannier band comes
closer than `tol` to $0$ or to $1/2$, and `topology.wannier_gap(h)` gives
this distance. The quantization of $q_{xy}$ needs the two mirrors; without
them the formula gives a number with no meaning.

![Wannier bands of the quadrupole insulator as a function of the momentum k2.](img/topology_quadrupole.png#only-light)
![Wannier bands of the quadrupole insulator as a function of the momentum k2.](img/topology_quadrupole-dark.png#only-dark)

The figure shows the Wannier bands $\nu_1(k_2)$ of the snippet, the hybrid
Wannier centers along $\vec a_1$ from `topology.z2_wannier_centers(h,full=True)`.
There are two, one per occupied band. They are mirror images of each other,
and they form the two sectors: blue for $\nu_1>0$ and orange for
$\nu_1<0$. They come closest to $0$ at $k_2=0$, at $\pm0.073$, which is the
value of `topology.wannier_gap(h)`, and they reach $\pm0.25$ at $k_2=1/2$.
They never touch $0$ or $1/2$, so the two sectors are well defined. The value
of $q_{xy}$ is not visible in this picture: it comes from the nested Wilson
loop over each sector, which gives the four polarizations $1/2$.

??? example "Code of this figure (documentation/figures/topology_quadrupole.py)"

    ```python
    --8<-- "topology_quadrupole.py"
    ```

- `nk`: k-points per direction, 40 by default.
- `gauge="atomic"`, only in `h.get_wannier_sector_polarization()`: put each
  orbital at its position in the cell. By default every orbital is at the
  origin of its cell, which is the convention that defines the quadrupole
  moment. With `"atomic"` the polarization of a sector is a position in the
  unit cell, in units of the lattice vector and modulo 1. In the model above
  it is $0.75$ (returned as $-0.25$) for `delta=0.3`, the middle of the bond
  between two cells, and $0.25$ for `delta=-0.3`, the middle of the bond
  inside the cell. The sites have to be written in one compact cell: the
  sectors are the two sides of the mean position of the orbitals, and this has
  to be the center of the mirrors.

See `examples/2d/quadrupole/main.py` for the invariant across the
transition, `examples/0d/cornermodes/main.py` for the corner modes of the
flake, and
`jupyter-notebooks/functionalities/topological_characterization/09_quadrupole_moment.ipynb`.

## Strong and weak Z2 indices in three dimensions

In three dimensions, `h.get_topological_invariant()` returns four $Z_2$
indices. Take a plane of the Brillouin zone at a fixed momentum $k_i$ along
one reciprocal lattice vector. At $k_i=0$ and at $k_i=1/2$, time reversal
maps the plane to itself, so each of these six planes is a two-dimensional
time-reversal symmetric insulator, with its own $Z_2$ invariant. Four
combinations of them are independent, written $\nu_0;(\nu_1\nu_2\nu_3)$:

- the weak index $\nu_i$ is the invariant of the plane $k_i=1/2$;
- the strong index $\nu_0$ is the product of the invariants of the planes
  $k_i=0$ and $k_i=1/2$, which is the same for the three directions.

You can think of a weak topological insulator, $\nu_0=0$ with some
$\nu_i=1$, as quantum spin Hall layers stacked along
$\nu_1\vec b_1+\nu_2\vec b_2+\nu_3\vec b_3$. It has Dirac cones only on the
surfaces that cut the layers. A strong topological insulator, $\nu_0=1$, has
an odd number of Dirac cones on every surface, which is what ARPES sees.

We take the Fu-Kane-Mele model: the diamond lattice with spin-orbit coupling
between second neighbors. The gap opens when one of the four first-neighbor
bonds is different from the other three.

```python
from pyqula import geometry
g = geometry.diamond_lattice_minimal() # diamond lattice, two sites per cell
h = g.get_hamiltonian() # first-neighbor hopping
h.add_kane_mele(0.05) # spin-orbit coupling between second neighbors
h.intra = 1.3*h.intra # make the bond inside the unit cell stronger
z2 = h.get_topological_invariant() # strong and weak Z2 indices
```

The result is `(1, (1, 1, 1))`, a strong topological insulator. With this
bond weaker than the other three, `h.intra = 0.7*h.intra`, it is
`(0, (1, 1, 1))`, a weak topological insulator of layers stacked along the
bond. When the bond dominates, `h.intra = 3.1*h.intra`, it is
`(0, (0, 0, 0))`, a band insulator of decoupled dimers.

Note that here the indices are 0 or 1, not the $\pm 1$ of the
two-dimensional invariant, because the weak ones are the components of a
vector. They are given in the reciprocal lattice vectors of the geometry, so
the weak vector depends on the choice of unit cell, but $\nu_0$ does not.
Each plane needs one two-dimensional invariant, with `nk` and `nt` as there,
60 by default. The call raises an error if the occupied bands touch the ones
above them anywhere in the Brillouin zone. This happens in the diamond lattice
without spin-orbit coupling, a semimetal with nodal lines. It also raises
an error if the strong index is different for the three directions, which means
that the flow of some plane was not resolved.

When time reversal is broken, or for a spinless crystal, the same call
returns the Chern vector
$(C_1,C_2,C_3)$: the Chern numbers of the planes at fixed $k_1$, $k_2$ and
$k_3$. It needs an insulator. In a Weyl semimetal the Chern number of a plane
changes when the plane crosses a Weyl point, so the call raises an error, and
`topology.wannier_winding()` with `kfix` gives the number of one plane. For
Chern insulator layers stacked along $\vec a_3$ it is $(0,0,C)$,
with $C$ the Chern number of one layer, the Hall conductance of each layer in
units of $e^2/h$. Both are also available as `topology.z2_invariant_3d(h)` and
`topology.chern_vector(h)`. See `examples/3d/z2_diamond/main.py` for the
three phases of the diamond model, and
`jupyter-notebooks/functionalities/topological_characterization/10_z2_three_dimensions.ipynb`.

## Invariants from symmetry eigenvalues

We will now see how a crystal symmetry gives a topological invariant from a
few momenta only. Take a point-group operation $g$, a rotation or the
inversion, and a momentum $\vec k$ that $g$ maps onto itself, up to a
reciprocal lattice vector. At such a momentum the Bloch states are also
eigenstates of $g$. Their eigenvalues are the symmetry labels of the bands,
the same labels that a group-theory analysis of ARPES or DFT bands uses. For
a rotation $C_n$ of a spinless state they are the $n$-th roots of unity,
$\lambda^n=1$. For a spinful state the rotation acts on the spin too, a
rotation by $2\pi$ gives $-1$, and $\lambda^n=-1$.

These labels are computed with `h.get_symmetry_eigenvalues(op,k)`, for the
occupied states, the ones below zero energy. The operation is built with
`topology.rotation_operation(n,center)`, the rotation by $2\pi/n$ about the
$z$ axis through the point `center`, or with
`topology.inversion_operation(center)`. The momenta that the operation leaves
invariant are given by `topology.invariant_momenta(h,op)`, in units of the
reciprocal lattice vectors.

The labels are read at a few momenta, but the invariants below need a gap in
the whole Brillouin zone. In graphene the bands touch at K, and the parities at
$\Gamma$ and M do not see it. So these methods look for the smallest direct
gap in the zone, and they raise `ValueError` when it is zero.

The Hamiltonian of a mean-field calculation keeps its symmetries only up to
the error of the loop, which follows its tolerance `tol`. The labels are then
the ones of the symmetric state, given by the average of $H$ over the
operation. The average moves every energy by at most the size of the term that
breaks the symmetry. So the occupied states stay the same when the gap at
$\vec k$ is larger than twice this term. The invariants below need the same
for the smallest direct gap in the Brillouin zone, since a sublattice mass can
make the insulator trivial at $K$, and the labels do not see it. With a
smaller gap the methods raise `ValueError`. In that case, converge the mean
field with a smaller `tol`.

### Chern number modulo n

In a two-dimensional insulator with a $C_n$ rotation, the Chern number is
fixed modulo $n$ by the rotation eigenvalues of the occupied bands. For
$C_3$ the relation is

$$
e^{2\pi i C/3} = \prod_{m\in\text{occ}} (-1)^F\,\theta_m(\Gamma)\,\theta_m(K)\,\theta_m(K') ,
$$

where $\theta_m(\vec k)$ is the $C_3$ eigenvalue of the band $m$ at the
momentum $\vec k$, and $F=1$ for a spinful Hamiltonian and $0$ for a
spinless one. The relations for $C_2$, $C_4$ and $C_6$ have the same form:
$C_4$ uses its eigenvalues at $\Gamma$ and $M$ and the $C_2$ eigenvalues at
$X$, and $C_6$ uses its eigenvalues at $\Gamma$, the $C_3$ eigenvalues at
$K$ and the $C_2$ eigenvalues at $M$. So the Hall conductance in units of
$e^2/h$ is known modulo $n$ from three or four momenta, without any
integral over the Brillouin zone. We take the Haldane model, which has a
$C_3$ rotation about every site.

```python
from pyqula import geometry
from pyqula import topology
g = geometry.honeycomb_lattice() # honeycomb lattice
h = g.get_hamiltonian(has_spin=False) # first-neighbor hopping
h.add_haldane(0.1) # Haldane coupling, Chern number 1
c3 = h.get_chern_mod_n(n=3,center=g.r[0]) # Chern number modulo 3, C3 about a site
c2 = h.get_chern_mod_n(n=2) # Chern number modulo 2, C2 about the origin
op = topology.rotation_operation(3,center=g.r[0]) # the C3 rotation
ks = topology.invariant_momenta(h,op) # Gamma, K and K'
ev = [h.get_symmetry_eigenvalues(op,k) for k in ks] # C3 eigenvalue of the occupied band
```

Both `c3` and `c2` are $1$, the Chern number of the model. The three momenta
are $\Gamma$ and the two valleys, and the eigenvalue of the occupied band is
$1$ at $\Gamma$ and at one valley and $e^{2\pi i/3}$ at the other one. With
the opposite Haldane coupling the Chern number is $-1$, and `c3` is $2$,
since the result is always between $0$ and $n-1$. Now the eigenvalue
$e^{-2\pi i/3}$ is at the other valley, so the Chern number is read from
which valley carries the nontrivial label.

- `n`: 2, 3, 4 or 6. By default it is the largest one that is a symmetry
  about `center`.
- `center`: a point of the rotation axis, the origin by default. The Chern
  number does not depend on it, but the rotation has to be a symmetry about
  it. In `honeycomb_lattice()` the origin is the center of a bond, so it has
  $C_2$ but not $C_3$.
- `nocc`: use the lowest `nocc` bands instead of the bands below zero
  energy.

### Z2 invariant from the inversion eigenvalues

With inversion and time reversal, the $Z_2$ invariant has a simple form. At
the time-reversal-invariant momenta $\Gamma_i$ the inversion eigenvalues are
$\pm 1$, and the two states of a Kramers pair have the same one. With
$\delta_i$ the product of the eigenvalues at $\Gamma_i$, taking one state
per Kramers pair, the invariant is

$$
(-1)^\nu = \prod_i \delta_i ,
$$

meaning that the band inversion at a single $\Gamma_i$ changes $\nu$. In two
dimensions the product runs over the four momenta. In three dimensions the
product over the eight momenta gives the strong index $\nu_0$, and the
product over the four momenta with $k_i=1/2$ gives the weak index $\nu_i$.
This is computed with `h.get_parity_z2()`.

```python
g = geometry.honeycomb_lattice() # honeycomb lattice
h = g.get_hamiltonian() # spinful, first-neighbor hopping
h.add_kane_mele(0.1) # Kane-Mele spin-orbit coupling
z2 = h.get_parity_z2() # Z2 invariant from the inversion eigenvalues
```

The result is $1$, the quantum spin Hall insulator. Note that it is $\nu$,
$0$ or $1$, and not the $\pm 1$ of `topology.z2_invariant(h)`. For the
Fu-Kane-Mele diamond model of the previous section it gives
`(1, (1, 1, 1))`, the same four indices as `h.get_topological_invariant()`,
from eight momenta only. The inversion center is found automatically, and
any of them gives the same $\nu$; it can also be passed as `center=`. The
call raises an error when time reversal or inversion is broken, and when
the gap closes at one of the momenta, where the states below zero energy do
not form a representation of the inversion.

### Corner charge

A crystalline insulator can have zero Chern number and zero polarization, and
still be different from an atomic insulator. Take a flake made of whole unit
cells, with a $C_n$ rotation. The electrons of the bulk can sit away from the
center of the unit cell, for example on the bonds between cells. Then the
cells at a corner miss part of their electrons. The number of electrons
needed for neutrality and the number of states below the gap do not match,
which is what is called a filling anomaly. As a result each corner carries a
fractional charge, a multiple of $e/n$, while the bulk and the edges are
neutral. This charge is fixed by the rotation eigenvalues of the occupied
bands. For $C_6$ the relation is

$$
Q = -\left(\tfrac14 [M_1^{(2)}] + \tfrac16 [K_1^{(3)}]\right) \mod 1 ,
$$

where $[\Pi_p] = \#\Pi_p - \#\Gamma_p$ is the number of occupied bands with
the eigenvalue $e^{2\pi i(p-1)/n}$ at the momentum $\Pi$, minus the same
number at $\Gamma$, and the minus sign makes $Q$ the total charge of the
electrons and the ions, in units of $|e|$. The relations for $C_2$ and $C_4$
have the same form. This is computed with `h.get_corner_charge()`, and STM
or a local charge measurement would see it as a charge accumulated at each
corner of the flake. We take the honeycomb lattice with a Kekulé modulation
of the hopping, in a unit cell of six sites around one hexagon.

```python
g = geometry.honeycomb_lattice_C6() # honeycomb lattice, six sites around a hexagon
h = g.get_hamiltonian(has_spin=False) # spinless, first-neighbor hopping
h.add_kekule(-0.3) # weaker hopping inside the hexagon of the cell
q = h.get_corner_charge() # corner charge, in units of |e|
```

The result is $q=1/2$. The strong bonds are between the cells, so each of
the three electrons of a cell sits on a bond between two cells, half in each
of them. At a corner of the flake these bonds are cut, and the charge that
is left is $e/2$ modulo $e$. With `h.add_kekule(0.3)` the strong bonds are
inside the hexagon, the electrons sit at the center of the cell, and $q=0$.
For a spinless model with a chiral symmetry, like this one, $q=1/2$ comes
with $n$ zero modes at the corners.

- `n`: 2, 4 or 6. By default it is the largest one that is a symmetry. With
  $C_2$ the two related sectors are halves of the flake, so $q$ is the
  charge of each half.
- `center`: the center of the unit cell, the origin by default. The flake
  is built from whole cells centered on the rotation axis, and another choice
  of unit cell gives another corner charge.

The relations hold only for a spinless Hamiltonian with time reversal and
zero polarization. With a nonzero polarization the edges are charged, and the
call raises an error. The $C_3$ case is not available, because its relation
uses a complex eigenvalue, and so it depends on which of the two valleys is
called $K$.

### Z4 indicator in three dimensions

In three dimensions the inversion eigenvalues give more than the $Z_2$
indices. With $n_K^\pm$ the number of occupied states with parity $\pm1$ at
the time-reversal-invariant momentum $K$, counting both states of every
Kramers pair, the indicator

$$
\kappa_1 = \frac14 \sum_{K} \left(n_K^+ - n_K^-\right) \mod 4
$$

is an integer between 0 and 3, and $\kappa_1=\nu_0$ modulo 2. So
$\kappa_1=1$ and $3$ are strong topological insulators. The new case is
$\kappa_1=2$ with all the $Z_2$ indices equal to zero: no Dirac cone on any
surface, but a helical mode along the hinges of an inversion-symmetric
crystal, the edges where two surfaces meet. This is a second-order
topological insulator, and the simplest one is two copies of a strong
topological insulator, coupled. This is computed with
`h.get_z4_indicator()`.

```python
g = geometry.diamond_lattice_minimal() # diamond lattice, two sites per cell
h = g.get_hamiltonian() # first-neighbor hopping
h.add_kane_mele(0.05) # spin-orbit coupling between second neighbors
h.intra = 1.3*h.intra # make the bond inside the unit cell stronger
k1 = h.get_z4_indicator() # Z4 indicator, with time reversal
h.add_exchange([0.,0.,0.05]) # a uniform exchange field breaks time reversal
z4 = h.get_z4_indicator() # Z4 indicator, without time reversal
```

The strong topological insulator of the previous section gives
$\kappa_1=3$. With the bond weaker than the other three, the weak
topological insulator $0;(111)$, it gives $\kappa_1=2$. These values are for
the inversion center that the method finds first. When a weak index $\nu_i$
is not zero, moving the center by half a lattice vector $\vec a_i/2$ changes
$\kappa_1$ by $2\nu_i$ modulo 4, so about the center of the bond inside the
cell the two phases give $1$ and $0$. Only $\kappa_1$ modulo 2, the strong
index, and $\kappa_1=2$ with all the $Z_2$ indices zero do not depend on the
center. So a weak topological insulator can also have $\kappa_1=2$, and the
$Z_2$ indices of `h.get_topological_invariant()` are needed to tell it from
a second-order one. Without time reversal the states are no longer Kramers pairs,
and the indicator is

$$
z_4 = \frac12 \sum_{K} \left(n_K^+ - n_K^-\right) \mod 4 ,
$$

which is $2\kappa_1$ for a time-reversal symmetric insulator. With the
exchange field, `z4` is $2$, and the Chern vector is still zero. This is an
axion insulator: its magnetoelectric response has $\theta=\pi$, meaning
$\theta = \pi z_4/2$, and each surface with a gap carries a half-integer
quantum Hall effect. In a crystal with inversion it has chiral modes along
the hinges. With an exchange field of $0.3$ the gap closes, and the call
raises an error. It also raises when $z_4$ would be odd: the total number of
occupied states of parity $-1$ is then odd, which no insulator has, so the
gap closes somewhere else in the Brillouin zone, at Weyl points. This is
what happens in this model near the transitions between its phases, once
the exchange field is large.

- `center`: the inversion center, found automatically by default. With a
  nonzero weak index the value of $\kappa_1$ depends on it.
- `nocc`: use the lowest `nocc` bands instead of the bands below zero
  energy.

Note that `h.get_z4_indicator()` returns $\kappa_1$ for a spinful Hamiltonian
with time reversal and $z_4$ otherwise, so the two numbers of one material
are not compared directly.

See `examples/2d/symmetry_indicators/main.py` and
`examples/3d/z2_diamond/main.py` for these invariants across their
transitions, and
`jupyter-notebooks/functionalities/topological_characterization/14_symmetry_eigenvalues.ipynb`.

## Winding number of a chiral chain

In one dimension `h.get_topological_invariant()` returns the Berry (Zak)
phase. It is $0$ or $\pi$, so it only tells whether the number of zero modes
at each end is even or odd. To count them we use `h.get_winding_number()`.

The simplest case is the Su-Schrieffer-Heeger chain: two sites per cell, an
intracell hopping $t_1$ and an intercell hopping $t_2$. The Hamiltonian only
connects the two sublattices, so it anticommutes with the sublattice operator
$S$. This is called a chiral symmetry. In the eigenbasis of $S$, the Bloch
Hamiltonian is off-diagonal, with a block $q(k)$ between the two
sublattices. The winding number is

$$
W = \frac{1}{2\pi i}\oint dk\, \partial_k \log\det q(k) ,
$$

the number of times the phase of $\det q(k)$ turns around when $k$ crosses
the Brillouin zone. It is the number of zero modes at each end of an open
chain, all on one sublattice. STM sees them as a zero-bias peak at the end.

```python
from pyqula import geometry
g = geometry.bichain() # two-site chain with a sublattice
def fun(r1,r2): # intracell hopping 0.5, intercell hopping 1
    dr = r1-r2
    if abs(dr.dot(dr)-1.)>1e-4: return 0. # first neighbors only
    return 0.5 if abs((r1[0]+r2[0])/2.)<1e-4 else 1.0 # the intracell bond is centered at x=0
h = g.get_hamiltonian(fun=fun,has_spin=False) # SSH chain
W = h.get_winding_number() # winding number, with the sublattice operator
```

The result is $W=-1$, one zero mode at each end. It becomes $0$ when the
intracell hopping is the stronger one. The sign depends on which sublattice
$S$ counts as positive.

![The off-diagonal block q(k) of the SSH chain in the complex plane, as k crosses the Brillouin zone.](img/topology_winding.png#only-light)
![The off-diagonal block q(k) of the SSH chain in the complex plane, as k crosses the Brillouin zone.](img/topology_winding-dark.png#only-dark)

The figure shows $q(k)$ of the snippet in the complex plane, as $k$ crosses
the Brillouin zone once. Each sublattice has one site, so $q(k)$ is a single
number, and here it is $q(k)=0.5+e^{-ik}$, with $k$ in units of the inverse
lattice constant. This is a circle: its center is the intracell hopping
$0.5$, and its radius is the intercell hopping $1$. So the circle goes around
zero, the black cross, once and clockwise, and this is $W=-1$. With the
intracell hopping larger than the intercell one, the circle does not contain
zero, and $W=0$.

??? example "Code of this figure (documentation/figures/topology_winding.py)"

    ```python
    --8<-- "topology_winding.py"
    ```

For a normal Hamiltonian the default chiral operator is the sublattice
operator. For a Nambu Hamiltonian it is $\sigma_y\tau_y$ on every site, the
chiral symmetry of a BdG Hamiltonian that is real in real space. So the same
call counts the Majorana zero modes of a Kitaev chain:

```python
from pyqula import geometry
h = geometry.chain().get_hamiltonian() # spinful chain
h.add_onsite(20.) # shift both spin bands up
h.add_zeeman([0.,0.,20.]) # and bring one of them back to the Fermi energy
h.add_pairing(mode="pwave",delta=0.3,d=[1.,0.,0.]) # p-wave pairing: a Kitaev chain
W = h.get_winding_number() # sigma_y tau_y is the chiral operator by default
```

This gives $W=1$ when the chemical potential is inside the band, and $0$
outside. The difference with the Zak phase appears for two such chains
coupled by a weak rung hopping: there are two Majorana zero modes at each
end, $W=2$, while the Zak phase gives $0$, the same as a trivial chain.

- `chiral`: another chiral operator, as a name, a matrix or an `Operator`.
  The call raises an error if it does not anticommute with the Hamiltonian,
  or if the gap closes.

See `examples/1d/winding_kitaev_ladder/main.py` for the single chain and the
ladder across the band, and
`jupyter-notebooks/functionalities/topological_characterization/11_one_dimensional_invariants.ipynb`.

## Z2 invariant of a helical superconducting wire

A wire with time-reversal symmetry, a class DIII superconductor, has a
Kramers pair of Majorana zero modes at each end. This is a zero-bias peak
that a magnetic field splits. The two invariants above do not see it: the
Zak phase adds the two Kramers partners and is always trivial, and the
winding with $\sigma_y\tau_y$ counts them with opposite signs and gives $0$.
For a time-reversal symmetric Nambu chain, `h.get_topological_invariant()`
returns instead the $Z_2$ invariant, the Kramers polarization

$$
\nu = \det U \, \frac{\mathrm{Pf}\,\theta(0)}{\mathrm{Pf}\,\theta(\pi)} ,
$$

where $U$ is the product of the overlaps of the negative-energy states from
$k=0$ to $k=\pi$, and $\theta$ is the time-reversal operator restricted to
these states at the two time-reversal invariant momenta. So $\nu$ compares
how the Kramers partners are paired at the two ends of half of the Brillouin
zone, and it is $-1$ when they switch.

We take a helical p-wave wire, where the two spins pair with opposite
chirality, with Rashba spin-orbit coupling so that spin is not conserved, and
with a competing s-wave pairing:

```python
from pyqula import geometry
h = geometry.chain().get_hamiltonian() # spinful chain
h.add_onsite(0.5) # shift the band, keeping the Fermi energy inside it
h.add_rashba(0.2) # Rashba spin-orbit coupling, so that spin is not conserved
h.add_pairing(mode="pwave",delta=0.5j,d=[1.,0.,0.]) # helical p-wave pairing
h.add_swave(0.2) # a competing s-wave pairing
nu = h.get_topological_invariant() # Z2 invariant of the wire
```

The result is $-1$, a topological wire. When the s-wave pairing is larger
than the p-wave one, `h.add_swave(1.3)`, it is $+1$, and the gap closes in
between, near $0.9$. When spin is conserved, without the Rashba coupling,
$\nu$ is the Zak parity of one spin block, a Kitaev chain.

- `nk`: number of k-points from $0$ to $\pi$, 200 by default. A value of
  $\nu$ far from $\pm 1$ raises an error, which asks for a larger `nk`.

It is also available as `topology.z2_invariant_1d(h)`. See
`examples/1d/z2_helical_wire/main.py` for the invariant as the s-wave pairing
grows, and the `11_one_dimensional_invariants.ipynb` notebook above.
