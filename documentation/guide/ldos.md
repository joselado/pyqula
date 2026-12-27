# Local density of states

In this page we resolve the density of states in space. This is the
quantity that STM measures: the differential conductance $dI/dV$ at bias $V$
and tip position $\mathbf r$ is, in a first approximation, proportional to
the local density of states at energy $eV$ and position $\mathbf r$.

## Local density of states at one energy

The local density of states on site $n$ is

$$
D(\omega,n) = \frac{1}{N_k}\sum_{k,\alpha}
\delta(\omega-\epsilon_{k,\alpha})\, | \langle n | \Psi_{k,\alpha} \rangle |^2 ,
$$

where $\epsilon_{k,\alpha}$ are the eigenenergies,
$\langle n | \Psi_{k,\alpha}\rangle$ is the amplitude of the eigenstate on
site $n$, and the delta function is broadened with a Lorentzian of width
$\delta$. It counts the states at energy $\omega$, each one weighted by its
probability on site $n$. The sum over all the sites gives back the density of
states of [Band structures and DOS](bands-and-dos.md). We compute it with
`h.get_ldos()`:

```python
from pyqula import geometry
g = geometry.honeycomb_zigzag_ribbon() # get the geometry
h = g.get_hamiltonian()  # get the Hamiltonian
(x,y,d) = h.get_ldos()
```

`h.get_ldos()` returns three arrays: the $x$ and $y$ coordinates of the sites,
and the local density of states on each site, at the energy `e` (zero by
default). For a periodic system the unit cell is repeated a few times, so
the map is easier to see. For the zigzag ribbon at zero energy, $81\%$
of the weight is on the outermost sites of the two edges. These are
the zigzag edge states, and this profile is what STM measures at a zigzag
edge of graphene.

The sum over $k$ is an integral over the Brillouin zone, and with a small
broadening it needs many k-points. In 1D, `h.get_ldos()` does not use a k-mesh
by default. It takes the Green's function of the infinite crystal, which
contains the same sum in the limit of an infinite number of k-points,

$$
D(\omega,n) = -\frac{1}{\pi}\,\textrm{Im}\,G_{nn}(\omega+i\delta) ,
$$

with $\delta=0.001$. For a spinless chain, this gives
$1/(\pi\sqrt{4t^2-\omega^2})$ on every site, also when we write the chain with
two sites per cell.

In 2D and in 3D the default is the sum over a k-mesh, with a broadening that
this mesh resolves: $0.05\,t$ in 2D and $0.17\,t$ in 3D, with $t$ the largest
hopping. The number of k-points follows the hoppings and the shape of the cell,
so a crystal and its supercell give the same map.

For a sharper map, give a smaller `delta`. In 2D this takes the Green's function
of the infinite crystal. In 3D it interpolates the bands linearly inside the
tetrahedra of the k-mesh. A crystal and its supercell give the same map.
The interpolation loses weight at an energy where two bands touch at points or
along lines of the Brillouin zone. For the diamond lattice at $\omega=0$ the map
is 10 to 30% too low. So compare with the default `delta` close to such an energy.

If you give `nk`, the map is the sum over that k-mesh, and the default broadening
is the one that this mesh resolves (see [Band structures and DOS](bands-and-dos.md)).

The keywords are

- `e`: the energy $\omega$.
- `delta`: the broadening $\delta$, by default $0.001\,t$ in 1D and in a
  finite system, $0.05\,t$ in 2D and $0.17\,t$ in 3D, and the one that the
  k-mesh resolves when you give `nk`.
- `nk`: the number of k-points per direction. It asks for the sum over that
  k-mesh. For a 2D cell of hundreds of sites and a small `delta`, this is much
  faster than the Green's function.
- `operator`: weight each state with an operator, for example `"sz"` for a
  map of the spin density of states instead of the charge one.
- `mode`: choose the method, `"green"` (Green's function), `"arpack"` (sum over a
  k-mesh) or `"KPM"` (Chebyshev expansion, for large
  systems, see [Kernel polynomial method](kpm.md)).
- `projection`: `"TB"` (default, one value per site), `"TBRS"` (the same
  values, interpolated on a continuous grid in real space) or `"atomic"`
  (each site replaced by an atomic orbital, which gives a smooth map closer
  to an STM image).
- `num_bands`: compute only this many states around `e`, for large
  Hamiltonians. It is a sum over a k-mesh. Take a `delta` much smaller than the
  energy range of these states, because the tails of the other states are
  missing.
- `solver`: with `num_bands`, `"dacp"` is faster for hundreds of states (see
  [Band structures and DOS](bands-and-dos.md)).

With an operator $A$, every mode uses the local matrix element. A state
$\Psi$ adds $\textrm{Re}\,\Psi^*(n)(A\Psi)(n)$ to site $n$, summed over the
spin and Nambu components of the site. For a spin operator this is the local
spin density, what a spin-polarized STM tip measures. Summed over the sites,
the map gives the density of states weighted by $A$, as
`h.get_dos(operator=...)` returns it. For a state that is an eigenstate of
$A$ the weight is $\langle\Psi|A|\Psi\rangle\,|\Psi(n)|^2$. For a state whose
spin changes from site to site, the map shows this change. An operator that depends on momentum, such as `"valley"`, only
works with the sum over a k-mesh, `mode="arpack"`, which is then the default, because the Green's function has already summed
over the Brillouin zone.

For a smoother map than one value per site, use `projection="TBRS"`:

```python
from pyqula import geometry
g = geometry.honeycomb_zigzag_ribbon() # get the geometry
h = g.get_hamiltonian()  # get the Hamiltonian
(x,y,d) = h.get_ldos(e=0.0,projection="TBRS") # interpolated real-space map
```

To follow how the map changes with energy, as in a series of STM conductance
maps at different biases, `h.get_multildos()` computes the local density of
states at many energies at once:

```python
import numpy as np
(x,y,es,ldos) = h.get_multildos(energies=np.linspace(-2.0,2.0,100),projection="atomic") # one map per energy
```

`x` and `y` are the positions, `es` the energies, and `ldos` has one row for
each energy, so the rows are the frames of a stack $D(x,y,\omega)$. The maps
are also written to the folder `MULTILDOS/`, one file per energy, together
with the total density of states in `MULTILDOS/DOS.OUT`, unless `write=False`
is given. `DOS.OUT` has the same normalization as `h.get_dos()`. With the
default projection, `projection="TB"`, the maps have the same normalization
as `h.get_ldos()`, and the sum of a map over the sites is the density of
states at that energy. With `projection="atomic"` the map is a density on a
continuous grid in real space. Each
eigenstate is written in real space as
$\Psi(\mathbf r)=\sum_n \Psi(n)\,\phi(\mathbf r-\mathbf r_n)$, with
$\phi(\mathbf r)=e^{-|\mathbf r|/1.5}$ an atomic orbital, and the map is
$|\Psi(\mathbf r)|^2$ in the plane $z=0$. The orbitals of neighboring sites
overlap, so $|\Psi(\mathbf r)|^2$ also contains the interference between them.
For this reason each state is normalized, before the broadening. In the
simplest case all the sites are in the plane $z=0$. The integral of
$|\Psi(\mathbf r)|^2$ over one unit cell of the plane is then the weight the
state has on the sites of the cell in the map of `projection="TB"`. In a
finite system the integral is over the whole plane. The states of an exactly
degenerate level are orthonormalized in real space together, so the map
depends only on the level. As a result, the integral of an atomic map over one
unit cell is the density of states at that energy, and the intensities at
different energies can be compared. The value at a point is a property of the
crystal: it does not depend on how many cells or how much margin the map shows
(`nrep`, `deltax`, `deltay`), and a supercell gives the same map as its
unit cell. Note that the default window has a margin around the sites and
does not cover a whole number of cells, so the sum over the drawn grid is
not the density of states. For the zigzag ribbon with `delta=0.1` and
`nk=200`, the integral of the atomic map over one cell is 13.3 at both
$\omega=-2t$ and $\omega=2t$, the same as the sum of the tight-binding map
over the sites of the cell, because the density of states is the same at the
two energies. The interference is still in the shape: the maximum of the map
is between 2 and 3 times higher at $\omega=-2t$ than at $\omega=2t$.

The broadening of these maps is also `delta`. In 1D the default is
$0.01\,t$, and in 2D and in 3D it is the one of `h.get_ldos()`. With a smaller
`delta` the maps are computed as in `h.get_ldos()`, in 2D one energy after the
other. With `projection="atomic"` the maps are a sum over a
k-mesh, since every state is drawn in real space. The default is $0.25\,t$, and $0.5\,t$ in 3D, with
the k-mesh that resolves it. For a smaller `delta` give also a larger `nk`. For a
finite system the default is $0.01\,t$, and $0.05\,t$ with `projection="atomic"`.

With sites out of the plane $z=0$, as in a bilayer, and in 3D, each state is
normalized over the volume instead. The map is then a cut of this density at
$z=0$, so its integral over a cell is not the density of states. The orbitals decay
with the height, so a far layer looks darker, as in STM. An isolated orbital at height
$z$ is fainter by $e^{-2|z|/1.5}$. In a layer the states that change fast in the plane decay
faster, so at the same height the antibonding states are much darker than the bonding ones. A state that is odd in $z$ vanishes in the
plane, and it adds nothing to the map. In 3D the map is a density per volume.
For a layer or an island the scale is chosen so that an isolated orbital in
the plane gives the same map as in a flat system. The orbitals of neighboring
sites overlap differently in the plane and in the volume, so do not compare
the absolute intensity of a flat layer with the one of a buckled layer.

With an operator, `h.get_multildos()` uses the same local matrix element as
`h.get_ldos()`. With `projection="atomic"` a state adds
$\textrm{Re}\,\Psi^*(\mathbf r)(A\Psi)(\mathbf r)$ at the point $\mathbf r$.
For `operator="sz"` this is a real-space map of the spin density of states.

![Local density of states of the zigzag ribbon at zero energy in real space, and resolved in position across the ribbon and energy.](img/ldos_zigzag.png#only-light)
![Local density of states of the zigzag ribbon at zero energy in real space, and resolved in position across the ribbon and energy.](img/ldos_zigzag-dark.png#only-dark)

In both panels the position across the ribbon is the vertical axis. On the
left, the map at zero energy with `projection="TBRS"`, with the ribbon along
the horizontal axis. We take `nrep=12`, twelve unit cells of the ribbon, so
that the map is not a thin strip. Lengths are in units of the first-neighbor
distance $a$. The weight is on the outermost sites of the two edges, and it
decays into the ribbon on every second site, on one sublattice only. On the
right, the maps of `h.get_multildos()` at 401 energies, one column per
energy, as a stack of STM maps. Here we use the default projection, one value
per site, instead of `projection="atomic"`, so that each row is one site. We
take `nk=1000` and `delta=0.05`. With `nk=100` and
`delta=0.01` the map is speckled, for two reasons. The first is the k-mesh:
the broadening is smaller than the energy step between neighboring k-points.
At `nk=1000` this is gone, and `nk=3000` changes the map by less than
$10^{-5}$. The second is physical: the ribbon has 40 sites in its unit cell,
so 40 subbands, and the edge of each subband gives a sharp peak in energy.
The larger `delta=0.05` smooths them, as the finite energy resolution of an
STM does. You see a bright line at $\omega=0$ on the edge sites,
with the value $2.8$, against $0.60$ on the next site of the same sublattice
and almost zero on the other sublattice. Away from zero energy the weight
spreads over the whole ribbon, with the bulk van Hove peaks at $\pm t$. The
alternation from one row to the next is the sublattice.

??? example "Code of this figure (documentation/figures/ldos_zigzag.py)"

    ```python
    --8<-- "ldos_zigzag.py"
    ```

See `examples/0d/island/main.py` for a runnable script on a superconducting
island with `projection="TBRS"`.

## Local density of states of a finite island

On a finite island the states are discrete, and the map at each energy shows
one or a few of them. For a triangular island of the honeycomb lattice, we
compute the maps at many energies with `h.get_multildos()`:

```python
from pyqula import islands
g = islands.get_geometry(name="honeycomb",n=3,nedges=3) # get an island
h = g.get_hamiltonian() # get the Hamiltonian
h.get_multildos(projection="atomic") # get the LDOS
```

![Local density of states of a triangular honeycomb island at zero energy and at the first level above it, with the atomic projection.](img/ldos_island.png#only-light)
![Local density of states of a triangular honeycomb island at zero energy and at the first level above it, with the atomic projection.](img/ldos_island-dark.png#only-dark)

The island has 61 sites. Its Hamiltonian has five zero-energy states, the
difference between the number of sites of the two sublattices. On the left,
the map at $\omega=-0.02t$, the energy of the grid closest to zero, shows
these states: the weight is on the outer sites of the three zigzag edges, on
one sublattice, and it is almost zero inside. On the right,
at the first level above them, $\omega=0.67t$, the weight is spread over the
inside of the island, with a node line between the edge and the center. The
small dots are the sites. Here we assign the output of `h.get_multildos()`
to arrays, which the snippet above does not do.

??? example "Code of this figure (documentation/figures/ldos_island.py)"

    ```python
    --8<-- "ldos_island.py"
    ```

The map at each energy is what STM measures on the island at that bias, and
`DOS.OUT` is the spectrum of the whole island. See
`examples/readme_examples/ldos_island/main.py` for a runnable script that
plots the maps.
