# Band structures and density of states

In this page we compute the two basic quantities of a periodic
Hamiltonian: the band structure, the energies as a function of momentum, and
the density of states, the number of states at each energy. The local,
momentum-resolved and surface versions of the density of states are in
[Local density of states](ldos.md) and
[Spectral functions](spectral-functions.md).

## Band structure

For a system that is periodic in space, the momentum $k$ is a good quantum
number, and the Hamiltonian is diagonal in the basis of the Bloch states,

$$
H = \sum_{k,\alpha} \epsilon_{k,\alpha}\, \Psi^\dagger_{k,\alpha} \Psi_{k,\alpha} ,
$$

where $\alpha$ is the band index and $\epsilon_{k,\alpha}$ is the energy of
band $\alpha$ at momentum $k$. So at each $k$ there is one energy per band.
This is the band structure, the quantity that ARPES measures for the
occupied states. We compute it with `h.get_bands()`:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # geometry of the 2D model
h = g.get_hamiltonian() # generate the Hamiltonian
(k,e) = h.get_bands() # compute band structure
```

`h.get_bands()` returns two arrays of the same length: the position along the
k-path, and the energy. Each k-point appears once for each band, so the two
arrays together are a scatter plot of the band structure. For the honeycomb
lattice you see two bands that touch at zero energy at the K point, the
Dirac point. Each band extends to $\pm 3t$.

The keywords are

- `kpath`: the k-path, as a list of high-symmetry points (`["G","K","M"]`)
  or of explicit k-vectors. By default, the standard path of the lattice.
- `nk`: number of k-points along the path.
- `operator`: an operator, or a list of operators, whose expectation value
  is computed in each eigenstate. The output is then `(k,e,c)`.
- `num_bands`: compute only this many bands around `central_energy`, for
  large Hamiltonians.

With an operator $A$, the third array is
$\langle \Psi_{k,\alpha}|A|\Psi_{k,\alpha}\rangle$ for each state, and it is
the color of the bands in a plot. For example, the group velocity tells
apart flat bands from dispersive ones, and the spin operator `"sz"` tells
apart the two spin channels of a magnet, which we use in
[Mean-field Hubbard models](mean-field.md):

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=True)
(k,e,c) = h.get_bands(operator="velocity") # bands colored by group velocity
```

![Band structure of the honeycomb lattice, colored by the group velocity of each state.](img/bands_honeycomb.png#only-light)
![Band structure of the honeycomb lattice, colored by the group velocity of each state.](img/bands_honeycomb-dark.png#only-dark)

The two bands touch at zero energy at K and K', the Dirac points, and they
reach $\pm 3t$ at $\Gamma$. The color is the group velocity. At the Dirac
points it is $1.5\,ta/\hbar$, which is $3ta/2\hbar$, the Dirac velocity of
graphene, with $a$ the first-neighbor distance. It goes to zero at $\Gamma$
and at M, where the bands are flat. The flat bands at M, at $\pm t$, are the
saddle points that give the van Hove singularities of the density of states.

??? example "Code of this figure (documentation/figures/bands_honeycomb.py)"

    ```python
    --8<-- "bands_honeycomb.py"
    ```

With a list of operators, the output has one extra array per operator,
`(k,e,c1,c2,...)`:

```python
(k,e,c_sz,c_site) = h.get_bands(operator=["sz","site"]) # two operators at once
```

All the operators of the list are evaluated on the same states. Inside a
degenerate level the first operator fixes these states (see
[Operators](operators.md)), so the arrays of one call can be combined state
by state, while the arrays of two separate calls cannot.

The available operators are described in [Operators](operators.md).

For a very large unit cell, for example a moire supercell, we usually only
want a few bands near the Fermi energy. With `num_bands`, only these bands
are computed, which is much faster than computing all of them:

```python
(k,e) = h.get_bands(num_bands=20) # only the 20 bands closest to central_energy
```

These are the exact eigenvalues nearest to `central_energy` at each k-point.
A degenerate level counts once for each of its states, so a spin-degenerate
band takes two of the `num_bands`. If `num_bands` cuts a degenerate level,
only part of its copies is returned. At each k-point pyqula checks that no
state nearer to `central_energy` was missed, and raises a `RuntimeError` if
it cannot find them. For a spectrum with no degenerate levels, the check can
be switched off with `krylov.set_check(False)`, after
`from pyqula.algebratk import krylov`, which makes each k-point faster.

When we want hundreds of states of a large unit cell, for example the levels
in the middle of the band of a disordered three-dimensional system, use
`solver="dacp"`. It gives the same eigenvalues, and it is much faster for
many states:

```python
(k,e) = h.get_bands(num_bands=300,solver="dacp") # many bands of a large cell
```

For a few states the default solver is usually the faster one, and it is
the safer one for states next to a flat band or a level with many copies.

See `examples/3d/level_statistics/main.py` for a runnable version, where the
spacings between 300 levels distinguish a metal from an Anderson insulator.

See `examples/2d/velocity_bands/main.py` and `examples/2d/strain_TBG/main.py`
for runnable scripts, and
`jupyter-notebooks/functionalities/single_particle_hamiltonians/04_state_resolved_bands.ipynb`
for bands colored by an operator.

## Density of states

The density of states counts how many states there are at energy $\omega$,

$$
D(\omega) = \frac{1}{N_k}\sum_{k,\alpha} \delta(\omega-\epsilon_{k,\alpha})
= -\frac{1}{\pi N_k}\sum_k \textrm{Im}\, \textrm{Tr}\, G(k,\omega+i\delta) ,
$$

where $N_k$ is the number of k-points and
$G(k,z) = (z - H_k)^{-1}$ is the Green's function. In practice the delta
function is replaced by a Lorentzian of width $\delta$, the broadening. With
this normalization, the integral of $D(\omega)$ over all energies is the
number of states per unit cell, for example 2 for a spinful chain. A flat
part of a band gives a peak in $D(\omega)$, and a saddle point gives a
logarithmic peak, a van Hove singularity. The density of states is what is
measured, averaged over space, by tunneling spectroscopy, and it controls
the specific heat and the Pauli susceptibility. We compute it with
`h.get_dos()`:

```python
from pyqula import geometry
g = geometry.triangular_lattice() # get the geometry
h = g.get_hamiltonian()  # get the Hamiltonian
(es,ds) = h.get_dos()
```

`h.get_dos()` returns the energies and $D(\omega)$ at each energy. By default
the energies go from $-4$ to $4$, in units of the hopping. For the triangular
lattice the band goes from $-3$ to $6$, so the density of states is not
symmetric. You see a van Hove singularity at $E=-2$, the energy of the saddle
point at the M point. The top of the band, at $E=6$, is outside the default
window, so give `energies=` when you need the whole band.

The keywords are

- `energies`: the energies where $D(\omega)$ is computed.
- `delta`: the broadening $\delta$. For `mode="ED"` the default is $0.05\,t$,
  with $t$ the largest hopping. For a gap or for levels much
  smaller than $0.01\,t$, give `delta`, smaller than the energy you want to see.
- `operator`: project the density of states on an operator.
- `mode`: how the integral is done: `"ED"` (default), `"Green"` (or
  `"RG"`), `"KPM"` or `"adaptive"`.
- `nk`: number of k-points per direction of the k-mesh. It is one number, or one
  number per direction, as in `nk=[20,40]`. This is useful for a cell that is
  long in one direction, which needs fewer k-points along it. By default it is
  the k-mesh that resolves `delta`.

The broadening should be larger than the energy spacing that the finite
k-mesh gives, otherwise you see the k-mesh and not the band structure. The
spacing is $2\pi v/N$, with $N$ the number of k-points in one direction and $v$
the velocity $\partial\epsilon/\partial k$. So a smaller `delta` needs more
k-points. With `mode="ED"` you can give `delta` alone, and the k-mesh follows
from the hoppings and the shape of the cell. You can also give `nk` alone, and
`delta` is the smallest broadening that gives a smooth curve on this k-mesh. In
2D the number of k-points grows as $1/\delta^2$ and in 3D as $1/\delta^3$. For
the cubic lattice `delta=0.016` already needs 86 million k-points, and it takes
about one minute.

For a small `delta` in 2D or 3D it is better to use `integration="triangle"`.
The bands are interpolated linearly between the k-points of the mesh, and the
integral over each triangle or tetrahedron is done exactly. So the k-mesh has to
resolve only the bands and not `delta`:

```python
from pyqula import geometry
g = geometry.cubic_lattice()
h = g.get_hamiltonian(has_spin=False)
(es,ds) = h.get_dos(delta=0.016,nk=30,integration="triangle") # DOS with a small broadening
```

This takes a few seconds, and it is equal to the sum over the 86 million k-points
to about 1% of the maximum. A `delta` that needs more than $10^8$ k-points is refused when you do
not give `nk`, and the error names this option.

All modes compute the same quantity with the same normalization, and they
differ only in cost. `"ED"` diagonalizes $H_k$ on a k-mesh. `"Green"`
computes the Green's function at each energy, which is cheaper when you need
only a few energies. `"KPM"` uses an expansion in Chebyshev polynomials and is
the choice for very large systems (see
[Kernel polynomial method](kpm.md)). `"adaptive"` integrates over the
Brillouin zone with a quadrature that refines the k-points where it is
needed, so `nk` has no effect. The target error, relative to the density of
states, is `error=1e-1`, and an error is raised when it is not reached. In one
dimension a very small broadening raises an error too, because a narrow peak in
$\mathbf k$ could be missed. For the chain with a hopping $t$ the limit is
$\delta=5\times10^{-5}t$. In two dimensions this mode is slow: the whole
band of a square lattice takes over one minute at $\delta=0.1$, and the time
grows as the broadening drops. For a small broadening use `"Green"` or
`"ED"`. In the example below, a spinful chain with longer-range hopping and Rashba
spin-orbit coupling, the ED and Green's function results fall on top of each other:

```python
from pyqula import geometry
import numpy as np
g = geometry.chain()
h = g.get_hamiltonian(tij=[0.5,0.,0.,0.5],has_spin=True)
h.add_rashba(0.7)
energies = np.linspace(-4.,4.0,60)
(e1,d1) = h.get_dos(energies=energies,delta=1e-2,mode="ED",nk=1000)
(e2,d2) = h.get_dos(energies=energies,delta=1e-2,mode="Green")
```

With an operator $A$, the projected density of states is

$$
D_A(\omega) = \frac{1}{N_k}\sum_{k,\alpha}
\langle \Psi_{k,\alpha}|A|\Psi_{k,\alpha}\rangle\,
\delta(\omega-\epsilon_{k,\alpha}) .
$$

For the sublattice operator, which is $+1$ on sublattice A and $-1$ on
sublattice B, this is the difference between the density of states of the
two sublattices. In a honeycomb lattice with a sublattice imbalance, the
states below the gap live on one sublattice and the states above it on the
other, so $D_A(\omega)$ has opposite signs on the two sides of the gap:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=True)
h.add_sublattice_imbalance(.4)
(es,ds) = h.get_dos(operator="sublattice",nk=200,delta=5e-2)
```

![Density of states of the triangular lattice, of the chain with Rashba coupling in two modes, and the sublattice-projected density of states of the honeycomb lattice.](img/bands_dos.png#only-light)
![Density of states of the triangular lattice, of the chain with Rashba coupling in two modes, and the sublattice-projected density of states of the honeycomb lattice.](img/bands_dos-dark.png#only-dark)

In the left panel, the density of states of the triangular lattice starts at
$-3t$ and has its van Hove peak at $-2t$, with a height of $0.77$. The window
stops at $4t$, so the integral over the window is $1.78$ and not $2$: the
states between $4t$ and $6t$ are missing. For this panel we take `nk=400` and
`delta=0.05`, the default broadening. With `nk=100` and the same `delta` the
curve has small regular ripples on the right of the peak. Each
ripple is a group of k-points of the mesh, which the broadening does not
merge. At `nk=400` they are gone, and `nk=800` changes the curve by less than
$10^{-4}$. The default k-mesh, with 200 k-points per direction, gives the same curve
to $0.003$, and `nk=100` is off by up to $0.04$. In the middle
panel, the ED (line) and the Green's function (dots) results
fall on top of each other at every energy. In the right panel, the
sublattice-projected density of states is zero for $|\omega|<0.4$, the gap
of the sublattice imbalance, up to the tails of the broadening. It is
negative below the gap and positive above it, with its largest values,
$\pm0.52$, at $\pm 1.08$, the van Hove peaks $\pm\sqrt{t^2+0.4^2}$ moved by
the gap. Here `nk=200` is converged: `nk=400` changes the curve by less than
$10^{-5}$.

??? example "Code of this figure (documentation/figures/bands_dos.py)"

    ```python
    --8<-- "bands_dos.py"
    ```

See `examples/1d/dos_GF/main.py` and `examples/2d/operator_dos/main.py` for
runnable scripts, and
`jupyter-notebooks/functionalities/single_particle_hamiltonians/06_operator_resolved_dos.ipynb`
for an executed notebook.
