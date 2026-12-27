# Convergence and large systems of a mean field

A mean-field calculation is a loop, and the loop can fail to converge. In
this page we see the keywords that control it, the nonlinear solvers, and
how to run the loop on a system too large to diagonalize, with the kernel
polynomial method.

## Convergence

All the mean-field methods of [Mean-field Hubbard models](mean-field.md) and
of [Exchange interactions](exchange.md) raise an error,
`MeanFieldConvergenceError`, when the loop does not converge. Its message gives
the number of iterations, the error reached and `tol`. In a sweep over a
parameter, catch it with `try` and `except` to skip the points that do not
converge. It is imported with
`from pyqula.meanfield import MeanFieldConvergenceError`. The functions of
`pyqula.meanfield` that run the loop directly, such as
`meanfield.VJinteraction()`, raise the same error. With
`check_convergence=False` they return the unconverged result instead, with
`.converged` set to `False`.
Four keywords control the convergence:

- `nk` (default 8): the number of k-points per direction used to compute the
  expectation values.
- `mix` (default 0.6): the fraction of the new mean field mixed into the old
  one at each iteration.
- `maxiter` (default 1000): the maximum number of iterations; `None` means no
  limit.
- `tol` (default $10^{-5}$ times the largest hopping of `h`): the largest allowed
  change of the mean field between two iterations, in the units of `h`. The
  number of electrons per cell is held to `tol` divided by the largest
  hopping.

We take the chain of
[Exchange interactions](exchange.md#spin-spin-exchange), with a
ferromagnetic $S^zS^z$ coupling away from half filling:

```python
from pyqula import geometry
g = geometry.chain() # a chain, prone to ferromagnetic order away from half filling
h = g.get_hamiltonian(has_spin=True)
h = h.get_szsz_mean_field_hamiltonian(J1=-2.0,filling=0.2,
                                       mf="ferroZ", # ferromagnetic Sz-Sz coupling
                                       nk=10,mix=0.3,maxiter=300)
m = h.get_magnetization() # uniform moment along z
```

The k-mesh is usually the problem. If the mesh does not resolve the Fermi
surface, the occupied states change from one iteration to the next, and no
mixing helps. The chain above at `filling=0.2` never converges with `nk=8`,
and converges at once with `nk=10`, `nk=12` or `nk=15`. So `nk` is the first
thing to change. A
smaller `mix` helps when the loop oscillates around a solution. A second
problem appears when two states, at $k$ and $-k$, sit exactly at the Fermi
level, as for the polarized chain at $J_1=-6$ of
[Spin-spin exchange](exchange.md#spin-spin-exchange) with `nk=60` or
`nk=100`. At the default temperature, $T=10^{-7}$ in units of the hopping, a
very small change of the mean field puts
one of them below the Fermi level and the other one above. At the next
iteration the two swap, so the loop oscillates forever and no `mix` helps. A
small temperature, `T=0.01` in units of the hopping, smooths the occupation of
these two states, and the loop converges to the same state as at `nk=40`, with
moment $-0.4$ and the same energy per site within $10^{-3}$. The same holds
for `h.get_combined_mean_field_hamiltonian()`, for example with $U=5$ and
$J_1=-1$ at `nk=40`. On a large
system 1000 iterations take long, so a smaller `maxiter` is useful while you
explore parameters.

### Nonlinear solvers

If a loop does not converge with plain mixing, it can be solved with a
nonlinear solver instead, with `use_jax=True`. One iteration of the loop is a map
$x\to f(x)$ of the mean field, and the solver looks for the root of
$x-f(x)=0$. `solver="error_gradient"` is the most robust on a generic
Hamiltonian and the first one to try; `"newton"` is the default. The other
options are `"newton_krylov"`, `"fsolve"`, `"lbfgs"`, `"broyden_mixing"` and
`"linear_mixing"`. These solvers work only for the normal state, and do not
accept `constraints`.

```python
h = g.get_hamiltonian(has_spin=True)
h = h.get_combined_mean_field_hamiltonian(U=5.0,J1=-1.0,filling=0.2,
                                            mf="ferroZ",use_jax=True,
                                            solver="newton")
```

### Expectation values from the kernel polynomial method

At each iteration the expectation values come from diagonalizing the Bloch
Hamiltonian at every k-point, and for a large system this is the expensive
step. With `integration="kpm"` the density matrix is computed instead with a
Chebyshev expansion, the [kernel polynomial method](kpm.md), with no
diagonalization inside the loop:

```python
h = g.get_hamiltonian(has_spin=True)
h = h.get_combined_mean_field_hamiltonian(U=5.0,J1=-1.0,filling=0.2,
                                            mf="ferroZ",integration="kpm")
```

The expansion with `npol` polynomials resolves energies down to roughly the
bandwidth divided by `npol`. A magnetic splitting or a superconducting gap
smaller than this is smeared out. In practice the resolution should be several
times smaller than the gap, and about ten times smaller close to a transition,
where a gapped and a gapless solution have almost the same energy. When a
model has several self-consistent states, this route and exact
diagonalization can converge to different ones from the same guess. Keep the
one with the lower total energy.

### On a GPU

The same calculation can run on a GPU (see [GPU](gpu.md)). There `kpm_prec`
sets the precision. Single precision, the default on the GPU, changes the
density matrix by about $10^{-8}$, much less than a finite `npol` does, but
the change of the mean field between iterations then stops at about
$10^{-6}$. For a `tol` below this, use `kpm_prec="double"`.

```python
from pyqula import gpu
gpu.set_gpu(True)
h = g.get_hamiltonian(has_spin=True)
h = h.get_combined_mean_field_hamiltonian(U=5.0,J1=-1.0,filling=0.2,
                                            mf="ferroZ",integration="kpm",
                                            npol=400,kpm_prec="single")
```

`gpu.set_gpu(False)` returns the rest of the script to the CPU.

## Large islands

For a large finite island, say $10^5$ sites, a dense Hamiltonian does not fit
in memory. Build it sparse, with `is_sparse=True`. Then the interaction, the
density matrix and the mean field stay sparse during the whole loop, and the
memory grows linearly with the number of sites. This works with spin-orbit
coupling, with exchange, and with the Nambu basis of a superconductor:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice().get_supercell(12) # a honeycomb island
g.dimensionality = 0 # make it finite
h = g.get_hamiltonian(has_spin=True,is_sparse=True) # keep the matrices sparse
h.add_rashba(0.2) # spin-orbit coupling, so the moments are not collinear
h = h.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf="random",
                                  integration="kpm",npol=150,mix=0.5,
                                  tol=1e-3)
```

The result is the same self-consistent Hamiltonian as with a dense matrix, and
it is still sparse, so `h.extract("mx")` and similar read the exchange field
site by site without any diagonalization. Some points to keep in mind:

- `tol` is the change of the mean field per entry, for any size of the
  island. The direction of the moments, which the Rashba coupling selects
  only weakly, relaxes slowly. The snippet reaches a change of $10^{-3}$ in
  less than a hundred iterations, while $2\times10^{-4}$ takes about 400.
- The total energy is the band energy of the KPM density matrix at zero
  temperature, $\mathrm{Tr}(H\rho)$. It tends to the sum of the occupied
  levels as `npol` grows.
- On an island, `Vr` and `Jr` need an explicit `rcut`, otherwise every pair
  of sites interacts.
- On a small island the filling times the number of states may not be an
  integer. Then KPM and exact diagonalization both keep the fractional number
  of electrons, and the level at the Fermi energy is partly occupied. The
  density matrix, the filling and the magnetization of the converged
  Hamiltonian keep this fraction at any temperature.

![Length of the self-consistent magnetic moment on each site of a honeycomb island with Rashba coupling.](img/exchange_island.png#only-light)
![Length of the self-consistent magnetic moment on each site of a honeycomb island with Rashba coupling.](img/exchange_island-dark.png#only-dark)

The map shows the length of the moment on each of the 288 sites of the
island. In the bulk it is about $0.42$. On the zigzag edges, where a site has
two neighbors instead of three, it grows to about $0.62$, and on the two
corner sites, with one neighbor, it is $0.82$. The moment of every site is
antiparallel to the ones of its neighbors, so this is the antiferromagnet of
the honeycomb lattice, and its direction changes across the island because of
the Rashba coupling. Spin-polarized STM would see the larger moments at the
edges.

??? example "Code of this figure (documentation/figures/exchange_island.py)"

    ```python
    --8<-- "exchange_island.py"
    ```

See `examples/0d/kpm_scf_sparse/main.py` for a runnable script with an
antiferromagnet and a superconductor.

### Truncation to a radius

The time of one iteration grows as the square of the number of sites, because
the occupation of each orbital comes from a Chebyshev recursion over the
whole island. But after $n$ steps of the recursion, a vector that starts on
one orbital has only reached the sites within $n$ hops. So we can compute the
occupations around an orbital with the Hamiltonian restricted to the sites
within $R$ hops: this is exact up to the moment $2R$. Whether this is enough
depends on the physics. In a gapped state the density matrix decays
exponentially, over a length of the order of the velocity divided by the gap
(or by the temperature at finite temperature), so the error falls
exponentially with $R$. In a metal at zero temperature the density matrix
decays as a power law, and the truncation is not controlled. `kpm_radius`
sets $R$, in hops between sites:

```python
h = g.get_hamiltonian(has_spin=True,is_sparse=True) # the same island
h.add_rashba(0.2)
h = h.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf="random",
                                  integration="kpm",npol=150,mix=0.5,
                                  tol=1e-3,kpm_radius=8)
```

The cost of an iteration is now linear in the number of sites. Converge $R$
as you converge a k-mesh, by comparing two values. For the antiferromagnet of
a half-filled honeycomb island at $U=3$, the exchange field differs from the
one of the full recursion by 0.11, 0.023, 0.005 and 0.001 at 2, 4, 6 and 8
hops, so every two hops reduce the error by a factor of about five. On six
desktop cores, one iteration of the Hubbard model with Rashba coupling on a
square island of $10^5$ sites takes about half a minute with `kpm_radius=10`
and `npol=100`, and about two minutes with the Nambu basis of a
superconductor.

See the notebooks `11_kpm_scf.ipynb` and `12_jax_scf_solvers.ipynb` in
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/` for
executed versions.
