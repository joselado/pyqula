# The Fermi surface

The Fermi surface of a 2D Hamiltonian is the spectral weight
sum_n <n|A|n> delta/((e-E_n)^2+delta^2) on a mesh of the Brillouin zone,
pi times the spectral function at the energy e, with A the identity when
no operator is given. On 5 December 2026 the two codes that computed it
became one, and the operator path became batched. This record says what
exists now, what was measured, and what was left unbuilt.

## What exists

`fermisurfacetk/singlefs.py` holds the whole method. `fermi_weights` takes
a list of k-points and a list of energies and returns the weight with one
column per energy. `h.get_fermi_surface()` builds the mesh and calls it, and
its `e` takes a number or a list. `fermisurface.fermi_surface_generator`,
behind `h.get_multi_fermi_surface()`, the QPI and the magnetic response,
builds its own mesh (it keeps `full_bz` and its own use of `refine_delta`)
and calls the same `fermi_weights`.

In `mode="eigen"` the H(k) are diagonalized in batches with `peigh_bloch`.
An operator with a matrix is applied to the whole batch at once. An operator
known only by its action, the unfolding projector or a non-linear one, is
applied state by state with its braket, as `get_bands` does. Before, every
k-point went through `h.get_dos(ks=[k])`, and `mode="lowest"` also made a
copy of the Hamiltonian at every k-point. `mode="full"` takes G^A as the
adjoint of G^R for a Hermitian Hamiltonian, so one inversion per energy.

Old and new agree to 1e-13 or better on every path (the three modes with
and without `sz` and `sx`, `det`, the generator dense, sparse, with an
operator and with `full_bz`, the unfolded map on the primal mesh). On a
24x24 mesh of a spinful honeycomb 2x2 supercell, measured on the
workstation and so a diagnosis rather than a timing: `eigen` with an
operator 3.0 s before and 0.06 s after, `lowest` with an operator 8.7 s and
2.2 s, the unfolded map 0.56 s and 0.10 s.

Behavior that changed:

- `multi_fermi_surface` without `nk` takes nk=6/delta, the rule of
  `get_fermi_surface`, instead of 10/delta. The README example (delta=0.1)
  goes from 100 to 60 points per direction, the d-wave and f-wave examples
  (delta=0.04) from 250 to 150. Its `DOS.OUT` is written inside the output
  folder.
- With a sparse Hamiltonian and no operator, the generator takes the `numw`
  states nearest to the middle of the energy list, not nearest to zero. A
  window symmetric around zero gives the same result. The TBG example, the
  main sparse caller, is marked slow and was not rerun. Since
  23 December 2026 every state is computed by default, and only a `numw` in the
  call selects the nearest ones.
- `mode="eigen"` and `mode="lowest"` refuse a non-Hermitian Hamiltonian and
  name `mode="full"`. Before they returned the map of a Hermitian
  diagonalization of a non-Hermitian matrix.
- `spectrum.boolean_fermi_surface` was removed. It failed on every call
  (an undefined `R`, an undefined return value, an infinite default delta
  for a one-site cell with zero onsite energy) and nothing called it.

## Left unbuilt

`fermisurfacetk/swarmfs.py` is a prototype that finds points of the Fermi
surface by minimization with jax. It has no energy argument and a fixed
delta of 1e-4. It prints at every step, and its `while True` never ends when
the energy is inside a gap. Only `examples/2d/fermi_surface_swarm` uses it.

Three generalizations were proposed and deferred by the maintainer:

- A plane cut of a 3D Brillouin zone, kz fixed or any plane given by two
  vectors. Today a 3D Hamiltonian raises `ValueError`.
- Sharp Fermi contours: the iso-lines of each sorted band at e, by marching
  squares on the band energies of the mesh, with no delta, and with the
  Fermi velocity and the value of an operator on every point of the line.
  The sorted bands are continuous, so crossings need no band tracking. This
  is the natural replacement of `swarmfs`.
- A thermal kernel, -df/dE at a temperature T instead of the Lorentzian,
  closer to what an ARPES map at finite temperature integrates.
