# The state of a mean-field loop after a change of the Hamiltonian, 29 December 2026

A loop writes its interaction and its record (`h.V`, `h.nk`, `h.filling`, `h.integration` and others)
as attributes of the Hamiltonian. The methods that add a term change the matrices and leave these
attributes, so a response dressed with `h.V` could be computed on a state that is not self-consistent.

## What was measured

Honeycomb lattice, U=4, half filling, nk=6, `mf="antiferro"`, and a sublattice mass of 1. The mass
does not break the rotation of the spin, so the magnon at q=0 has to be at zero.

| mass added | `method="tdhf"` | `method="pair"` |
|---|---|---|
| before the loop | 0.004i | 0.008 |
| after the loop | 1.2568 | 1.2569 |

There was no error and no warning in the second row. `method="rpa"` also returned numbers. No mode was
identified in them.

## What is built

The maintainer chose to put the check in the dressed responses first ("Check in the responses"), and
not to replace the attributes by one object. It extends the first decision of 14 December 2026
(`open_items.md`), by which a dressed response takes the mesh and the record of the loop.

- Every loop that ends in `record_loop_shift` stores its matrices in `h.loop_matrices`
  (`scftk/loopmatrices.py`). A sum or a product of Hamiltonians carries them (`algebratk/loopterms.py`).
- `require_loop_state(h)` is called by the site, the pair and the TDHF routes when the interaction is
  the one of the loop. An interaction given in the call (`V=`, `W=`) is not checked.
- When the matrices are not the stored ones, the levels on the mesh of the loop are compared. A
  supercell, a rotation or a gauge transformation keeps them, and a new term moves them. This was chosen
  over a list of the allowed operations, since the tests, and so the users, also change the basis by hand
  in `h.intra`. The price is two diagonalizations of the mesh, only after such a change.
- A rigid shift is accepted when it changes no occupation. Since 31 December 2026 every term that leaves the density
  matrix of the mesh as it is, up to 1e-6, is accepted too, a small uniform field along the moments of an antiferromagnet for instance.
  The mean field is then the one of the new Hamiltonian, so the state is self-consistent.
- The excitons (`bsetk/`) have the same check since that day. This file said before that they have no zero mode that
  shows the error, which was wrong: the spin-flip excitons of a magnet have the Goldstone mode, and it moved to finite
  energy.
- A pairing is compared only when the loop ended with a condensate. After any other loop it is a gap
  set by hand, which is served as before.

A change of the matrices below the error of the loop (`h.matrix_error`, 1e-4 at the default `tol`) is
not seen, and it moves the magnon by about as much as the tolerance of the loop does.

## What users will see

A dressed response raises `ValueError` after a new term that changes the occupied states, after another
filling in a metal, for an open flake cut from a converged crystal, and for the average of two different loops. Bands, DOS and the bare
responses work as before. `h.loop_matrices = None` turns the check off for one Hamiltonian.

## What stays open

- The Kondo and the Anderson lattice have their own responses and store no matrices.
- A non-Hermitian Hamiltonian is not judged, since its levels are complex.
- The record of the loop is still a dozen attributes. One object with one owner would replace them, and
  `LoopState` of `algebratk/loopterms.py` is close to it.
