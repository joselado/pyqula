# Structure of the user guide: what the 14 December 2026 layout leaves open

On 14 December 2026 the maintainer locked one criterion for the layout of the guide, a guide that
is coherent, intuitive and pedagogical, with the rules of section 5 of `documentation/VOICE.md`.
The same day the guide was rebuilt on them: 14 tabs in reading order, two new pages
(`magnons.md`, `mean-field-convergence.md`), the Kondo and Anderson lattices split from
`pseudofermions.md`, and eleven section moves. The layout was proposed by a review of all the
pages that read every cross link, and approved by the maintainer.

This file lists the places that still break a rule of section 5, with the reason each one was
left. Nothing here is built. The earlier plan of 29 November, `user_guide_pedagogy.md`, keeps its
sketches, boxes and missing topics; its section 3 on the topic distribution is superseded.

## One function per quantity

Each of these is a choice of public API and an edit of code blocks, not a layout change.

- The transverse spin response. `spin-response.md` computes it with `h.get_spinchi_ladder()`,
  and `magnons.md` ("Which magnon method") with `h.get_transverse_spinchi()`. The second is the
  direct entry to the pair basis; the first reroutes to the same pair basis for an interaction
  between sites.
- The local Chern marker. `topology.real_space_chern(h)` and `h.get_kpm_chern_marker()` are two
  entries for the same marker, and `real_space_chern` has a `mode="kpm"` of its own.
- The Z2 invariant in two dimensions. "Z2 invariant" calls `topology.z2_invariant()`, and the 3D
  and 1D sections call `h.get_topological_invariant()`, which returns the same Z2 in 2D with
  time-reversal symmetry.
- Not checked: `h.get_anomalous_hall_conductivity()` against the static limit of
  `h.get_optical_conductivity()`, and `h.get_kondo_spectrum()` against
  `h.get_cotunneling_didv()`.

## One subject per page

- "The temperature of a response" in `optical-conductivity.md` is about every response routine.
  No page fits it, and a page of its own would come after `excitons.md`, in a tab whose name does
  not describe it. Optional: move it to the end of its page.
- "Second-harmonic generation" is in `optical-conductivity.md`, the linear page. Optional: move it
  to `nonlinear-response.md`, after "The Berry curvature dipole". The reading order holds today.
- "Listing the accepted names" in `operators.md`: four of its five lists are not operators.
  Optional: move it to `errors.md`.
- Two pages are above the 1000-line check. `topological-invariants.md`: its title names every
  section; if it is cut, the cut is after "Chern number", which becomes a page of its own.
  `kondo-lattice.md`: the title names both models; if it is cut, "Anderson lattice with Hubbard
  bands" moves whole.

## One home per concept

- The Boltzmann conductivity of any order is built in `altermagnets.md`, and the second-order one
  in `nonlinear-response.md`. Each section stands alone, so the reading order holds.
- The RPA series is typeset again for the spinons, for the moments of the Kondo lattice and for
  the six operators of a superconductor. These are different cases, each linked to
  `spin-response.md`.
- The state of a collective mode is typeset in the magnon and in the exciton Chern sections, with
  another position convention for the exciton. The exciton section links to the magnon one.

## Tabs and sections

- The thermal Hall conductivity of magnons covers both the local moments and an electronic mean
  field, and sits under "Spin waves of local moments" because its first snippet reads the spin
  model built there.
- `operators.md` is the weakest fit of the Spectra tab. Its place is set by the reading order,
  since its opening uses the DOS, the LDOS and the spectral function.
- `superconductivity.md` adds the pairing by hand, so it is not an interaction page. It stays
  first in Interactions because the Nambu basis is built there.
- `kpm.md`, `exchange.md` (now `mean-field-convergence.md`) and `spin-response.md` each have a
  short section on the precision on a GPU, each for one observable; `gpu.md` is the home of the
  switch.
- `non-hermitian.md` names the mean field and the tensor cross interpolation in its list of what
  is available, before their pages.
