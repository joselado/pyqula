# The eleventh sweep: areas no sweep had read, 30 November 2026

The areas of item 19 of `open_items.md`, in this order: `chitk/simplexchi.py`,
`chitk/responsewinding.py`, then `keldyshtk/` (`floquet.py`, `quadrature.py`,
`current_jax.py`, the jitted RGF kernels of `current.py`, and whether
anything reaches the quarantined `boundary.py`), then lines 1-230 of
`symmetrytk/pointgroup.py`. The Wannier code and the GPU paths were left out.
Every finding was run on the workstation against an independent oracle; a
defect seen only by reading is listed as a candidate. The scripts lived in the
session scratchpad and are not kept, so each case is stated with its inputs.
HEAD was 0d6dba4a when the sweep started.

This record is written as the sweep goes; a section without a status is still
being checked.
