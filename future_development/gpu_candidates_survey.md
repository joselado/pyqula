# Further GPU candidates, a survey

This is a reading survey of 16 December 2026. The question was which parts of the code, not on
the device yet, would gain from a device path on the RTX A2000 of the development workstation.
Nothing was run and nothing was built. Each item below is a proposal for a measurement, and by
the rule of `documentation/gpu_porting_plan.md` each one wants the maintainer's sign-off.

The A2000 is a float32 card. Its float64 peak is about 0.12 TFLOPS, close to the GTX 1060 on
which most tables of the porting plan were measured, so those double precision tables are a
fair first guess for it. The baseline is harder, since the six performance cores of the
workstation are faster than the CPUs of those tables. So single precision is where this card
pays, and a candidate is only worth it when the physics tolerates single precision, or when
the matrices are large enough that double wins anyway.

Left out of the survey are the paths already on the device, the four ports of the same day
(the KPM Kubo conductivity, the memory budget of the chi device path, the band Kubo
conductivity and the RPA dressing), and the paths ruled out before by a measurement: the
Floquet-Keldysh chain, classical spins and local symmetries, and the jax modules that already
land on the card.

## Candidates worth a measurement

- **The dense BSE solve in single precision**, `bsetk/solve.py` (`solve_pseudo_hermitian` and
  the Tamm-Dancoff `eigh`), and the scans over Q that repeat it (`bsetk/bands.py`,
  `bsetk/topology.py`). One dense matrix per Q, of dimension npair or 2 npair, with npair from
  1600 to 4096 in the profiled cases. The profile of `bse_excitons.md` puts about 90% of a
  screened full BSE in this solve. On the GTX 1060 the chain gave 1.5x in double and 10x to
  13x in single, at 1e-6 relative error, and the dimension 8192 did not fit 6 GB. The CPU route
  has become 1.2 to 2 times faster since, so these ratios are stale. Single precision is
  plausible for exciton energies and absorption, and for an exciton Chern number only when the
  band is isolated by much more than 1e-6. It is not plausible for magnons: the same solver
  gives the Goldstone mode of the spin-flip BSE, a zero mode of a pseudo-Hermitian problem,
  which an error eps moves by roughly sqrt(eps). So the magnon route stays in double. A single
  precision Cholesky also moves the test that detects an unstable reference, and the jax
  Cholesky returns NaN instead of raising. First measurement: the jitted chain at 2048, 4096
  and 8192 in both precisions, against the present scipy route on six cores, then `get_bse`
  end to end on the 2x2 cell at `nk=8`.
- **The fused density matrix for the normal-state mean field.** The mean field of
  `scftk/densitydensity.py` and `scftk/spinspin.py` takes its density matrix from
  `densitymatrix.full_dm_accumulate_sparse`, which diagonalizes through `peigh_bloch` and so
  follows the switch, but then brings the (nk,n,n) eigenvectors back to the host every
  iteration and contracts them there. This is exactly what Tier 2c removed for
  `full_dm_accumulate`, so in practice only the BdG loops and `h.get_density_matrix()` reach
  the fused kernel of `dmtk/fulldmjax.py`. `collinear=True` refuses the device altogether. The
  shape is a supercell of 36 to 648 states on 16 to 1600 k-points, once per iteration, in
  double, with a small return (the requested pairs and the eigenvalues for the Fermi search).
  Tier 2c gave 2.3x to 3.2x in double on the GTX 1060. The collinear CPU route, 2.7 to 4.8
  times cheaper from 144 states (`mean_field_survey.md`), is the baseline to beat, and a
  collinear device route would stack the two spin blocks as one batch of half the size. First
  measurement, with no new code: `full_dm_accumulate_sparse` against
  `full_dm_accumulate(ds=...)` with the switch on, at n = 64, 144, 256 and 648, then one
  iteration of a 6x6 honeycomb Hubbard loop with the switch on and off, against the collinear
  CPU route.
- **One large dense eigh routed on the switch.** `algebra.eigh` is plain scipy and does not
  look at `gpu.get_gpu()`, so single large solves never reach the card. Three users would gain.
  The ultracell mean field (`ultracelltk/meanfield.py`) diagonalizes 1500 to 4700 kept states
  once per iteration in double, the new wall of `ultra_long_range.md`, measured on two BLAS
  threads only. The Bott index (`topologytk/bott.py`) diagonalizes up to about 10^4 states,
  and single precision is plausible there, since the result is an integer built from bounded
  unitaries. The dense Chern marker (`topologytk/realspace.py`) is borderline in single, since
  the position operators grow with the sample and the marker is a difference. As a reference
  on the workstation CPU, dense ED per iteration takes 1.2 s at 768 orbitals and 4.1 s at 1728
  (`gpu_kpm_mean_field.md`), and the KPM mean field on the card in single already beats it
  from 768 orbitals, so for islands a device ED competes with KPM as well. First measurement:
  `jnp.linalg.eigh` at 1024, 2048, 4096 and 8192, complex128 and complex64, eigenvectors
  brought back, against scipy on six cores.
- **The local spin response of the Kondo lattice**, `chitk/localspinchi.py` (`_accumulate`),
  called by `h.get_moment_spinchi()`. For the local response every pair k, k+q of the mesh
  enters at every energy, with Lorentzian weights built elementwise and contracted with a
  skinny matrix of at most 4 nw columns. This is the wall of entry 4 of `open_items.md`: 2.3
  minutes at the default `nk=60` in 2D, about 11 minutes at `nk=20` in 3D. Single precision is
  plausible for the imaginary part at a broadening of 1e-2 and above, with a tree reduction of
  the sum. The CPU fix below comes first, and the card is measured against it.

## Ruled out

- The simplex and tetrahedron kernels lose about eps (|x|/s)^d with d of 3 to 4 to the divided
  differences (`tetrahedron_susceptibility.md`), which is of order one in float32. They are
  double only, scalar numba arithmetic, and the card's float64 does not beat six cores.
- The qtci routes are driven from the host in small oracle batches at tolerances of 1e-6 to
  1e-8.
- Sancho-Rubio, the transport sweeps and the Dyson step of the embedding are double only,
  since their roundoff grows as 1/delta, and their blocks are 4 to 64 wide. Only a lead of 64
  orbitals or more would be worth a second look.
- The velocity-gauge SHG kernel is a triple band sum with cancellations, not a matrix product,
  and the nonlinear recursion already gives harmonic generation on the device.
- The magnon TDHF scans are double only because of the Goldstone mode, and small.
- The iterative BSE drives LOBPCG from the host, and its device matvec was slower than numba on
  the A2000 (`kpm_excitonic_optics.md`).
- The kdos with Green's functions, the QPI maps (ARPACK shift-invert, Tier 4), the quantum
  geometric tensor and Berry maps (matrices below 32, denominators in double), linear spin
  waves, Wannierization and Floquet have matrices too small or the wrong shape.

## CPU fixes found on the way

These come before any device work, since they remove Python loops that a card cannot help.

- `chitk/localspinchi.py`: the Lorentzian weights are built with single-threaded numpy
  broadcasting before the product. A numba `prange` kernel that never forms them is the repair
  of the wall above.
- `topology.wannier_centers`, used by the Z2 invariants: one eigh per (k,t) through
  `occupied_states`, 3600 at the defaults, plus Python gauge loops. They can go through
  `peigh_bloch`.
- `topologytk/berry.py`: the post-processing is a Python loop per k of four overlaps and a
  determinant, which stacked products and a stacked determinant replace.
- `sctk/superfluidweight.py`: one `algebra.eigh` and the rotations per k in Python. Batched,
  they would reach Tier 2 by themselves; double is needed anyway, because the paramagnetic and
  diamagnetic terms cancel.
- `ldos.ldosmap` and the weights of `ldos.py` are built with one Python call per k or per
  eigenstate.
- The pair-basis chi builds its band pairs in a Python loop over k, already open in
  `chi_grid_kernel.md`.
- Smaller loops of scalar eigvalsh per k: `topologytk/topologicalsector.py`,
  `fermisurfacetk/spinsplitting.py` and `gap.py`.
