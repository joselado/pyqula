# GPU porting plan

Status: **Tiers 1, 2, 2b, 2c and 3 done** (KPM batched GPU path; batched dense
diagonalization, with the Bloch build fused into it and the density matrix kept on the
device; the forced-CPU modules no longer switch jax's platform behind the package's
back); Tier 4 not started. On 16 December 2026 the band Kubo conductivity, the memory budget
of the site-basis chi and the RPA dressing went to the device, and on 17 December the KPM
Kubo conductivity followed; the measurements of those days, on the RTX A2000 and on an A100,
are in the section "December 2026: the A2000 and an A100".

**The backend is now one package-wide switch, `pyqula/gpu.py`.** `gpu.set_gpu(True)` puts
every GPU-capable routine on the device and points jax's default device there, which is
also how the jax modules with no backend branch of their own follow it; the default is the
CPU. The per-call `kpm_cpugpu`/`chi_cpugpu` arguments this file describes below were
removed in favour of it (they now raise, naming `set_gpu`), so read them as history. What
stays per-call is precision: `kpm_prec`, `chi_prec`, `eigh_prec`. A
separate tier for the RPA response kernel (`chi_cpugpu`, with `chi_prec` single precision
as the GPU default) is implemented and measured on a V100 and a GTX 1060 -- see
`future_development/gpu_rpa_spin_response.md`.
This is a roadmap for future work, written after surveying the codebase for GPU-portable hot spots.
It complements, and is independent of, the CPU-side `perf_optimization_plan` work (numba
batching of dense diagonalization and KPM moments, already landed; SCF-loop redundancy
still pending). Nothing here should be implemented without explicit user sign-off per tier,
same as that plan.

**The dev workstation has a consumer GPU** (GeForce GTX 1060 6GB, Pascal) with a
CUDA-built jax in a separate environment; the default environment's jax is CPU-only.
Earlier tiers were written on a GPU-less machine and validated only through jax's CPU
fallback, so every tier still needs checking two ways: (1) numerical correctness against
the existing CPU reference, and (2) actual speedup, measured on a device. Don't claim a
speedup number that wasn't measured on a GPU, and state the card with every number: a
consumer card's FP64 is an order of magnitude behind its FP32 (21x on the GTX 1060, see
`future_development/gpu_rpa_spin_response.md`), so data-centre and consumer ratios do not
transfer.

## Why jax, not torch/cupy

`jax` is already a hard runtime dependency (`pyproject.toml`), not optional, and several
modules already run through it: `scftk/densitydensity_jax.py`,
`scftk/vjinteraction_jax.py`, `keldyshtk/current_jax.py`,
`transporttk/kappa_jax.py`, `kpmtk/kpmjax.py`. jax transparently targets GPU when one is
present and `jaxlib` is built with CUDA/ROCm support, and falls back to CPU otherwise — no
code changes needed at the call site, only at the environment level. `kpmtk/kpmjax.py`
already encodes the right pattern for this:

```python
def is_gpu_available():
    import jax
    try:
        jax.devices("gpu")
        return True
    except Exception: return False

if is_gpu_available():
    pass
else:
    import os
    os.environ['JAX_PLATFORMS'] = 'cpu'
```

Any new GPU work should reuse this pattern rather than inventing a second one.

A prior, never-wired-up attempt at an MPI + `torch.cuda` `pcallgpu` (zero callers, `torch`
isn't even a dependency) lived in `parallelmpi.py` and has since been removed as dead code.
Don't resurrect that approach. Introducing torch or cupy as a second GPU backend alongside
jax would split the codebase's GPU story in two for no benefit; jax already covers dense
linear algebra, sparse matvecs, and batching (`vmap`) well enough for every candidate
identified below.

## Candidate hot spots, ranked

### 1. Batched dense diagonalization — `htk/eigenvectors.py` (`peigh`/`peigvalsh`)

The single most reused hot path from the CPU perf work: a numba `prange`-parallel batched
`eigh` over many k-point Hamiltonians, called from `dos.py`, `spectrum.py`,
`bandstructure.py`, and (per the original CPU survey, not yet migrated to the batched
helper) `topology.py`, `ldos.py`, `gap.py`, `ipr.py`, `dostk/adaptivedos.py`,
`scftk/hubbard.py`/`coulomb.py`. This is bounded by `limits.densedimension`
(currently 10000) below which dense diagonalization is used at all; above it the code goes
sparse (ARPACK via `scipy.sparse.linalg`), which is a different problem (see item 3).

Batched `eigh` over many independent small-to-medium matrices is a textbook GPU batching
win in principle (`jax.vmap(jnp.linalg.eigh)` or `jax.numpy.linalg.eigh` with a leading
batch axis) — but GPU kernel-launch and host-device transfer overhead can dominate for
small matrices/small k-meshes, where the existing numba CPU path may already be faster.
**This needs a benchmarking sweep across matrix size × batch size (k-mesh density) to find
the crossover point** before deciding whether to add a GPU path at all, and if so, whether
it replaces or supplements the numba path.

**Sweep on the GTX 1060 (2026-09-17/18).** Random dense Hermitian batches, warm times in
seconds, numba `peigvalsh`/`parallel_diagonalization` on 8 threads against
`jax.jit(jnp.linalg.eigvalsh/eigh)` on the device, host-device transfers included (what a
drop-in replacement would pay). `err32` is the single-precision eigenvalue error relative
to the spectral scale; double agrees with numba to <1e-10 everywhere.

| n | batch | numba vals | GPU double vals | GPU single vals | numba vecs | GPU double vecs | GPU single vecs | err32 |
|---|---|---|---|---|---|---|---|---|
| 8 | 4096 | 0.029 | 0.067 | 0.006 | 0.029 | 0.070 | 0.007 | 2e-6 |
| 16 | 4096 | 0.076 | 0.152 | 0.011 | 0.077 | 0.157 | 0.018 | 3e-6 |
| 32 | 256 | 0.055 | 0.086 | 0.006 | 0.057 | 0.090 | 0.007 | 6e-6 |
| 32 | 4096 | 1.70 | 1.34 | 0.090 | 1.83 | 1.38 | 0.111 | 6e-6 |
| 64 | 16 | 0.019 | 0.009 | 0.002 | 0.022 | 0.010 | 0.003 | 4e-7 |
| 64 | 4096 | 7.68 | 1.88 | 0.365 | 7.73 | 2.04 | 0.446 | 1e-6 |
| 128 | 256 | 2.10 | 0.60 | 0.088 | 2.14 | 0.50 | 0.083 | 1e-6 |
| 128 | 1024 | 4.10 | 1.75 | 0.320 | 3.99 | 1.93 | 0.389 | 2e-6 |
| 256 | 16 | 0.48 | 0.14 | 0.030 | 0.66 | 0.15 | 0.033 | 1e-6 |
| 256 | 64 | 1.33 | 0.49 | 0.114 | 1.40 | 0.57 | 0.134 | 1e-6 |
| 256 | 256 | 6.38 | 2.00 | 0.483 | 6.59 | 2.29 | 0.588 | 2e-6 |
| 512 | 16 | 2.53 | 0.68 | 0.150 | 2.77 | 0.72 | 0.164 | 3e-6 |
| 512 | 64 | 11.3 | 2.70 | 0.608 | 13.1 | 3.02 | 0.662 | 2e-6 |
| 1024 | 8 | 20.0 | 2.18 | 0.422 | 20.8 | 2.84 | 0.520 | 1e-6 |
| 1024 | 16 | 39.9 | 5.56 | 0.989 | 40.1 | 5.74 | 1.04 | 1e-6 |

The crossover is in the matrix size, not the batch size. Below n~32 double precision on the
device loses to numba however large the batch, because the per-matrix solve is too small to
fill the card and the transfers are not amortized. It breaks even near n=32, wins 2-4x at
n=64-256, and 7-9x at n=512-1024 -- eigenvalues and eigenvectors behave the same, so
`peigh` and `peigvalsh` would both benefit and neither needs its own crossover. Single
precision wins everywhere, 5-40x, at ~1e-6 relative eigenvalue error: fine for DOS and
bands, not for anything differencing eigenvectors, which is the same trade `chi_prec`
already exposes for the RPA kernel.

Note that n here is `limits.densedimension`-bounded (10,000) but realistically a few
hundred, and a k-mesh gives batches of hundreds to thousands, so the wide-and-shallow
corner (small n, huge batch) is the common one for bands/DOS and is exactly where the
device does not help in double precision. A GPU option should therefore not be the
default, and should probably not even be offered below a size threshold.

One hard constraint surfaced: cuSOLVER's batched Jacobi solver needs ~500 bytes of
workspace per matrix entry, so a 4096 x 64 x 64 batch asked for 7.75 GiB in one dispatch
and failed on the 6 GB card. A GPU path must chunk by workspace, not by the size of the
matrices themselves (2^21 entries per dispatch worked for every row above).

### 2. KPM moments, batched GPU path — `kpmtk/kpmnumba.py` / `kpmtk/kpmjax.py` — **done**

`kpm_moments_batch`'s GPU branch used to loop in plain Python over the single-vector
`kpm_moments_gpu` kernel, one dispatch per vector. It now calls
`kpmjax.kpm_moments_batch_gpu`, which builds the sparse `BCOO` matrix once and dispatches
the batch via `jax.lax.map(..., batch_size=gpu_batch_size)` (default 256, jitted as
`_kpm_moments_sparse_batch_jit`) instead of one `jax.vmap` over the whole batch — a plain
vmap would materialize `nvec` copies of the per-vector recursion state on-device at once,
which for a full-space trace (`kpm.full_trace`/`full_trace_A`, one basis vector per site,
so `nvec=nsites`) can reach `limits.densedimension` (10,000) and plausibly exceed real GPU
memory; chunking bounds device memory independent of `nvec`. The same treatment was
extended to `kpm_moments_A_batch` (the operator-weighted moments used by
`random_trace_A`/`full_trace_A`), which previously had no GPU path at all
(`kpm_cpugpu="GPU"` raised `ValueError`) — it now calls `kpmjax.kpm_momentsA_batch_gpu`,
built the same way around a new `_kpm_momentsA_sparse` recursion.

Separately, `kpm_cpugpu` used to be unreachable from the actual user-facing entry points:
`random_trace`, `random_trace_A`, `full_trace_A`, and `tdos` (which `pdos`/`ldos` build on)
took no `**kwargs` and never forwarded a backend choice down to
`get_moments_batch`/`get_moments_A_batch`, so `kpm.tdos(..., kpm_cpugpu="GPU")` silently
ran on the CPU regardless. All four now accept and forward `**kwargs` (including
`kpm_cpugpu`, `kpm_prec`, and the new `gpu_batch_size`).

Both the chunked dispatch and the reachability fix are verified in
`tests/kpm/test_kpm_gpu_batch.py`: batched moments and A-batched moments each against the
CPU reference (real/complex input, single/double precision), an explicit multi-chunk check
(batch size > the default chunk, plus a small custom `gpu_batch_size` forcing many uneven
chunks), and an end-to-end check through `kpm.tdos`/`kpm.ldos`/`kpm.full_trace`/
`kpm.full_trace_A`. All of this is exercised transparently through jax's CPU fallback on
this GPU-less machine at the time. On the GTX 1060 (2026-09-17) the same tests pass on the
device, and the batched moments (64 vectors, 200 moments, 8-thread numba as the CPU side)
measure:

| sites | input | numba double | GPU double | GPU single |
|---|---|---|---|---|
| 10,000 | real | 0.25 s | 0.16 s | 0.12 s |
| 10,000 | complex | 0.58 s | 0.35 s | 0.23 s |
| 160,000 | real | 7.6 s | 4.4 s | 2.5 s |
| 160,000 | complex | 15.6 s | 11.5 s | 7.8 s |

Double precision on the device agrees with numba to ~1e-14 relative, single to ~3e-7.
A 1.4-3x gain is modest because a sparse matvec is memory-bandwidth bound rather than
FLOP bound, which is not where a consumer card beats a CPU by much. Real GPU memory
behavior at `nvec=nsites` is still untested, so the chunk size is a reasoned default, not
a benchmarked one.

The same measurement exposed a CPU-side bug, since fixed: the numba kernels computed
`2.*data[k]*a[col[k]]`, and the float64 literal promoted every single-precision product
to double, so `kpm_prec="single"` on the CPU was *slower* than double at 10,000 sites.
With `2*data` precomputed in the data's own dtype, CPU single is now 1.4-1.6x faster than
double at 160,000 sites. One difference remains between the backends: numba accumulates
the inner products sequentially in float32, so its single-precision error grows with
system size (~8e-6 relative at 10,000 sites, ~4e-5 at 160,000), while jax's tree
reduction stays at ~3e-7.

The KPM mean field does not use this path: on a consumer RTX A2000 this
kernel was no faster than numba, and the mean field's density matrix was a
per-pair numba loop the switch never reached. It has its own kernel since
5 October 2026, `kpmtk/pairmomentsjax.py`, a block recursion over every
starting column and k-point with the sparse product as ELL row gathers
instead of the `BCOO` scatter-add; `future_development/gpu_kpm_mean_field.md`
has the measurements. Whether the ELL form would also speed up this
kernel's own `BCOO` product is untested.

### 3. Sparse / Green's-function work — lower priority, needs its own research spike

`green.py`, `embedding.py`, `ldos.py`, `chitk/*`, `transporttk/*` (~30 `parallel.pcall`
sites, per the CPU survey) call `scipy.sparse.linalg` (ARPACK) or dense per-energy-point
Green's function inversions. The CPU survey already concluded these are *not* good numba
batching candidates (non-jittable SciPy calls per iteration), and the same reasoning likely
extends to GPU: there's no drop-in jax/cupy equivalent of ARPACK's shift-invert Lanczos, and
much of this work is single-shot (one energy/one defect configuration) rather than
embarrassingly parallel over many independent same-shape instances, which is what GPU
batching needs to pay off. Worth a dedicated feasibility spike later (e.g. cupy's sparse
eigensolvers, or reformulating as dense-batched recursive Green's function where
`densedimension` allows), but don't bundle it with items 1–2.

**One member of this group has since been profiled and answered: no.** The Floquet-Keldysh
dI/dV (`keldyshtk/current.py`, a LocalProbe with both probe and sample superconducting) is
the shape here that looks most GPU-friendly -- thousands of independent quasienergy nodes,
each a dense recursive Green's-function chain. It is not: the chain blocks are `dim x dim`
with `dim` the lead unit cell's Nambu dimension, 4 for a spinful chain, an order of magnitude
under Tier 2's measured n~32 crossover, and 91% of the call was not linear algebra at all but
per-energy Python scaffolding in the lead self-energy. Batching that on the CPU and removing
two per-energy deepcopies gave 5.2x with no device involved; the chain solve is now 41% of a
call and still far too small to send. Measurements in the last section of
`documentation/keldysh_sideband_decimation_plan.md`. A wide (ribbon) lead would clear the
crossover and is the only version of this worth revisiting.

### 4. Modules that forced jax onto CPU — **done**

`classicalspin.py` and `symmetrytk/localsymmetry.py` used to call
`jax.config.update('jax_platform_name', 'cpu')` at import time. The commits that added it
gave no reason. The switch was global: in a script importing either module before any jax
array existed (the normal order, imports at the top), every later `kpm_cpugpu="GPU"` or
`chi_cpugpu="GPU"` call ran on the CPU while still printing "GPU available". Imported after
jax had already placed an array, it did nothing, so the modules then ran on the GPU.

Measured on the GTX 1060 (2026-09-17) with the platform switched either way, the GPU buys
these modules nothing: both drive `scipy.optimize` from the host with one small jitted call
per step, so per-call transfer dominates. A 400-spin `minimize_energy` takes 8.3 s on the
CPU and 8.4 s on the GPU; `all_permutations(n=4)` on bilayer graphene 2.3 s against 5.1 s.
The CPU placement was therefore kept but scoped: `classicalspin.jit_on_cpu` jits a function
and `jax.device_put`s its inputs on the CPU (`jax.jit(device=...)` is deprecated in jax
0.11), and `localsymmetry` (same shape, previously on whatever device was default) uses it too.
`classicalspintk/align.py` did as well until 25 December 2026, when it became a plain
diagonalization without jax. jax's default device is no longer touched;
`tests/classicalspin/test_classicalspin.py` checks that in a fresh interpreter.

### 5. jax modules that already run on the GPU implicitly

Without any switch, `scftk/densitydensity_jax.py`, `scftk/vjinteraction_jax.py`,
`graphenetk/relax.py`, `transporttk/kappa_jax.py` (called from `transporttk/kappa.py`),
`keldyshtk/current_jax.py` and `fermisurfacetk/swarmfs.py` place their arrays on the GPU
whenever a CUDA jax is installed, which is not the explicit-dispatch convention below.
Their test files (a proxy for realistic sizes) take the same time either way on the
GTX 1060: GPU/CPU wall-time ratios 0.95-1.14, 2026-09-17. Nothing is gained, and whether
to pin them to the CPU or give them a switch is still open.

Running them on the device did expose a real bug, now fixed: the jax Newton SCF
differentiated the density matrix through `eigh`'s eigenvector tangent, which is NaN at an
exact degeneracy. cuSOLVER returns degenerate levels bit-identical where LAPACK splits
them by ~1e-16, so the Newton SCF stalled only on the GPU.
`densitydensity_jax.fermi_projector` now carries a Daleckii-Krein custom JVP.

### 6. The Chebyshev resolvent of the excitonic optics: **done**

`method="kpm"` of `h.get_excitonic_optical_conductivity()` and
`h.get_excitonic_shg_conductivity()` runs its recursion on the device with the switch on
(`bsetk/chebyshevjax.py`, maintainer's go-ahead of 2026-10-26), in double precision or with
`kpm_prec="single"`. The matvec is the convolution apply of `bsetk/convolution.py` written in
jax, dense batched contractions plus a device FFT. On an RTX A2000 single precision is 2.6 to
3.3 times faster end to end than six CPU cores and differs from double by 1e-5 to 5e-5 of the
maximum; double gains 1.0 to 1.6 times. Since the review of 26 October 2026 the Lanczos run of
the spectral bounds is compiled on the device too, and the kernels take the block as arguments,
so a second call on the same mesh does not compile again; single precision is then about six
times faster than the CPU, for the absorption and for the SHG of the tetralayer at nk=48. The
numbers and what is left on the host are in `future_development/kpm_excitonic_optics.md`.

### 7. The general nonlinear response recursion: **done**

`h.get_nonlinear_conductivity()` and everything built on it (`h.get_nonlinear_susceptibility()`,
`h.get_shift_current()`, the rectified and sum-frequency conductivities of
`conductivitytk/photocurrent.py`) runs its density-matrix recursion on the device with the
switch on (`conductivitytk/nonlinearkernel.py`, maintainer's go-ahead of 2026-11-07). The
recursion is written once as functional array code; under the switch it runs under jax jit and
vmap over a k-batch, with the eigenpairs from the device solver, the last k-batch and frequency
chunk padded with zero-occupation copies so that a call compiles once, and every contraction at
the highest matmul precision. `prec="single"` is per call, through `gpu.resolve_prec`, and the
kernel warns when a field frequency is below the broadening, where the $1/(\omega_1\cdots
\omega_n)$ prefactor cancels terms of order one. On an RTX A2000, honeycomb supercells, `nk=40`,
$\omega$ from 0.2 to 2 at $\delta = 0.1$, one component, timed while the machine was shared:

| bands | order | frequencies | numpy | device single | device double | err32 |
|---|---|---|---|---|---|---|
| 2 | 2 | 100 | 0.045 s | 0.013 s | 0.091 s | 2e-6 |
| 8 | 2 | 100 | 0.55 s | 0.022 s | 0.29 s | 2e-6 |
| 24 | 2 | 100 | 4.7 s | 0.092 s | 1.06 s | 7e-6 |
| 24 | 3 | 100 | 9.6 s | 0.15 s | 1.57 s | 1e-5 |
| 64 | 2 | 1 | 1.8 s | 0.40 s | 1.22 s | 3e-6 |
| 100 | 2 | 1 | 4.9 s | 0.93 s | 3.96 s | 1e-6 |

Double precision on the device agrees with numpy to 1e-15 to 1.5e-14. With many frequencies
single precision wins from 2 bands on and by 50 to 65x from 24 bands; double wins 4 to 6x from
24 bands, a number that says nothing about a data-centre card. With one frequency the
crossover is a few bands in single and 24 to 64 bands in double. The pinned timing on an idle
machine and the full table are in `future_development/nonlinear_response.md`. The dc routines
(`nonlinear_dc_conductivity`, `berry_curvature_dipole`) and the injection rate stay on the CPU:
they are a few einsums per k-batch after the diagonalization, which already goes to the device
through Tier 2.

## Proposed phased plan

Each tier is independent and needs explicit user confirmation before implementation, same
process as the CPU perf plan.

- **Tier 1 — finish the KPM batched GPU path** (item 2 above). **Done.**
- **Tier 2 — batched `eigh` on GPU** (item 1 above). **Done.** The sweep above settled the
  crossover, and `htk/eigenvectorsjax.py` holds the device path: `peigh`/`peigvalsh` send a
  stack to it when `gpu.set_gpu(True)` is set and the matrices are at least
  `eigenvectors.gpu_min_dimension` (32) wide, chunked by matrix entries because of the
  cuSOLVER workspace. No call site needed changing, since the switch is global and both
  entry points keep their signatures; `eigh_prec="single"` is available per call and is not
  the default anywhere. Tests: `tests/parallel/test_eigh_gpu.py`.
- **Tier 2b — fuse the Bloch build into the device solve.** **Done.** Tier 2 left the
  *stack* being built on the host: `hk_matrix_batch` is a Python loop calling the Bloch
  generator once per k-point, after which the whole `(nk,n,n)` array is transferred. That
  was a rounding error while the solve was on the CPU and is not once it is on the device
  — measured on the GTX 1060 at 15% of the pair's cost in double precision and 34% in
  single (n=64-144, nk=900-1600). `htk/bloch.py` now attaches the hopping matrices and
  their lattice vectors to the generator it builds (`f.bloch_data`), and
  `htk/eigenvectors.py`'s new `peigh_bloch`/`peigvalsh_bloch` hand those to
  `eigenvectorsjax.peigh_bloch_gpu`/`peigvalsh_bloch_gpu`, which do the Bloch sum on the
  device inside the same jit as the solve. What crosses the bus is `(nhop,n,n)` once
  instead of `(nk,n,n)` per call, and the host loop disappears. Measured end to end
  through the dispatcher, against the same call with the host build:

  | n | nk | double | single |
  |---|---|---|---|
  | 64 | 1600 | 1.29x | 2.52x |
  | 144 | 900 | 1.19x | 1.85x |

  The CPU route is unchanged and bit-for-bit identical (it is still `hk_matrix_batch`
  followed by the numba kernels), and a generator with no `bloch_data` — a sparse
  Hamiltonian, a 0d one, any hand-written closure — falls back to it, so the pair is safe
  to call with any generator. The size threshold is Tier 2's `gpu_min_dimension`,
  unchanged. Call sites migrated: `dos.py`, `filling.py`, `spectrum.py`,
  `bandstructure.py`, `ldos.py`, `densitymatrix.py`, `fermisurface.py`,
  `fermisurfacetk/singlefs.py`, `topologytk/berry.py`, `topologytk/qgt.py`. Not migrated:
  `spectrum.py`'s total-energy branch, which reuses the stack for `eh_energy`.
  `conductivitytk/kubo.py`, which reuses it for the velocity operators, has its own fused
  kernel since 16 December 2026 (see the December 2026 section). Tests:
  `tests/parallel/test_bloch_eigh_gpu.py`.
- **Tier 2c — keep the density matrix on the device.** **Done.** Tier 2b removed the host
  build; this removes the host *return*. `densitymatrix.full_dm_accumulate` used to bring
  every k-point's eigenvectors back as a `(nk,n,n)` complex128 stack and contract them on
  the host with `dmtk/fulldm.py`'s numba kernels — the largest array in the calculation,
  existing only to be summed away, and paid once per SCF iteration. `dmtk/fulldmjax.py`
  now does the Bloch sum, the diagonalization, the occupations and the k-sum in one jit,
  so what comes back is the finished `(nd,n,n)` whatever the k-mesh. Measured on the GTX
  1060 against the numba route, three hopping directions, double precision throughout:

  | n | nk^2 | CPU | GPU | |
  |---|---|---|---|---|
  | 36 | 400 | 0.255 s | 0.080 s | 3.17x |
  | 64 | 400 | 0.525 s | 0.163 s | 3.23x |
  | 144 | 256 | 1.879 s | 0.817 s | 2.30x |
  | 256 | 100 | 2.733 s | 1.047 s | 2.61x |

  Agreement with the numba route is to machine precision (2e-16 absolute on a density
  matrix of order 0.5), since both are double precision and the only arithmetic
  difference is the Fermi function, written on the device as a sigmoid so that a level a
  bandwidth from the Fermi energy saturates instead of overflowing `exp` — at the default
  `delta` of 1e-6, `es/delta` reaches 1e6 routinely. The undirected density matrix is the
  d=(0,0,0) case of the directed one and takes the same path. `batch_size` does not apply
  on the device route, which chunks the mesh itself. Tests:
  `tests/densitymatrix/test_density_matrix_gpu.py`.

  **A measurement caveat worth repeating**, since it nearly went into this file as fact:
  the first run of this benchmark reported 25-45x, taken while the test suite was running
  on the other cores. It was entirely an artifact of the loaded machine — the honest
  figure is the 2.3-3.2x above. `CLAUDE.md` already says a timing taken while other jobs
  run is meaningless; it is worth adding that a GPU comparison exaggerates it, because
  only the CPU side of the ratio slows down.
- **Tier 3 — audit the forced-CPU jax modules** (item 4 above). **Done**: no GPU option,
  the CPU placement is now local to those modules.
- **Tier 4 — research spike only, not committed work**: sparse/Green's-function GPU
  feasibility (item 3 above). Write up findings before proposing an implementation tier.
- **The nonlinear response recursion** (item 7 above). **Done**, on the maintainer's
  go-ahead of 2026-11-07 for the nonlinear-response build.
- **The Chebyshev filter of the partial diagonalization** (`algebratk/chebfilterjax.py`,
  behind `solver="chebyshev"` of `algebra.partial_eigh`). **Done**, on the maintainer's
  request of 2026-11-30. It is a sparse iterative solver, the shape this plan calls
  unfavourable, and the measurement agrees. On an RTX A2000 the block recursion runs at
  1.5 ns per row, column and step in double precision, the same as 12 CPU threads. Single
  precision gains at most 1.2, since the passes finish in double. A data-centre card is not
  measured. The numbers are in `future_development/krylov_eigensolver.md`, "Built: stage 4".
- **The RPA response kernel** (`chitk/chiAB.py::chiAB_matrix`, the `N^4` Lindhard
  contraction behind every spin/charge RPA entry point) has its own plan and its own
  measurements in `future_development/gpu_rpa_spin_response.md`. It follows the conventions
  of this file (the `kpmjax` fallback pattern, an import kept inside the GPU branch) and is
  implemented through its Tier 2. Its `chi_cpugpu` argument is now the global switch.
  The **pair-basis** kernel behind the same entry points, taken whenever the interaction
  couples different sites (`chitk/pairchi.py::_accumulate` ->
  `chitk/pairchijax.py`), was ported afterwards and is section 12 of that plan: the same
  contraction with the site index replaced by the pair index, measured on the GTX 1060 at
  29x in double and 206x in single at 128 pairs, and *slower* than the CPU at 32, so the
  crossover is in the size of the pair basis. These ratios are against the CPU kernel
  as it was then, a numba loop per band pair. Finding 9 of `future_development/bug_audit_9.md`
  (29 November 2026) replaced it with one matrix product per block of frequencies, 13 to 15
  times faster on one core at 128 pairs, so the GPU against CPU ratio had to be measured
  again; it was, on an A100 on 16 December 2026 (see the December 2026 section).
- **The static polarizability behind the screened interaction**
  (`bsetk/screening.py::polarizability_jit` -> `bsetk/screeningjax.py`), which every
  `screening="rpa"/"crpa"` BSE pays for, is ported too; the write-up and its measurements
  are the last section of `future_development/bse_excitons.md`. It is the one device path
  in the package that **loses in double precision on the GTX 1060** at every size measured
  (0.1-0.6x) while winning 7-8x in single from about 36 orbitals up: its output is only
  `norb x norb`, so it masks rather than gathers, which doubles the arithmetic pushed
  through that card's 21x FP64 penalty. A data-centre card is expected to behave
  differently and has not been tried.

## December 2026: the A2000 and an A100

We now see what the measurements of 16 December 2026 say, on the RTX A2000 of the
workstation and on an A100 of the cluster, and what was built that day.

### The batched eigh on the A2000

The question is whether the size gate `eigenvectors.gpu_min_dimension = 32` still holds on
the card we use. Its float64 rate is close to the GTX 1060, but it sits next to a much faster
CPU. The answer is no. On the fused Bloch route, which the call sites take, the device loses
to numba on six performance cores at every size from 8 to 288 in double precision, and it
wins at every size in single precision. Spinful honeycomb supercells with an exchange field,
`peigh_bloch`, warm times in seconds, jax 0.11:

| n | k-points | CPU, 6 threads | device double | device single |
|---|---|---|---|---|
| 16 | 1600 | 0.021 | 0.043 | 0.004 |
| 32 | 1600 | 0.093 | 0.267 | 0.016 |
| 64 | 1600 | 0.220 | 0.607 | 0.131 |
| 144 | 1296 | 1.173 | 3.003 | 0.712 |
| 288 | 900 | 5.094 | 9.487 | 2.135 |

The ratio in double improves slowly with n, to 0.54 at n=288, so a break-even may sit
above n of 400 to 500; this is an extrapolation. Single precision has a step between n=32
and 36, a factor 4 to 5 in time, which fits a change of the eigensolver of jax at 32. Its
error is about 1e-6 of the spectral scale. As a result, `gpu.set_gpu(True)` makes a band
structure or a DOS in double precision slower on this card. The eigenvalues alone
(`peigvalsh_bloch`) behave the same way.

### The same sweep on an A100

On an A100 with the cluster's jax 0.7.1, the device wins about 8 times in double up to
n=32, even against six performance cores. Between n=32 and 36 its time jumps by a factor of
about 100, in both precisions, and above that it grows slowly, about 0.7 ms per k-point. The
step comes from the eigh path of that jax version and not from the card, so the A100 numbers
above n=32 do not measure the card. The CPU side there was three physical cores, a weak
reference for every ratio below.

### What this means for the size gate

The gate stays at 32. This was decided on 17 December 2026 with the data above, and it is
kept open. One number cannot be right for every use, for two reasons. The bare eigh in double
never won on a card above n=32 in these runs. The same gate also routes the fused kernels,
the density matrix of Tier 2c and the band Kubo conductivity below, and these win on the A100
even with the slow eigh: the density matrix is 3.3 times faster at n=144 and 6.7 times at
n=256, against the weak CPU. A fair A100 measurement needs jax 0.8.1 or newer on the cluster.
Splitting the gate between the bare eigh and the fused kernels is the option on the table.

### Built on 16 December 2026

- **The band Kubo conductivity** (`conductivitytk/kubo.py` -> `conductivitytk/kubojax.py`).
  Under the switch the Bloch sum, the velocity operators, the eigensolve, the matrix
  elements and the frequency contraction run in one jit per chunk of k-points, and only the
  conductivity comes back. The velocity is exactly the one of the CPU route, the atomic-gauge
  velocity in the lattice-gauge eigenbasis, and the CPU route is unchanged bit for bit. It is
  double precision only, since in single the conductivity is 3e-4 to 3e-3 away from double.
  On the A100, at n=128 with 900 k-points and 100 frequencies, the device takes 2.4 s against
  14.5 s for the three CPU cores, and agrees to 1e-14. The Drude weight, the sum rule, the
  band window and the triangle and qtci integrations stay on the CPU. Test:
  `tests/conductivity/test_kubo_gpu.py`.
- **The site-basis chi** (`chitk/chijax.py`). The device now shares the diagonalization of
  the mesh across the q-points of a path, as the CPU grid does, takes the bands at k+q by
  relabelling the mesh when q is on it, and sums the mesh in chunks under
  `chijax.max_memory_gb` (2 GB). A path of 15 q-points at `nk=12` takes 2.2 s warm on the
  A100 against 9.4 s before at 18 sites, and 5.5 s against 11.4 s at 32 sites, with a peak of
  1.0 GB on the card. A block of up to 65536 band pairs is summed in single precision, which
  gives at most 6e-7 against double. The test
  `test_chunked_relabelled_mesh_matches_the_direct_diagonalization` compares a q on the mesh
  with H(k+q) diagonalized directly, on a system with no inversion and no time reversal; it
  fails with an error of 0.46 when the shift is forced to -q.
- **The RPA dressing** (`chitk/rpadress.py`). chi0 (1 - V chi0)^-1 is one batched solve of
  (1 - chi0 V) X = chi0, which is the same matrix since chi0 (1 - V chi0) = (1 - chi0 V) chi0,
  at every dressed response of `chitk`, on the CPU and under the switch on the device. At 32
  to 512 operators and 100 to 500 frequencies, the batched CPU solve is 1.1 to 1.6 times
  faster than the old loop of inverses, and the A100 5 to 10 times.
- **The KPM Kubo conductivity** (`conductivitytk/kpmkubo.py` ->
  `kpmtk/doublemomentsjax.py`), finished on 17 December. The double moments of
  `integration="kpm"` and of the Bastin formula run on the device, in double precision by
  default (the maintainer's decision), and with `kpm_prec="single"` as complex64 products over
  chunks of 256 entries added in complex128. Plain single precision shifted the Hall
  conductivity by 2e-4 e^2/hbar; the chunks bring it to 1e-5. On the A2000 at 1e6 orbitals and
  npol 171, one vector takes 128 s on six CPU cores, 78 s on the card in double and 7.3 s in
  single. The record is the section on the device kernel of
  `future_development/kpm_optical_conductivity.md`. Test:
  `tests/conductivity/test_kpm_conductivity_gpu.py`.

None of the first three new routes was timed on the A2000.

### The pair basis, measured again

On the A100, against three CPU cores, at `nk=8` with 100 frequencies, the device loses at 32
and 64 pairs (0.29 s against 0.04 s and 0.15 s), and wins 3.3 times at 128 pairs and 17 times
at 288 pairs in double. Single precision gains little more here. So the crossover stays
between 64 and 128 pairs.

### Left open

- Both new device routes go over their memory budget, silently instead of refusing, when one
  k-point alone does not fit it, which happens for cells of several hundred bands.
- On the workstation card, the selection `pytest tests -k "gpu or jax"` stopped once after 18
  tests, waiting on a lock with nothing running on the card. The test is not named: the 19th
  test in collection order passes alone. Running the first 19 tests in one process with
  `-o faulthandler_timeout=300` names it.
- The single-shot route of the KPM conductivity on the device, and the KPM Kubo kernel on a
  data-centre card.

## Process notes

- This repo has no CI (no GitHub Actions, no lint config — see `CLAUDE.md`). GPU-path
  correctness must be verified manually, the same way Tier 1/2 of the CPU perf plan were:
  new tests under `tests/` following the existing numerical-equivalence pattern (e.g.
  `tests/kpm/test_kpm_moments_A.py`), run against the CPU reference implementation.
- Keep GPU dispatch **explicit**, not silently automatic: `gpu.set_gpu(True)` is the one
  switch, and the default is the CPU. This keeps every GPU path benchmarkable against a
  known-correct CPU baseline on demand, and keeps a test suite deterministic. A new GPU path
  routes on `gpu.get_gpu()` rather than growing a second switch of its own.
- Ask for `jax.lax.Precision.HIGHEST` in every float32 product. On an Ampere or later card
  jax runs float32 matmuls in TF32 by default, a ten-bit mantissa, which put the single
  precision Chebyshev resolvent of the excitonic optics 8e-4 away from double on the RTX A2000
  against 4e-6 on jax's CPU backend. A test on jax's CPU backend cannot see this.
- Preserve the CPU fallback: `gpu.set_gpu(True)` on a machine with no device warns and runs
  the same jax kernels on jax's CPU backend, so the package keeps working unmodified and
  the jax code paths stay covered by the tests there.
