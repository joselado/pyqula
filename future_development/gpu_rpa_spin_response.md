# GPU port of the RPA spin response

**API note (2026-09-18):** the `chi_cpugpu="CPU"|"GPU"` argument this plan
designed and refers to throughout was replaced by the package-wide switch
`pyqula/gpu.py`: `gpu.set_gpu(True)` selects the device for every
GPU-capable routine, and passing `chi_cpugpu` now raises. Everything else
here, including `chi_prec` and every measurement, is unchanged; read
`chi_cpugpu="GPU"` below as "with the switch set".

Status: **Tiers 0-2 and 4 implemented. Tiers 0-2 were measured on a V100
(833x at N=64, crossover near N=7, section 11) and on a GTX 1060; Tier 4
(`chi_prec`, single precision, the GPU default) on the GTX 1060, ~220x over
double-precision numba at N=64. A run at N=100 itself and on a newer card
are what is left open. The pair basis, which sections 1 and 10 put out of
scope and which the public entry points have since come to depend on, was
ported afterwards and has its own section 12.** Target: good performance for
1d/2d systems with ~100 sites in the unit cell. Developed on a local
workstation that at first had no GPU and now has a GTX 1060; data-centre
timing on a Triton GPU node. See
section 11 for exactly what landed and what is still open.

This is a concrete tier for `documentation/gpu_porting_plan.md`, which
already sets the conventions this plan follows (jax, not torch/cupy; an
explicit `*_cpugpu` switch rather than silent dispatch; the
`kpmtk/kpmjax.py` CPU-fallback pattern). Read that file first; nothing
here overrides it.

## 1. Scope

"The RPA spin response" is the **site-basis** route of
`future_development/magnons_tdhf.md`: the N x N (really 3N x 3N)
site-resolved spin susceptibility dressed as `chi@(1-V@chi)^-1`. Concretely
the entry points

| entry point | implementation |
|---|---|
| `h.get_spinchi_full` | `chitk/spinchi.py::spinchi_full` -> `chitk/rpa.py::chi_ops_RPA` |
| `h.get_spinchi_ladder` | `chitk/spinchi.py::spinchi_ladder` -> `chitk/rpa.py::chi_AB_RPA` |
| `h.get_magnon_bands(method="rpa")` | `chitk/spinchi.py::magnon_bands` -> `rpa_kernel_poles_ops` |
| `h.get_rpa_kernel_poles` | `chitk/rpa.py::rpa_kernel_poles` |
| `h.get_iets_ldos`, `get_qdos_iets` | both call `get_spinchi_full` |
| `chitk/densitychi.py` (charge channel) | `chi_AB_RPA` with the default identity operator |

all of which bottom out in **one** function:
`chitk/chiAB.py::chiAB_matrix`, the numba Lindhard kernel -- i.e. `chiAB`'s
`mode="matrix"` branch, and only that branch. `mode="trace"` and
`mode="diagonal"` (`h.get_chiAB_trace`) route through `getAB`/`chiAB_jit`
once per projector instead and are **not** part of this port; they stay on
numba, and the two must not be allowed to drift apart.

Everything above that kernel -- the RPA dressing, the pole tracking, the
q-path loop -- is cheap by comparison. So this is a port of one kernel,
plus the plumbing needed to keep data on the device around it.

**Out of scope**, deliberately:

- `chitk/pairchi.py` (the pair-basis ladder) and `bsetk/spinflip.py`
  (TDHF). Both are also "the spin response", but their cost is set by the
  interaction's support (`N(z+1)`, *linear* in N -- eight pairs for a
  honeycomb cell with V1) or by a Casida eigenproblem, not by the N^4
  contraction below. They are not the thing that hurts at 100 sites. If
  they turn out to matter, they get their own tier, not this one.
- `chiAB`'s `ij_mode="accelerated"` path
  (`chiAB_full_matrix_jit_kmesh`), which is a second, spinful-only
  implementation of the same quantity. It is not the default and is not
  what the spin entry points use; port the default path, leave that one
  on numba, and do not let the two drift.
- `imode="adaptive"`. Its integrator calls back into Python per point;
  it does not batch. Leave it on the CPU path.

## 2. Where the time actually goes (measured)

`chiAB_matrix`'s inner loop is

```
out[i,j,w] += MA[i,a,b] * MB[j,b,a] * (f_a - f_b) / (e_a - e'_b - w + i*delta)
```

over `i,j in [0,ni)`, `a,b in [0,n)`, `w in [0,nw)`, with

- `n  = 2N`  spin-orbitals (`N` sites, spinful),
- `ni = nj = 3N` for the full (Sx,Sy,Sz) response (`build_ops_projectors`
  makes one projected operator per site *per operator*); `ni = nj = N` for
  the S+/S- ladder,
- `nw` frequencies, and one such contraction **per k-point** in the mesh,
  and the whole mesh **per q-point** of a dispersion scan.

Cost is therefore `ni*nj*n^2*nw` = **`36 N^4 nw` complex FMA per k-point**
for the full spin response. Measured on this workstation (1 BLAS thread,
`nw=100`, synthetic operators with the same site-block structure
`build_ops_projectors` produces):

| N | n | ni=nj | `chiAB_matrix`, one k-point |
|---|---|---|---|
| 10 | 20 | 30 | 0.035 s |
| 20 | 40 | 60 | 0.353 s |
| 30 | 60 | 90 | 1.77 s |
| 40 | 80 | 120 | 5.86 s |

The ratios (5.0x, 3.3x for 20->30->40) match `N^4` to within a few
percent, so extrapolation is safe: **N=100 is ~230 s per k-point**, which
is `2.9 TFLOP` of complex arithmetic. A modest 1d run -- nk=20, a 20-point
q-path, nw=100 -- is then ~25 CPU-hours for one dispersion. That is the
problem this plan exists to solve.

### What is *not* the problem

Two things were checked so the plan does not chase them:

- **The eigendecompositions are not the bottleneck.** Two `eigh` of a
  200x200 per k-point is milliseconds against 230 s.
- **The numba kernel is not badly written.** Rewriting the contraction as
  BLAS ZGEMM (`out[w] = (TA*D[:,w]) @ TB.T`, see below) is only **1.6x**
  faster single-threaded, and multi-threaded BLAS adds nothing at these
  shapes (M=N=120, K=6400 is too small to thread). The measured single-core
  ZGEMM rate is ~22 GFLOPS, i.e. already near this CPU's roofline. There is
  no large CPU-side win being left on the table; the win has to come from
  hardware with more FP64 throughput.

So the expected payoff is essentially the FP64 GEMM throughput ratio:
~20 GFLOPS/core (and ~12 GFLOPS effective for the threaded numba kernel)
against an H200's tens of TFLOPS. **Order 100x is the expectation; the
number goes in this file only once measured on the device.**

## 3. The reformulation (exact, already verified)

The kernel is a GEMM in disguise. With `p = (a,b)` a single flattened
index of length `n^2`:

```
TA[i,p] = MA[i,a,b]                        (ni x n^2)
TB[j,p] = MB[j,b,a]                        (nj x n^2)   <- note the swap
D[p,w]  = (f_a - f_b) / (e_a - e'_b - w + i*delta)
out[w]  = (TA * D[:,w]) @ TB.T             (ni x nj), one GEMM per w
```

`MA[i] = conj(ws1) @ (A_i @ ws2.T)` and `MB[j] = conj(ws2) @ (B_j @ ws1.T)`
exactly as the current code builds them.

This was checked against `chiAB_matrix` directly on random input with the
site-block operator structure: **max absolute difference 4.6e-13 on
elements of magnitude 3.7e3**, i.e. agreement at the last bit of
complex128. The reformulation is not an approximation, and this check is
the template for the acceptance test in Tier 1.

### The one subtlety: the occupation cutoff

`chiAB_matrix` does `if abs(f_a-f_b) < delta/100: continue`. At low
temperature that skips every occupied-occupied and empty-empty pair. The
surviving fraction is `2f(1-f)` with `f` the filling (occupied->empty plus
empty->occupied), so the saving is **2x at half filling** and grows away
from it -- ~5.5x at `f=0.1`. It is a real saving that the numba loop
already collects and that a naive dense GEMM throws away by multiplying
zeros, but it is filling-dependent: quote it per case, and do not expect
the 100-site metallic runs near half filling to see more than ~2x from
this alone.

The device version must therefore **gather** the contributing pairs into a
compact `p` list rather than mask them. The complication is that the
number of surviving pairs varies with k, q and filling, and a varying
shape makes jax retrace the whole kernel. The fix is the one the dmrgpy
GPU port already paid for: **pad the gathered list to a fixed length**
(next power of two, or a per-run constant derived from the band structure)
and zero the padding. Padding plus a stable shape was worth 6.4-12.1x on
cold-start there, against 2.4-3.8x for padding alone -- the two knobs are
not independent, and neither is optional.

## 4. Design

### New module: `src/pyqula/chitk/chijax.py`

Mirrors `kpmtk/kpmjax.py` in structure and in header conventions
(`is_gpu_available()`, the `JAX_PLATFORMS=cpu` fallback,
`jax.config.update("jax_enable_x64",True)` -- without which every
"complex128" request is silently truncated to complex64).

Public surface, one function, deliberately a drop-in for the numba kernel
so both can be diffed on identical input:

```python
def chiAB_matrix_gpu(ws1, es1, ws2, es2, energies, Ais, Bjs, temp, delta,
                     w_batch_size=..., pair_pad=...):
    """Same contract and same return value as chiAB.chiAB_matrix."""
```

plus a k-batched entry point that keeps the eigenvectors on the device:

```python
def chi_matrix_kmesh_gpu(hks1, hks2, energies, Ais, Bjs, temp, delta, ...):
    """Batched eigh over the whole k-mesh, then accumulate chi over k
    without returning to the host."""
```

The second one is where most of the real speedup lives once the kernel is
fast: at N=100 a single k-point's `TA`/`TB` are 192 MB each, and shipping
them across PCIe per k-point would dominate the 0.2 s of arithmetic.

### Import discipline (not optional)

`chijax` must be imported **inside** the `chi_cpugpu=="GPU"` branch, never
at `chiAB.py` module scope. Three reasons, all visible in the existing
code: `kpmjax` prints an availability banner at import time (which would
then greet every CPU-only user of `get_spinchi_full`); it flips
process-global jax configuration at import (`JAX_PLATFORMS`,
`jax_enable_x64`); and the default CPU path still runs under
`parallel.pcall`'s fork-based pool, so initializing jax state in the
parent before a fork is precisely the hazard class the `workqueue`
comment at the top of `parallel.py` exists to document.

### Dispatch

Follow `kpm_cpugpu` exactly: a `chi_cpugpu="CPU"|"GPU"` kwarg, defaulting
to `"CPU"`, threaded down through `chiAB` -> `chiAB_q` -> the kernel.

**The lesson from Tier 1 of the KPM port applies here verbatim and is the
most likely way this lands broken:** there, `kpm_cpugpu` was unreachable
from the user-facing entry points because `random_trace`, `tdos` and
friends took no `**kwargs` and never forwarded the choice down, so
`kpm.tdos(..., kpm_cpugpu="GPU")` silently ran on the CPU. The spin chain
here is longer than KPM's -- `get_spinchi_full` -> `chi_ops_RPA` ->
`_chi_ops_matrix_vectorized` -> `chiAB` -> `chiAB_q` -> kernel, and
separately `magnon_bands` -> `rpa_kernel_poles_ops` -> the same. Every
link must forward `**kwargs`, and the test suite must assert reachability
end to end (a test that only exercises `chijax` directly would not have
caught the KPM bug either).

### Precision

Add `chi_prec="double"|"single"` alongside, following `kpm_prec`. Not a
Tier 1 deliverable -- only worth wiring once double precision is measured
on the device, since on a data-centre card FP64 is fast enough that the
single-precision option may not be worth its accuracy cost. *(This
originally said never to make single the default. The maintainer decided
otherwise on 2026-09-17, after the consumer-card measurement of section
11: single is the GPU default, double stays the CPU default. See Tier 4.)*

## 5. Tiers

Each needs explicit user sign-off before implementation, same process as
the rest of `gpu_porting_plan.md`.

### Tier 0 -- baseline and reference, no GPU code

- `benchmarks/cases/rpa_spin_response.py` following the existing
  `benchmarks/harness.py` contract (`time_cold_warm`, `save_records`),
  sweeping N (a chain and a 2d supercell) at fixed nk/nw, so that every
  later claim has a same-machine baseline to divide by.
  Use a **realistic nk for a 100-site cell**, not `chiAB`'s `nk=60`
  default: a 100-site supercell has an already-folded Brillouin zone, and
  60 would mean 3600 k-points in 2d, which would dominate the benchmark
  with something no real calculation does.
- On this workstation the baselines must be taken under `taskset` pinned
  to the performance cores: it is a 2P + 10E-core hybrid part, and the
  same kernel is ~2x slower on E silicon, so an unpinned baseline is not
  a number a later speedup can be divided by.
- A pinned numerical reference for a small system (chain, honeycomb Neel)
  so Tier 1 has something exact to diff against beyond "it looks right".

Acceptance: the table in section 2 reproduced by the committed benchmark.

### Tier 1 -- the exact GPU Lindhard kernel

`chijax.chiAB_matrix_gpu` as above: gather + pad the contributing pairs,
build `TA`/`TB`, `lax.map` (not `vmap`) over chunks of the frequency grid
to bound device memory, jitted with static chunk shapes.

Chunk over `w`, not over `p`: the `p` axis is the GEMM's contraction
dimension and splitting it forces an accumulation, while `w` is a free
output axis that splits for free. The KPM port chose chunking over
`vmap` for exactly the same memory reason (`vmap` materializes every
slice's state at once) and the same argument applies.

Acceptance:
- max abs difference against `chiAB_matrix` below 1e-10 relative, on
  chain and honeycomb, gapped and metallic, q=0 and q!=0, one operator
  (`ladder`) and three (`full`) -- run through jax's CPU fallback on the
  dev machine.
- no shape retraces across k-points or q-points in a scan (assert on
  `jit._cache_size()` or count compilations; a retrace per k-point would
  eat the entire speedup).

### Tier 2 -- keep the whole (k,q,omega) sweep on the device

The kernel being fast is not sufficient. Three things around it currently
force a round trip per k-point or per q-point:

1. `chiAB_q` builds `H(k)` and `H(k+q)` and calls `algebra.eigh` per k in
   a Python loop. Batch: build the whole mesh, one batched `jnp.linalg.eigh`.
   Note `es1/ws1` (at `k`) is **q-independent** -- compute it once and
   reuse it across the entire q-path instead of recomputing it at every q,
   which halves the eigen work in a dispersion scan.
2. The RPA dressing `chi@inv(1-Vq@chi)` (`chi_AB_RPA`, `chi_ops_RPA`) is a
   Python list comprehension over frequencies of a 3N x 3N inverse. Batch
   it as `jnp.linalg.solve` over the frequency axis on device. Cheap in
   flops (300^3 * nw) but it is a per-frequency host round trip today.
3. `magnon_bands` and `get_qdos_iets` scan q with `parallel.pcall`, i.e.
   **multiple processes**. With one GPU that is contention, not
   parallelism -- and it is exactly the failure mode `gpu_porting_plan.md`
   item 4 suspects behind `classicalspin.py`'s unconditional
   `jax_platform_name='cpu'`. Under `chi_cpugpu="GPU"`, force `cores=1`
   and loop over q in-process on the device.

Acceptance: a full `get_magnon_bands(method="rpa")` q-path at N=100
completes with a single set of jit compilations and no per-q host
transfer of `TA`/`TB`; the resulting bands match the CPU path's poles to
the frequency-grid spacing.

**Documentation is part of this tier, not an afterthought.**
`chi_cpugpu` (and later `chi_prec`) are user-facing kwargs, so
`CLAUDE.md`'s rule applies: `documentation/user_guide.md` gets a section
in the existing style (physics/motivation, runnable snippet, an entry in
the "Main functions and methods" reference), and `README.md`'s
FUNCTIONALITIES list gets the mention. Land it with the tier that
introduces the switch.

### Tier 3 -- optional binned spectral acceleration (approximate, opt-in)

An algorithmic reduction available on top of the port, worth writing down
because it is large and because it must never be enabled silently.

`D[p,w]` is a Lorentzian in `e_a - e'_b` alone. Deposit the pairs into a
histogram of that energy difference with linear (cloud-in-cell) weights,
`S[i,j,bin] = sum_{p in bin} TA[i,p] TB[j,p] * weight`, then broaden once
with an `(nbins x nw)` Lorentzian matrix. Cost drops from
`ni*nj*n^2*nw` to `ni*nj*n^2 + ni*nj*nbins*nw` -- at nw=100 and
nbins~400 that is roughly **50x** on top of whatever the device gives.

It is an approximation: the error is set by (bin width / delta) and is
second order with linear deposition. It ships only as `chi_binned=True`
with an explicit `nbins`, only after a convergence study against the exact
kernel is committed as a test, and never as a default. Do not fold this
into Tier 1 -- a plan that changes the numbers and the hardware in the
same step cannot attribute either.

### Tier 4 -- single precision

Only if Tier 2's measurements justify it. See section 4. **Done**, see
section 11.

## 6. Memory

Per k-point at N=100, complex128: `TA`, `TB` are `ni * n^2 * 16 B` =
**192 MB each**; `D` (all frequencies) 64 MB; the output `(nw,3N,3N)`
144 MB. Under 1 GB, comfortable on any data-centre card.

The scaling is what matters for the chunking design: `TA` is
`3N * (2N)^2 * 16 B = 192 N^3` bytes, i.e. **1.5 GB at N=200**. The
frequency chunking of Tier 1 does not help with that (it is the `p` axis
that grows), so above ~N=150 the k-loop must stream `TA`/`TB` per k rather
than hold several. Build it that way from the start.

## 7. Testing on the dev machine (no GPU)

`tests/chi/test_chi_gpu.py`, mirroring `tests/kpm/test_kpm_gpu_batch.py`:

- kernel vs numba reference (the Tier 1 acceptance list above);
- an explicit multi-chunk case: a frequency grid larger than the default
  chunk, plus a small custom `w_batch_size` forcing several uneven chunks;
- a padding case: a filling where the number of contributing pairs is not
  a round number, so the padded and gathered paths must still agree;
- end-to-end reachability through `get_spinchi_full`,
  `get_spinchi_ladder`, `get_magnon_bands(method="rpa")` and
  `get_iets_ldos` with `chi_cpugpu="GPU"` -- asserting the GPU code
  actually ran (not just that the answer is right, which it would also be
  if the kwarg were silently dropped);
- the physics invariants that already exist, re-run through the GPU path:
  the Goldstone residual (`tests/magnon/test_goldstone.py`) and the
  RPA-vs-TDHF crosscheck (`tests/magnon/test_rpa_crosscheck.py`, which
  agrees to 0.4917/0.9037 today).

All of this runs through jax's transparent CPU fallback, which validates
correctness but says nothing about speed -- per `gpu_porting_plan.md`,
**do not quote a speedup that was not measured on a GPU.**

Remember `CLAUDE.md`'s rule: do not pipe pytest's output. Redirect to a
file and read that.

## 8. Measuring on Triton

Cluster rules live in `CLAUDE.local.md` / `docs/hpc_cluster.local.md`;
this is only the part specific to this work.

**Environment.** jax must be a CUDA build there; the workstation's is
CPU-only. Check `module spider cuda` and whether a jax/CUDA module exists
before installing anything, and **ask before any install** -- if a pip
install into a venv is needed it is `jax[cuda12]` matching the driver, and
that is a user decision, not an agent one.

**Where.** `$WRKDIR/calculations/pyqula_gpu_rpa/`, never `$HOME`.

**Job script.** Every `#SBATCH` value must be checked against
<https://scicomp.aalto.fi/triton/tut/gpu/> before proposing it -- this
plan deliberately does not invent time/memory/partition/`--gres` values.
Two things that are settled regardless:

- `export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1` and `-c 1` for the GPU
  runs. The CPU baseline run is the one case that wants more cores, and it
  must then be timed alone on the node or its numbers are meaningless.
- Price the queue with `sbatch --test-only` before committing to a
  partition. In the dmrgpy GPU work this is what surfaced a ~10-hour A100
  wait against an immediately-free H200 partition; it creates no job and
  is not polling.

**Do not poll the queue.** Wait on the job's output file; use
`seff <jobid>` afterwards.

**What to report.** Cold and warm timings separately, per the benchmark
harness's own contract -- the dmrgpy port found cold-start (jit tracing
plus compilation) dominating everything until shapes were held still, and
found the effect roughly twice as large on the device as the host
measurement predicted. A GPU number here that does not separate the two is
not interpretable.

## 9. What could make this not pay off

Written down in advance so the answer is a measurement, not a
rationalization:

- **Small N.** Below roughly N=30 the kernel is milliseconds and dispatch
  overhead dominates; the GPU will lose. That is fine and expected -- it is
  why the switch is explicit. What must be produced is the **crossover in
  N**, the same deliverable `gpu_porting_plan.md` demands of its Tier 2.
- **FP64 throughput.** Everything here is complex128. On a card with
  1/32-rate FP64 (any consumer GPU) none of these estimates hold. State
  the card with every number.
- **Retracing.** A shape that varies per k-point or per q-point (the pair
  gather is the obvious candidate, the frequency chunk the second) turns a
  one-off compile into a per-iteration compile and can make the GPU path
  slower than numba outright. This is the single largest implementation
  risk and is why padding is in Tier 1 rather than deferred.
- **`parallel.pcall` contention.** If Tier 2's `cores=1` forcing is
  forgotten, several processes will each try to hold ~400 MB of device
  state and the q-scan can serialize or fail outright.

## 10. Follow-ups this plan deliberately leaves out

- The pair-basis (`chitk/pairchi.py`) and TDHF (`bsetk/spinflip.py`)
  routes -- see section 1. If a 100-site *non-collinear* or non-onsite-V
  case is the real target, that is a different plan, since the site-basis
  vertex refuses those interactions anyway
  (`_require_onsite_only_V`). **The pair basis was ported after all,
  in section 12; `bsetk/spinflip.py` still has not been.**
- `htk/eigenvectors.py`'s batched `eigh` (Tier 2 of
  `gpu_porting_plan.md`). Tier 2 here batches the eigendecomposition
  *locally* inside the chi path; folding that into the shared helper so
  `dos.py`/`bandstructure.py` benefit too is the more general job and
  should not be smuggled in here.

## 11. Implementation status

What landed in `b4af1e6`, against the tiers
above:

**Tier 0 -- done.** `benchmarks/cases/rpa_spin_response.py`, registered in
`benchmarks/cases/__init__.py`, on the existing `harness.py` contract
(`time_cold_warm` + `save_records`, cold and warm reported separately). It
sweeps N for a ferromagnetic chain supercell at `nk=4`, `nw=40`, and
compares the two backends' `Im Tr chi` summed over the frequency grid. The
exchange field is explicit rather than self-consistent on purpose -- the
kernel's cost does not depend on the mean field being converged, and an SCF
per size would time the solver. `--quick` (N=4,8,12) reproduces the shape
of section 2's table; the docstring carries the `taskset` warning for
hybrid CPUs.

**Tier 1 -- done.** `src/pyqula/chitk/chijax.py`: `pair_plan` (gather +
quantized padding), `_gathered_operator_tensors`, `_chi_from_tensors`
(`lax.map` over frequencies), `chiAB_matrix_gpu` (drop-in for
`chiAB_matrix`) and `chi_matrix_kmesh_gpu` (batched `eigh` over the mesh,
accumulation without host round trips). Verified against the numba kernel
at ~1e-15 relative on chain and honeycomb, gapped and metallic, q=0 and
q!=0, one operator and three, and at low temperature -- see
`tests/chi/test_chi_gpu.py`. `_occupations` uses the tanh form rather than
`1/(1+exp(beta*e))`: identical mathematically, but the exp form overflows
noisily at low temperature (`chiAB_full_matrix_jit` already used tanh, so
there was precedent in the file).

**Tier 2 -- done, minus one deferred optimization.**
`chiAB_q` gained `chi_cpugpu="CPU"|"GPU"`; the GPU branch builds `H(k)` and
`H(k+q)` for the whole mesh and calls `chi_matrix_kmesh_gpu`. It
**raises** for `mode="trace"`/`"diagonal"` and for `imode="adaptive"`
rather than silently computing on the CPU -- a silent fallback is the same
failure as a dropped kwarg. `chijax` is imported inside that branch only.
`spinchi._map_over_q` replaces the bare `parallel.pcall` in `magnon_bands`,
`get_qdos_iets` and `densitychi.plasmon_bands`, keeping the q-loop in one
process under `chi_cpugpu="GPU"`. Documented in `documentation/user_guide.md` (prose
section plus a reference entry) and `README.md`, per CLAUDE.md.

*Deferred:* the `ws1`-at-`k` reuse across a q-path (section 5, Tier 2
item 1). It halves the eigen work in a dispersion scan, but the eigen work
is milliseconds against the kernel's seconds, so it buys nothing until the
kernel is actually fast on a device. The RPA dressing (item 2) is likewise
still a host-side per-frequency solve; same reasoning. Both are now worth
re-profiling -- see "What is still open" below, since the kernel they were
measured against has since become ~800x faster.

**Tier 3 -- not started, and deliberately so.** The binned spectral
acceleration changes the numbers, and should not be touched before the
device measurement attributes the plain port.

**Tier 4 -- done (2026-09-17).** `chi_prec="single"|"double"` on `chiAB_q`,
forwarded by every entry point the way `chi_cpugpu` is, defaulting to
`"single"` under `chi_cpugpu="GPU"` and `"double"` on the CPU (the
maintainer's call, made after the GTX 1060 numbers below). Both backends
take both values:

- *Device.* The batched `eigh` and the pair plan stay in double; only the
  operator tensors `TA`/`TB` and the per-frequency GEMM run in
  complex64, which is where the time is. The energy denominators are
  formed in double and rounded to complex64 just before the GEMM, and
  each k-point is cast to complex128 before the k-sum, as in
  `pairchijax` (since 9d55d1d2, 13 December 2026; before, `dE` and the
  frequencies were rounded to float32 first). The result is returned as
  complex128.
- *CPU.* `chiAB_matrix` follows the dtype of `ws1`/`Ais`; the energy
  denominators are still formed in double and only then rounded. `pAs`
  and `pBs` are now handed to numba as arrays rather than lists, which
  also removes the reflected-list deprecation warning.
- *Refusals.* `mode="trace"`/`"diagonal"` and `ij_mode="accelerated"` use
  other kernels and raise `NotImplementedError` for `"single"` on the CPU
  (the GPU path already refuses them), and so does the pair-basis route.

Accuracy. A float32 GEMM puts the bare response ~1e-7 from double, but
only when the energy denominators D = fac/(dE-w+i delta) are formed in
double. dE-w is a near cancellation, and rounding dE and w to float32
first loses about 6e-8*max|dE|/delta, an error that grows as 1/delta.
This paragraph used to say that forming the denominators in double
recovers nothing, from a measurement at a broadening where the
cancellation does not show; at small delta it does. The device kernel
formed them in float32 until 9d55d1d2. On a spinful honeycomb metal with
Rashba 0.2, exchange (0.1,0,0.3) and onsite 0.4 (q=(0.2,0.1), nk=6,
T=0.05, 30 frequencies in [0.05,2.5]) the error of the device default
against the CPU in double went from 4.2e-6, 3.6e-5 and 5.5e-5 to 6.0e-8,
1.1e-7 and 1.3e-7 at delta=1e-2, 1e-3 and 1e-4: it now sits at the
float32 rounding of the contraction and no longer grows as 1/delta. The
1.4e-7 on the Neel honeycomb measured with the denominators in double is
that same floor. The RPA dressing amplifies that by the condition
number of `1-V*chi0`: at q=0 on the gapped Neel honeycomb, next to the
Goldstone mode, the dressed response is 2.6e-4 off. The Goldstone check
(residual/delta constant as delta shrinks) still passes in single, so the
rounding does not open a gap. The tests hold single to 1e-6 bare, for the
per-k kernel against numba and for the k-mesh response of the metal above
at delta=1e-4 (`tests/chi/test_chi_gpu.py`); the dressed response in single
has had no test since the suite reduction of 5 December 2026.

Timing on the GTX 1060 (`benchmarks/cases/rpa_spin_response.py`, nk=4,
nw=40, warm, numba on 8 threads):

| N | numba double | numba single | jax double | jax single |
|---|---|---|---|---|
| 8 | 0.019 s | 0.014 s | 0.056 s | 0.020 s |
| 16 | 0.192 s | 0.100 s | 0.204 s | 0.023 s |
| 32 | 8.00 s | 1.95 s | 0.721 s | 0.077 s |
| 48 | 28.2 s | 11.7 s | 2.18 s | 0.153 s |
| 64 | 80.5 s | 43.7 s | 4.98 s | 0.359 s |

Single agrees with numba double to 1e-7 or better at every size. On the
card it is 13-15x faster than double at N>=48, which is the FP64 penalty of
section 11 showing up almost undiluted; on the CPU it is ~2x. Cold start in
single is a flat 0.4-0.6 s. On a data-centre card the single/double gap
should be closer to the ~2x of the hardware, so there the default buys much
less; the numbers above are a consumer card's.

### What runs where: the port is chi0, not the whole RPA

Worth stating plainly, because "the RPA runs on the GPU" is the natural but
wrong reading of `chi_cpugpu="GPU"`. What the switch moves to the device is
the **bare** susceptibility and the eigenproblem feeding it; the dressing
around it is still host numpy.

**On the device** (`chitk/chijax.py`):

- the batched `eigh` of `H(k)` and `H(k+q)` over the entire k-mesh, one
  dispatch rather than a Python loop (`chi_matrix_kmesh_gpu`);
- the Lindhard contraction itself -- `TA`/`TB` built from the eigenvectors
  and the operator tensors, then one GEMM per frequency over the gathered
  pairs -- accumulated over k **without returning to the host in between**.
  This is the `36 N^4 nw` per k-point of section 2, i.e. the whole reason
  this plan exists.

**Still on the host, in numpy/scipy:**

- the RPA dressing `chi @ inv(1 - Vq @ chi)`, a list comprehension over
  frequencies in `rpa.chi_ops_RPA` / `chi_AB_RPA`;
- the pole finding behind `get_magnon_bands(method="rpa")` and
  `get_rpa_kernel_poles`: `np.linalg.eigvals` per frequency in
  `_poles_from_chi_matrix`, plus `_track_eigenvalue_branches`;
- `interaction_at_q`'s Fourier transform of V, and `build_ops_projectors`'
  operator/projector construction (both q-cheap, and the latter is already
  built once per q-path rather than per q);
- the pair selection in `pair_plan`, deliberately: it is O(n^2) bookkeeping
  on eigenvalues, and doing it host-side is what lets one padded length
  cover a whole mesh.

The reason this split was acceptable is arithmetic, not laziness: the
host-side work is `O((3N)^3 nw)` against the kernel's `O(N^4 nw)` *per
k-point*, so at the sizes measured it is a rounding error -- roughly 0.03 s
against the kernel's 0.189 s at N=64.

The reason it will stop being acceptable is that the same arithmetic does
not shrink when the kernel gets 800x faster. Extrapolating both: around
N ~ 100 with a frequency grid of ~100 points, the per-frequency `inv` and
`eigvals` become **co-dominant** with the device kernel, and past that they
are the bottleneck. That is what the "deferred" Tier 2 items in the status
section above are for -- batching the dressing as a `jnp.linalg.solve` over
the frequency axis, and reusing the q-independent `ws1` across a q-path --
and why they should be re-profiled on a real `get_magnon_bands` q-path
rather than re-derived from these estimates.

### Device measurements (Tesla V100-SXM2-32GB, 2026-08-27)

Triton jobs 19967215 (`--quick`, 1:35 wall, 1.77 GB host RAM) and 19967260
(`--full`), both on partition `gpu-debug` with 1 GPU + 1 core and
`MKL_NUM_THREADS=OMP_NUM_THREADS=1`, using jax 0.7.1 + `jax_cuda12_plugin`
from `scicomp-python-env/2025.2`. **No install was needed**: that
environment already carries a CUDA-capable jax, which removes the one user
decision section 8 was blocked on.

`benchmarks/cases/rpa_spin_response.py --full` (job 19967260; nk=4, nw=40,
complex128, the full Sx,Sy,Sz response of a ferromagnetic chain supercell,
one core with BLAS pinned on both sides):

| N | numba warm | jax/V100 warm | ratio | agreement |
|---|---|---|---|---|
| 4 | 0.006 s | 0.016 s | 0.36x | 1.3e-15 |
| 8 | 0.041 s | 0.018 s | 2.2x | 1.8e-16 |
| 12 | 0.196 s | 0.015 s | 12.8x | 1.4e-15 |
| 16 | 0.635 s | 0.016 s | 40x | 2.6e-15 |
| 24 | 3.031 s | 0.026 s | 116x | 3.4e-16 |
| 32 | 9.513 s | 0.046 s | 207x | 1.7e-16 |
| 48 | 48.097 s | 0.096 s | 499x | 2.3e-16 |
| 64 | 157.712 s | 0.189 s | 833x | 5.1e-16 |

Three things this settles.

**The crossover of section 9 is real and sits at N ~ 7** on a V100. Below it
the CPU wins, which is exactly why the switch is explicit and defaults to
CPU.

**Above it the ratio keeps growing, and it has not stopped.** The CPU side
follows `N^4` (157.7 s at N=64 against 9.5 s at N=32 is 16.6x for 16x the
work); the device side grows far more slowly (0.046 -> 0.189 s over the
same step), because at these sizes the card is still filling up. At N=12
`seff` reported 1% average GPU utilization; by N=64 the kernel sustains
~4.1 TFLOP/s of the nominal complex128 work, against the V100's 7.8
TFLOP/s FP64 peak -- so the card is finally busy, and the gather means the
real arithmetic is lower still. **Order 100x was the section-2 guess; the
measured number at N=64 is 833x, on the smallest of Triton's data-centre
cards.**

**The reformulation is exact on the device**, at every size: the two
backends agree to 1e-16..1e-15 relative, so `jax_enable_x64` is doing its
job and nothing silently dropped to complex64.

Cold start is flat at 0.5-0.8 s for jax at *every* N, against numba's 12 s
one-off compile -- i.e. the padding+jit work of Tier 1 did its job and
there is no per-k or per-q retrace. The 24 GB of reserved VRAM `seff`
reports is jax's default preallocation, not real use.

Projecting to the 100-site target: the CPU side is ~940 s per (nk=4, nw=40)
call, which is a safe `N^4` extrapolation of a clean `N^4` curve. The device
side is **not** safe to extrapolate the same way -- it is still bending
(48 -> 64 cost 1.97x for 3.16x the work, i.e. the card was still filling
up), and N=100 also crosses into the memory regime of section 6, where
`TA`/`TB` are ~192 MB each and the k-loop has to stream rather than hold
several. Nothing at N<=64 exercised that. So the honest statement is: the
CPU side of a 100-site dispersion is hours, the device side is very
probably minutes, and only a run at N=100 turns "probably" into a number.

The 54 passes of `tests/chi/test_chi_gpu.py` in that job are 27 non-slow
tests run twice: Triton's pytest 8.4.2 collects every file in this repo
twice (pre-existing files included, so it is a pytest-version quirk of that
environment, not something about this test file). Nothing failed, and
complex128 held on the device -- which is the thing that would silently
break if `jax_enable_x64` were not set.

### Consumer-card measurements (GeForce GTX 1060 6GB, 2026-09-17)

The same `benchmarks/cases/rpa_spin_response.py` sweep on the dev workstation's
Pascal consumer card, jax 0.11.1 + `jax-cuda12-plugin`. Unlike the V100 run, the numba
side uses all 8 threads of the laptop CPU (i7-7700HQ), because that is the baseline a
user of this machine actually has:

| N | numba warm (8 threads) | jax/GTX 1060 warm | ratio | agreement |
|---|---|---|---|---|
| 4 | 0.005 s | 0.018 s | 0.3x | 6.4e-16 |
| 8 | 0.020 s | 0.053 s | 0.4x | 1.9e-15 |
| 12 | 0.067 s | 0.132 s | 0.5x | 9.0e-16 |
| 16 | 0.201 s | 0.226 s | 0.9x | 3.4e-16 |
| 24 | 1.100 s | 0.481 s | 2.3x | 2.3e-16 |
| 32 | 5.188 s | 0.955 s | 5.4x | 6.8e-16 |
| 48 | 30.307 s | 2.873 s | 10.5x | 5.7e-16 |
| 64 | 81.395 s | 3.753 s | 21.7x | 3.4e-16 |

The kernel is exact here too, and nothing retraced (cold start 0.5-4.5 s). But the
crossover moves from N ~ 7 to N ~ 17, and at N=64 the card is 20x slower than the V100
(3.75 s against 0.189 s). The reason is FP64: a bare `TA@TB` GEMM at the N=64 shape takes
21.8 ms in complex128 and 1.0 ms in complex64 on this card, a **21x** gap, against the
roughly 2x a data-centre card shows. `tests/chi/test_chi_gpu.py` passes on the device.

### What is still open

- **A bigger card.** Everything above is a V100 (7.8 TFLOP/s FP64). An A100
  or H100 should widen the ratio further; queue prices on 2026-08-27 were
  ~2 h and ~6 h against gpu-debug's immediate start, so that is a
  deliberate, later run rather than something to wait on.
- **N=100 itself**, rather than an extrapolation from N=64. The CPU
  baseline there is ~940 s per call, so the honest way to run it is
  device-only against the N=64 CPU point, or an overnight CPU baseline in
  its own job.
- **The deferred Tier 2 items** (`ws1` reuse across a q-path, the RPA
  dressing on device). Now that the kernel is 800x faster, the host-side
  per-frequency `solve` and the duplicated eigendecomposition are a much
  larger share of the remaining time than they were when they were
  deferred; re-profile a full `get_magnon_bands` q-path before deciding.
- **Tier 3** (binned spectral acceleration) remains untouched and
  unjustified: single precision already brought the consumer card to
  ~220x, and the V100's double precision to 833x.
- **Single precision on a data-centre card.** Tier 4 was measured only on
  the GTX 1060; whether the single default is worth its rounding on a V100
  or newer, where FP64 is not penalized, is unmeasured.

### Test coverage

`tests/chi/test_chi_gpu.py`, 28 tests: kernel-vs-numba across
system/q/operator-count and at low temperature; padding to lengths that are
not the survivor count; `pair_pad` too small raising instead of truncating;
end-to-end backend agreement through `get_spinchi_full`/`get_spinchi_ladder`
with and without the RPA dressing; a jit-cache assertion that a 3-q, 6-k
scan adds at most one compilation (the retracing risk of section 9); a spy
asserting `chi_cpugpu="GPU"` actually *reaches* the kernel from
`get_spinchi_full`, `get_spinchi_ladder`, `get_iets_ldos`,
`get_magnon_bands(method="rpa")`, `get_qdos_iets` and
`get_densitychi_RPA`, and that the default never does; refusals
for the unsupported combinations; and the site-basis Goldstone invariant of
`tests/chi/test_magnon_goldstone_doped_chain.py` re-run on the device path.

### The scope question, answered in section 12

Section 1 assumes "the RPA spin response" means the site-basis route. The
three commits preceding this work are all pair-basis transverse-RPA
(`chitk/pairchi.py`, `bsetk/spinflip.py`). If those were the intended
target, the device-residency machinery here transfers but the kernel does
not -- their cost is linear in N, or a Casida eigenproblem -- and that
needs its own tier.

That was the right guess about the machinery and the wrong one about the
kernel: `chitk/pairchi.py`'s contraction turned out to be this same GEMM
with the site index replaced by the pair index, so the port was a near-copy
rather than a new tier (section 12). `bsetk/spinflip.py` remains as
described, a Casida eigenproblem that needs its own.

---

## 12. The pair basis, ported (2026-09-18)

Status: **done**, and it answers the scope question section 11 leaves
open: the pair basis was the target too.

Section 1 put `chitk/pairchi.py` out of scope, and section 10 listed it as
a deliberate follow-up, on the grounds that its cost is linear in N rather
than the N^4 of the site-basis kernel. That reasoning was about the *cost*
and it still holds. What changed underneath it is *which route the public
entry points take*: since `f8ead33` any interaction that couples different
sites is summed in the pair basis even through `get_spinchi_full`,
`get_spinchi_ladder`, `get_iets_ldos` and `get_magnon_bands`, and
`chitk/spinchi.py` refused the device outright for exactly those calls. So
on any Hamiltonian with a V1 or a J1 -- which is most of what the magnon
work is about -- `gpu.set_gpu(True)` did nothing but raise. That refusal is
what this closes.

### What landed

- **`src/pyqula/chitk/pairchijax.py`**: `band_pair_plan` (gather +
  quantized padding), `_pair_operator_tensor`, `_chi_from_tensor`
  (`lax.map` over frequencies) and `pair_chi0_kmesh_gpu` (batched `eigh`
  over the mesh, accumulation without host round trips). It is
  `chijax.py`'s structure with one operator tensor instead of two, since
  both sides of the pair response carry the same pair operators and
  TB = conj(TA); it imports `_chi_dtypes` and `PAIR_PAD_QUANTUM` from
  `chijax` rather than copying them, so `chi_prec` cannot come to mean two
  different things on the two routes.
- **The selection rule is this module's, not `chiAB_matrix`'s.**
  `_accumulate` drops a band pair on `df == 0.` exactly; the site-basis
  kernel drops it below `delta/100`. Reusing the site-basis rule would
  agree at zero temperature and silently drop contributions at finite
  temperature and at small q, where every pair contributes a little.
  `test_the_gather_keeps_the_pairs_a_finite_temperature_adds` pins the
  difference on a spectrum pair at q=1e-6.
- **Dispatch**: `pair_chi0` consults `gpu.get_gpu()`, as the convention of
  `documentation/gpu_porting_plan.md` requires, and `pairchi._chi_prec`
  resolves the precision (single on the device, double on the CPU, and the
  CPU raises for `"single"` rather than quietly answering in double, since
  `_accumulate` is complex128 only). `chi_prec` is threaded through
  `pair_rpa_kernel`, `pair_chi_rpa` and `pair_rpa_poles`, and
  `magnon_bands_pair` now maps its q-path with `spinchi._map_over_q`, so
  with one device the scan stays in one process instead of forking
  `parallel.pcall` workers that would each build their own context.
- **`chitk/spinchi.py`**: the two `NotImplementedError`s of
  `_pair_route_kwargs` (one for the device, one for `chi_prec`) are gone
  and `chi_prec` is forwarded to the pair route. The `imode` and Nambu
  refusals stay.

### Device measurements (GeForce GTX 1060 6GB, 2026-09-18)

Neel honeycomb supercells with U=3, V1=0.5, `nk=8`, 100 frequencies, one
q-point. `npair` is the size of the pair basis, which is what the
contraction is quadratic in. The CPU column is `_accumulate`.

| cell | norb | npair | numba | device double | device single |
|---|---|---|---|---|---|
| 1x1 | 4 | 32 | 0.104 s | 0.253 s (0.4x) | 0.277 s (0.4x) |
| 2x2 | 16 | 128 | 68.9 s | 2.37 s (29x) | 0.335 s (206x) |

So there is a crossover in `npair` between 32 and 128, and below it the
device loses -- the same shape the batched `eigh` sweep found in the matrix
size. This is an argument for the switch staying opt-in, which it is, and
not for a size threshold inside the dispatch: unlike `eigh`, whose callers
cannot see how big their matrices are, anyone calling the pair basis knows
how large their interaction's support is.

One asymmetry to keep in mind before reading the 206x as a device number:
`_accumulate` is a **serial** numba kernel (`@jit(nopython=True)`, no
`parallel=True`), where the site-basis `chiAB_matrix` is `prange`-parallel.
Part of that factor is therefore the CPU side using one core. Putting a
`prange` on `_accumulate`'s outer band loop is an untaken CPU-side win of
perhaps the thread count, and it would shrink these ratios accordingly
without changing which side is faster at `npair=128`.

### Correctness (measured on the device, not on the CPU fallback)

| quantity | double | single |
|---|---|---|
| bare `pair_chi0` against `_accumulate` | 1.4e-15 | 2.6e-7 |
| dressed `pair_chi_rpa` | 6.4e-15 | 3.6e-7 |
| `get_spinchi_full` through the reroute | -- | 3.7e-7 |

The dressed response stays at the rounding of the bare one here, rather
than being amplified by the condition number of `1 + K chi0` the way the
site-basis dressing is at q=0; that amplification is a property of how
close the calculation sits to an instability, so the test tolerances keep
the site-basis file's looser dressed bound rather than assuming this.

The Goldstone invariant of the J1=3 Neel honeycomb survives both
precisions. The smallest eigenvalue of `1 + K chi0` at q=0, w=0 goes as
delta^2: 6.35e-6 at delta=1e-2 and 6.33e-8 at delta=1e-3 on the CPU and on
the device in double precision (agreeing to 9e-16 absolutely), and 5.54e-8
in single -- still a hundredfold drop for a tenfold delta, so single
precision does not put a floor under the mode.

### Test coverage

`tests/chi/test_pairchi_gpu.py`, 28 tests: kernel-vs-numba across
system/q/temperature; the selection rule; padding to lengths that are not
the survivor count; `pair_pad` too small raising instead of truncating; a
jit-cache assertion that a 3-q scan adds at most one compilation;
end-to-end agreement through `pair_chi_rpa`, `get_spinchi_full` and
`magnon_bands_pair`; a spy asserting the switch *reaches* the kernel from
`get_spinchi_full`, `get_spinchi_ladder`, `get_transverse_spinchi` and
`get_magnon_bands(method="pair")`, and that the default never does; the
CPU refusal of `chi_prec="single"`; and the Goldstone invariant above.
`tests/chi/test_pair_basis_reroute.py` lost its assertion that the device
was refused, which is now wrong.

### What is still open here

- **The rest of the pair-basis tail.** Only `chi0` moved. `pair_chi_rpa`
  still does `nw` host-side `npair^3` inversions (`algebra.inv(iden +
  K@c0)`) and `pair_rpa_poles` an `np.linalg.eigvals` per frequency. At
  `npair=128` those were noise next to a 63 s kernel; at 0.68 s they are
  not, and the same re-profiling section 11 asks for on the site-basis
  route is now due here. `jnp.linalg.solve` over a stacked frequency axis
  is the obvious shape.
- **A prange on `_accumulate`**, so the CPU baseline is not single-threaded
  (above).
- **A larger cell than 2x2.** The sweep above stops where the numba
  baseline stops being affordable; the device side alone would go further.
- **`bsetk/spinflip.py`** (TDHF, the third magnon route) is still not
  ported, and its cost is a Casida eigenproblem rather than this
  contraction, so it needs its own tier -- as does `bsetk/kernel.py`'s
  ladder build, which is where a screened BSE spends its time.
