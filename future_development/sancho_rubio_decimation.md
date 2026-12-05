# The Sancho-Rubio decimation

This record says what changed in `greentk/rg.py` on 5 December 2026, what was measured, and
what is left. The decimation gives the bulk and the surface Green's function of a
semi-infinite 1D lead. Transport, the embedding and every `green_kchain` call go through it.

## What changed

- The numba backend is the default (`rg.use_numba = True`), a choice of the maintainer.
  The Python backend stays, with `numba=False` in the call or `rg.use_numba = False`.
- All three backends (Python, numba for one energy, numba for a batch of energies) take
  the same default broadening, `delta=1e-3`. The two numba backends had 1e-4, so the same
  call gave a different answer depending on the switch.
- A divergence is judged by the result, not by the couplings. When the couplings of the
  decimation overflow, the loop stops and builds the Green's function from the
  self-energies it has. If they are finite, the result goes through the same Dyson residual
  and causality check as any other result, with the fixed-point fallback when the check
  fails. Only non-finite self-energies, or a truncated loop (`nite=`), still raise "the
  decimation diverged". Before, Python and the single-energy numba backend raised here,
  while the batch backend accepted the result without a check. On the Rashba wire at the
  energy where the lead used to hang, the result now has a Dyson residual of 2e-14, and
  `didv` is continuous across that energy.
- `delta=0` needs a threshold. Without `error=` the loop has nothing to stop on, so it now
  raises a `ValueError` saying so. With `error=1e-14`, a chain inside its gap gives the
  exact surface Green's function, (-3+sqrt(5))/2 at E-onsite=-3 and t=1.
- The loop has a cap, max(100/|delta|, 100000) iterations, so a lead that does not converge
  cannot hang a calculation.
- The causality check first tries a Cholesky factorization of i(g-g^dagger), shifted by the
  tolerance. The eigenvalues are computed only when the factorization fails, so the check
  is cheaper in the common case and gives the same verdict.
- The numba backend checks its result with a compiled copy of that check (`_accept_jit`):
  the same Dyson residual, the same Hermiticity test of the onsite block, and the
  causality test through a Cholesky factorization written in the kernel. It only accepts.
  When it does not accept, the Python check runs as before, so the two can differ only by
  roundoff at the threshold. On 1512 decimations of random, advanced and non-Hermitian leads
  the two gave the same decision every time. For a small lead the Python check was some
  twenty numpy calls on 2x2 matrices, and cost more than the decimation itself.
- What `kchain` reads from the Hamiltonian and does not depend on k (the range of the
  hoppings, the dagger check of a multicell Hamiltonian, the list of cell hoppings) is
  prepared once per loop over k-points and energies (`htk.kchain.prepare_kchain`) and passed
  down through `green_kchain(..., prepared=)`. The self-energy of the embedding in its two
  modes, the surface DOS and the surface kdos use it. Before, it was redone at every
  k-point and energy, the range twice.

## What was measured

On one cluster node, BLAS and numba at one thread, 50 energies, `delta=1e-2` and `1e-4`.
The numba decimation is about 3 times faster than Python for leads up to dimension 8,
1.3 times at dimension 16, and gives nothing at 64 and 128, where the matrix products
dominate. The embedded density matrix of the square metal at onsite 0.37 goes from 2.1 to
1.3 s, the Nambu square from 2.2 to 1.6 s, the gapped honeycomb from 1.2 to 0.85 s, all
on top of the `kchain` change of the same day (`bug_audit_6.md`).

The two backends agree exactly on most leads. On a 1x1 chain at `delta=1e-4` they differ
by 1.4e-11 on one node and by 0 on another, which is roundoff amplified by 1/delta. A
comparison of the old and new code over random leads, five broadenings and eight energies
gave the same numbers bit for bit, except for the intended changes above.

The compiled check and the single range detection were measured on another node of the
same cluster, against the code before them, with the same results bit for bit. The embedded
density matrix of the square metal at onsite 0.37 goes from 1.44 to 0.67 s, the Nambu
square from 1.63 to 0.88 s, the gapped honeycomb from 0.92 to 0.42 s, and the honeycomb
supercell with Rashba coupling from 2.7 to 1.7 s. A dI/dV sweep does not change, since the
S-matrix does not go through this check. Preparing the chain once per k-loop then gave,
on a faster node of the same cluster and again bit for bit, 0.46 to 0.38 s for the square
metal, 0.52 to 0.29 s for the Nambu square, 0.29 to 0.20 s for the gapped honeycomb and
0.99 to 0.80 s for the honeycomb supercell. The square metal took 3.2 s on that node class
before the `kchain` change of the same day.

## What is left

- The first numba call in a fresh interpreter compiles the kernel. With the on-disk cache
  (`cache=True`) it takes 0.14 s on the workstation and 0.6 s on a cluster node. With an
  empty cache the first decimation takes 9.2 s on a cluster node, 1.1 s of it for the
  compiled check. On an install where the package folder is not writable numba falls back
  to a cache in the home folder; an install where neither is writable was not tried.
- For leads of dimension 64 and above the time is in the dense products and solves, and
  numba does not help. A faster lead there needs a smaller lead cell, not a faster loop.
