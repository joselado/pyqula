# The ninth sweep: ten areas, every finding run

On the morning of 29 November 2026, ten agents each reviewed one area of `src/pyqula` for
bugs and optimization opportunities: the mean-field loops, the conductivity, the
susceptibilities, the BSE, topology and Wannierization, KPM and densities of states, transport
and embedding, the quantics codes, the core Hamiltonian and geometry code, and the model
modules. Unlike the eighth sweep, every finding had to be shown by running something: a
reproduction for a bug, a timing of a prototype for an optimization. All 77 findings below
were, and a 78th entry (77) was found during the repairs. The agents changed no file. Their scripts were kept in a session scratch directory
(written `<scratch>` below), which does not survive, so an entry gives enough of the case to
redo it.

The entries are ranked by severity, bugs before optimizations. The status says whether a
commit has fixed it; an open entry is not a judgement that it should stay open.

## 0. bug, high: `src/pyqula/transporttk/didv.py:67`

Status: fixed in f2a69be4.

Every dI/dV of a 2D junction crashes. heterostructures.build(h1,h2) on 2D leads sets ht.generate = create_generator(...).outf, which takes only k (transporttk/builder.py), but zero_T_didv_2D calls self.generate(k,self.scale_lc,self.scale_rc). So ht.didv(...) fails with a TypeError for every imode. examples/transport/N_TSC_2D and examples/transport/graphene both hit it. Two smaller defects in the same function: imode='grid' applies np.trapezoid(out,dx=1/nk) to an endpoint=False periodic mesh, which drops the last interval and halves the end points (the right estimate is np.mean(out)); and the error message lists 'mesh' although the code accepts 'grid'.

**Evidence.** Script <scratch>/sweep_transport/r2d.py (square_lattice, build(h,h)): ht.didv(energy=0.5,imode='quad') and imode='grid' both raise 'TypeError: create_generator.<locals>.outf() takes 1 positional argument but 3 were given' at didv.py:67. Calling ht.generate(k).didv by hand: the converged k-average over 400 points is 0.7675. At nk=4 the trapezoid gives 0.5000 and np.mean gives 0.7500; at nk=10 the trapezoid gives 0.6000 and np.mean gives 0.7000.

**Suggested fix.** Call self.generate(k): the generator already copies scale_lc, scale_rc and delta from the parent. In the grid branch return np.mean(out). Change 'mesh' to 'grid' in the error message, or build the message from a tuple of accepted modes.

## 1. bug, high: `src/pyqula/embeddingtk/didv.py:17`

Status: fixed in 8d1923c8. The cache it adds is keyed on (energy, delta) and grows with every energy visited, which matters for a large embedding with many Keldysh sidebands. Bounded on 30 November 2026 in 23caa13d: the probe keeps Green's functions while they fit in `localprobe.gf_cache_bytes`, 2 GB as `superfluidweight._cache_bytes`, and past it keeps nothing new and drops nothing. The limit counts the bytes of the arrays only, so for a cell of a few orbitals, where the Python objects of an entry weigh more than its array, the real ceiling is a few times higher. An LRU was not chosen: the per-site loops of `Embedding.get_didv` visit the same energies at every site, and a Keldysh current visits many sideband energies (thousands, by a comment in `keldyshtk/current.py`, not counted here), so an LRU smaller than one site's energies would drop each entry just before it is asked for again, while the entries kept first still serve every site. A test in `tests/embedding/test_embedding_didv.py` caps the store at two entries and checks the dI/dV against the uncapped probe.

Embedding.get_didv and get_didv_all set lp.reuse_gf=True on the LocalProbe. generate_gf then returns the sample Green's function stored at the first energy, whatever energy is asked for later. Within one call, every energy after the first therefore uses the wrong Green's function. As a result Embedding.get_didv(energies=[...]) returns the same number for every energy, Embedding.get_didv(temp=...) ignores the temperature, and the Keldysh path (many sideband energies) is wrong too. embeddingtk/kappa.py:29 has the same pattern.

**Evidence.** Scripts <scratch>/sweep_transport/rbatch.py and remb.py, pristine chain, Embedding(h), T=0.3, delta=1e-2. Separate calls at E=1.6 and E=2.0 give 0.26067 and 0.69421, but eb.get_didv(energies=[1.6,1.8,2.0,2.2]) returns [0.26066921, 0.26066921, 0.26066921, 0.26066921]. At E=1.8, temp=0.1: Embedding.get_didv gives 0.340409, the zero-temperature value, while LocalProbe(h,T=0.3,delta=1e-2).didv(energy=1.8,temp=0.1) gives 0.324038. At temp=0 the two agree exactly (0.3404085747881598). 'reuse_gf' does not appear anywhere in future_development/.

**Suggested fix.** Key the reused Green's function on the energy, for example by storing (energy, gf) and checking that the energy matches. Or drop reuse_gf, since the per-site sweep already reuses the probe selfenergy through reuse_selfenergy, whose cache is keyed on energy.

## 2. bug, high: `src/pyqula/sctk/pairing.py:40`

Status: fixed in 1b11fffd. A callable mode= refuses unknown keywords too since f7b05ff0.

Several registered pairing builders drop the caller's keyword bag, so typos and d= are ignored without a warning. Others crash on a valid nn=. With swave at the default nn, the builder calls swave(r1,r2,H=H,**kw), and swave() returns at `if nn==0:` (line 280) without looking at kwargs. So add_pairing(mode='swave', detla=0.3) adds no pairing and raises nothing. The px, snn and C3nn builders (lines 49, 60, 61) call px(r1,r2), swavenn(r1,r2) and C3nn(r1,r2) and drop everything. px and C3nn always return a tau_z (d along z) triplet, so add_pairing(mode='px', d=[1,0,0]) silently gives d_z. nn=2 is also ignored by px, snn and C3nn (they stay on the first shell) and by swaveA, swaveB and swavesublattice (they stay onsite). Second symptom: with nn=2, extended_swave raises TypeError 'multiple values for keyword nn' (line 41 hard-codes nn=1 and also passes **kw). triplet, pwave and chiral_pwave raise TypeError 'get_triplet() got an unexpected keyword argument nn', because pairing_generator adds dist2 but leaves nn in kwargs. chiral_fwave, dx2y2 and dpid handle nn=2 correctly.

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/typo.py
Output:
  swave with detla=0.3: max |H| anomalous = 0.0
  px with d=[1,0,0]: average |d|^2 = [0.   0.   0.18]
  pwave with d=[1,0,0]: average |d|^2 = [0.18 0.   0.  ]
Running pairing_kwargs.py (foo=1 passed to every mode): swave, px, snn and C3nn are 'accepted foo=1 in silence'. Every other mode raises TypeError. Also from that run: 'px avg |d|^2 with d=z: [0 0 0.0756], with d=x: [0 0 0.0756]' and 'C3nn ... d=z: [0 0 0.1422], with d=x: [0 0 0.1422]'.
Running pairing_nn.py on a honeycomb 3x3 flake with nn=2:
  extended_swave -> TypeError: swave() got multiple values for keyword argument 'nn'
  triplet/pwave/chiral_pwave -> TypeError: get_triplet() got an unexpected keyword argument 'nn'
  px -> 1st shell 0.200, 2nd shell 0.000
  snn -> 1st shell 0.200, 2nd shell [...]

**Suggested fix.** Make every builder in _pairing_builders consume kw explicitly. swave(nn=0) should refuse leftover kwargs with a TypeError naming them. px, snn, C3nn and swaveA/B/sublattice should raise a TypeError on nn= or d= (or honour them: px and C3nn could build their spin matrix from df through dvector2delta, as get_triplet does). Pop 'nn' out of kwargs in pairing_generator once dist2 is computed, so get_triplet never sees it. extended_swave should take nn from kw (default 1) rather than hard-coding nn=1 next to **kw. Add a test that passes a bogus keyword to every registered mode.

## 3. bug, high: `src/pyqula/htk/g2h.py:71`

Status: fixed in 78c5347e.

A hopping given as a list of shells, tij=[t1,t2,...], is evaluated only on the box of cells |n_k| <= 2*len(ts)+1, which has nothing to do with how far the shells reach. On a sheared cell a first neighbour lies outside that box and is dropped without a warning, so the bands are wrong. On a large supercell the same box is far too big (see the next finding).

**Evidence.** S=<scratch>/sweep_core; pyslot.sh env PYTHONPATH=src python $S/batch5.py. Square lattice with g.a2 = g.a2 + 6*g.a1:
default cells [(-6,1,0),(-1,0,0),(0,0,0),(1,0,0),(6,-1,0)]
tij=[1] cells [(-1,0,0),(0,0,0),(1,0,0)]
k [0.1,0.2,0] eig default [-0.]  eig tij=[1] [1.618034]
k [0.37,0.11,0] eig default [0.171932]  eig tij=[1] [-1.369094]
The default first-neighbour builder finds the bond at (6,-1) (fixed in 932bafe for that path). The list-of-shells path (nc = 2*len(ts)+1 = 3) misses it. Not recorded in future_development (the shear entries in bug_audit_8 cover the default path and non_orthogonal_supercell only).

**Suggested fix.** In the is_iterable(tij) branch, stop setting nc = 2*len(ts)+1. Take ds = g.neighbor_distances(n=len(ts))[:len(ts)] and let hopping_cells use specialhopping.cells_within(g, ds[-1]+_TOL), i.e. nc=None and reach = ds[-1], as the rcut path already does. Prototype: g.get_hamiltonian(mgenerator=specialhopping.neighbor_hopping_matrix(g,ts), rcut=ds[-1]) gives matrices identical to tij=ts on unsheared cells (maxdiff 0) and includes the far cell.

## 4. bug, high: `src/pyqula/geometrytk/sublattice.py:5`

Status: fixed in c3aedbde. The global sign is now fixed (the first site of each connected part is +1, as the lattice builders do, so a one-site cell gives [1] where it gave [-1]); a site with no bond at distance 1 and an odd loop raise a ValueError. The open part, two parts of the cell bonded only across its boundary getting an arbitrary relative sign, is closed in fef54a90: Geometry.get_sublattice passes the periodic lattice vectors, and when the cell has more than one part the bonds to the neighbouring cells fix the relative signs (a breadth-first search over the parts; the part with the lowest site keeps its sign). A group whose boundary bonds are frustrated (a supercell of odd period) keeps the in-cell colouring of today, and a connected cell never runs the search, so every builder array tested (14 cells) is unchanged. A site bonded only across the boundary is now coloured where it raised. Seen with it and fixed in 8021791d: non_orthogonal_supercell(mode="brute") recomputed the sublattice, so a kagome supercell raised the bipartite error; each site now keeps the sublattice of the site it replicates, as the fill mode does.

get_sublattice() loops forever (`while True` with no exit) when a site has no partner at distance 1 +- 10% among the in-cell sites. That happens for a cell with two disconnected parts (a bilayer, a geometry with isolated sites) or any lattice whose bond length is not 1. On a non-bipartite lattice it returns an inconsistent two-colouring and no error. It is also O(n^2) pure Python per sweep. This is the routine the refusal messages of add_sublattice_imbalance, add_antiferromagnetism and check.require_sublattice tell the user to call.

**Evidence.** pyslot.sh env PYTHONPATH=src timeout 30 python $S/r_sublat.py <case>:
mono   -> 'done in 0.00s [1,-1,-1,1]', exit 0
bilayer (two 4-site square layers 3 apart in z) -> exit 124 (killed by timeout 30 s, on an 8-site geometry)
scaled (same lattice, bond 1.42) -> exit 124
$S/batch1.txt: a triangular 2x2 cell gives the colouring [-1,1,1,-1] with no error.
Speed, $S/t_sublat_speed.py: honeycomb sites=200 0.26s vs 0.010s; sites=800 6.29s vs 0.0020s; sites=1800 21.22s vs 0.0035s. The KD-tree+BFS prototype gives the same colouring up to the global sign.

**Suggested fix.** Build the bonds with cKDTree.query_pairs(sqrt(1+tol)) filtered to 1-tol < d^2 < 1+tol, then colour each connected component (scipy.sparse.csgraph.connected_components plus breadth_first_order, depth parity). Raise ValueError for a component with an edge between equal colours (not bipartite) and for an isolated site with no bond. The prototype is in $S/t_sublat_speed.py (proto).

## 5. optimization, high: `src/pyqula/topologytk/topologicalsector.py:58`

Status: done in 63f1b793. 44 to 129 times faster on the default mesh; operator_gap and _check_insulator still diagonalize their own meshes.

The split Chern numbers (h.get_spin_chern, h.get_mirror_chern, split_chern, get_chern_operator_sign_sector) cost about 100x more than they need to. Each sector goes through mesh_chern with an os_gen, which use_berry_curvature_mesh refuses, so every plaquette rediagonalizes its 4 corners (4*nk^2 full eighs per sector, twice). On top of that, each corner runs filter_state twice: one disentangle_manifold over the energy operator, which re-diagonalizes states that are already eigenstates, and one over the operator. Each of those calls algebra.get_representation, a Python double loop.

**Evidence.** Script: <scratch>/sweep_topology-wannier/spinchern_proto.py (output in spinchern_proto.txt next to it). Model: Kane-Mele 0.1 + Rashba 0.05 honeycomb supercells, nk=20, both signs, one core.
- 16 orbitals: current C+,C- = 1.0000000000000004, -1.000000000000002 in 22.36 s; prototype 1.0000000000000002, -0.9999999999999999 in 0.20 s.
- 36 orbitals: current 1.0000000000000024, -1.0000000000000016 in 117.16 s; prototype 1.0, -1.0000000000000002 in 0.40 s.
The machine was shared, so the absolute times are noisy (the 16-orbital baseline read 14 to 22 s across runs). The two numbers of each line come from the same run. This includes the speedup of the next finding; the two do not multiply.

**Suggested fix.** Prototype:
1. Diagonalize the (nk x nk) corner mesh plaquette.mesh(nk, shift=(-1/(2nk), -1/(2nk))) once with peigh_bloch.
2. Keep v[:, e<0] from the energies directly, with no energy filter.
3. Diagonalize w^dag O w once per corner and split by the sign of its eigenvalues.
4. Feed both sectors to plaquette.mesh_berry_fluxes (or a loop that keeps berry_curvature's two zero fallbacks).
Limits: this holds for kmesh=None and the default dk. A k-dependent operator (the mirror) has to be evaluated at each corner k. operator_gap and _check_insulator can reuse the same corner diagonalizations.

## 6. optimization, high: `src/pyqula/sctk/superfluidweight.py:824`

Status: done in f58a2f87. superfluid_weight_function diagonalizes each k once and keeps es, w^dag A w, diag(w^dag B w); bkt_temperature bisects on it: same T_BKT bit for bit, 4.7x (honeycomb nk=20) and 12.3x (18-site cell). The open low-memory fallback is in 6dd5ff0a: the cache holds at most superfluidweight._cache_bytes = 2e9 bytes (the 2 GB of the other whole-mesh budgets) and the k-points past it are re-diagonalized at each T, so T_BKT does not depend on the budget (bit for bit). 3x3 honeycomb, nk=30: whole cache 12.1 s (+159 MB), half 69.8 s (+84 MB), none 123.0 s (+9 MB), the old per-T recompute 139.2 s. The budget is the memory= keyword (in GB, as kpmkubo) of h.get_bkt_temperature since 83045269, by the maintainer's decision; a negative or NaN value raises.

bkt_temperature bisects T = (pi/8) D_s(T), and each evaluation of f(T) calls superfluid_weight(h, ks=ks, T=T) from scratch: it rebuilds TwistOperators and re-diagonalizes every k-point. The run takes about 20 to 60 evaluations (bracket plus bisection). |Delta| is frozen, so the BdG eigensystem, the rotated currents w^dag A_a w and diag(w^dag B_ab w) at each k do not depend on T. Only the Fermi factors and the divided difference W(T) change. Caching them once gives the identical T_BKT 4x faster on the 2-site honeycomb cell and 13x faster on an 18-site cell, and the gain grows with the cell size.

**Evidence.** Commands: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/bkt_cache.py (and bkt_cache_big.py)
Honeycomb, onsite -0.4, swave 0.3, nk=20:
  current bkt_temperature  T = 0.07928748733564778 time 4.72 s
  cached prototype         T = 0.07928748733564775 time 1.15 s   (difference 2.8e-17)
3x3 honeycomb supercell (18 sites, 72x72 BdG), nk=10:
  current bkt_temperature  T = 0.07932976392643937 time 13.15 s
  cached prototype         T = 0.07932976392643937 time 1.00 s   (difference 0.0)
All runs were single core, through the slot wrapper.

**Suggested fix.** Inside bkt_temperature, build TwistOperators once and precompute per k: es, Arot[a]*Arot[b].T for a<=b, and diag(w^dag B_ab w). Then evaluate D(T) = sum_k 0.5*(sum W(T)*AA + sum n_F(T)*bd)/(N_k V) inside the bisection (prototype bkt_cached in bkt_cache.py). The cache holds about nk^2 x 3 x (4N)^2 complex numbers in 2d. For large cells, the low-memory variant is to hoist only TwistOperators and the (es, ws) eigensystems. Related, smaller: _band_basis_quantities (line 638) calls ops.B(k) once per key plus once more, giving 320 B evaluations for 64 k-points in 2d instead of 64. Compute Bk = ops.B(k) once.

## 7. optimization, high: `src/pyqula/classicalspintk/localenergy.py:28`

Status: done in 2195f167. One numpy pass (einsum per pair, np.add.at half to each end): same to 2e-15, 237x at 100 sites, 3100x at 900.

get_local_energy (SpinModel.get_local_energy) is O(N_sites x N_pairs) in pure Python. For every site it deep-copies the model, scans every pair, and calls the jax energy (one jit dispatch per site, recompiled when the pair-array shape changes). One vectorized pass gives identical local energies about 3600x faster on 900 sites: per-pair energies m_i.J.m_j with einsum, then half to each end with np.add.at (the whole pair for i==i, as the current rule does).

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/local_energy.py
Output (square 30x30, Jij=[1,0.3], field, random angles):
  sites 900 pairs 7201
  current get_local_energy (first call): 6.46 s
  current get_local_energy (second call, compiled): 5.08 s
  vectorized prototype:     0.0014 s
  max |difference| 1.33e-15
  sum local vs total -6.111665522582413 -6.11166552258242

**Suggested fix.** Replace the per-site loop with: ms from get_magnetization; out = sum(ms*b, axis=1); ep = einsum('pa,pab,pb->p', ms[p0], J, ms[p1]); w = where(p0==p1, 1, 0.5); np.add.at(out, p0, w*ep); np.add.at(out, p1[p0!=p1], 0.5*ep[p0!=p1]). This keeps the sign convention of energy_jax_master (Zeeman +m.b, exchange +m_i J m_j).

## 8. optimization, high: `src/pyqula/chitk/chiAB.py:214`

Status: done in 10d153cd. 9 to 43 times faster with the default site projectors; a user projs= keeps the old loop. mode="diagonal" was not timed.

chiAB_q(mode="trace"), which is the mode h.get_chi() uses, calls chiAB_jit once per site projector. Each call recomputes the O(n^3) transforms A@ws2.T and B@ws1.T and the O(n^3) matrix-element sums. With the default site projectors (projs=None), one transform per k-point is enough: the per-site elements come from slicing the orbitals of each site, and the site average can be taken on <a|P_iA|b><b|P_iB|a> before the Lindhard contraction, since the contraction is linear in it. The cost per k drops from O(N n^3 + N n^2 nw) to O(n^3 + n^2 nw). simplexchi already does this for integration="triangle" (bug_audit_7), but the default grid path never got it. mode="diagonal" (chiAB.py:217-218) has the same per-site transform and takes the same fix; that case was not timed.

**Evidence.** Script: <scratch>/sweep_chi/bench_trace.py. The current path and the prototype ran back to back, one core each.
- Spinless honeycomb 4x4 supercell, 32 sites, nk=3, 50 energies: 0.37 s -> 0.05 s (7.9x), max|diff| 1.7e-16.
- Spinless honeycomb 7x7 supercell, 98 sites, nk=2, 100 energies: 7.06 s -> 0.13 s (54x), max|diff| 2.0e-16.
- Spinful 5x5 cell (100 orbitals), exchange plus Rashba, A=B="sz": 4.30 s -> 0.11 s (40x), max|diff| 7.2e-16 on |chi| 0.6.

**Suggested fix.** In getk, when projs is None (the default site projectors from operators.index), compute Aw2=A@ws2.T and Bw1=B@ws1.T once. For each site take MA_i = conj(ws1[:,o_i])@Aw2[o_i,:] and MB_i = conj(ws2[:,o_i])@Bw1[o_i,:]. For trace mode, accumulate S = mean_i MA_i*MB_i.T and contract S once with the lindhard_pair factors (same PAIR_TOL skip). For diagonal mode, contract each S_i. Keep the current chiAB_jit loop for user-supplied projs.

## 9. optimization, high: `src/pyqula/chitk/pairchi.py:198`

Status: done in 664a8a56. The CPU pair_chi0 gathers the band pairs with a nonzero factor into M[(n,m),P] across k-points and adds (M^T D_w) conj(M) for a block of frequencies (no numba any more), same to 1.6e-15: 13-15x at 128 pairs (2x2 Rashba honeycomb), 10x Neel, 3.5x at 32 pairs; slower on tiny bases, 0.93x at 20 pairs and 0.75x on a 12-pair chain (0.08 s to 0.11 s). The GPU ratios of gpu_porting_plan.md were against the old kernel.

The CPU kernel of the pair-basis response, pairchi._accumulate, which serves pair_chi0, pair_chi_rpa, pair_rpa_poles and magnon_bands_pair (every spin RPA whose interaction couples different sites), runs a scalar quadruple loop for each band pair: frequencies, then P, then P'. It accumulates into chi0[P,P',w], so the innermost index has a stride of nw*16 bytes and every band pair sweeps the whole npair^2*nw array. Gathering the band pairs with nonzero factor into M[(n,m),P] and doing one GEMM per frequency, acc[w] += (M.T*G[:,w]) @ conj(M), into a (w,P,P') accumulator that is transposed at the end, gives the same numbers. chitk/pairchijax.py already uses this form on the device; only the CPU path still has the scalar loop.

**Evidence.** Script: <scratch>/sweep_chi/bench_pair.py (plus bench_pair_col.py), one core. The pair basis is a nearest-neighbour exchange with complete spin blocks, as _complete_spin_blocks builds it, at q=(0.1,0.05), T=0.05, 100 energies.
- Honeycomb unit cell, 4 orbitals, 32 pairs, nk=6: 0.24 s -> 0.16 s (1.5x).
- 2x2 supercell, 16 orbitals, 128 pairs, nk=3, non-collinear (Rashba, every M[P] nonzero): 54.6 s -> 1.70 s (32x).
- Same supercell, collinear Neel state, where the current kernel skips its M[P]==0 rows: 22.6 s -> 1.06 s (21x).
In all runs max|diff| was below 1e-15 on |chi0| of about 0.4.

**Suggested fix.** Replace the numba loop in pair_chi0's CPU branch:
1. Build fac,de with the existing pair_factors.
2. Keep the pairs with fac != 0.
3. Form M = conj(u1[n_i][:,iP])*u2[m_i][:,jP]*phase.
4. For each w, add (M.T*(f/(d-w+i*delta))) @ conj(M) into a (nw,npair,npair) accumulator, and return its transpose to (P,P',w).
Chunk the kept band pairs (as localspinchi._CHUNK_ENTRIES does) so that M stays bounded on large cells. The result is identical, including the degenerate-pair rule.

## 10. optimization, high: `src/pyqula/htk/g2h.py:71`

Status: fixed in 78c5347e.

The same over-sized box nc = 2*len(ts)+1 makes tij=[t1,t2,t3] on a supercell evaluate the dense N x N matrix generator on ~110 forward cells when only the 4 that can hold a pair within the last shell are needed. It costs 20 to 50x, with the same Hamiltonian.

**Evidence.** pyslot.sh env PYTHONPATH=src python $S/t_shells.py (one core):
honeycomb sites=288  tij=list 2.59s  rcut=last shell 0.05s  cells 9 vs 9  maxdiff 0.0e+00
honeycomb sites=800  tij=list 7.20s  rcut=last shell 0.31s  cells 9 vs 9  maxdiff 0.0e+00
square sites=1  tij=list 0.03s  rcut=last shell 0.00s  cells 13 vs 13  maxdiff 0.0e+00
The profile in $S/p_build.txt (1800-site honeycomb, tij=[1,0.1]) is 18.0 s, of which 15.8 s is specialhopping.mgenerator over 61 cells.

**Suggested fix.** Same fix as the bug above: cells from cells_within(g, last shell distance) rather than the 2*len(ts)+1 box.

## 11. optimization, high: `src/pyqula/topology.py:508`

Status: done in 9733c962. integrate_robust caches f per node, one dict shared by the pivot scan and integrate(): 14.7x at nk=10, 13.6x at nk=40 (Haldane), same Chern number.

chern(integration="qtci") computes the Berry curvature 13 to 17 times per distinct k-point. integrate_robust (qtcitk/gkintegrate.py:80-84) passes the bare curvature function to the vendored integrate(), and crossinterpolate2 does not cache. Every full pivot search, sweep and global pivot search therefore runs the Wilson-loop diagonalizations again at nodes it has already seen.

**Evidence.** Script <scratch>/sweep_quantics/chern_calls.py (output in out_chern.txt). Model: Haldane honeycomb (t2=0.1, imbalance 0.05), topology.chern(h,integration="qtci").
- nk=10: 4940 berry_curvature calls for 289 distinct k. 3.18 s, and 0.20 s with a dict cache in front of the function. Chern 1.0005569266529821 both ways.
- nk=40: 9263 calls for 625 distinct k. 6.04 s against 0.48 s. Chern 0.9992718437078975 both ways, identical.
Not recorded in future_development/ (grep for chern_qtci, integrate_robust, CachedFunction).

**Suggested fix.** This is pyqula's own code, so it can be fixed directly. In qtcitk/gkintegrate.integrate_robust, wrap f once and pass the wrapper both to the pivot scan and to integrate():

    cache = {}
    def fc(k):
        key = (float(k[0]),float(k[1]))
        if key not in cache: cache[key] = f(k)
        return cache[key]

The Gauss-Kronrod nodes are fixed floats, so the key is exact.

## 12. optimization, high: `src/pyqula/qutecipytk/matrix/_numba_kernels.py:52`

Status: done in fe5771f3. The next pivot is found inside the rank-1 update in row-major order, with the old tie-break, and the exact |a| only near the running maximum or outside the safe range of |a|^2: the same pivots and factors bit for bit on the 636 matrices of an SCF iteration and on 1800 edge cases (exact ties, underflow, inf, NaN), 4.8x on those matrices. A qtci SCF (spinful Rashba honeycomb, nk=64) goes from 14.3 s to 4.3 s with 12, 39 and 40, the same mean field bit for bit. The same patch must reach the upstream qutecipy before the next re-vendor.

The numba rrLU pivot kernel spends most of its time on the complex abs, a hypot, of every trailing entry at every pivot step. It also scans the C-ordered matrix column by column, against the memory order. It is 42 to 56% of a qtci mean field. A fused prototype gives the same pivots bit for bit and is 4.7x faster. In the prototype, the scan is done inside the rank-1 update, in row-major order with the column-major tie-break, and the exact abs is only taken when |a|^2 >= best^2*(1-1e-13) (or best^2<1e-290, or NaN).

**Evidence.** Before the fix, rrlu._optimize took 7.68 s of 13.84 s in a cProfile of 3 SCF iterations. Model: spinful honeycomb, Rashba 0.2, U=3, filling 0.35, mf=ferro, integration=qtci, nk=64. Script: <scratch>/sweep_quantics/prof_scf.py.

All 636 matrices the LU sees in one iteration were captured (capture.py), up to 263x256 complex, ranks about 165. Benchmark bench_rrlu4.py with the prototype kern_gate.py, output out_bench_rrlu4.txt:
- current kernel 5.14 s and 5.11 s; gated fused kernel 1.10 s and 1.09 s;
- bitwise identical npivot, error, permutations and factored matrix on all 636;
- a variant that uses |a|^2 alone (1.07 s) changes pivots on near-ties at 1e-15, so it is not bitwise identical.

Edge cases (kern_ties.py, out_kern_ties.txt): 1800 runs with exact ties (+-1, +-i), entries of 1e-160 whose square underflows, 1e200 whose square overflows, a 1e+-30 range and subnormals, both [...]

**Suggested fix.** qutecipytk is a verbatim vendor whose __init__ says to fix upstream (github.com/joselado/qutecipy) and re-vendor. Port the kernel in kern_gate.py upstream and re-vendor. Its parts:
- the first scan in row-major order with `if v > best or (v == best and j < best_j)`;
- the rank-1 update loop that also tracks the argmax of the updated entries;
- the gate `v2=a.real**2+a.imag**2; if v2>=best2*(1-1e-13) or best2<1e-290 or v2!=v2: v=abs(a); ...`.
All the qtci routes (density matrix, DOS, LDOS, conductivity, BSE qtt, Fermi surface) go through this kernel.

## 13. optimization, high: `src/pyqula/bsetk/solve.py:213`

Status: done in 2646e4c6. 2.4 to 2.6 times faster at 576 pairs; with vectors=False the amplitudes are None.

BSE.solve always computes eigenvectors, and in the full problem it also runs the triangular back-solve, even when only energies are used. exciton_bands (bands.py:67, tda=False by default), exciton_energies, exciton_binding_energies and the bounds pass of _qpath_map read only get_energies. An energies-only path (eigh with eigvals_only=True after the same Cholesky, skipping solve_triangular) gives the same energies to 1e-13. It is 2.4 to 2.9 times faster on the full problem and 2 to 3.8 times on TDA, and the eigensolve is nearly the whole call.

**Evidence.** eigvals_only.py, spinful gapped honeycomb, U=1, V1=0.5, Q=(0.1,0.05). One core through pyslot.sh, so read the ratios rather than the absolute times:
npair 576  full: with vectors 5.24 s, values only 1.94 s, max diff 6.9e-14 (whole BSE call 5.57 s)
npair 576  TDA : with vectors 0.34 s, values only 0.16 s, max diff 2.6e-14
npair 1296 full: with vectors 61.86 s, values only 21.46 s, max diff 1.1e-13 (whole BSE call 51 s)
npair 1296 TDA : with vectors 5.62 s, values only 1.48 s, max diff 2.9e-14
Nothing in future_development records this; bse_excitons.md:1285 records only the evd driver and the positive-half back-solve.

**Suggested fix.** Add a keyword such as vectors=True to BSE and solve_pseudo_hermitian. With vectors=False, run lg.eigh(M, driver='evd', eigvals_only=True) and skip lg.solve_triangular, keeping the Cholesky-failure fallback (lg.eigvals). Leave amplitudes as None, or compute them lazily on first access. Pass vectors=False from exciton_bands, exciton_energies, exciton_binding_energies and the bounds pass of spectral._qpath_map. Keep the default for exciton_states, excitonicoptics, spectral._Dense and topology._exciton_modes, which read the amplitudes.

## 14. bug, medium: `src/pyqula/dos.py:610`

Status: fixed in 98505563. bulkandsurface returns (energies, bulk, surface), the file columns in the same order; a matrix operator is -Im Tr(G@A). Breaking: 2nd/3rd outputs and file columns swap. The one caller (examples/3d/surface_diamond) already read (bulk, surface).

dos.bulkandsurface returns (energies, surface DOS, bulk DOS), but its name, its output file DOS_BULK_SURFACE.OUT and its example caller treat it as (bulk, surface). surface_multienergy returns [sf, gs], the surface Green's function first. Second, at line 602 a matrix operator is applied as -np.trace(g*operator) on numpy arrays, which is an elementwise product: only the diagonal of the operator counts, and an off-diagonal operator gives exactly 0.

**Evidence.** Script: <scratch>/sweep_kpm-dos/batch2.py

Order check, in band: square lattice, one k-point, chain slice with eps=0.3501 and t=1, E=eps+0.3.
- Analytic bulk -ImG = 1/sqrt(4t^2-(E-eps)^2) = 0.50572.
- Analytic surface -ImG = sqrt(4t^2-(E-eps)^2)/(2t^2) = 0.98869.
- bulkandsurface's second output, which examples/3d/surface_diamond/main.py names dosbulk, is 0.98868: the surface value.
- Its third output, named dossurf there, is 0.50572: the bulk value.

Operator check: script batch1.py, honeycomb, operator=[[0,1],[1,0]].
- bulkandsurface returns 0.0 and 0.0.
- -Im Tr(G@op) is -1.0457 for the bulk and 0.0838 for the surface.
- G is a numpy.ndarray, so * is elementwise.

**Suggested fix.** Return energies, dosout[1], dosout[0] (bulk, surface) to match the name, the file name and the example, or swap the order in fp. Write the file columns in the same order. Use -np.trace(g@operator).imag for a matrix operator.

## 15. bug, medium: `src/pyqula/kpm.py:443`

Status: fixed in dfaee90d.

kpm.edge_dos crashes on every input: ds = np.zeros(ne) is real, and ys from ldos0d (kpmtk/ldos.get_ldos) is the complex output of generate_profile, so the in-place ds += ys raises UFuncTypeError. Its live caller, the 2D branch of kdos.write_surface_kpm, crashes with it.

**Evidence.** Scripts: batch2.py and surfkpm.py in <scratch>/sweep_kpm-dos/

- kpm.edge_dos(chain.intra, chain.inter, scale=4, w=10, npol=50, ne=50) raises: UFuncTypeError: Cannot cast ufunc 'add' output from dtype('complex128') to dtype('float64') with casting rule 'same_kind'.
- kdos.write_surface_kpm(square-lattice h, ne=50, klist=[0.1], npol=50, w=10) raises the same error.

future_development/bug_audit_5.md:885-901 changed the normalization of this family but does not record the crash.

**Suggested fix.** Accumulate the real part, ds += ys.real and dsb += zs.real, or return .real from kpmtk/ldos.get_ldos as tdos/moments_to_dos already does.

## 16. bug, medium: `src/pyqula/transporttk/thermaldidv.py:92`

Status: fixed in 93bead1a. Every finite-temperature value this path returns moves slightly, which is the fix.

The default finite-temperature dI/dV (thermalmode='adaptive', used by every non-Keldysh junction and by LocalProbe) does not use the kernel -df/dE. It uses [f(e-T)-f(e+T)]/(2T), a central difference whose step equals the temperature itself. That is -f' convolved with a box of half-width T, so the effective thermal broadening is about 5% wider and the curve is visibly off near any sharp feature.

**Evidence.** Script <scratch>/sweep_transport/rthermal.py. Pristine chain build(h,h), delta=1e-6, T=0.05. The zero-T conductance is a step at the band edge E=2, so the exact thermal result is f((E-2)/T). pyqula gives 0.86766, 0.71689, 0.50000, 0.28311, 0.13234 at E=1.90, 1.95, 2.00, 2.05, 2.10. The exact -f' convolution (quad) gives 0.88080, 0.73106, 0.50000, 0.26894, 0.11920, which is 11% off at E=2.1.

**Suggested fix.** Weight with the exact kernel: out = zero_T_didv(...)*dFDdT(e,temp) (fermidirac.dFDdT is already -df/dE = 1/(4T cosh^2(e/2T))), and drop the /2 and the /de. With +-20T the kernel's weight outside the window is below 1e-8.

## 17. bug, medium: `src/pyqula/transporttk/localprobe.py:403`

Status: fixed in 57b3d9b6.

LocalProbe.get_dos (get_dos_bulk) crashes on any sample whose unit cell has more than one site. g11 is the local block of the probed site (site dofs x site dofs), but the operator is built on the whole unit cell, O*get_operator('site',index=0). It also always uses site 0 instead of self.i, so after a shape fix it would project on the wrong site for i!=0.

**Evidence.** Scripts <scratch>/sweep_transport/rlp.py and rlp2.py. honeycomb_lattice, setup_nambu_spinor(), LocalProbe(h,i=0 or 1).get_dos(energy=0.5) raises 'ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 4 is different from 8)' at localprobe.py:405. On a chain (one site) the function is right: at T=1e-3 it gives 0.328749, against the exact 2/(pi sqrt(4-E^2)) = 0.328749.

**Suggested fix.** Take the local block of the operator matrix on site self.i with htk.extract.local_hamiltonian(self.H, O.get_matrix(), i=self.i), as _prepare_system_localprobe does for the electron and hole projectors, then form O_loc@g11.

## 18. bug, medium: `src/pyqula/heterostructures.py:433`

Status: fixed in 9fb7b974.

With exactly one central cell, create_leads_and_central_list returns create_leads_and_central(h_right,h_left,list_h_central[0]) early and drops scale_right_coupling, scale_left_coupling, right_coupling, left_coupling and coupling. So build(h,h,central=[hc],scale_left_coupling=0.3) silently gives the unscaled junction, while two central cells do honour the keyword. extra_delta_central is also ignored in this one-cell (block_diagonal=False) case, because only the block-diagonal branch of smatrix.get_central_gmatrix adds it.

**Evidence.** Script <scratch>/sweep_transport/rbatch.py, chain leads, hc = h + 0.3 onsite, E=0.5. central=[hc]: default 0.9765625, scale_left_coupling=0.3 also 0.9765625 (ignored). central=[hc,hc]: default 0.99904, scale_left_coupling=0.3 gives 0.27590. extra_delta_central=0.1: one cell 0.9765625 against 0.9765625 (ignored), two cells 0.99904 against 0.99952.

**Suggested fix.** Apply the coupling keywords in the one-cell branch as well: scale ht.left_coupling and ht.right_coupling, or use the given matrices. Or raise a TypeError there when they are passed. Add delta+ht.extra_delta_central in build_effective_hlist as the block-diagonal branch does.

## 19. bug, medium: `src/pyqula/transporttk/thermaldidv.py:78`

Status: fixed in d6902d7f. With two superconducting leads, method="smatrix" now raises its own ValueError (it needs a normal lead) instead of a TypeError.

For a junction with two superconducting leads, any finite-temperature dI/dV that carries method= crashes. finite_T_didv's direct Keldysh branch forwards **kwargs, including method, to keldysh_didv and then to dc_current, which has no method parameter. didv_curve always injects method, so ht.didv_curve(energies,temp=T) on an SC-SC junction (or a superconducting LocalProbe) always fails, and so does ht.didv(temp=T,method='keldysh').

**Evidence.** Scripts <scratch>/sweep_transport/rbatch.py and rmethod.py, chain with add_swave(0.2) on both leads, set_coupling(0.3). ht.didv_curve([0.5],temp=0.05), ht.didv(energy=0.5,temp=0.05,method='keldysh') and ht.didv(energy=0.5,temp=0.05,method='smatrix') all raise 'TypeError: dc_current() got an unexpected keyword argument 'method'' within 0.0 s.

**Suggested fix.** Pop method in finite_T_didv before the Keldysh branch, and if it is 'smatrix' skip the direct Keldysh mode. Or have keldysh_didv drop method before calling dc_current.

## 20. bug, medium: `src/pyqula/topologytk/topologicalsector.py:82`

Status: fixed in 58f202ce.

operator_gap builds the matrix of the complex conjugate of the operator. w holds conjugated states as rows (occupied_states), so np.conjugate(w)@o@w.T is psi_i^T O psi_j^* = conj(<psi_i|O*|psi_j>), whose spectrum is that of P O* P, not P O P. get_representation, split_bott and the actual sector filter (filter_state) all use P O P. So split_chern's gap guard checks a different operator from the one the states are split by. sz and the mirror are real operators, so the shipped callers are not affected. Any complex Hermitian operator= (for example n.sigma with a y component) gets the wrong guard.

**Evidence.** Script <scratch>/sweep_topology-wannier/opgap.py and opgap3.py. Model: spinful honeycomb, Kane-Mele 0.1, Rashba 0.05, exchange [0.03,0.04,0.02], O=(sx+sy+sz)/sqrt(3), nk=12.
- operator_gap returns 0.5616027279934926.
- Direct min|eig(v^dag O v)| on the same mesh is 0.47739942301898386; min|eig(v^dag O* v)| is 0.561602727993492, which is what the code computes.
- split_chern(h, operator=O, nk=12, tol=0.5) returns 0.9999999999999993 instead of raising, although the true P O P gap 0.477 is below tol.

**Suggested fix.** m = w@o@np.conjugate(w).T, which is <psi_i|O|psi_j> for the conjugated rows w, or v=w.conj().T; m=v.conj().T@o@v. Add a test with a complex Hermitian operator such as (sx+sy+sz)/sqrt(3) on a model with an exchange field that has a y component.

## 21. bug, medium: `src/pyqula/sctk/pairing.py:216`

Status: fixed in fbeeec7e.

check_periodic_pairing measures the deviation relative to the largest pairing (tol*scale) and only returns early when scale is exactly 0. A pairing that vanishes by symmetry, but that exp(i L phi) leaves at the 1e-17 roundoff level, is therefore refused with a misleading 'the pairing breaks Fermi antisymmetry between unit cells ... differs by 0.0 (of a largest pairing 0.0)' ValueError. Two examples are dxy on the first shell of the square lattice or the chain (sin 2phi = 0) and nodal_fwave with nn=2 on the triangular or honeycomb lattice (cos 3phi = 0). This happens even on a zero-dimensional flake, where there are no other cells.

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/roundoff_pairing.py
Output:
  square dxy nn=1 largest pairing 4.90e-17 -> ValueError: the pairing breaks Fermi antisymmetry between unit cells, ...
  chain dxy nn=1 largest pairing 4.90e-17 -> ValueError: ...
  triangular nodal_fwave nn=2 largest pairing 2.82e-16 -> ValueError: ...
nodal_fwave.py: 'honeycomb flake nodal_fwave nn=2 ValueError ... site 16 of the cell and site 10 of the cell at R=(0, 0, 0) differs by 0.0 (of a largest pairing 0.0)', while chiral_fwave nn=2 on the same flake is ok.

**Suggested fix.** Use an absolute floor as well as the relative test: `if scale<=tol: return` (or compare dev against max(tol*scale, tol)). Optionally warn that the requested symmetry has zero amplitude on that shell. The same absolute floor belongs in check_fermi_antisymmetry for callables.

## 22. bug, medium: `src/pyqula/magnetism.py:135`

Status: fixed in 6185d743. The reference direction is normalized, so |exchange| = m on kagome and pyrochlore as on a bipartite lattice, for a number and a function. Breaking: results of kagome/pyrochlore scripts move (x1/0.577, x1/0.612).

h.add_antiferromagnetism(m) on a geometry with more than two sublattices goes through add_frustrated_antiferromagnetism. That routine uses -g.r[sublattice]*m, with g.r the unnormalized positions of a reference kagome or pyrochlore cell. The exchange field per site is therefore m*|r_ref| instead of m: m/sqrt(3) on the kagome lattice and 0.612*m on the pyrochlore. On a bipartite lattice the same call gives exactly m, so one amplitude means different exchange strengths depending on the lattice. The callable branch at line 133 has the same scaling.

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/frustrated.py
Output:
  honeycomb_lattice    sublattices 2, |exchange| per site for m=0.3: [0.3 0.3]
  kagome_lattice       sublattices 3, |exchange| per site for m=0.3: [0.1732 0.1732 0.1732]
  pyrochlore_lattice   sublattices 4, |exchange| per site for m=0.3: [0.1837 0.1837 0.1837 0.1837]
The reference kagome positions have norm 0.5774. future_development/bug_audit.md:464-475 records the frustrated routing but not the amplitude.

**Suggested fix.** Normalize the reference direction: v = g.r[int(ii)]/np.linalg.norm(g.r[int(ii)]), then ms.append(-v*m) (and -v*m(r) for a callable). The exchange magnitude then equals m, as on a bipartite lattice.

## 23. bug, medium: `src/pyqula/chitk/chiAB.py:146`

Status: fixed in dbf4c770.

chiAB_q silently drops an operator when only one of A, B is given. `if A is None or B is None: A = identity; B = A` replaces a given A (or B) with the identity, so get_chi/chiAB_q(A="sx") returns the charge response with no warning.

**Evidence.** Script: <scratch>/sweep_chi/repro1b.py, on a spinful chain with exchange (0,0,0.3), q=0.1, nk=20, mode=trace, w=0.2:
A=sx,B=sx : [-0.34061146+0.0209968j]
A=sx only : [-0.34033574+0.00971175j]
B=sx only : [-0.34033574+0.00971175j]
identity  : [-0.34033574+0.00971175j]

**Suggested fix.** Use the identity only when both A and B are None. When exactly one is given, either raise a ValueError naming both arguments (as _require_conserved_density at chiAB.py:347 already does on the Mermin path) or default the missing one to the given one (B=A).

## 24. bug, medium: `src/pyqula/chitk/rpa.py:161`

Status: fixed in 6e96f42d.

In chi_ops_RPA with mode_rpa="sequential", the comprehension `[[chi[i,j] for i in range(nop)] for j in range(nop)]` makes j the outer (row) index, so np.block puts <<A_i;B_j>> in block (j,i). The full response is block-transposed relative to the vectorized route, and therefore so is its RPA dressing. tests/chi/test_acceleration.py compares only np.trace(c).imag, which cannot see this.

**Evidence.** Script: <scratch>/sweep_chi/repro3b.py. Honeycomb (2 sites) with exchange (0,0,0.4), Rashba 0.3 and sublattice imbalance, at q=(0.13,0.05), V=None:
max|chi| 0.113
vectorized - sequential: 0.0699
vectorized - sequential, blocks swapped: 0.0
vectorized - sequential, full transpose: 0.0241
trace diff (what test_acceleration compares): 0.0

**Suggested fix.** Write `chi = [[chi[i,j,:,:] for j in range(nop)] for i in range(nop)]`, so that row block i is operator A_i. Extend test_acceleration to compare whole matrices on a model where chi_xy != chi_yx, for example exchange plus Rashba.

## 25. bug, medium: `src/pyqula/operators.py:329`

Status: fixed in df7d7b0b.

get_bulk (the 'bulk' and 'surface' operators, and bulk1d) reads r = h.geometry.r and then calls g.center(), which rebinds geometry.r to a new array. The 0d radial cut is therefore measured from the old, uncentred positions. The same call also moves the caller's geometry in place. Two consecutive calls on the same Hamiltonian give different operators, and the first call on an off-centre flake is wrong.

**Evidence.** pyslot.sh env PYTHONPATH=src python $S/batch4.py and $S/r_bulk.py. An 8x8 square flake with its centre at x=5:
get_bulk twice on the same Hamiltonian: weights 108.0 120.0 equal: False
centred flake 120.0 vs the same flake shifted 108.0; 'h.geometry moved by get_bulk: 5.0'

**Suggested fix.** Do not mutate h.geometry. Compute r = np.array(h.geometry.r); r = r - r.mean(axis=0) locally, and use that for the 0d radii (1d/2d are translation invariant already).

## 26. bug, medium: `src/pyqula/hamiltonians.py:1271`

Status: fixed in acdddbff. The default momentum is now 0.0 instead of [0.0].

h.get_1dh() crashes with its own default k=[0.0] (and with any one-element list) on a 2d Hamiltonian. kchain_NN passes k to geometry.bloch_phase, which in 2d does ka[0:2] on a one-element array and then a dot product with the two-component direction. Only a bare scalar k works.

**Evidence.** $S/batch1.txt and $S/batch2.txt (honeycomb, spinless):
h.get_1dh(k=0.2) -> ok (2,2)
h.get_1dh(k=[0.2]) -> ValueError shapes (2,) and (1,) not aligned
h.get_1dh() -> ValueError shapes (2,) and (1,) not aligned

**Suggested fix.** In get_1dh (or kchain), normalise k: k = np.atleast_1d(k); pad it to the dimensionality with the chain direction set to 0 (e.g. k3 = [k[0],0,0] in 2d), or change the default to k=0.0. Alternatively make bloch_phase pad short k vectors with zeros.

## 27. bug, medium: `src/pyqula/bsetk/solve.py:288`

Status: fixed in 6293e696.

get_direct_interaction crashes when nk is a numpy array or nkW/nk is a list. Any screened BSE hits this (screening='rpa'/'crpa' in BSE, exciton_bands, exciton_kdos_bands and exciton_structure_factor). `reuse = (nkW==nk)` becomes an array whose truth value is ambiguous, and `nkW%nk` fails on lists. This breaks the contract bug_audit_5 recorded: 'an nk given as a numpy array works wherever a list does'. The unscreened BSE accepts the same nk.

**Evidence.** Script <scratch>/sweep_bse/screen_nk.py (spinless gapped honeycomb, V1 plus a Vr tail, tda=True, screening='rpa'):
nk=6 int                   [1.46493425 1.46493425 2.12587013]
nk=np.array([6,6])         FAILED: ValueError The truth value of an array with more than one element is ambiguous.
nk=[6,6]                   [1.46493425 1.46493425 2.12587013]
nk=6, nkW=12               [1.46470252 ...]  (works)
nk=[6,6], nkW=[12,12]      FAILED: TypeError unsupported operand type(s) for %: 'list' and 'list'
nk=np.array([6,6]), nkW=12 FAILED: ValueError The truth value ... ambiguous
no screening, nk=np.array([6,6]) [1.48350313 ...]  (works)

**Suggested fix.** Normalize both values with kpointstk.kmesh.nk_per_direction(nk, dim) before comparing. Set reuse = (list(nkWs)==list(nks)), and run the multiple check per direction: all(w%n==0 and w>=n for w,n in zip(nkWs,nks)). bands.py:654 and spectral.py:_qpath_map pass nk the same way, so this one fix covers them. A test with nk=np.array([6,6]) and screening='rpa' would pin it.

## 28. bug, medium: `src/pyqula/bsetk/iterative.py:153`

Status: fixed in b9bf96a2.

solver='iterative' crashes on a rectangular k-mesh such as nk=[6,4], which get_kmesh supports and the dense solver handles. resonant_block always builds ConvolutionKernel first, to compare costs. Its _mesh_shape (convolution.py:165-170) accepts only n^dim meshes and raises, even when the low-rank factorization would be chosen and is exact on that mesh. For the same reason the default method='kpm' of exciton_kdos_bands and exciton_structure_factor refuses every rectangular mesh. The convolution itself works with a per-direction shape.

**Evidence.** rect_mesh.py, spinless gapped honeycomb, V1=0.5, tda=True:
nk [6, 4] dense [1.79565117 1.84350983 2.25191587 2.38239877]
nk [6, 4] iterative FAILED: ValueError the convolution apply needs the k-points of a regular n^2 mesh in the order of geometry.get_kmesh
nk [8, 8] iterative matches dense to 1.1e-15.
qpath_twice.py: KernelFactorization alone on nk=[6,4], Q=(0.1,0.05) gives eigenvalues equal to the dense ones to 1.3e-15. exciton_kdos_bands(nk=[6,4]) with method='kpm' FAILED with the same ValueError; method='dense' works.
rect_conv_patch.py: with _mesh_shape patched to return (6,4), ConvolutionKernel.to_dense() equals the factorization to 2.9e-17 (spinless) and 4.4e-16 (spinful, npair 96) at Q=(0.13,0.07). So the strict check, not the convolution, is what fails. No test in tests/bse asserts this refusal.

**Suggested fix.** In _mesh_shape, take the shape per direction, e.g. from a regular_mesh that returns (n1,...,ndim) and checks k_0 + idx/n per axis. The cyclic FFT convolution already works on any shape. Independently, resonant_block should catch a refusal from ConvolutionKernel (or check the mesh first) and fall back to KernelFactorization when the direct W is a real-space dict.

## 29. bug, medium: `src/pyqula/scftk/densitydensity.py:800`

Status: fixed in bcb1a484.

maxiter is never passed to the scipy solvers (solver="krylov", "anderson", "broyden1", "linear") of generic_densitydensity, so Vinteraction/hubbard/SzSz/SxSx/SySy run them with no limit you can set. bug_audit_3 #19 bounded the plain loop and broyden_mixing at maxiter=1000 but missed these four. scipy's own default (nonlin_solve: maxiter=None means 100*(x.size+1)) is effectively unbounded for a mean-field vector. If it is ever reached, scipy raises a raw NoConvergence instead of returning converged=False.

**Evidence.** Script: <scratch>/sweep_scf/maxit.py. It runs densitydensity.Vinteraction(honeycomb, U=3, filling=0.5, nk=6, mf='antiferro', maxiter=3, tol=1e-10) and counts density matrices through callback_dm. Output:
plain maxiter=3 -> density matrices computed: 4 converged False
broyden_mixing maxiter=3 -> density matrices computed: 6 converged False
linear maxiter=3 -> density matrices computed: 220 converged True
anderson maxiter=3 -> density matrices computed: 39 converged True
broyden1 maxiter=3 -> density matrices computed: 31 converged True
krylov maxiter=3 -> density matrices computed: 54 converged True
scipy.optimize._nonlin.nonlin_solve source: `if maxiter is None: ... maxiter = 100*(x.size+1)`. Lines 800/803/806/816 call newton_krylov/anderson/broyden1/linearmixing with only f_tol=maxerror. bug_audit_3.md #19 lists only the plain loop and broyden_mixing as fixed.

**Suggested fix.** Pass maxiter=maxiter to the four scipy calls when it is not None. Wrap them in try/except scipy.optimize.NoConvergence as e: x = e.args[0]. Then let the existing residual check set scf.converged=False, as the plain loop and broyden_mixing already do.

## 30. optimization, medium: `src/pyqula/densitymatrix.py:181`

Status: done in d650fe5b. With two or more directions the projector of each k is built once (full_dm_batch_vectorized) and the phases summed with tensordot; one direction keeps its kernel: 1.47x at 3 directions, 2.6x at 9, 6.1x at 25 (196 orbitals, 36 k), same to 1.2e-16; a BdG U+V1 loop 1.31x. Thread-independent (1, 2 and 4 threads).

When it gets ds, full_dm_accumulate runs one (n,n)@(n,n) product per hopping direction and per k-point: (conj(w)*occ*phase)@w.T. The phase is a scalar per k, so the k-resolved projector P_k can be built once per k-point and every direction becomes a cheap phase sum, dm_d = sum_k exp(2 pi i k.d) P_k. The dense branch of _accumulate_dm_batch (densitymatrix.py:268) has the same shape, one full_dm_batch_d_vectorized call per dense direction.

**Evidence.** Scripts: <scratch>/sweep_kpm-dos/dmdirs.py and dmdirs2.py.

Setup: spinful honeycomb 7x7 supercell, 196 orbitals, with Rashba and exchange; nk=6 (36 k-points); one pinned core; current and prototype timed in the same process.

The prototype is peigh_bloch, then full_dm_batch_vectorized giving P (nb,n,n), then np.tensordot(phases.T, P).

Results, current versus prototype:
- nd=1: 0.61 s vs 0.61 s (1.01x)
- nd=3: 0.82 s vs 0.63 s (1.32x)
- nd=9: 1.41 s vs 0.63 s (2.24x)
- nd=25: 2.93 s vs 0.63 s (4.62x)

The largest difference between the two results is 2e-16. Diagonalization alone takes about 0.5 s, so with several directions the contraction, not the eigh, is the cost.

Callers that pass ds:
- scftk/densitydensity.py:353, the Nambu/shell route of get_dm
- scftk/densitydensity.py:971
- scftk/kondolattice.py:364

bug_audit_8.md:84 already records "one n^3 matmul per k-point per direction" [...]

**Suggested fix.** In full_dm_accumulate's ds branch, compute contribs = full_dm_batch_vectorized(es_batch,vs_batch,delta) once per batch. Then set batch_total = np.tensordot(np.exp(2j*np.pi*kbatch@np.array(ds,float).T).T, contribs, axes=(1,0)) and keep the current per-direction kernel when len(ds)==1. Do the same in _accumulate_dm_batch for all dense directions together. The memory for P (nb,n,n) is already allocated today.

## 31. optimization, medium: `src/pyqula/ldos.py:41`

Status: done in f5530d3f. Moments averaged over k and summed over orbitals, one profile: 35x (10.28 s to 0.29 s, nk=5, spinful honeycomb), same to 1.6e-14.

dos_site_kpm (ldos.dos_site(mode="KPM")) calls kpm.ldos once per k-point and per spin/Nambu orbital. Each call builds a full Chebyshev profile on 5*npol energies, with npol of about 1850 at the default scale=10 and delta=0.01. The profile is linear in the moments, so averaging the moments over k and summing them over the orbitals first, then one profile, gives the same curve.

**Evidence.** Script: <scratch>/sweep_kpm-dos/dossite.py

Setup: spinful honeycomb with exchange, nk=5 (25 k-points), 300 energies, default delta and scale, one pinned core, same process.

Result: current 11.34 s, prototype 0.27 s, a 41.4x speedup. The largest difference is 1.6e-14, on a maximum value of 5.86.

The prototype sums kpm.moments_local_dos(hk(k)/scale, i=j, n=npol) over k and the orbitals, divides by nk, runs check_scale with bound=len(orbitals), then one generate_profile on the same 5*npol grid and the same interp1d.

Not recorded in future_development: sparse_kpm_mean_field.md:568 notes only that it is one recursion per site.

**Suggested fix.** Inside get(j), or better across all orbitals of the site, accumulate the moments over k and orbitals and call generate_profile once. kpm.ldos's per-call check_scale becomes one check_scale(mus, scale, bound=number of orbitals) on the sum.

## 32. optimization, medium: `src/pyqula/dos.py:398`

Status: done in 916b453e. Moments averaged over k in serial and pool branches, one moments_to_dos: 3.1x at nk=20, same to 1.6e-14.

dos_kpm (h.get_dos(mode="KPM")) builds one full profile per k-point through kpm.pdos -> tdos -> moments_to_dos -> generate_profile, then averages the profiles. With 2*npol of about 3700 moments by default, the profile dominates for small cells. Averaging the moments over k first and building one profile gives the same result.

**Evidence.** Script: <scratch>/sweep_kpm-dos/doskpm.py

Setup: spinful honeycomb with Rashba and exchange, 400 energies, nk=20 (400 k-points), random=False, delta=0.01, one pinned core.

The cProfile split: dos_kpm 6.10 s, of which generate_profile is 3.92 s (400 calls) and random_trace is 2.03 s.

The prototype draws the same random vectors in the same order: per k, kpm.random_trace(hk/scale, ntries=20, n=npol, fun=randomwf(n)) plus check_scale, then the mean of the moments, one kpm.moments_to_dos(x=energies), times norb. It takes 1.86 s, a 3.3x speedup, with a largest difference of 1.6e-14 on a DOS of up to 3.85.

Caveat: the current time was measured under cProfile and the prototype without it, so the ratio is somewhat flattering. The default nk=100 in 2D is 10^4 k-points, where the per-k profile costs about 100 s.

The prototype covered only operator=None, given energies, serial and random=False.

**Suggested fix.** Have f(k) return the moments, from kpm.random_trace with the projected generator as pdos builds it, and run check_scale per k. Average them over k, in the serial and the pcall branch, and call kpm.moments_to_dos(mus, scale=scale, ne=ne, ewindow=ewindow, x=energies) once. Keep the norm_dim factor and the projector path.

## 33. optimization, medium: `src/pyqula/transporttk/ldos.py:18`

Status: done in 7c29844c. gaussinv.diagonal_blocks gives every cell from one sweep per side; ht.get_ldos 4.7x at 5 cells, 14x at 20, 33x at 60, to 1.6e-15.

The junction LDOS (Heterostructure.get_ldos), and get_full_green(mode='central') with ic=None or an iterable ic, call get_full_green once per central cell. Each call recomputes both lead selfenergies, enlarge_hlist (including a deepcopy) and a full gauss_inverse sweep, so the cost is quadratic in the number of cells. One left recursive sweep and one right recursive sweep give every diagonal block in O(N) from a single gmatrix. This is not recorded in the code or in future_development/.

**Evidence.** Script <scratch>/sweep_transport/rldos.py, square_ribbon(20) leads, central [hc]*nc, delta=1e-3, E=0.3, one pinned core. nc=20: ht.get_ldos 0.128 s, two-sweep prototype 0.009 s (14.2x), max|diff| 2.5e-16. nc=60: 0.711 s against 0.018 s (38.5x), max|diff| 3.9e-16.

**Suggested fix.** Build the selfenergies and gmatrix once, as in fullgreen.get_full_green. Run a forward sweep gL_i=(M_ii - M_{i,i-1} gL_{i-1} M_{i-1,i})^-1 and the mirror backward sweep, then G_ii=(M_ii - Sigma^L_i - Sigma^R_i)^-1. Use it in transporttk/ldos.py and in the ic=None and iterable branches of get_full_green.

## 34. optimization, medium: `src/pyqula/topologytk/occstates.py:113`

Status: done in f85e01ca. get_representation is W A W^dag, disentangle_manifold a product with the eigenvectors and now returns (evals, states) for its two callers: get_chern_operator_sector 10x and the sign sector 20x at 36 orbitals, Chern numbers 1 to 1e-15. h.get_spin_chern no longer reaches this code (it goes through _sector_chern).

filter_state (and max_valence_states at line 172) builds the operator matrix in the occupied states through algebra.get_representation (algebra.py:145) and algebra.disentangle_manifold (algebra.py:123). Both are Python double loops over pairs of states, doing vi@A@vj and wf += iv*wfs[i]. These are the only callers of the two functions. Also, ls = get_representation(...) right after disentangle_manifold recomputes a matrix that is already diagonal, since its eigenvalues are the evals just computed. Inside h.get_spin_chern, get_representation alone took 9.3 s of 15.4 s.

**Evidence.** cProfile of h.get_spin_chern(nk=20) on a 16-orbital Kane-Mele+Rashba cell: algebra.get_representation 12800 calls, 9.27 s tottime; disentangle_manifold 2.66 s tottime; total 15.40 s. Script <scratch>/sweep_topology-wannier/spinchern_fast.py monkeypatches vectorized versions, measured in the same run:
- 16 orbitals: 14.23 s down to 2.16 s, spin Chern 1.0000000000000013 in both.
- 36 orbitals: 89.23 s down to 6.75 s, spin Chern 1.000000000000002 against 1.0.
- Representation difference on random data: 1e-14.

**Suggested fix.** get_representation: W=np.array(wfs); return W@A@W.conj().T.
disentangle_manifold: build ma the same way, evals,evecs=eigh(ma), return list(evecs.conj().T@W). Return evals as well, so that filter_state can use them instead of calling get_representation a second time.

## 35. optimization, medium: `src/pyqula/topology.py:430`

Status: done for mesh_chern in 2db4f321. berry_curvature_shared_corners diagonalizes each of the (n1+1)(n2+1) corners once (no wrap, so no H(k+G)=H(k) assumption) on the default mesh and automatic dk; a user kmesh or dk keeps the 4-corner route: 2.9x at 36 orbitals, 1.9x at 4, fluxes to 3e-15. The open get_berry_curvature_master part is in 186bd830: topologytk/berry.berry_curvature_distinct_corners keys the corners on the dk grid, diagonalizes each distinct one once and walks the plaquettes 256 at a time, dropping a corner's states after its last plaquette (at most 616 of 20200 corners alive at 36 orbitals), so it needs neither the dedupe of every state nor the wrap. 1.8-2.0x on a spinful 3x3 Haldane honeycomb (36 orbitals, nk=100, insulator and metal), 1.6x at 4 and 8 orbitals; curvature to 3e-11, Chern number to 1e-14, the same zeroed plaquettes. Momenta off the dk grid (a custom dk, a kpath, nsuper>1, reciprocal=False) keep berry_curvature_mesh. Open: the wrap mod G would halve the corners again on the hexagonal windows but needs every corner's states at once.

mesh_chern (the default h.get_chern path) diagonalizes the 4 corners of every plaquette separately: berry_curvature_mesh does 4*nk^2 eighs. With the default kmesh and dk=1/(2nk), the corners (i +- 1/2)/nk are shared by 4 plaquettes, so nk^2 diagonalizations give the same per-plaquette numbers. The same sharing applies to get_berry_curvature_master when the window is one reduced zone.

**Evidence.** Script <scratch>/sweep_topology-wannier/chern_shared2.py (outputs in chern_shared2.txt and chern_shared3.txt). The prototype diagonalizes the shifted corner mesh once with peigh_bloch and keeps berry_curvature's fallbacks (0 when the corner counts differ or are zero). Spinful Haldane on a 3x3 honeycomb supercell (36 orbitals), nk=30:
- Insulator: current berry_curvature_mesh 1.17 s against prototype 0.33 s. C = 2.000000000000 in both, max pointwise curvature difference 2.4e-12.
- Metal (onsite +1.0): 1.13 s against 0.33 s. C = 0.308044090349 in both, 215 zeroed plaquettes in both, max difference 2.3e-12.
- 4 orbitals: 0.09 s against 0.03 s.

**Suggested fix.** When kmesh is None and dk is the automatic 1/(2nk), build the corner mesh (np.arange(nk)-0.5)/nk along each axis and diagonalize it once with peigh_bloch. Then form the plaquette (i,j),(i+1,j),(i+1,j+1),(i,j+1) with periodic wrap. Keep the two zero fallbacks, so metals give the same numbers. Keep the current path for a user kmesh or a custom dk.

## 36. optimization, medium: `src/pyqula/statphystk/correlator.py:20`

Status: done in d72d9f91. shell_correlators, one cKDTree search with the same 1e-3 binning: same to 7e-18, 14x at 400 sites, 57x at 1600 (triangular).

get_nnc (used by LatticeGas.get_correlator and LatticeIsing.get_correlator) runs the numba double loop over every (site, replica site) pair once per neighbor shell: n_shells x N x 9N distance evaluations in 2d. A single KD-tree query of the pairs within the largest shell, followed by binning the pair distances into the shells with the same |d^2 - d_s^2| < 1e-3 rule, gives identical correlators about 60x faster at 1600 sites, and the cost becomes linear in N.

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/nnc.py
Output (triangular 40x40 = 1600 sites, n=20 shells, jit warmed first):
  sites 1600 current get_nnc: 11.43 s
  KD-tree prototype: 0.184 s
  max |difference| x 0.0 y 7.9e-18

**Suggested fix.** Compute deni/denj minus their means once. Query cKDTree(ri).query_ball_tree(cKDTree(rj), sqrt(d_max^2+delta)) once, form the pair arrays ii, jj and d2, then for each shell s use mask |d2-ds[s]^2|<delta and take sum(prod[mask])/count (prototype get_nnc_tree in nnc.py). The same idea applies to get_nnci_jit_v1.

## 37. optimization, medium: `src/pyqula/operatortk/spin.py:25`

Status: done in a55a7441. scipy.sparse.kron for get_sx/sy/sz, get_electron/hole/pairing, get_interface: same entries, 330-480x at 900 sites. get_electron on a normal Hamiltonian is now a sparse identity instead of a dense one.

The spin operators (get_sx/sy/sz) and the Nambu operators operators.get_electron, get_hole and get_pairing build an n x n Python list of None and pass it to scipy.sparse.bmat. That is quadratic in time and memory for an operator that is block diagonal. get_interface (operators.py:234) has the same pattern (by code reading only, not timed). These run on every get_vev('sz') and get_magnetization (three times), and vev_operator calls get_hole on every Nambu expectation value. The construction-path sweep in sparse_kpm_mean_field.md fixed this pattern in magnetism and superconductivity, but not here.

**Evidence.** pyslot.sh env PYTHONPATH=src python $S/t_blockdiag.py and $S/t_nambu.py (one core):
sites=900  get_sz 0.38s  kron 0.0006s  diff 0 | Nambu get_hole 0.46s
sites=2500 get_sz 2.65s  kron 0.0006s  diff 0 | Nambu get_hole 2.99s
sites=3600 get_sz 4.79s  kron 0.0007s  diff 0 | Nambu get_hole 6.03s  kron 0.0007s  diff 0
Nambu sites=900: get_electron 0.42s, get_pairing 0.42s, kron 0.0005s, all identical (diff 0).

**Suggested fix.** Use scipy.sparse.kron(identity(nsites), block, format=...) (or block_diag) for get_si (block sx/sy/sz, then build_eh), get_electron (proje), get_hole (projh), get_pairing (op) and get_interface (diag(fun(r_i)) kron identity(dind)). Return the same sparse format the callers receive today (bmat gives coo; some callers check types). Also, get_electron on a non-Nambu Hamiltonian returns a dense np.identity(n), which should be a sparse identity.

## 38. optimization, medium: `src/pyqula/htk/eigenvectors.py:107`

Status: done in 94f2a1a6. nlg.eigvalsh in the prange kernel, same ascending eigenvalues to 1e-12: 2.1x (400 of 40) to 3.5x (50 of 400). The thread-count tests were not run with more than one thread.

_peigvalsh_numba, the eigenvalue-only batched kernel behind peigvalsh/peigvalsh_bloch (31 call sites: bands, DOS, filling, Fermi surface...), calls nlg.eigh and throws away the eigenvectors. nlg.eigvalsh is supported by numba and gives the same eigenvalues 2 to 2.6x faster.

**Evidence.** pyslot.sh env PYTHONPATH=src python $S/t_eigvalsh.py (one thread):
nh=400 n=40   eigh-based 0.153s  eigvalsh 0.076s  2.01x  maxdiff 9.2e-14
nh=200 n=100  eigh-based 0.517s  eigvalsh 0.246s  2.10x  maxdiff 3.1e-13
nh=50  n=400  eigh-based 5.204s  eigvalsh 1.992s  2.61x  maxdiff 1.0e-12

**Suggested fix.** In _peigvalsh_numba replace `e,w = nlg.eigh(hks[i,:,:]); es[i,:] = e[:]` with `es[i,:] = nlg.eigvalsh(hks[i,:,:])` (prange kept).

## 39. optimization, medium: `src/pyqula/qutecipytk/globalpivot.py:62`

Status: done in 0af4250b. Left and right environments of each random point and one batched filltensor per site: 3.6x on the 43 finder calls of an SCF; 42 of 43 pivot lists identical, one differs on a near-tie at 6e-12, the SCF mean field bitwise identical. The same patch must reach the upstream qutecipy.

DefaultGlobalPivotFinder evaluates f and the full tensor-train chain once per (site, value) pair, in Python. That is O(L^2 chi^2 D) per random point plus about L*D Python calls into f. Left and right environments of the starting point and one batched filltensor call per site give the same pivots 5x faster. After the rrLU fix this step is about 30% of a qtci SCF iteration.

**Evidence.** Script <scratch>/sweep_quantics/gp_bench.py with the prototype gp_batched.py. Outputs: out_gp_compare.txt, out_gp_old.txt, out_gp_new.txt. Same SCF as the rrLU finding, with the fast rrLU kernel.
- compare mode runs both finders on the same random state in every call: 47 calls, 47 identical pivot lists. 1.25 s in the current finder against 0.24 s.
- end to end, seeded: 4.70 s against 3.77 s, max |intra difference| 0.0.

**Suggested fix.** This is vendored code, so the fix goes upstream with a re-vendor. Per random point:
- build lefts[p] = prod_{q<p} T_q[:,x_q,:] and rights[p] = prod_{q>=p} T_q[:,x_q,:];
- for each site, take the exact values with filltensor(dtype,f,localdims,[x[:p]],[x[p+1:]],1);
- predict with lefts[p] @ T_p @ rights[p+1];
- keep the strict > scan over v in the same order.
The prototype is in gp_batched.py.

## 40. optimization, medium: `src/pyqula/qtcitk/meshfields.py:141`

Status: done in 9cb02d44. ensure looks the points up first and runs np.unique only on the misses: 11x on the cache lookups, ensure from 8% to 3% of a qtci SCF, bitwise identical.

_MeshCache.ensure runs np.unique (a sort or hash of every requested index) on every batch evaluation of the TCI. Almost all batches are cache hits after the first sweep. A fast path that first tests self.slot[lin]<0 and runs unique only on the misses cuts the cache cost by about 3x, with identical results.

**Evidence.** Script <scratch>/sweep_quantics/ensure_bench.py, output out_ensure.txt. Same 3-iteration qtci SCF, in one process, alternating the two versions after a warm-up.
- ensure: 12081 calls taking 1.372 s cumulative, against 583 calls into the unique branch taking 0.377 s;
- _MeshCache.get: 1.597 s against 0.694 s;
- whole SCF: 6.32 s and 7.13 s against 5.45 s and 5.87 s;
- max |intra difference| 0.0.

**Suggested fix.** pyqula's own code. At the top of ensure:

    lin = np.asarray(lin,dtype=np.int64).ravel()
    miss = lin[self.slot[lin]<0]
    if len(miss)==0: return
    new = np.unique(miss)

The rest is unchanged.

## 41. optimization, medium: `src/pyqula/bsetk/solve.py:173`

Status: done in 222e3716. 2.1 to 2.7 times faster for a screened TDA at 576 pairs; under TDA b.Abar and b.B are now None.

With tda=True the dense solver still builds all three blocks A, Abar and B through build_blocks, but solve() and get_matrix() use only A. The two extra blocks are pure wasted work, plus two extra npair^2 arrays of memory. The waste is largest with screening, where each block is the numba direct_block loop. Separately, at Q=0 Abar is identical to A (elA is el, and W(-0)=W(0) is real), so the full problem builds it twice.

**Evidence.** tda_screened.py, honeycomb 2x2 supercell (16 spin-orbitals), U plus a Vr tail, nk=6, nv=nc=4, screening='rpa', Q=(0.1,0,0), one core: whole BSE(tda) 3.20 s; build_blocks(A,Abar,B) 2.82 s; A alone 0.93 s (identical, |A-A1|=0); eigh 0.27 s. Skipping Abar and B cuts the call from 3.2 to about 1.3 s.
tda_blocks.py, spinful honeycomb, U plus a Vr tail (nterm 500), nk=12, npair 576: three blocks 0.217 s against A only 0.050 s, out of 0.44 s for the whole BSE(tda). With U+V1 (nterm 40): 0.024 against 0.008 s out of 0.29 s, which is negligible.
The maintainer's 8-thread profile (bse_excitons.md ~1179) measured the full non-TDA problem, where the solve dominates; under TDA the solve is far cheaper, so the ladder build dominates.

**Suggested fix.** Give build_blocks a blocks=('A',) option, or let BSE.__init__ call KernelFactorization(...,block='A').to_dense() (or the direct_block path for A alone) when tda=True, and set self.Abar=self.B=None. In the full problem at Q=0 (pb.elA is pb.el), reuse Abar=A instead of building it again.

## 42. optimization, medium: `src/pyqula/bsetk/kernel.py:108`

Status: done in d5dcded0 with the precomputed factors (variant a): 2.2-3x for an RPA-screened W, 2.7x for onsite U, same to 5e-18. Variant (b) is in 0f6c78f4 as one matrix product per row k-point rather than per q, which needs no padding for the spinflip and metallic masks: kernel.direct_block_kpoints routes to direct_block_batched when the rows hold at least 8 pairs per k-point on average, else to the prange kernel. build_blocks on a screened spinful 2x2 honeycomb (nv=nc=4) 2.5-3.2x on one core (nk 6 and 8, TDA and not), the whole solve 1.1-1.3x; magnons 1.5-2.3x; blocks to 1e-16, energies to 3e-15. The 11x was against the kernel before d5dcded0. Padded per-q products fell to 1.0-1.5x with masked pairs. Open: measured on one core only; the batched route threads through BLAS alone, so with many numba threads it may lose to the prange kernel.

direct_block_jit, the ladder term for a tabulated (RPA-screened) W where nnz becomes norb^2, recomputes the 5-factor product conj(u1)u2 W conj(w1)w2 for every (m,n,t). Two equivalent forms are faster. (a) Precompute the pair factors L[m,t]=conj(u1[m,a_t])w2[m,b_t], R[n,t]=u2[n,a_t]conj(w1[n,b_t]) and Wv[q,t] once, so the prange inner loop does two multiplies: 3x on one core, and it stays a prange kernel, so the gain carries to N threads. (b) Group the pairs by k-point and do one batched matmul (L_ik*W_q)@R_jk^T per k-k' difference: 11x on one core. Both match the current kernel to 1e-17, the coupling block B included.

**Evidence.** direct_prange.py, one core, honeycomb 2x2 supercell spinful (norb 16), nv=nc=4, screening='rpa', nnz=256:
nk 6 npair 576: current prange kernel 0.66 s, precomputed-factor prange kernel 0.22 s (3.0x), |d| 7e-18
nk 8 npair 1024: 2.41 s against 0.72 s (3.3x), |d| 3.5e-18
direct_batched.py, same model: nk 6: numba loop 0.94 s, batched matmul 0.083 s (11.4x), |dA| 3.1e-17, |dB| 8.2e-18; nk 8: 2.86 s against 0.268 s (10.7x).
The batched timing is a one-core comparison against a threaded kernel run on one thread; its multi-thread gain was not measured. bse_excitons.md ~1179 says the ladder is about 10% of a full non-TDA screened solve at 8 threads, so the end-to-end gain is mainly for TDA (see the TDA finding) and for the 2x2-cell 22 s ladder of that table.

**Suggested fix.** Precompute L, R and Wv in direct_block (numpy) and pass them to a slimmer prange kernel, or add a batched path for meshes with the same number of pairs per k-point. In the batched path, group the (ik,jk) pairs of each q by an argsort of iqk rather than np.nonzero(iqk==iq) per q, which is O(nk^3). spinflip._channel_blocks uses the same kernel, but its masks give a different number of pairs per k-point, so it would keep the loop or pad.

## 43. optimization, medium: `src/pyqula/bsetk/interaction.py:213`

Status: done in ab590b8f. regular_mesh reads the points per direction and returns the shape; both maps take the modulo per direction: qdifference_map 408-490x and mesh_sum_index 276-478x on [24,12] and [36,18], a screened TDA BSE at [24,12] 19x, arrays identical. mesh_sum_index now sends a q off the mesh to the dictionary route, which raises.

regular_mesh recognizes only n^dim meshes (one n for every direction), so a rectangular mesh nk=[n1,n2] falls back to the O(nk^2) Python dictionary loops of qdifference_map (kernel.py:54) and mesh_sum_index (screening.py:313). The integer-index arithmetic already in both functions works unchanged with a per-direction shape. On such meshes the fallbacks dominate the screened BSE and every magnon call.

**Evidence.** rect_qdiff.py / rect_msi.py, honeycomb kmesh, one core:
nk [24,12]: qdifference_map dict path 1.564 s, per-direction prototype 0.0037 s (427x, same q for every pair); mesh_sum_index 0.780 s against 0.0033 s (237x, identical arrays)
nk [36,18]: qdifference_map 8.480 s against 0.0167 s (508x); mesh_sum_index 4.014 s against 0.0132 s (304x, identical)
rect_e2e.py (cProfile): screened BSE(tda) nk=[24,12], spinless honeycomb: 4.08 s total, of which 1.92 s in qdifference_map and 1.90 s in mesh_sum_index (93%). magnon_energies on the Neel honeycomb at nk=[24,12]: 2.56 s total, 1.90 s in qdifference_map (74%).

**Suggested fix.** Have regular_mesh try the per-direction shape too. The candidate shape can come from the distinct values of each fractional coordinate, checked with k_0 + idx/shape for idx = unravel_index(i, shape). Return (shape, dim), and use np.array(shape) in place of n in the modulo and ravel_multi_index calls of qdifference_map and mesh_sum_index. The same helper fixes convolution._mesh_shape (the rectangular-mesh crash finding).

## 44. optimization, medium: `src/pyqula/interactions/vijkl.py:43`

Status: done in f4466ed9. V = rho vs rho^T with rho_ij(a) = conj(w_i[a]) w_j[a], and the default Coulomb vs from the distance array (a user fv keeps the loop): 29x at N=73 numw=8, 160x at numw=16, 465x at N=130, same to 2.2e-15. get_vijkl_jit is replaced by get_vijkl.

get_vijkl_jit (h.project_interactions) evaluates V_ijkl = sum_ab vs[a,b] w_i*[a] w_j[a] w_k*[b] w_l[b] as an O(n^4 N^2) nested loop. It factorizes: rho_ij(a) = conj(w_i[a]) w_j[a], then V = rho @ vs @ rho^T, which is O(n^2 N^2 + n^4 N) with BLAS. The Python N^2 list comprehension that builds vs (line 24) also vectorizes for the default Coulomb fv.

**Evidence.** Script: <scratch>/sweep_scf/vijkl.py. It first checks correctness: Vijkl agrees with a brute-force einsum to 6.7e-16 on the 30-site triangular island of the existing test. Prototype: rho=(ws.conj()[:,None,:]*ws[None,:,:]).reshape(n*n,N); out=((rho@vs)@rho.T).reshape(n,n,n,n). Timings (one core, jit already compiled):
N=73 numw=8   jit 0.104s  factored 0.0004s  speedup 253x  maxdiff 1.4e-15
N=73 numw=16  jit 1.611s  factored 0.0025s  speedup 650x
N=130 numw=8  jit 0.310s  factored 0.0008s  speedup 406x
N=130 numw=16 jit 5.270s  factored 0.0047s  speedup 1124x  maxdiff 2.5e-15
Building vs: Python 0.034s, vectorized 0.0001s, identical.

**Suggested fix.** Replace get_vijkl_jit with the two-matmul factorization above (no numba needed). For the default fv, build vs from the pairwise distance array with np.where(d2<0.1, 0, 1/sqrt(d2)); keep the comprehension only for a user fv.

## 45. optimization, medium: `src/pyqula/conductivitytk/shg.py:399`

Status: done in 1176a3d6. kubo.flat_axes(h) (no lattice vector of a periodic direction and no intracell offset along the axis) and nonflat_components: shg_conductivity, nonlinear_response and injection_current return exact zeros for the components on a flat axis without computing them: 2.1x SHG grid, 3.3x third order, 2.3x rectified, 1.27x SHG triangle; differences 0. A call with every component pruned now returns zeros where it could raise inside the integration before. sigma2_length and sigma2_length_diagonal are not pruned.

With the default components=None, a planar 2D cell runs the second- and higher-order recursions for every z component, and all of them are exactly zero. shg_conductivity, nonlinear_conductivity (nonlinearkernel.py:486), sum_frequency_conductivity, and rectified_conductivity / shift_current (photocurrent.py:261) all default to every 3^(n+1) component. Since the vertex pruning landed (bug_audit_7, qtci_shg.md), the z derivatives are left as exact zeros and never built. But the jit kernels still do the full commutator matmuls and traces for every pair (b,c) and every triplet that involves z, so 19 of 27 components (65 of 81 at third order) are computed only to give 0.0.

**Evidence.** <scratch>/sweep_conductivity/bench_flat2.py and bench_flat3.py. Model: 2x2 honeycomb, spinful, Rashba plus exchange, n=16, 40 frequencies, one thread, interleaved runs. Times are best of 3 (bench_flat2) and best of 2 (bench_flat3).
- shg_conductivity grid, nk=20: 1.48 s with the 27 default components, 0.68 s with the 8 in-plane ones (2.2x).
- nonlinear_conductivity order=3, nk=12: 4.83 s with 81 components, 1.36 s with 16 (3.5x).
- rectified_conductivity, nk=20: 4.05 s against 1.68 s (2.4x).
- shg triangle, nk=24: 124.7 s against 99.1 s (1.26x).
Every z component was exactly 0.0, and the in-plane values matched the default call bit for bit (diff 0.0). On a buckled honeycomb (site B at z=0.3) the z components are genuinely nonzero: max |z comp| 0.053 against 0.114 in-plane (buckled.py).

**Suggested fix.** Before calling the kernel, drop every requested component that has an index on an axis where all bond vectors vanish. That is the `flat` set already computed in shg._eigenbasis_derivatives (`not np.any(d[:,a]!=0.)`). Run the recursion on the remaining components only and return exact zeros for the dropped ones. Key this on the bond vectors, not on h.dimensionality, because a buckled or bilayer 2D cell has real z components. nonlineardc._default_labels already restricts its own defaults to the periodic directions, which is a precedent.

## 46. optimization, medium: `src/pyqula/conductivitytk/kubo.py:401`

Status: done in 774eaee8. kubo._sigma_sum: a jit pass builds ratio*v^a_nm*v^b_mn once for the pairs with ratio != 0 on the active axes, then a contiguous frequency sum; _sigma_jit kept as the test reference, same to 1e-12. Kernel 2.0-2.4x at nw=100 (Haldane, 3x3 Rashba), whole call 1.25-1.9x; about 1.0-1.2x in 3D and at a few frequencies. The per-k memory budget of _slab_size went from 100 to 300 n^2 bytes.

_sigma_jit, the Kubo sum that dominates the grid optical conductivity, redoes all the frequency-independent work at every frequency. For every frequency it walks the whole (nk,n,n) mesh again, re-reads vs[ik,b,j,i] with a transposed stride, forms va*vb for 9 components, and does a complex division. One pass can instead precompute M[p,ab] = ratio*v^a_nm*v^b_mn, only for the pairs with ratio != 0 and only for the active Cartesian axes (4 of 9 components in a planar cell). The per-frequency loop then becomes a contiguous sum over p of M[p]/(w+i delta-dE[p]), with the resolvent in real arithmetic. On the 3x3 cell this kernel was about 90% of the whole call (5.7 s of 6.3 s at nw=200).

**Evidence.** <scratch>/sweep_conductivity/bench_sigma_final.py. Old and new were interleaved in one process, best of 5, on one thread.
- Spinful Haldane honeycomb, n=4, nk=120, nw=100: old 0.762 s, compressed 0.475 s (1.61x), compressed with real-arithmetic resolvent 0.378 s (2.02x). Relative error 3.2e-16.
- Spinful 3x3 honeycomb with Rashba and exchange, n=36, nk=24, nw=100: old 2.639 s, compressed 1.528 s (1.73x), compressed real 1.234 s (2.14x). Relative error 5.0e-16.

**Suggested fix.** In _sigma_grid's term(), work out the active axes, mask = ratio!=0, dEp = dE[mask], and Mp[:,c] = ratio[mask]*vs[:,a][mask]*swapaxes(vs,2,3)[:,b][mask] for each active (a,b). Then call a jit kernel that is prange over frequencies: x = w-dEp[p], inv = 1/(x*x+delta^2), acc[c] += (x*inv - 1j*delta*inv)*Mp[p,c]. Scatter the result back into the (nw,3,3) tensor. Memory per slab is about the same as now (npair*ncomp complex numbers, against 3*n^2 per k-point), and _slab_size still bounds it.

## 47. bug, low: `src/pyqula/ldos.py:824`

Status: fixed in a9899a9a. It now returns the per-site profile it writes; there are no callers.

ldos.ldos_finite crashes for every n>1 on a plain single-cell 1d Hamiltonian. It calls spatial_dos(h, dos) with the unit-cell h and a profile of the n-cell supercell, and full2profile raises a size mismatch. Past that, each eigenstate is weighted with |psi| instead of |psi|^2, so the profile is not the LDOS.

**Evidence.** Script: <scratch>/sweep_kpm-dos/ldosfinite.py

Spinless chain, n=10: ValueError from htk/matrixcomponent.full2profile, "the profile must have one entry per row of the intracell matrix".

The |psi| weighting was seen only with ldos.spatial_dos monkeypatched to the identity to get past the crash (batch1.py):
- ldos_finite/sum: [0.1423 0.0405 0.1308 0.0777 0.1087 ...]
- |psi|/sum: [0.1423 0.0405 0.1308 0.0777 0.1087 ...], identical
- |psi|^2: [0.1781 0.0144 0.1504 0.0531 0.1038 ...]

hopping_range.md:40 lists ldos_finite only as failing on a multicell Hamiltonian, which is a different failure. There are no callers in src, examples or tests.

**Suggested fix.** Use np.abs(f)**2. Resum the profile with h.geometry.supercell(n) and a supercell Hamiltonian, or reshape per cell before spatial_dos. Return odos.

## 48. bug, low: `src/pyqula/ldos.py:112`

Status: fixed in e821957e.

ldos.dos_site silently returns None for any mode other than "ED" or "KPM": the if/elif has no else branch. Every other string-selected option raises a ValueError that lists the accepted values, per error-conventions.

**Evidence.** Script: <scratch>/sweep_kpm-dos/batch2.py

ldos.dos_site(h, mode="bogus") returns None.

It is also case-sensitive: mode="kpm" returns None as well, where the rest of the package uses keywords.canonical.

**Suggested fix.** Keep a small registry {"ED": ..., "KPM": ...}, resolve the mode with keywords.canonical, and raise ValueError("unknown mode ...; dos_site accepts " + list of the registry) otherwise.

## 49. bug, low: `src/pyqula/dos.py:386`

Status: fixed in 17897041. There are no callers in src, examples, notebooks or tests.

dos.convolve broadens with half the requested width. It maps x to linspace(-1,1), a span of 2, but rescales delta by (max(x)-min(x)) instead of (max(x)-min(x))/2.

**Evidence.** Script: <scratch>/sweep_kpm-dos/batch1.py

A unit spike at x=0 on linspace(-5,5,1001) with delta=0.5 comes out with a measured HWHM of 0.245.

There are no callers in src or examples.

**Suggested fix.** Set d2 = 2*delta/(np.max(x)-np.min(x)), or build the kernel directly in physical units on x - x[len(x)//2].

## 50. bug, low: `src/pyqula/transporttk/didv.py:362`

Status: fixed in 3dd55987.

Two input crashes in the 2D junction sweeps. ht.kdidv(energies=[...]) with a plain list fails at energies*0.+k, because didv_kmap lacks the np.array cast that transporttk/kdos.py has. ht.get_dos() on a 2D junction with the default energies=None fails, because the 2D branch of transporttk/dos.get_dos (line 21) never sets the default that the 1D branch sets. The same 2D get_dos also averages over np.linspace(0,1,nk), which counts k=0 and k=1 twice; the effect is a bias of order 1/nk, not shown cleanly at small nk.

**Evidence.** Script <scratch>/sweep_transport/rbatch.py, square_lattice build(h,h). ht.kdidv(energies=[0.1,0.2],kpath=[0.1],write=False) raises 'TypeError: can't multiply sequence by non-int of type 'float''. ht.get_dos(write=False) raises 'TypeError: 'NoneType' object is not iterable'.

**Suggested fix.** Add energies = np.array(energies) in didv_kmap. Give the 2D get_dos the same default energies as the 1D branch, and use np.linspace(0,1,nk,endpoint=False) for the k average.

## 51. bug, low: `src/pyqula/wanniertk/wannierize.py:1596`

Status: fixed in 122c060a. auto_split_clusters with trial_vectors= or with a Nambu Hamiltonian raises NotImplementedError naming the combination, as the disentanglement case does; docstring and the wannierization skill say so.

auto_split_clusters=True is silently ignored when trial_vectors= is given, and when h.has_eh: the condition is `auto_split_clusters and not h.has_eh and not trial_vectors_given`. The docstring mentions neither exception. The neighbouring unsupported combination, disentanglement with auto_split_clusters, raises NotImplementedError naming it.

**Evidence.** Script <scratch>/sweep_topology-wannier/wsplit2.py puts a spy on _split_gapped_clusters. On a two-site chain, get_wannier_hamiltonian(bands=[0,1], nk=8, auto_split_clusters=True):
- default trial vectors: split attempted 1 time.
- the same call with trial_vectors=np.eye(2): split attempted 0 times, with no error and no warning.

**Suggested fix.** Raise NotImplementedError naming the combination, the way the disentanglement case does, for auto_split_clusters with trial_vectors= and for auto_split_clusters with has_eh. Or document that the option is skipped.

## 52. bug, low: `src/pyqula/topology.py:408`

Status: fixed in f11fee5a. berry_curvature and berry_curvature_mesh also take dk per direction.

h.get_chern(nk=[n1,n2]) crashes with a TypeError. klist.kmesh and the other observables take nk as one number or one per direction, but mesh_chern computes dk=1./float(2*nk) and normalizes by nk*nk with nk assumed scalar. chern_qtci (line 497) has the same issue.

**Evidence.** Script <scratch>/sweep_topology-wannier/nklist.py:
- h.get_chern(nk=12) gives 1.9999999999999993.
- h.get_chern(nk=[12,12]) raises TypeError: float() argument must be a string or a real number, not 'list'.
- nk=np.array([12,12]) raises TypeError: only 0-dimensional arrays can be converted to Python scalars.

**Suggested fix.** Resolve nk with klist's nk_per_direction. Then either accept a square mesh only and raise a ValueError naming the requirement, or use one dk per direction (plaquette sides 1/n1 and 1/n2) and normalize by n1*n2.

## 53. bug, low: `src/pyqula/specialhamiltoniantk/decorated.py:13`

Status: fixed in 465b1d0c.

decorated_triangular(mode=...) does not validate its string option. Any mode other than 'th' or 'tri' crashes with UnboundLocalError on 'pot' instead of a ValueError listing the accepted modes, which goes against the error conventions. It also prints g.a1 and g.a2 on every call (a leftover debug print at line 9).

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/decorated.py
Output:
  [1.5       0.8660254 0.       ] [0.         1.73205081 0.        ]
  UnboundLocalError : cannot access local variable 'pot' where it is not associated with a value

**Suggested fix.** Add `else: raise ValueError("unknown mode '"+str(mode)+"'; decorated_triangular accepts 'th' and 'tri'")` after the elif, and remove the print(g.a1,g.a2).

## 54. bug, low: `src/pyqula/chitk/rpa.py:140`

Status: fixed in 2d5671be.

chi_ops_RPA(h, pAs=..., pBs=..., V=..., q=...) without ops crashes. `nop = len(ops)` runs first, even though build_ops_projectors's docstring advertises passing pAs/pBs to chi_ops_RPA in place of ops. rpa_kernel_poles_ops accepts this call; chi_ops_RPA does not.

**Evidence.** Script: <scratch>/sweep_chi/repro3.py. Calling `pAs,pBs = rpa.build_ops_projectors(h, ops); rpa.chi_ops_RPA(h, pAs=pAs, pBs=pBs, V=None, q=[0.13,0,0], ...)` gives: G: TypeError object of type 'NoneType' has no len()

**Suggested fix.** Compute nop only inside the mode_rpa=="sequential" branch, which is the only place it is used. If ops is None there, raise a ValueError that names ops as required by the sequential mode.

## 55. bug, low: `src/pyqula/chi.py:108`

Status: fixed in 88b5196e. Both open parts are closed in 4aafba58: elementchi and elementchi_row take Fermi occupations at temp>0 (step at temp<=0), keeping the default temp=1e-7, so chargechi, chargechi_row and chargechi_reciprocal honour temp= (at 0.1 and 0.5 the old result missed a Fermi-Dirac Lindhard sum by 3e-3 and 6e-2); a level within about 1e-6 of the Fermi energy is now half filled. chargechi_reciprocal sorts the sites along x (keeping each site's orbitals together) before the transform, not by distance from site i, which is ill-defined for the two neighbours of the central site.

chargechi_reciprocal resolves the reference site i (default: the central site) but never passes it to chargechi_row, so the result is always that of site 0, whatever i is. Two more defects were found by reading the code and were not run. First, the interpolation `interp1d(xs,ic)(xs)` evaluates on the same points it was built on, so it is a no-op that never reorders the sites by their distance dx (dx is computed and unused). Second, the routine prints a debug line (line 119). Separately, chi.chargechi accepts temp= and ignores it: elementchi uses step occupations es<0. internal_consistency.md:361 records these old static routines as left at temp=1e-7, but not that the keyword is dropped.

**Evidence.** Scripts: <scratch>/sweep_chi/repro1.py (out1.txt) and repro2.py (out2.txt). On a 0D 12-site chain:
A: |chi(q)| for i=0 vs i=6, max diff = 0.0
A: the rows themselves differ by 1.3941383645126364
C: chargechi temp=1e-7 vs temp=1.0, max diff 0.0

**Suggested fix.** Pass i=i to chargechi_row. Interpolate from the sorted distances dx (interp1d(np.sort(dx), ic[np.argsort(dx)])(xs)) or drop the interpolation. Remove the print. Either use T in elementchi/elementchi_row (Fermi occupations) or remove temp from the signature.

## 56. bug, low: `src/pyqula/chitk/spinchi.py:228`

Status: fixed in 6ddd9119. A v not along +z is refused rather than the frame rotated.

spinchi_ladder accepts v= (documented by its signature as a direction) and silently ignores it: v is converted to an array and never used, so every v gives the S+/S- response about z.

**Evidence.** Script: <scratch>/sweep_chi/repro3.py. On a chain with exchange plus Rashba, RPA=False, q=0.13: H: spinchi_ladder v=z vs v=x, max diff 0.0

**Suggested fix.** Either build the ladder operators in the frame where v is z (rotate sx,sy,sz as localspinchi._frame does), or remove v and raise a ValueError for a v that is not along z.

## 57. bug, low: `src/pyqula/chitk/static.py:30`

Status: fixed in f977c684. The hand-written spin guard of chitk/chiAB.py (chiAB_matrix_ksum) followed in ddf81b92.

There are two spin guards that do not go through check.require_spin. First, static.szchi (static_sz_correlator) on a spinless Hamiltonian silently returns the charge correlator, with no /4 and no error; its siblings sxchi and sychi already raise there through rotate_spin.py:181 (require_spin). Second, chiAB.py:570, chiAB_matrix_ksum (ij_mode="accelerated"), has a hand-written guard `if not h.has_spin: raise NotImplementedError("Not implemented for spinless")`.

**Evidence.** Script: <scratch>/sweep_chi/repro2.py, on a 0D 6-site chain:
D: spinless szchi(0,0) = (0.25+0j)  chargechi(0,0) = (0.25+0j)
D: spinful szchi(0,0) = (0.125+0j)  chargechi(0,0) = (0.5+0j)
E: NotImplementedError Not implemented for spinless

**Suggested fix.** In szchi call check.require_spin(h, "the static Sz correlator") instead of the spinless fallback. In chiAB_matrix_ksum use check.require_spin(h, "the accelerated (ij_mode='accelerated') response") and give the Nambu guard a full message.

## 58. bug, low: `src/pyqula/hamiltonians.py:937`

Status: fixed in 32310796.

add_hopping_matrix (and add_kekule / add_chiral_kekule on periodic systems, which go through it) builds the extra term with get_hamiltonian's default sparsity rather than self.is_sparse. On a forced-sparse Hamiltonian below limits.densedimension, the merged MultiHopping holds a mix of csc_matrix and dense np.matrix blocks while is_sparse stays True.

**Evidence.** $S/batch3.txt: honeycomb 3x3, get_hamiltonian(is_sparse=True): before 'is_sparse True csc_matrix'; after add_kekule(0.1) 'is_sparse True matrix [matrix, matrix, matrix]'. $S/t_addhop.txt: types per key ['csc_matrix','matrix']; forwarding is_sparse=self.is_sparse gives csc everywhere, identical matrices (maxdiff 0), 0.61s -> 0.31s. get_bands still ran, so no crash was seen; the flag is simply wrong.

**Suggested fix.** Pass is_sparse=self.is_sparse to self.geometry.get_hamiltonian(...) in add_hopping_matrix (unless the caller gives it in kwargs).

## 59. bug, low: `src/pyqula/klist.py:42`

Status: fixed in ec43ae6a.

get_klist writes wrong BANDLINES.OUT indices from the fourth label on. It does kinds.append(nki+sum(kinds)), which adds the running sum of cumulative indices rather than the previous cumulative index. It has no caller inside the package (a public helper).

**Evidence.** $S/batch1.txt, honeycomb nk=50: ['G','K','M','G'] -> len(ks)-1 = 66 but BANDLINES gives '0 G, 23 K, 41 M, 89 G'. ['G','K','M',"K'",'G'] -> len 122, BANDLINES '... 98 K', 209 G'.

**Suggested fix.** kinds.append(kinds[-1]+nki).

## 60. bug, low: `src/pyqula/qtcitk/densitymatrix_qtci.py:277`

Status: fixed in 5e9fd7e0. dm_entries_qtci allocates the interpolated directions and their opposites and returns only the requested ones; both cases agree with the triangle to 1e-16.

dm_entries_qtci, and through it full_dm_qtci and get_dm_qtci, assumes that the set of directions is closed under d -> -d. _canonical_entries keeps min((d,i,j),(-d,j,i)), and the code then writes the conjugate into dm[-d], which is not allocated when neither -d nor the canonical entry is in the set. Two consequences:
- full_dm_qtci(h,[(0,0,0),(-1,0,0)]) raises KeyError (1,0,0);
- full_dm_qtci(h,[(0,0,0),(1,0,0)]) returns an extra key (-1,0,0) holding an all-zero matrix, whose true value has entries of 0.26. The triangle backend returns only the keys it was asked for.
The SCF path is safe: every scf.v checked (honeycomb, square and triangular with V1 and V2) is closed under -d.

**Evidence.** Script <scratch>/sweep_quantics/keyerr.py, output out_keyerr.txt, on a spinless honeycomb at nk=8:
- simplexdm.get_dm with [(0,0,0),(0,1,0)] returns those keys;
- full_dm_qtci with [(0,0,0),(1,0,0)] is 'ok' with keys [(-1,0,0),(0,0,0),(1,0,0)];
- full_dm_qtci with [(0,0,0),(-1,0,0)] fails with KeyError (1, 0, 0).
Script vkeys.py (out_vkeys.txt) prints |dm[(-1,0,0)]| returned: 0.0 against a true value of 0.26250242386755396, and the scf.v directions closed under -d: True for all three lattices.
With a symmetric ds, dmconv.py shows qtci equals the triangle to 1e-14 in every direction (and 3D in dm3d.py to 4e-15), so the transpose and conjugation convention is right.

**Suggested fix.** Allocate the working dict over the canonical directions and their negatives:

    canon = {e[0] for e in entries}
    work = canon | {tuple(-x for x in d) for d in canon}
    dm = {d: zeros for d in work}

Build `out` only over the directions of `needed`. get_dm_qtci still adds its placeholders for the directions of v.

## 61. bug, low: `src/pyqula/ultracelltk/observables.py:64`

Status: fixed in 22ddc8fa.

u.get_kdos_bands(mode=...) is case-sensitive, while h.get_kdos_bands takes the mode in any case. The ultracell stage-3 commits (025e7dff, eb3a3c40) were made in parallel with f983ef6e 'Read the formalism names in any case' and do not descend from it, so the sweep missed this selector. mode='kpm' and mode='ed' raise ValueError on the ultracell and work on h. The error-conventions skill asks that a mode= selector go through keywords.canonical.

**Evidence.** Script <scratch>/sweep_quantics/kdoscase.py, output out_kdoscase.txt:
- h.get_kdos_bands mode='kpm' ok;
- u.get_kdos_bands mode='kpm' ValueError: unknown mode 'kpm' of the unfolded spectral function of the ultracell; the accepted modes are 'ED', 'KPM';
- the same split for mode='ed'.
`git merge-base --is-ancestor f983ef6e 025e7dff` is false, as for eb3a3c40. The current behaviour is pinned by tests/ultracell/test_ultracell_harmonics.py:224-225, which asserts that mode="kpm" raises.

**Suggested fix.** Add `mode = keywords.canonical(mode,kdos_modes)` before the check at observables.py:64. Change test_ultracell_harmonics.py:224-225 to pass an unknown name, for example mode="foo", instead of "kpm".

## 62. bug, low: `src/pyqula/qtcitk/densitymatrix_qtci.py:213`

Status: fixed in 889c5357. densitymatrix_qtci.forget_search(), called by the SCF after band_energy_qtci (so the post-loop full_dm_qtci and band energy still reuse the record); get_fermi4filling_qtci drops an earlier record when it keeps nothing. A loop that raises midway keeps its record until the next qtci search.

The qtci Fermi search leaves its eigenpair cache in the module global _last_mesh after the mean field returns. The cache is never dropped; only the simplices are dropped after one call. The triangle backend's simplexdm._last_search is taken and cleared every iteration ('nothing is held past one iteration'). By reading, the only bound is simplexdm.max_memory_gb = 2 GB, checked against the size at search time, so a large 3D qtci SCF can leave up to about 2 GB alive after the call. Also, when a later search exceeds that cap, the stale record of an earlier Hamiltonian is not cleared.

**Evidence.** Script <scratch>/sweep_quantics/retain.py, output out_retain.txt. Spinful cubic lattice with Rashba, U=2, qtci at nk=16, 2 iterations. After get_mean_field_hamiltonian returned, densitymatrix_qtci._last_mesh still held 3276 eigenpairs (0.33 MB here). simplexdm._last_search after the same SCF with integration="triangle" is None. The size scales with the visited points times nb^2*16 B; the 2 GB bound comes from reading lines 211-215, not from a run.

**Suggested fix.** Clear _last_mesh when the record is used: in _energies, set `_last_mesh = None` after taking it, as simplexdm._take_search does. In get_fermi4filling_qtci, set `_last_mesh = None` when `keep` is False or the Bloch data is missing. Alternatively, the SCF loop in scftk/densitydensity.py could clear it after band_energy_qtci.

## 63. bug, low: `src/pyqula/scftk/densitydensity.py:695`

Status: fixed in 3e411855. A STOP file ends the loop with its current iterate and converged=False, so the public entry points raise MeanFieldConvergenceError; this covers the plain loop, the scipy solvers and broyden_mixing (through a private _ManualStop from fsol) and the KPM loop. A stopped loop writes no MF.pkl. The fs.rmfile("STOP") at the start is kept. Breaking: a STOP now raises. The legacy scftk/hubbard.py and coulomb.py loops were left alone: none of them runs at all (scftypes.hubbardscf raises NameError on get_udxc, hubbardscf_spinless refuses its own maxiter, coulombscf fails in Geometry.replicas), and the one example that names hubbardscf exits before calling it, so their STOP branch could not be reached. By the maintainer's decision they were deleted, with scftk/accelerate.py, on 29 November 2026; scftypes no longer exports hubbardscf, coulombscf or repulsive_hubbard, and examples/0d/scf runs the Hubbard mean field of h.get_mean_field_hamiltonian on a smaller island (576 sites).

A file named STOP in the working directory, created while the loop runs, sets scf.mf back to the incoming guess. The plain loop then sees diff=0 and returns converged=True on an unconverged iterate. This bypasses MeanFieldConvergenceError, and the energy is wrong. The KPM loop has the same branch (densitydensity_kpm.py:189); that one was read in the code, not run.

**Evidence.** Script: <scratch>/sweep_scf/guessfun.py. A callback_dm writes STOP on the 3rd density matrix of Vinteraction(honeycomb, U=3, filling=0.5, nk=6, mf='antiferro', tol=1e-10). Output:
with STOP after 3 dms: converged True iterations 2 E=-3.09152901 | reference converged True iterations 206 E=-1.68091604
No entry on STOP in future_development/.

**Suggested fix.** If the STOP mechanism is kept, make the loop break with scf.converged=False (a manual stop is not convergence) instead of setting scf.mf = mf0. Or remove the feature, together with the fs.rmfile("STOP") at line 640 that deletes a user's file of that name on every call.

## 64. bug, low: `src/pyqula/meanfield.py:317`

Status: fixed in 00f9e7b4 and 2fe21e9c. The signature default is now fun=None, with every mode keeping its old effective amplitude; these four modes refuse a function as fun.

guess(h, mode, fun=) silently ignores fun for mode="CDW"/"Charge density wave" (always the +-1 sublattice), "random"/"Fully random", "randomXY"/"XY" (always unit moments) and "dimerization". Only the other builders scale with fun.

**Evidence.** Script: <scratch>/sweep_scf/guessfun.py. Same np.random seed before each call, fun=0.1 against fun=10:
guess CDW           identical matrices = True
guess random        identical matrices = True
guess randomXY      identical matrices = True
guess dimerization  identical matrices = True
guess ferro         identical matrices = False
The causes are at lines 319 (add_onsite(h.geometry.sublattice)), 256 (m/|m|) and 272 (np.random.random - 0.5, no fun). _guess_dimerization forwards fun to the random builder, which drops it.

**Suggested fix.** Multiply by fun in _guess_CDW (fun*sublattice), _guess_randomXY (fun*m/|m|) and _guess_random (fun*(random matrix)). Alternatively document that these modes take no amplitude. Either way, check whether a test pins the current magnitudes.

## 65. bug, low: `src/pyqula/scftk/mfconstrains.py:143`

Status: fixed in 6ea0716b.

The magnetic constraints ("no_magnetism", "no_inplane_magnetism", "no_offplane_magnetism") on a spinless Hamiltonian raise a generic NotImplementedError that names neither the constraint nor the missing spin. _no_normal_term (line 179) hand-writes its Nambu guard. Both should go through check.require_spin / check.require_nambu, as remove_net_moment already does at line 175 (error-conventions skill).

**Evidence.** Script: <scratch>/sweep_scf/guards.py. Output:
no_magnetism on spinless -> NotImplementedError: this Hilbert space is not implemented in the mean-field constrain
(the same for no_inplane_magnetism and no_offplane_magnetism)
no_normal_term on spinless -> ValueError: constrain 'no_normal_term' only makes sense ... has_eh=False
check.require_spin would say -> ValueError: the constrain 'no_magnetism' needs a spinful Hamiltonian; call h.turn_spinful() first, or build it with g.get_hamiltonian(has_spin=True)

**Suggested fix.** Call check.require_spin(h, "the constrain '<name>'") in remove_magnetism / remove_inplane_magnetism / remove_offplane_magnetism, and check.require_nambu(h, "the constrain 'no_normal_term'") in _no_normal_term. Keep the NotImplementedError only for a Hilbert space that is genuinely unbuilt.

## 66. bug, low: `src/pyqula/conductivity.py:1244`

Status: fixed in abcc4135.

dielectric_function picks the KPM branch with the raw string kwargs.get("integration","grid"), without keywords.canonical. integration="KPM" (any case other than "kpm") therefore takes the band branch, which calls optical_conductivity with intraband=False. optical_conductivity does canonicalize the name, sends the call to KPM, and the KPM path raises because it cannot split the two channels. With return_error=True the same call raises "return_error is only for integration='kpm'". optical_conductivity itself accepts "KPM".

**Evidence.** <scratch>/sweep_conductivity/diel_case.py, output in diel_case.txt:
- optical_conductivity(integration='KPM') returns [2.9e-06-0.0248j, 1.8e-05-0.0592j].
- dielectric_function(integration='kpm') returns [3.989+0.00035j, 4.568+0.0011j].
- dielectric_function(integration='KPM') raises NotImplementedError: the KPM conductivity does not separate the intraband and interband channels, since it never builds the eigenstates...
- dielectric_function(integration='KPM', return_error=True) raises ValueError: return_error is only for integration='kpm'...

**Suggested fix.** At the top of dielectric_function, canonicalize the name once with integration = keywords.canonical(kwargs.get("integration","grid"), get_integration_names()), store it back in kwargs["integration"], and branch on that value.

## 67. bug, low: `src/pyqula/conductivitytk/kubosimplex.py:126`

Status: fixed in 48d63292.

A Hamiltonian whose velocity vanishes along every axis crashes in the triangle and KPM integrations instead of returning sigma=0. An atomic-limit crystal, with onsite terms only and no hopping, is the case; the grid integration handles it and returns zeros. Triangle: no axis is active, so W has size 0, wmax=np.zeros(0), and np.max(wmax) in _prune raises ValueError (zero-size array to reduction operation maximum). KPM: _Operators.dirs is empty, so nd=0 and _block_size (kpmkubo.py:371) divides memory*1e9 by per=0, raising ZeroDivisionError. The same ZeroDivisionError comes out of kpmkubo.dc_conductivity.

**Evidence.** <scratch>/sweep_conductivity/edge3.py, output in edge3.txt. Model: chain supercell(2) with tij=0 and a staggered onsite of ±0.5.
- integration='grid' returns [0,0,0].
- integration='triangle' raises ValueError: zero-size array to reduction operation maximum which has no identity (kubosimplex.py:126, _prune).
- integration='kpm' raises ZeroDivisionError: float division by zero (kpmkubo.py:372, _block_size).
- kpmkubo.dc_conductivity raises the same ZeroDivisionError.
A one-band chain with hopping works on every path, so the trigger is specifically that no Cartesian axis is active.

**Suggested fix.** In _prune, use max(np.max(wmax) if wmax.size else 0., 1e-300), or return early with zero pairs when W.size==0. Check that sigma_triangle and sigma_qtci then return a zero tensor. In kpmkubo, when st.dirs is empty, return zeros (or raise a ValueError saying that no Cartesian direction carries a current) before calling _vector_moments, in optical_conductivity, dc_conductivity and sum_rule_weight.

## 68. optimization, low: `src/pyqula/kpm.py:300`

Status: done in 37855612. full_trace_A chunks at _TRACE_CHUNK: peak memory 1728 MB to 806 MB at nd=6000, same time, same to 4e-14.

kpm.full_trace_A still builds the full dense nd x nd block of site vectors, from a Python list, plus A@vs, so its memory is quadratic in the dimension. full_trace was changed to chunk at _TRACE_CHUNK entries for exactly this reason (2.6 TB at 4e5 orbitals).

**Evidence.** Script: <scratch>/sweep_kpm-dos/ftA.py (tracemalloc peak, chain, identity A).

| nd | full_trace | full_trace_A |
|---|---|---|
| 3000 | 217 MB | 432 MB |
| 6000 | 537 MB | 1728 MB |

full_trace_A is about 3 x 16 nd^2 bytes and grows as nd^2. That full_trace stays capped rests on reading its _TRACE_CHUNK loop. At nd=4e4 full_trace_A would need about 77 GB. Its only callers are tests.

**Suggested fix.** Use the same chunked loop as full_trace: blocks of at most _TRACE_CHUNK//nd site vectors through get_moments_A_batch, summing the moments.

## 69. optimization, low: `src/pyqula/transporttk/smatrix.py:106`

Status: done in 70976131. gaussinv.corner_blocks takes the corners from two mirror sweeps (a single sweep lost accuracy on an ill-conditioned lead): 1.34x at 60 cells, 1.02-1.09x at 0-5 cells, and closer to the brute-force inversion than the four calls (2e-14 against 1.8e-7).

get_smatrix takes G11, G1N, GN1 and GNN from four independent gauss_inverse calls, each a full forward and backward sweep over all blocks. One forward sweep that carries gL_i, G^L_{1,i}, G^L_{i,1} and (A^-1)_11 gives all four corner blocks. Note that the get_smatrix docstring already records this as a follow-up, though future_development/ does not.

**Evidence.** Scripts <scratch>/sweep_transport/rsm2.py and rgf.py. Ribbon of width 20, 60 central cells, delta=1e-6, five energies, one core. get_smatrix takes 0.0569 s per energy now and 0.0364 s with the one-sweep corner blocks (1.56x end to end); max|S_old-S_new| = 1.6e-15. A profile (rsm.py) puts gauss_inverse at 43% of didv. A shallow instead of deep copy in enlarge_hlist gains only 0.0569 to 0.0553 s. The prototype agrees with a dense inverse to 6e-17, and gauss_inverse itself is correct for mixed block sizes and all (i,j) (max error 2.8e-16).

**Suggested fix.** Add an algebratk.gaussinv.corner_blocks(m) returning (G11,G1N,GN1,GNN) from one forward recursion and use it in get_smatrix. The same helper serves landauer's single G_N1.

## 70. optimization, low: `src/pyqula/sctk/fastdeltaud.py:52`

Status: done in 40d81ab8. hopping2deltaud keeps csr hoppings, updn_block from a sparse mask with two krons: bit-identical, 2.7x at 512 sites, 30x at 2048.

hopping2deltaud, whose docstring says it 'can be fast for very large systems', still converts every hopping of T to a dense n x n array (algebra.todense) and scans it with np.nonzero in updn_block. That is O(n^2) time and memory per lattice vector, even when H and T are sparse. bug_audit_8 replaced the earlier Python double loop but kept the dense matrices. Keeping the hoppings sparse (a mask from abs(mud).maximum(abs(mdu))>=tol, then kron with the two 2x2 projectors) gives a bit-identical result 23x faster at 2048 sites. Nothing in the package calls this routine (only tests), hence the low severity.

**Evidence.** Command: <scratch>/pyslot.sh env PYTHONPATH=/home/joselado/Documents/programs/pyqula/src python <scratch>/sweep_models/deltaud_sparse.py
Output (honeycomb 32x32 = 2048 sites, sparse H and T):
  current hopping2deltaud: 1.40 s
  sparse prototype:        0.06 s
  same keys True
  max |difference| 0.0

**Suggested fix.** Keep td[R] as csr_matrix instead of todense. Write updn_block for sparse input: keep = (abs(mud).maximum(abs(mdu))>=tol); mud,mdu = mud.multiply(keep), mdu.multiply(keep); return kron(mud,[[1,0],[0,0]]) + kron(mdu,[[0,0],[0,1]]). Use a sparse zero for the missing directions (prototype in deltaud_sparse.py). The test test_updn_block_is_the_double_loop_over_the_pairs should still pass with dense input converted to csr.

## 71. optimization, low: `src/pyqula/hamiltonians.py:1262`

Status: done in cfaaa9b4. spectrum.site_ev, the row sums of A*dm then full2profile, one dm for the three spin components: get_magnetization 2.1x at 512 sites (1.8x at 288), bit-identical; get_vev alone about 1.4x, not resolved against the noise.

get_vev and get_magnetization (line 1220) build one N x N sparse projector per site, multiply each by the operator, and spectrum.ev then computes np.trace(dmt@op) per site. Each of those is a dense-times-sparse product that allocates an N x N array. The site profile is just full2profile of the row sums of A.multiply(dm), which is O(nnz). The overhead is about 30% on top of the diagonalisation, growing as N^2.

**Evidence.** $S/t_vev.txt, 0d honeycomb with Rashba+Zeeman, nk=1: sites=512 full_dm 3.44s, get_vev('sy') 4.57s, prototype 3.14s (max diff 0); sites=288 0.42 / 0.70 / 0.46 s; get_magnetization 6.44 s at 512 sites. get_vev('sy') also agrees with an explicit eigenvector sum to 1.7e-16 ($S/batch5.txt), so no transpose problem.

**Suggested fix.** For an operator with a matrix: A = vev_operator(h,op).get_matrix(); dm = full_dm(h,...); return h.full2profile(np.asarray(csr_matrix(A).multiply(dm).sum(axis=1)).ravel()).real, and the same for the three components in get_magnetization.

## 72. optimization, low: `src/pyqula/bsetk/spectral.py:317`

Status: done in 5ca9aff5. 1.5 to 1.9 times faster over 3 q-points at 576 pairs.

With energies=None, _qpath_map builds the full solver at every q-point twice: once for the bounds of the energy window and once for the probe. For method='dense' that is two complete BSE diagonalizations, eigenvectors included, per q-point. The docstring of exciton_structure_factor mentions this, but nothing requires it: the solver objects of the bounds pass can be kept and reused, or the bounds pass can use energies only.

**Evidence.** qpath_twice2.py, spinful gapped honeycomb, U=1, V1=0.5, nk=12 (npair 576), 3 q-points, method='dense', one core: energies=None 1.71 s, energies given 0.85 s (2.0x). Spinless at nk=12 (qpath_twice.py): dense 0.12 against 0.05 s; kpm 0.54 against 0.43 s.

**Suggested fix.** Keep the list of solver objects from the bounds pass and pass them to the probe loop. Memory is one set of eigenvectors or one ConvolutionKernel per q, so cache only while their total size stays bounded. Alternatively, for method='dense', compute the bounds pass from an energies-only BSE (see the energies-only finding).

## 73. optimization, low: `src/pyqula/scftk/densitydensity.py:335`

Status: done in c50a9fa6. Each direction once on the dense ed route: 1.12-1.20x on a BdG 64-orbital loop, below the 1.3x bar but landed as it only removes duplicated work.

On every path that reaches the dense branch of _get_dm_ed (BdG Vinteraction/hubbard/SzSz, BdG VJinteraction through get_dm, an Embedding), ds = [(0,0,0)] + list(v) lists (0,0,0) twice, because v always holds (0,0,0). So full_dm_accumulate builds the onsite direction twice in every SCF iteration. _get_dm_triangle already removes the duplicate.

**Evidence.** Script: <scratch>/sweep_scf/dupds.py. On a 4x4 square BdG supercell (n=64), nk=8, U-only v, the ds requested is [(0, 0, 0), (0, 0, 0)]. Isolated h.get_density_matrix: duplicated 0.070/0.071 s, deduplicated 0.063/0.063 s, identical result (about 10%). The whole Vinteraction(U=-2, filling 0.3, nk=8, 111 iterations) loop took 10.59/10.41 s original and 9.00/9.87 s deduplicated, with the same energy. That spread is about the size of the effect, so only the isolated call is a clean measurement.

**Suggested fix.** ds = [(0,0,0)] + [d for d in v if tuple(d)!=(0,0,0)], as _get_dm_triangle does.

## 74. optimization, low: `src/pyqula/scftk/spinspin.py:907`

Status: dropped. 1.2-1.6x per call at n=36-200, none at 800, but 1.1x in a realistic VJinteraction loop (3x3 honeycomb, U+Vr+J1), below the 1.3x bar.

_block_rotate (applied to every direction of the dm and of the mean field, for each active x/y exchange channel, every iteration) uses two einsum(..., optimize=True) calls. At small n the einsum_path search dominates its cost. Writing the 2x2 rotation out on the four spin slices is 1.5-2.3x faster for n=36-200, with the same result to 1e-15. The gain disappears by n=800.

**Evidence.** Scripts: <scratch>/sweep_scf/brot.py (kernel) and <scratch>/sweep_scf/brot_loop.py (loop). Kernel: n=36 82.5 -> 55.5 us, n=200 822 -> 352 us, n=800 13449 -> 12456 us. Loop: VJinteraction on a 3x3 honeycomb (n=36) with U, Vr (rcut=6, 17 directions), J1=0.2, nk=2, 40 iterations, three repeats without cProfile: current 0.527/0.524/0.527 s, prototype 0.481/0.480/0.480 s (about 9%). Max |H diff| 7e-15. In a profile of the same scenario _block_rotate was 35% of the time, mostly einsum_path.

**Suggested fix.** Keep the sparse branch and the np.asarray coercion. For dense m, form a = rot[0,0]*m4[:,0]+rot[0,1]*m4[:,1] and b = rot[1,0]*m4[:,0]+rot[1,1]*m4[:,1], then the four output slices against rot.conj(). Or keep einsum with a path precomputed once.

## 75. optimization, low: `src/pyqula/conductivity.py:1262`

Status: done in dbfcaeff and 75ef9ce2. kubo.optical_conductivity_parts returns both channels from one diagonalization and rotation on the grid (triangle and qtci still one after the other); dielectric_function uses it: 1.6-2.1x at 19 frequencies, same to 1e-12.

In the band modes, dielectric_function calls optical_conductivity twice, once with intraband=False and once with interband=False. Each call diagonalizes and rotates the velocities on the whole mesh again, although the two channels differ only in the occupation weights (_response_weights). A single pass through kubo._bands_and_velocities, followed by the two weight/sum calls, gives the same tensor.

**Evidence.** <scratch>/sweep_conductivity/bench_diel.py. Model: 8x8 honeycomb supercell, n=128, nk=12, 19 frequencies, one thread, best of 3. The current dielectric_function takes 6.13 s. A prototype that diagonalizes once and calls _response_weights/_sigma_jit for each channel takes 4.02 s (1.5x), with max relative difference 3.2e-15. One plain optical_conductivity call takes 3.77 s.

**Suggested fix.** Give kubo a helper that returns the interband and intraband sums from one diagonalization, for example _sigma_grid returning both parts from one _mesh_sum, where term() returns the two _sigma_jit results stacked. Use it in dielectric_function for the band integrations, at least for integration='grid'. The triangle and qtci paths could share their field construction the same way.

## 76. optimization, low: `src/pyqula/conductivitytk/kubo.py:352`

Status: dropped. Measured 1.27x on _bands_and_velocities, 1.12-1.21x on drude_weight, about 1.0x on optical_conductivity once 46 is in (spinful 4x4 Rashba honeycomb, n=64), below the 1.3x bar. The change (skip the axes where jac[:,a] and dr[a] vanish) is two small edits.

_bands_and_velocities builds and rotates all three Cartesian velocity operators, wc@v@wb, which is two batched n^3 matmuls per axis. On a planar 2D cell v_z is identically zero, because jac[:,z]=0 and dr[z]=0, so a third of the rotation cost produces zeros. The same skip applies wherever this function is used: the grid optical conductivity, drude_weight, and the triangle and qtci fields.

**Evidence.** <scratch>/sweep_conductivity/bench_rot.py. Model: spinful 4x4 honeycomb with Rashba, n=64, nk=24, one thread. _bands_and_velocities takes 1.11 s now and 0.87 s when only the axes with nonzero jac[:,a] or dr[a] are built and rotated (1.28x), with identical output (max|dv| 0, max|de| 0). drude_weight goes from 1.45 s to 1.24 s (1.17x), diff 0.0.

**Suggested fix.** Work out act = [a for a in range(3) if np.any(jac[:,a]!=0) or np.any(dr[a]!=0)] once in _setup. In _bands_and_velocities and _velocities_batch, build and rotate only those axes and leave the others at zero.

## 77. bug, high: `src/pyqula/embeddingtk/kappa.py:36`

Status: fixed in 5e1b972d. The T of the call also never reached get_kappa_ratio, which used its own default of 1e-2, so results move for any other T. The s-wave chain now gives 1.10657, the value of LocalProbe.get_kappa, and a normal chain 1. Found on 29 November 2026 after the sweep, while repairing finding 1.

`Embedding.get_kappa` returns exactly 1 for the ratio of the superconducting to the normal
thermal conductance, whatever the state. `DualLocalProbe` makes its normal probe as a copy of
the superconducting one and calls `remove_pairing` on it, but the sample Green's function of
both copies is the lambda `lp.H.get_gf = lambda **kw: Hc.get_gf(...)` bound to the
superconducting embedding `Hc`. A deep copy keeps a reference to a function, and
`remove_pairing` changes the matrices of the probe, not what that lambda reads, so the
"normal" probe sees the superconducting sample.

**Evidence.** An s-wave chain ($\Delta=0.3$), `Embedding(h, m=h.copy())`, `get_kappa(T=0.02,
delta=1e-3)`: the ratio is `[1.]`, while `LocalProbe(h, T=0.02, delta=1e-3).get_kappa()` on
the same pristine chain gives 1.107.

**Suggested fix.** Build a second, normal embedding before the probes are made: the pristine
Hamiltonian with `remove_pairing()`, and the defect matrix `m` with its electron-hole blocks
set to zero (or `m` rebuilt from the defective Hamiltonian with its pairing removed when one
is at hand), and give the normal probe a `get_gf` bound to that embedding. A test: the ratio
of a normal chain is 1, and that of a gapped superconductor at a temperature far below the
gap is not, and agrees with `LocalProbe.get_kappa` when the embedding has no defect.

## 78. bug, medium: `src/pyqula/embedding.py` (`Embedding.get_gf` with `nsuper>1`)

Status: fixed in f93dba51. greentk/supercell.py decimates the unit cell as nsuper=1 does and propagates G_{m,0}=(g T^dag)^m G_00 over the supercell, on the nsuper=1 k-mesh in 2D; the local Green's function no longer depends on nsuper (and in 1D not on nk). get_kappa(nsuper=2) gives LocalProbe's 1.1066; cheaper per energy (square nsuper=19 2.06 s to 0.71 s). gf_mode is now honoured for nsuper>1 ("full" keeps the k-sum on the unit-cell mesh). Breaking: every nsuper>1 result moves (the guide's chain at nk=400 gave G00 -0.055-0.399i, now -0.506i). The fallback for hoppings beyond the next cell is replaced in cccd4e3b: the supercell of q cells along the chain (q the hopping range) is decimated and the unit-cell blocks read off it, on the fallback's own k-mesh so default results do not move (to 1e-15 at error=1e-10): 2.4x (honeycomb 4th neighbours 5x5) to 11.6x (spinful 5x5), 0.9-1.8x at nsuper 2-3 (0.15-0.25 s per call either way). The 2D k-mesh error at small delta stays open, measured: with the default nk=100 the local G of a square metal is up to 11% off at delta=1e-2 and 59% at 1e-3 (honeycomb 13% and 220% at E=1; a gapped s-wave 1e-6). A default nk tied to delta needs over 6400 points at 1e-3 (12 s per energy); gf_mode="adaptive" is 1e-5 to 1e-3 off on metals but converges falsely on smooth integrands (2e-2 just outside the band) and depends on nsuper at 1e-4, so neither became the default; an adaptive Simpson from 32 panels (worst 3.2e-4, 1.2-5x the cost) is a proposal. Users pass nk (about 400 at delta=1e-2). By the maintainer's decision the same day, gf_mode="adaptive" starts its adaptive Simpson rule from 32 panels (integration.integrate_matrix_panels, 3187db78), for nsuper=1 and in the supercell route: the old rule compared 3 and 5 points and stopped early on a smooth integrand. Against error=1e-8 the worst G00 error went from 2.1e-2 to 3.2e-4 (honeycomb near the Dirac point), 5e-6 above the band of the square (was 2.1e-2), 1.6e-4 in an s-wave gap, at 1.3-4.1x the cost of nk=100 (10x for honeycomb at E=1, delta=1e-3, where nk=100 is off by 2.2). Every 2D caller of the adaptive mode moves by 1e-5 to 7e-4, and up to 2e-2 where the old rule stopped early (h.get_gf, get_dos(mode="Green"), 2D transport leads, embedding.dos_impurity); the default gf_mode of Embedding stays "renormalization". And the long-hopping route sums on the unit-cell mesh (d0881985), so its local block equals nsuper=1 to 1e-14 (it differed by 7e-2 to 4e-1 at nk=100), 4-7x faster; its results move to those of nsuper=1 at the same nk. Found with it and fixed in 8d48ae60: Embedding.ldos/dos swallowed the old e= keyword in **kwargs and ran at E=0, which is what the README YSR examples passed; e= now raises a TypeError naming energy=. Found on 29 November 2026 while repairing finding 77, and reproduced by the repairing agent of the fix before it changed anything.

Closed by a second decision of the maintainer the same day (c4a81cf6): the default gf_mode of a 2D Embedding is "adaptive" (1D keeps the exact decimation, 3D the tetrahedra), and a mode that sums over a mesh takes nk=None, resolved as nk = max(100, ceil(8/eta)) with eta = |Im(energy)+delta| the distance to the real axis, so the lower contour of the density matrix (delta<0) and its points far from the axis resolve correctly; an nk passed by the caller is used as it is. Measured against adaptive at error=1e-9, relative to the largest entry of G00, on the spinful square metal at E=1 and E=3.9, the honeycomb metal at E=0.1 and E=1 and the s-wave honeycomb at E=0.05: the default adaptive is 7e-6 to 1.7e-4 off on the metals at delta=1e-1, 1e-2 and 1e-3 (2e-6 in the gap), at 0.08-0.2 s per energy (0.7 s for honeycomb at E=1, delta=1e-3); the body of c4a81cf6 says 4e-5 to 2e-4, which is loose. The renormalization mesh converges as exp(-a nk delta): at nk*delta=4 the worst was 1.3e-2, 4.0e-3 and 1.8e-3 (delta=1e-1, 1e-2, 1e-3), at nk*delta=8 9.4e-4, 2.9e-4 and 9.2e-5 (square at E=1 worst every time), so c=8 holds 1e-3; nk=8000 costs 5-8 s per energy at delta=1e-3. The nk x nk mesh of gf_mode="full" converges slower, 3.6e-3 at delta=5e-2 and 1.8e-3 at 1e-2 for nk=8/delta (17 s per energy at 1e-2), measured on the spinless square at E=1 only; it takes the same rule. dos_impurity resolves nk the same way for "renormalization" and "full", and keeps nk=50 for the tetrahedra and for use_generator, whose nk^2 eigenvectors are all kept and which was not measured. The rule assumes hoppings of order one; there is no ceiling, so gf_mode="renormalization" at the delta=1e-6 of LocalProbe would take 8e6 points. 3D was measured and left: the tetrahedra on cubic (E=1) and diamond (E=0.5) change by the same 3e-4 to 1e-3 from nk=80 to 160 at delta=1e-2 and 1e-3, an nk^-2 error with no delta in it, so nk stays 100 there. Costs of the new default against the old calls, in CPU time (process_time) after a warm-up call, each twice, on a core shared with other jobs so that wall times were 3-8x larger and not comparable: the README vacancy LDOS (honeycomb, nsuper=19, delta=1e-2) 1.46 s against 1.48 s at nk=400, the README YSR LDOS (nsuper=19, delta=1e-3) 1.47 s against 1.47 s, where the k-integral is a small part of the call; a 2D get_didv of one site (square s-wave, delta=1e-2) 0.09 s against 0.07 s at nk=100, get_kappa 0.23 s against 0.18 s; the density matrix of the pristine spinful honeycomb 6.7 s against 5.6 s at nk=100 and 1.05 s at nk=20, which hubbardscf(eb, nk=20) used to pass and which the adaptive mode no longer reads (the two 2e-4 apart). So examples/2d/embedding_scf, which passes nk=20, converges in the same 63 iterations as before (last change 9.4e-6 against 9.3e-6) but takes 1064 s of wall time where the old mode took 148 s (72 s CPU), about 7x. The in-gap energy search of the README YSR took 14 s in wall time with adaptive, and 158 s with renormalization at the delta-tied mesh, whose broadening there is 4e-3. Adaptive at very small delta is slow at a van Hove energy: honeycomb at E=1 takes 3.7, 22 and 68 s (wall time on the shared core) at delta=1e-4, 1e-5 and 1e-6, which a 2D get_didv or get_kappa reaches at the default delta=1e-6 of LocalProbe; elsewhere 0.1-2.8 s. Every 2D Embedding result moves: against the old nk=100 by what that mesh was off (up to 2.2 relative, honeycomb at E=1 and delta=1e-3), against a converged mesh by under 1e-3 (the README vacancy LDOS 8e-4 from nk=400). tests/embedding/test_embedding_default_mesh.py checks the default against the converged integral at delta=1e-2 and 1e-3, the rule, the contour energies and that an explicit nk is used; two tests whose invariant is the shared mesh of nsuper=1 and the supercell now set gf_mode="renormalization" and nk, and hold to round-off as before.

The maintainer then decided the two questions this left (eceaa2b8, 695f8813). An explicit nk does not switch a 2D embedding back to the mesh: "adaptive" stays the default, and the nk the default mode ignored is dropped from the README vacancy and YSR examples and their scripts (nk=400), examples/embedding/honeycomb_supercell (nk=100), examples/2d/embedding_scf (hubbardscf(mb, nk=20)) and the 2D tests of the operator LDOS, the energy sweeps and the supercell onsite matrix, whose numbers do not change. And the density-matrix contour of a 2D embedding in the default mode integrates embedding.ContourGreen, the decimation on a mesh nk = min(50, max(20, ceil(8/eta))) with eta = |Im z + delta|; no nk of the caller is read there, since the mean-field loops always pass one (nk=8 by default). The contour points reach eta = |delta| at the end of the contour at the Fermi energy, so the uncapped rule is bounded by 8/|delta|, 800 at the default delta=1e-2 and 8000 at 1e-3; of 84 to 100 points, 14 have eta<0.08 at delta=1e-2 and 32 at 1e-3, and they carry a small arc of the contour, which is the reason for the cap. Against adaptive at error=1e-9, spinful honeycomb at the default eps=1e-4 of the contour (whose own error is 5e-6, from eps=1e-6), max |dm - dm_ref|, CPU per density matrix: pristine at delta=1e-2, nk=20 everywhere 2.1e-4 in 1.06 s, floor 20 and cap 50 2.7e-5 in 1.6 s, cap 100 4.4e-6 in 2.6 s, cap 200 6.8e-7 in 2.8 s, uncapped 1.7e-7 in 5.1 s (floor 100 uncapped 2.8e-9 in 8.1 s), adaptive at error=1e-3 2.4e-7 in 6.7 s; with an antiferromagnetic cell (0.5) the same within 10%; pristine at delta=1e-3, cap 50 3.6e-5, cap 100 8.7e-6, at the same cost. Floor 20 and cap 50 were taken, at the tolerance of the contour. examples/2d/embedding_scf, now without nk, converges in the same 63 iterations in 103 s CPU, against 71 s with the old nk=20 and 446 s with the adaptive contour; its state is nonmagnetic (moment 3e-5) and agrees with the adaptive one to 1e-7 and with the old one to 7e-7, and its density matrix is 2.7e-5 from the reference one of the same state (old 2.1e-4, adaptive 2.4e-7). At U=6, where a local moment forms, the loop converges in 101 iterations to a moment 0.65495 in 178 s CPU (old nk=20: 0.65431, 127 s); the reference density matrix of that state gives 0.65499, 2.0e-5 off (old 1.6e-4, its moment 3e-4 off). The real-energy Green's functions stay adaptive, and gf_mode="renormalization" still integrates the contour on the nk of the caller. tests/embedding/test_embedding_default_mesh.py checks the bounds of the mesh, the density matrix against the adaptive one to 1e-4 and that an nk of the caller is not read in the default mode and is in "renormalization".

With `nsuper>1` the Green's function of the embedding sums over k with the default `nk=100`,
which at a small broadening is far too coarse: for a plain metallic chain at `delta=1e-3`
the local element is about $-20i$ instead of $-0.5i$, roughly $2/(n_k\delta)$. So
`Embedding.get_kappa(nsuper=2)` on the s-wave chain gives 1.124 where `nsuper=1` and
`LocalProbe.get_kappa` give 1.107.

**Suggested fix.** Tie the default k-mesh of the supercell sum to the broadening (a few
$W/\delta$ points), or compute the supercell Green's function from the same surface
recursion as `nsuper=1`. A test: the local Green's function of a pristine chain does not
depend on `nsuper`.

## The second repair pass, 29 November 2026

In the afternoon, eight agents in separate worktrees took every entry still open, each group
on its own files, and one commit per finding was cherry-picked to master. The maintainer
decided finding 22 (normalize the frustrated antiferromagnet). The other calls were taken
the conservative way: the bulk before the surface in 14, a manual STOP is not convergence
in 63, a refusal in 51. An optimization landed only if it measured at least 1.3x on a
realistic case, one core against the unchanged tree. Every entry above now has a status. The whole
suite passed on master after the pass (4965 tests), the four thread-count tests with
NUMBA_NUM_THREADS=4 on one pinned core.

### Changes a user sees

- `h.add_antiferromagnetism(m)` on kagome and pyrochlore gives an exchange field of
  magnitude m, not 0.577 m and 0.612 m (22). Results of those scripts move.
- `dos.bulkandsurface` returns (energies, bulk, surface), and `DOS_BULK_SURFACE.OUT` has its
  columns in that order. The two DOS were swapped before (14).
- A STOP file stops a mean-field loop as not converged, so the public routines raise
  `MeanFieldConvergenceError` (63).
- `Embedding` with `nsuper>1` gives a different, now correct, Green's function, and `gf_mode`
  is honoured there (78).
- New refusals: `auto_split_clusters` with `trial_vectors=` or a Nambu Hamiltonian (51),
  and a callable pairing `mode=` with keywords it does not use (2).
- `operators.get_electron` on a normal Hamiltonian is a sparse identity (37).
- A nonlinear conductivity whose every component lies along an axis with no bond returns
  zeros without computing, where it could raise inside the integration before (45).

### Decisions on the optimizations

- 76 and 74 were dropped: they measured 1.0 to 1.2x in their real callers.
- 73 was kept below the bar (1.12 to 1.2x) because it only removes duplicated work.
- 9 is 13 to 15x at 128 pairs but slower on a tiny basis (0.75x on a 12-pair chain), and
  the GPU ratios in `documentation/gpu_porting_plan.md` were measured against the old
  kernel.
- 12 and 39 change the vendored `qutecipytk`. The same patches have to reach the
  upstream qutecipy before the next re-vendor, or it undoes them. The provenance note in
  `qutecipytk/__init__.py` lists them.

### Still open

Nothing from the list that stood here; see the third pass below for what each
item became and what is left of it.

## The third pass (29 November 2026)

The items above that the second pass left open were taken up the same day, five
of them by one agent each in a worktree of its own, one core each, cherry-picked to
master one commit per finding. The same bar held: an optimization lands at 1.3x on a
realistic case, one core against the unchanged tree.

- 4: in fef54a90, and the brute-mode supercell in 8021791d (see its status).
- 6: in 6dd5ff0a, a 2 GB ceiling on the BKT cache.
- 35: in 186bd830, distinct corners in get_berry_curvature_master, 1.6-2.0x.
- 42: in 0f6c78f4, the direct block as one product per k-point, 2.5-3.2x on one core.
- 55: in 4aafba58, temp= honoured and the sites ordered along x.
- 63: the legacy loops could not run at all; deleted by the maintainer's decision.
- 78: in cccd4e3b, the supercell chain for long hoppings; the 2D k-mesh error at
  small delta is measured and left with users passing nk (see its status).
- The flaky qtt test: f01a6f7e seeds Python's random in solve_qtt with seed=, as
  numpy's already was, and gives the caller's state back. At nk=65536 ndiag is 7694
  for seed=0 every time, and 8074, 8182 and 7943 for seed=1 to 3, so the bound is
  nk/4 instead of nk/8.
- Found on the way, 8d48ae60: Embedding.ldos/dos swallowed the old e= keyword
  (energy= since 2022) in **kwargs and ran at E=0; it now raises a TypeError naming
  energy=. The README examples of a magnetic impurity passed e=, so their maps were
  at E=0. The vacancy and single-YSR figures were regenerated at nk=400 (5f8d6264);
  the YSR parity-switching section of the README was removed (4231e7e8).

Five of the defects the section below names without filing were fixed, each
reproduced first. Not taken: the absolute 1e-6 drop of
multihopping.multiply_hopping_dict, Geometry.__radd__, the 'line of band touchings'
error of superfluid_weight_decomposition on a 3x3 honeycomb supercell (a documented
limit), and the items whose text the section cuts with [...]. The first two were
closed later the same day (see "Closed in the evening of 29 November 2026").

- magnetism.compute_magnetization returns a real mz (0f3fd0f2).
- chitk/pmrkky.rkky_atom runs (8795408a): the guard read h for hin, and a dead loop
  over range(no/2) is gone. Its value, the unnormalised n(-delta)-n(+delta), is kept,
  and it matches second-order perturbation theory over 2 delta to 5e-8.
- The quantics BSE takes nk per direction when every entry is the same, and refuses
  unequal ones with a ValueError, through oracle.quantics_nk (ea4abe93, 0f6ae9c7). A
  rectangular quantics mesh is not built.
- kondotk/thermal.theta (e0283f93): the large-x tail is 1-(x-1)e^{-x}, not
  1-(x+1)e^{-x} (5% relative off on the negative side, about 1e-17 absolute), and the
  Taylor term near zero is x^3/180, not x^3/360 (2.7e-15 absolute at the switch). The
  commit body says both are below 1e-16; only the tail is. No kernel moves beyond
  1.1e-16. The closed form lost about 1.3e-12 just above its 1e-4 switch; closed in
  fb0e206e, see below.
- dos1d_ewindow, dos2d_ewindow (use_green=False) and surface2bulk sample a periodic
  mesh, endpoint=False (ce028966). Their O(1/nk) bias is gone, so their results move
  at that order: each doubling of nk now shrinks the change by 20, 28 and 580 times,
  against 2 before.

### Changes a user sees, third pass

- `Embedding.ldos`, `get_ldos`, `dos` and `get_dos` refuse `e=` with a TypeError
  naming `energy=`; before, they ran at energy 0.
- `dos1d_ewindow`, `dos2d_ewindow` (use_green=False) and `surface2bulk` move at
  O(1/nk), since k=0 is no longer counted twice.
- `chi.chargechi` and its row and reciprocal forms honour `temp=`; a level at the
  Fermi energy is half filled; `chargechi_reciprocal` orders the sites along x.
- `get_sublattice` colours a cell whose parts are bonded only across the boundary
  consistently, and colours a site bonded only to the next cells, where it raised.
- `magnetism.compute_magnetization` returns a real mz; the quantics BSE takes
  `nk=[n,n]`.
- The adaptive 2D Green's function (`gmode="adaptive"`, `gf_mode="adaptive"`)
  moves by 1e-5 to 7e-4, and by up to 2e-2 where it used to stop early.
- An embedding with `nsuper>1` and hoppings beyond the next cell gives the
  nsuper=1 local Green's function at the same nk.
- A 2D `Embedding` integrates its Green's function adaptively by default, and an
  `nk=` passed to it is read only with `gf_mode="renormalization"` or `"full"`,
  whose default mesh is now 8/delta points, at least 100 (78, c4a81cf6). Every 2D
  embedding result moves. Its density matrix, and so the mean-field loop over it,
  is integrated on a mesh of 20 to 50 points tied to the distance to the real axis
  and reads no `nk=` in the default mode (eceaa2b8).
- `h.get_bkt_temperature` takes `memory=`, in GB.
- The README section on the YSR parity switching, `images/YSR.png` and
  `examples/readme_examples/YSR/` are removed; the vacancy and single-YSR figures are
  regenerated.

### Still open after the third pass

- 35: the wrap mod G, which would halve the corners again on the hexagonal windows,
  needs every corner's occupied states at once.
- 42: measured on one core only. The batched route threads through BLAS alone, so at
  many numba threads it may lose to the prange kernel; a run at N threads decides it.
- 78: closed in c4a81cf6, the 2D embedding is adaptive by default and its mesh,
  where one is used, is tied to delta; its density-matrix contour takes a capped
  mesh tied to the distance to the real axis (eceaa2b8), and the dead nk of the
  README and examples is gone (695f8813). Left: the real-axis rule of
  "renormalization" and "full" has no ceiling and no bandwidth scaling, and
  `embedding.bulk_and_surface` keeps its fixed k-path of nk=100.
- 6 (smaller): _band_basis_quantities called ops.B(k) several times per k-point.
  This was already done in f58a2f87, which computes Bk once; the line above was stale.

### Closed in the evening of 29 November 2026

Three of the defects that the third pass did not take, fixed on master with a test each:

- `Geometry.__radd__` called `sum_geometries`, which geometry.py never imports, so
  `v + g` raised NameError, and numpy added the geometry to each entry of v first.
  numpy now defers to `__radd__`, a shift commutes, and the 0 that `sum()` starts
  from is the identity (25b6ac95).
- `multihopping.multiply_hopping_dict` dropped every product block below an absolute
  1e-6. The cutoff is now 1e-13 relative to the largest entries of the two factors
  times their inner dimension, so `(1e-4*h)*(1e-4*h)` is `1e-8*(h*h)` (de79d3e3).
- `kondotk/thermal.theta` lost up to 1.3e-12 just above its 1e-4 switch. Up to
  |x| = 1, sinh x - x is now summed as its power series over 4 sinh^2(x/2): within
  2.2e-16 of a 50-digit mpmath reference on the whole axis, antisymmetric and
  monotone (fb0e206e).

## What the agents did not cover

- I did not review these:
- the kernels at the top of dostk/simplexdos.py (lines 1-400) and dmtk/simplexdm.py (lines 1-520)
- kpmtk/kpmjax.py, kpmtk/pairmomentsjax.py and dmtk/fulldmjax.py beyond reading, since nothing ran on a GPU
- ldostk/atomicmultildos.py, read but not run
- densitymatrix.restricted_dm and kpmtk/density.py, read only; kpmtk/density.py has no callers

dos1d_ewindow, dos2d_ewindow and surface2bulk sample linspace(0,1,nk) with both endpoints, so k=0 is counted twice. My run used an under-resolved mesh and does not isolate that effect (an O(1/nk) bias), so it is not [...]
- I read and probed only part of keldyshtk/: the top of current.py, the AAA and qtci builders, and dc_current and iv_curve, about 600 of roughly 3000 lines. I did not read keldyshtk/boundary.py, current_jax.py, floquet.py or quadrature.py, the jitted RGF chain kernels in current.py, or keldysh.py. Also unread: transporttk/kappa_jax.py, the second half of transporttk/kappa.py (generate_HT and the finite-temperature kappa path), the second half of aaatk/selfenergy_aaa.py, transporttk/kdos.py and sdos.py beyond a skim, and green.py's file-I/O helpers. One more defect seen but not reported: [...]
- Not reviewed, or only skimmed:
- wanniertk/wannierize.py lines 1-800 (trial-vector selection, particle-hole and point-group enforcement, _smooth_degenerate_gauge) and the vendored wanniertk/wannierpy/ engine. Only _build_overlaps, the Fourier and Wigner-Seitz code and the get_wannier_hamiltonian body were read; every keyword in the signature was checked to be used.
- symmetrytk/pointgroup.py lines 1-230. symmetrytk/localsymmetry.py (experimental jax code) was read but not run.
- topologytk/symmetryeigenvalues.py beyond symmetry_eigenvalues; nestedwilson.py beyond _occupied_grid, [...]
- I checked the following but did not report them as findings: (a) magnetism.compute_magnetization returns a complex mz array, because in `/2..real` (magnetism.py:151) the .real binds to the literal 2. It is only referenced in comments. (b) superfluid_weight_decomposition raises the 'line of band touchings' ValueError at Gamma for a 3x3 honeycomb supercell (the folded K and K' cones), so it raises on every default mesh of that supercell. This is a documented limit and I did not dig further. (c) kondotk/thermal.theta uses the tail 1-(x+1)e^{-x} where the asymptotic form is 1-(x-1)e^{-x}. The [...]
- Not opened: chitk/simplexchi.py, chitk/kernelchern.py beyond a grep, chitk/responsewinding.py, chitk/chijax.py beyond its header, and chitk/pairchijax.py beyond a grep. None of the GPU/jax paths were run.

Read but not run: the Mermin branch of chiAB, qpi.py, epsilon.py, pmchi.py and pmrkky.py. In pmrkky.py, rkky_atom references h before it is assigned and would raise NameError, but it has no caller. In epsilon.py, epsilonk_2d_jit wraps the y index with %nx, which is harmless because the mesh is square.

Checked and found consistent:
- kpmchi with A != B (recursion moments against [...]
- I only skimmed geometrytk/lattices.py and geometrytk/write.py, and did not read paralleltk/slurmbackend.py, paralleltk/clustercommon.py, htk/eigenvectorsjax.py or the tail of operatortk/inplane_valley.py (get_inplane_valley onward). I read geometry supercell1d but did not exercise it; the top-level supercell.py and multicell.py are outside my area and I did not audit them. Low-value items I verified but left out of the list: (1) multihopping.multiply_hopping_dict drops product blocks below an absolute 1e-6, so (1e-4*h)*(1e-4*h) comes out empty ($S/batch1.txt); (2) Geometry.__radd__ raises [...]
- qutecipytk was covered only as far as the qtci mean-field hot path reaches: rrlu, the global pivot finder and tci2. Not reviewed: tci1.py, contraction.py, conversion.py, tensortrain/cache.py and core.py beyond evaluate, aca.py, quantics/grid.py, and the pure-Python rrlu fallback. Also not done:
- add_global_pivots/pushunique, which is quadratic in the number of pivots, was not timed.
- qtcitk/selfenergy_qtci.py numerics were not run. Its nearest-grid-point evaluation and its zeroing of an entry that vanishes at the five seed energies were read only.
- The qtci density matrix was checked [...]
- Not reached or only read:
- bsetk/qtt.py and bsetk/oracle.py: read only. The oracle's int(nk) means a list or array nk gives a raw TypeError; this was not run.
- bsetk/chebyshevjax.py, bsetk/screeningjax.py and every GPU path: not run.
- spinflip.check_su2_interaction, bsetk/topology.py (exciton and magnon Chern numbers) and bsetk/thermalhall.py: read, not run.
- exciton_bands, magnon_bands_tdhf and mode_chern with cores>1: not run, since it conflicts with the one-core slot rule.
- Case handling and hand-kept name lists of solver=, channel=, by= and screening=: noticed but skipped as style. Closed in 33f00cf6, 06c23e2d and 3cef3ccc. These options are now read in any case through keywords.canonical: solver=, screening=, the channel= of the screening and of the magnons, by=, gauge= (with "auto"), method= and particle= of the exciton maps, metric=, convention=, unfolding= of the quantics solver and method= of get_magnon_bands. An unknown value raises a ValueError with the names of one registry. Three of them were read before their check, so the case is folded there too: screening= in get_direct_interaction, and solver= in exciton_bands and in the exciton Chern number. Left case-sensitive on purpose: block= of the factorization (matrix symbols), kpm_prec= (its own registry in bsetk/chebyshev.py) and chi_prec= (gpu.resolve_prec). Both precisions already list their names. Tests: tests/bse/test_bse_option_names.py and tests/magnon/test_magnon_option_names.py.
- [...]
- src/pyqula/scf.py does not exist; the only scf* module is legacy scftypes.py. Not reviewed: scftk/hubbard.py, coulomb.py and accelerate.py (the dead code bug_audit_2 records) and updatescf.py (reached only from legacy scftypes.py). kondolattice.py was only skimmed (one possible small item, not measured: a full h1.copy() each iteration). The qtci and ultracell routes and the GPU route were not run. KPM had one cross-check (dense, sparse and Vinteraction_kpm against ED on a complex Haldane+Rashba+exchange honeycomb: all agree to 2.6e-3 at npol=1500, no transpose or conjugation error). The jax [...]
- Checked end to end with no bug found (each cell below is consistent):
- Rotation covariance (37 degree in-plane rotation) of the optical grid, triangle, qtci, ewindow and exact-trace KPM paths; drude_weight; sum_rule_weight; berry_curvature_dipole; dielectric_function; SHG in velocity and length gauge and triangle; injection; shift current; nonlinear_dc total; and the excitonic optics (dense and kpm) and SHG.
- Grid against triangle, qtci, ewindow, nv/nc and KPM on a low-symmetry Haldane cell, insulating and metallic, xy and yx included.
- SHG in velocity gauge against length gauge, triangle, [...]
