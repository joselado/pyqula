# Bugs found from Quantum Lattice, 6 December 2026

Quantum Lattice is the desktop interface over pyqula (github.com/joselado/quantum-lattice).
It vendors pyqula, and on 6 December 2026 it was refreshed to d7af2b8. A sweep then
clicked every button of every page over the lattices and Hamiltonian types, about 7,000
clicks, and measured the density of states of every page, Hamiltonian type, DOS mode and
operator. The failures that come from pyqula itself are recorded here. The interface
hides or refuses each of them for now, so none of them is urgent for it, but each one is
reachable by a pyqula user directly.

Every case was rerun on the master of this repository at 1111d72d, and every one still
fails there. `quantum_lattice_repros.py`, next to this file, reproduces all of them in
about a minute. It prints FAIL or the evidence per case. Every item was fixed on
6 December 2026, 3b and 6 by the choice of the maintainer, and each item says how. The
script then prints PASS for every case, with the refusal that 3b and 5 now give.

## 1. NbSe2 with a charge density wave raises

`specialhamiltonian.NbSe2(cdw=0.1)` raises `TypeError: cnpot() got an unexpected keyword
argument 'angle'`. The builder calls `potentials.commensurate_potential(g0, n=6,
angle=np.pi/6., ...)` at `specialhamiltonian.py:234`, which forwards its keywords to
`cnpot()` at `potentials.py:96`. But `cnpot(n, k, v, phi, r0)` has no `angle` any more.
So any nonzero `cdw` fails, while the default `cdw=0` works. The fix is to pass the
rotation the way `cnpot` takes it now, probably as `phi` or as a rotated `k`. Which one
is right depends on what `angle` meant when it was written, so the CDW pattern should
be checked against a figure before and after.

Fixed on 6 December 2026: `angle` was the rotation of the six wave vectors. When the call
was written, on 28 July 2021, `cnpot` took the modulus of the wave vector, here
(2/sqrt(3)) 2pi/|a1|, and `angle=pi/6` turned the star of six vectors onto the reciprocal
vectors of the 3x3 cell. In October 2021 `cnpot` started to take a vector, b1 of the cell,
and its `angle` was shadowed by the loop variable of the same name, so it did nothing. The
`k` of the call was dropped too, so the CDW stayed right by accident. In July 2022 the
vector became `k*b1`, so the wave vectors were 2/sqrt(3) times too long, not commensurate
with the cell. In July 2024 the keyword became `phi` and the call raised. The builder now passes `k=1` and no
rotation, so the wave vectors are b1 of the 3x3 cell and its rotations by 60 degrees. A
script that rebuilds the `cnpot` of July 2021 gives the same potential to 6e-15, on the
sites of the 3x3 cell and on 200 random points. The potential has the period of the 3x3
cell and the C6 symmetry about the origin to 3e-15, and on the 9 sites of the cell the CDW
takes three values, each on three sites.

## 2. The KPM DOS fails on a sparse projector

`dos.dos(h, mode="KPM", operator=h.get_operator("bulk"))` on a spinless ribbon raises
`ValueError: The truth value of an array with more than one element is ambiguous`. The
projector check at `dos.py:485`, `if np.max(np.abs(op - op@op))>1e-4`, assumes a dense
array. The bulk and surface operators of a spinless Hamiltonian are a scipy `dia_matrix`,
for which `np.max` returns a sparse matrix rather than a number. The spinful operator is a
`csc_matrix`, for which `np.max` happens to reduce to a number, so the spinful case
passes. The fix is `abs(op - op@op).max()`, which works for every format.

Fixed on 6 December 2026: `abs(.).max()` alone is not enough, since in scipy 1.18 a
`dia_matrix` has no `max` at all. The check now turns a sparse operator into csr first, and
takes `np.max(np.abs(.))` of a dense one. The new test `tests/dos/test_kpm_bulk_projector.py`
takes a spinless square ribbon four rows wide, with an onsite term that makes the rows
inequivalent. The KPM DOS projected on its bulk rows agrees with the one from the
eigenstates, the sum of <n|P|n> times a Gaussian of the Jackson half width, to 1.6% of the
maximum on a regular k-mesh. The test asks for 5%.

## 3. The KPM DOS of a zero operator reports a wrong cause

`dos.dos(h, mode="KPM", operator=h.get_operator("zposition"))` on a flat honeycomb sheet
raises "the KPM scale=10 does not cover the spectrum of the matrix". The spectrum is well
inside the scale. The operator is zero, since every site has z=0. The norm bound of a
zero operator is 0 in `kpmtk/scaleguard.py`, so the first nonzero moment from rounding is
taken as a scale failure. The same message appears for every operator that is the zero
matrix, which includes the bulk projector of item 3b. The fix is to refuse a zero
operator before the expansion, with its own message, or to return a zero DOS.

Fixed on 6 December 2026: the KPM DOS of an operator with no nonzero entry is now zero at
every energy, without an expansion. The zero matrix is the projector on no state, so its
projected DOS is exactly zero, and mode="ED" gives exactly that: both give zero on
"zposition" of a flat honeycomb sheet. A zero DOS was picked over a refusal for this
reason. The empty bulk of item 3b does not reach this point any more, since it is refused
when the operator is built.

### 3b. The bulk of two layers or two rows is empty

`get_bulk` (`fac=0.8`) rescales the coordinate across the system to [0,1] and keeps the
sites within 0.4 of the middle. With only two distinct positions, bilayer graphene or a
ribbon two rows wide, both sit at 0 and 1, so the bulk projector has no nonzero entry.
Under ED its DOS is exactly zero, silently. Under KPM it fails with the message of item
3. The surface projector is then every site. This is a design question rather than a
crash. A two-layer system has no bulk, so a readable refusal would say it, rather than a
zero DOS.

Fixed on 6 December 2026, by the choice of the maintainer to refuse it: `get_bulk` raises a
`ValueError` when no site is in the bulk. The message names the coordinate across the
system, the window fac/2 around the middle of the width (its mean until 25 December 2026), and how
many distinct values the sites take. So
the bilayer and the ribbon two rows wide are refused, with 2 distinct values, and the KPM
DOS on "bulk" meets this refusal before item 3. A ribbon three rows wide keeps its middle
row, as before. The surface operator did not change: on two rows or two layers it is every
site, which is right, since every site sits at an edge. It now builds the bulk sites
without the refusal. One case in `tests/operators/test_bulk_operator_translation.py`
checks the refusal and the surface operator on two rows.

## 4. Bands colored by the Berry operator fail on a degenerate spectrum

On an aligned twisted multilayer (`specialgeometry.twisted_multilayer(2, rot=[0,0])`, as
the interface builds it), `h.get_bands(operator=h.get_operator("berry"), num_bands=10)`
raises `ValueError: cannot reshape array of size 1 into shape (76,2)` at
`operatortk/degenerate.py:53`. The degenerate-level resolver applies the operator to the
block of states of a degenerate level, as columns, and reshapes the result to the shape
of the block. The Berry operator returns one number for the whole block. The sweep saw it
on the aligned bilayers AA and AB, the aligned trilayer ABC and the twisted trilayer 010,
the stackings with degenerate bands along the path. The fix is in `_apply_columns`, which should apply an operator
that returns one number per state column by column, or skip the resolution for it.

Fixed on 6 December 2026: the cause was not in the resolver. The Berry operator returns
B(k,e) w, a vector per column, and `_apply_columns` is right to apply it to the whole level
at the energy of the level. On a sparse Hamiltonian, which the interface builds, B(k,e) is
an `Operator` with no matrix, made of inverse Green's functions, and
`topologytk/green.py` applied it with `@`. On one vector `@` applies it, but on a block of
columns `Operator.__mul__` reads the array as a matrix and returns the product
`Operator`, and an array of that object has size 1. The sparse branch now calls the
operator, `bk(k)(e)(delta*w)`. `operatortk/degenerate.py` did not change, and dense
Hamiltonians were never affected. The aligned bilayer now gives its bands. On the spinful
Kane-Mele model at k=(0.3,0.3), a sparse Hamiltonian gives the same Berry values on the
Kramers doublets for two random rotations of each doublet, and the dense values within
0.3%, the difference of the two finite-difference steps in k. The test
`test_berry_on_kramers_doublets` of `tests/operators/test_degenerate_levels.py` now checks
the sparse case too. The same change repairs the Fermi surface in mode="full" with the Berry operator on a
sparse Hamiltonian, which raised before: on the Haldane model it gives -139.51, against
-139.55 for the dense one. The kdos in mode="green" on a sparse Hamiltonian raises, before
and after, even with no operator: the Green's function of a sparse Hamiltonian is itself an
`Operator` with no matrix, and its trace is not defined. This is left open.

## 5. The Green-function DOS of an island names the wrong case

`dos.dos(h, mode="Green")` on a 0d island raises `NotImplementedError: the adaptive
selfenergy is only implemented for 1d and 2d Hamiltonians; for a 3d crystal use
mode='triangle'` (`greentk/selfenergy.py:224`). The refusal is right, but the advice is for
a 3d crystal. For a 0d island it should say to use ED or KPM.

Fixed on 6 December 2026: the tail of the refusal depends on the dimensionality, in the
four modes that stop at two dimensions. For a 0d system it says that there is no momentum
to integrate over, and to use mode='ED' or mode='KPM' for the DOS of an island. For a 3d
crystal it still names mode='triangle'.

## 6. The site operator of a Nambu Hamiltonian is not a projector

`h.get_operator("site", index=0)` builds the operator as an onsite energy of 1 on that site
(`operators.get_site`). In the Nambu basis an onsite energy is +1 on the electrons and -1
on the holes, so the diagonal is `[1, 1, -1, -1, 0, ...]`. A DOS projected on it is the
electron minus the hole weight, which vanishes for a particle-hole symmetric spectrum. The
interface had a site DOS of exactly zero on every Nambu page because of it. It now builds
`|site|` times the electron projector, the quasiparticle LDOS
$\sum_n |u_n(i)|^2\,\delta(E-E_n)$, which summed over every site equals the DOS projected
on "electron". `ldos.dos_site_kpm` already takes the whole Nambu site by default, with a
`sector="electron"` choice, so a `site` operator with the same choice would make the two
agree.

Fixed on 6 December 2026, by the choice of the maintainer: the site operator of a Nambu
Hamiltonian is the projector on the whole site, +1 on its four Nambu components, as
`ldos.dos_site_kpm` takes by default. `sector="electron"` gives its electron part only,
the same choice as there. A normal Hamiltonian keeps the old construction. On an island of
24 sites with s-wave pairing, Rashba coupling and exchange, the site-projected DOS summed
over the sites equals the total DOS to 7e-13, and the electron sector summed over the
sites equals the DOS projected on "electron" to 9e-15. The new test
`tests/operators/test_site_operator_nambu.py` checks both. The other users of the site
operator are `examples/0d/dos_in_site` and the snippet with two operators of
`documentation/guide/bands-and-dos.md`, both on normal Hamiltonians, which do not change.

## 7. The sparse multildos refuses `num_bands=None`

`h.get_multildos(projection="TB", num_bands=None)` on a sparse Hamiltonian raises
`TypeError: '<' not supported between instances of 'int' and 'NoneType'` at
`algebra.py:311`, where `smalleig` does `min(numw, m.shape[0])`. The dense path and the
atomic projection accept `None`, meaning every state. The fix is to read `None` as
`m.shape[0]` there.

Fixed on 6 December 2026: `smalleig` reads `numw=None` as every state, as the dense path
does. The case of the reproduction script runs.

## Measured, not a bug

The real-space IETS, `h.get_iets_ldos`, builds the full $3N\times3N$ spin response, and its
cost grows as roughly the fifth power of the number of sites: 0.1 s per energy at 24
sites, 0.5 s at 42 and 32 s at 96, on four threads of a lightly loaded machine. A
193-site island would take about 17 minutes per energy. The interface now refuses islands
above 60 sites. This is the same cost as item 4 of `open_items.md` (the moment of the spin
susceptibility), and the binned local response named there would cut it.

# Bugs found from Quantum Lattice, 28 December 2026

Quantum Lattice refreshed its pyqula from 40ed707 to c552df7f and reported two points of
the library. Both were repaired the same day, by the choice of the maintainer.

## 8. The mesh of `full_bz=True` was a Cartesian square

With the default `reciprocal=True`, `fermi_surface_generator` passed the mesh of
`full_bz=True` through `get_k2K`, so it was a square of Cartesian momenta and not one
Brillouin zone. The DOS from the mean of the map was wrong by 5 to 8 percent on the
honeycomb, triangular and kagome lattices, and the error did not decrease from `nk=60` to
`nk=120`. The square lattice was right, and `get_qpi` too, since it passes
`reciprocal=False`.

Fixed: the mesh of the whole zone is always in reduced coordinates, and `reciprocal=True`
only returns its momenta in Cartesian ones. The DOS agrees with `h.get_dos` to 2e-14 on the
four lattices. With `primal_mesh=True` the momenta are the ones of the primal cell, and the
unfolded map divided by the number of primal cells is the map of the primal cell. The new
test is in `tests/fermisurface/test_fermi_surface_energies.py`.

## 9. A closed gap raised a plain `ValueError`

A sweep through a topological transition could recognize the point where the gap closes only
by the text of the message. `require_gap_regions` now raises `GapClosedError`, a subclass of
`ValueError` importable from `pyqula.topology`, for bands that touch, for a metal and for a
flat band at the Fermi energy. The messages did not change. The refusal of
`topologytk/symmetryeigenvalues.py`, a gap smaller than the term that breaks the symmetry,
stays a plain `ValueError`.
