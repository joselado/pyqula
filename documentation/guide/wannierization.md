# Wannierization

Often we only care about a few bands, for example the bands near the Fermi
energy. Wannierization builds a smaller tight-binding model that describes
only these bands. We do this with `h.get_wannier_hamiltonian()`.

## Maximally localized Wannier functions

Take a group of $J$ bands that is separated from the other bands by a gap in
the whole Brillouin zone. From their Bloch states $|\psi_{mk}\rangle$ we
build localized orbitals, the Wannier functions,

$$
|w_{n\mathbf R}\rangle = \frac{1}{N_k}\sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R}
\sum_{m=1}^{J} U_{mn}(\mathbf k)\,|\psi_{m\mathbf k}\rangle ,
$$

where $\mathbf R$ is a unit cell, $N_k$ is the number of k-points of the
mesh, and $U(\mathbf k)$ is a unitary $J\times J$ matrix at each k-point. The
Bloch states have an arbitrary phase (a gauge), and $U(\mathbf k)$ uses this
freedom. Maximally localized Wannier functions are the ones with the
$U(\mathbf k)$ that minimizes the total spread

$$
\Omega = \sum_{n} \left[ \langle w_{n\mathbf 0}|r^2|w_{n\mathbf 0}\rangle
- |\langle w_{n\mathbf 0}|\mathbf r|w_{n\mathbf 0}\rangle|^2 \right],
$$

the sum of the squared widths of the Wannier functions. The centre of
function $n$ is $\langle w_{n\mathbf 0}|\mathbf r|w_{n\mathbf 0}\rangle$.
In the basis of the Wannier functions the Hamiltonian has hoppings
$t_{nm}(\mathbf R)=\langle w_{n\mathbf 0}|H|w_{m\mathbf R}\rangle$, and this is
the new tight-binding model. It has one orbital per selected band, and it is
a normal pyqula Hamiltonian.

As an example we take the honeycomb lattice with a sublattice potential. The
potential opens a gap, so the lower band (the valence band) is isolated and
can be Wannierized alone:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_onsite([0.8,-0.8]) # sublattice potential opens a gap

# Wannierize just the lowest (valence) band: bands=[0,0] selects band
# index 0 at every k-point of a 12x12 Monkhorst-Pack wannierization mesh
hwan = h.get_wannier_hamiltonian(bands=[0,0],nk=12)

print("Number of Wannier functions:",hwan.intra.shape[0])
print("Wannier centres (Cartesian):\n",hwan.wannier_centres)
print("Wannier spreads:",hwan.wannier_spreads)
print("Total spread Omega:",hwan.wannier_spread_total)
```

`bands=[a,b]` selects the bands from index `a` to index `b`, both included,
counted from the lowest one. One band is selected, so `hwan` has one orbital
per cell. Its centre is close to the site with the lower onsite energy,
where the valence band has most of its weight. The spreads are in units of
the squared length of the geometry (the first-neighbor distance is 1). A
larger gap gives a more localized Wannier function and a smaller $\Omega$.
The minimization starts from the orbitals of the original model where the
selected bands have most weight; `trial_vectors=` sets another starting point.
From these orbitals alone it can stop at functions that are too symmetric, whose
spread is not the smallest one. So it also starts from four mixtures of them with
fixed random functions of the cell, and the smallest $\Omega$ is kept. The
same call always gives the same result.

The bands of `hwan` can be compared with those of the original model:

```python
(k,e) = h.get_bands(write=False)
(kw,ew) = hwan.get_bands(write=False)
```

`ew` is equal to the lower band of `e` at the k-points of the mesh, and
between them the Wannier model interpolates smoothly. So we have a model
with one orbital that carries the valence band of the model with two
orbitals. The quality of this interpolation depends on how localized the
Wannier functions are. A band that comes close to another band somewhere in
the Brillouin zone has wide Wannier functions, and needs a denser mesh `nk`.

![Bands of the gapped honeycomb lattice colored by sublattice, with the band of the one-orbital Wannier model on top.](img/wannier_valence.png#only-light)
![Bands of the gapped honeycomb lattice colored by sublattice, with the band of the one-orbital Wannier model on top.](img/wannier_valence-dark.png#only-dark)

For the figure the bands of `h` are computed with `operator="sublattice"`,
so the color gives the sublattice polarization of each state. The valence
band (blue) lives mostly on the sublattice with onsite energy $-0.8$, and
most strongly at K and K', where the gap is smallest, $2\times0.8$. The band
of the Wannier model (dashed) lies on top of the valence band along the
whole path, from $-3.10$ at $\Gamma$ to $-0.80$ at K. Its Wannier centre is
at $(0.5,0)$, exactly on the site with onsite energy $-0.8$, and its spread
is $\Omega=0.32$.

??? example "Code of this figure (documentation/figures/wannier_valence.py)"

    ```python
    --8<-- "wannier_valence.py"
    ```

The mesh only fixes each hopping up to a translation by the supercell of
`nk` cells. As in Wannier90, each hopping is put on the cell closest to the
origin (the Wigner-Seitz cell of that supercell), so the Bloch Hamiltonian of
the Wannier model is Hermitian at every k, also between mesh points.

The energies are exact at the points of the mesh, and between them they
depend on how localized the Wannier functions are.
`hwan.wannier_interpolation_error` gives the largest error of the bands
halfway between the mesh points. When it is large the code gives a warning,
and a larger `nk` is needed. This happens for a group of several bands that
comes very close to the other bands.

See `examples/wannier/get_wannier_hamiltonian/main.py` for a runnable script,
and `jupyter-notebooks/functionalities/wannierization/01_maximally_localized_wannier.ipynb`
and `02_exact_reproduction.ipynb` in the same folder for executed notebooks.

## Superconductors

For a superconductor the Bogoliubov-de Gennes (BdG) spectrum is symmetric: a
state with energy $E$ at $\mathbf k$ has a partner with energy $-E$ at
$-\mathbf k$. The Wannier model of a few BdG bands has to keep this symmetry,

$$
C\, t(\mathbf R)^*\, C^{-1} = -t(\mathbf R) ,
$$

where $t(\mathbf R)$ are the hoppings of the Wannier model and $C$ is one
unitary matrix, the same for all of them. The bands must contain both
partners of every pair, so in a model with $N$ bands `bands=[a,b]` needs
$a+b=N-1$. For example, these are the four bands closest to zero energy of a
honeycomb superconductor with a sublattice potential:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian()
h.add_rashba(0.3) # Rashba spin-orbit coupling
h.add_exchange([0.1,0.05,0.3]) # exchange field
h.add_onsite([1.0,-1.0]) # sublattice potential
h.add_swave(0.3) # s-wave pairing, the Hamiltonian has now 8 bands

hwan = h.get_wannier_hamiltonian(bands=[2,5],nk=6)
C = hwan.wannier_particle_hole_operator
for t in hwan.get_multihopping().get_dict().values():
    assert np.allclose(C@np.conj(t)@C.conj().T,-t) # electron-hole symmetry
```

The four Wannier functions of this example are two electron-hole pairs, and
the two functions of a pair have the same centre and the same spread. If the
selected bands cut a degenerate group of bands, there is no such symmetric set
and the code raises a `ValueError`. The vectors given with `trial_vectors=`
must contain the electron-hole partner of each one.

See `examples/wannier/superconducting_chain/main.py` for a runnable script.

## Several groups of bands

When the selected bands are several groups with a gap between them, the
minimization of all of them together can stop in a local minimum. With
`auto_split_clusters=True` each group is also Wannierized alone, and the
result is kept if it gives better energies between the points of the mesh.
`wannier_clusters` gives the groups that were used. For a superconductor
each group holds the bands at $E$ and their partners at $-E$. In 2D and 3D
use it only for groups that are topologically trivial, since a band with a
finite Chern number has no localized Wannier functions alone.

## Symmetry-enforced Wannierization

The Wannier Hamiltonian should respect the point-group symmetry of the
lattice. With `symmetries="auto"`, the point group is found from the
geometry and the Hamiltonian, and the code first checks that the selected
bands are a union of complete multiplets of this group at every k-point. If
the selection cuts through a degeneracy protected by symmetry, the code
raises a `ValueError` instead of returning a model with the wrong symmetry.
This is a condition on the bands and on the Hamiltonian. The Wannier
functions are still the ones of the minimization; the next section imposes
the symmetry on them.
A list of `symmetrytk.pointgroup.SymmetryOperation` can be given instead of
`"auto"`, to enforce only a subgroup.

The flat band of the kagome lattice is a good example. It is the lowest of
the three bands, at $E=-2$ in units of the hopping, and it touches the middle
band at $\Gamma$. So a selection with only the flat band is not a union of
complete multiplets at $\Gamma$. This touching is also the reason why the
flat band alone has no exponentially localized Wannier functions:

```python
from pyqula import geometry
from pyqula.symmetrytk import pointgroup

g = geometry.kagome_lattice()
h = g.get_hamiltonian(has_spin=False)

try:
    h.get_wannier_hamiltonian(bands=[0,0],nk=12,symmetries="auto") # the flat band alone
except ValueError as e:
    print("Flat band alone correctly rejected:",str(e).splitlines()[0])

# the full 3-band manifold has no such obstruction
hwan_sym = h.get_wannier_hamiltonian(bands=[0,2],nk=12,symmetries="auto")
print("Symmetries enforced:",[c.op.name for c in hwan_sym.wannier_symmetries])
```

The first call raises an error, and the message gives the symmetry and the
k-point, $\Gamma$, where the selection breaks a multiplet. The second call
gives a model with three orbitals, whose Hamiltonian has the operations
listed in `wannier_symmetries`.

![Bands of the kagome lattice, with the bands of the symmetric three-orbital Wannier model on top.](img/wannier_kagome.png#only-light)
![Bands of the kagome lattice, with the bands of the symmetric three-orbital Wannier model on top.](img/wannier_kagome-dark.png#only-dark)

The three bands of the Wannier model (small orange dots) lie on the bands
of the kagome lattice (blue): the flat band at $E=-2$, the Dirac crossings at
K and K' at $E=1$, and the top of the band at $E=4$ at $\Gamma$. The largest
difference between the two sets of energies along the path is $4\times10^{-15}$, the roundoff.
You also see the touching at $\Gamma$ between the flat band and the middle
band, which is the reason why the flat band alone is rejected.

??? example "Code of this figure (documentation/figures/wannier_kagome.py)"

    ```python
    --8<-- "wannier_kagome.py"
    ```

See `examples/wannier/symmetric_wannierization/main.py` for a runnable
script, and
`jupyter-notebooks/functionalities/wannierization/03_symmetry_enforced_wannierization.ipynb`
for the executed notebook.

## Wannier functions with exact symmetries

An atomic orbital goes into another orbital of the lattice under a symmetry.
We can ask the same from the Wannier functions. For every operation $g$ of
the group they have to fulfil

$$
g\,|w_{n\mathbf 0}\rangle = \sum_m D_{mn}(g)\,|w_{m\mathbf R_{mn}}\rangle ,
$$

where $\mathbf R_{mn}$ is the cell to which $g$ takes the function, and the
unitary matrix $D(g)$ says how the functions mix, for example the rotation of
the spin. With `symmetric_functions=True` the spread is minimized only over
the functions that fulfil this constraint, and they fulfil it to machine precision.
This is the method of [arXiv:2612.38492](https://arxiv.org/abs/2612.38492).
The group can contain time reversal $\Theta$ too, and then the two spin
functions at one position are a Kramers pair.

First we have to say how the functions transform. The way we do this is by
giving their positions with `target_centres=`. There is one $s$-like orbital
at each position, with its two spins in a spinful model. A position can be
empty, for example the center of a hexagon, and it can be in any unit cell. The other way is to give
`trial_vectors=`, orbitals of the unit cell that go into each other under the
group. This also allows other orbitals, such as the odd combination of two
sites.

The bands do not allow every position. At a high-symmetry point the Bloch
states have definite eigenvalues under the rotations, and the Wannier functions
must have the same ones. As an example we take the Kane-Mele model with a
sublattice imbalance $m$. It is a topological insulator for
$m<3\sqrt{3}\,\lambda_{SO}$, and trivial for a larger $m$:

```python
import numpy as np
from pyqula import geometry
from pyqula.symmetrytk import pointgroup

def kane_mele(mass):
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_kane_mele(-0.06*2/np.sqrt(3)) # lambda_SO=0.06
    h.add_onsite([mass,-mass]) # sublattice imbalance
    return h

h = kane_mele(0.5) # trivial insulator
r = h.geometry.r # the two sites, A and B
hexagon = r[0]-np.array([1.,0.,0.]) # center of a hexagon
a = 2*np.pi/3
C3 = np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
group = [pointgroup.SymmetryOperation(C3,center=hexagon), # rotation
         pointgroup.SymmetryOperation(np.diag([1.,-1.,1.]),center=hexagon), # mirror
         pointgroup.time_reversal_operation()]

# a Kramers pair on the site B, the one with the lower onsite energy
hwan = h.get_wannier_hamiltonian(bands=[0,1],nk=12,symmetries=group,
                    symmetric_functions=True,target_centres=[r[1]])
print("Centres:",hwan.wannier_centres)
print("Error of the constraint:",hwan.wannier_symmetry_error)

try: # the same pair on the site A
    h.get_wannier_hamiltonian(bands=[0,1],nk=12,symmetries=group,
                    symmetric_functions=True,target_centres=[r[0]])
except ValueError as e: print(e)
```

The first call puts the two functions exactly on the site B, and the error of
the constraint is about $10^{-15}$. The second call raises a `ValueError`. Its
message says at which k-point, here K, the bands do not have the
representation of these functions. So the electrons of this insulator are on
the site B. In the topological phase, $m=0.1$, both sites are refused, and the
center of the hexagon is allowed.

The Hamiltonian has to obey the symmetries to about $10^{-6}$ of the hopping. A
Hamiltonian from a mean-field loop often has larger errors, so converge the loop
further, with a smaller `tol=`, before you impose its symmetries.

## The quartic spread and topological bands

With time reversal alone, the representations allow a Kramers pair on
a site in both phases. The obstruction of the topological insulator
is a different one: such a pair exists, but it cannot be exponentially localized.
How do we see it? The spread $\Omega$ is infinite for these functions, but on a k-mesh it
grows only as the logarithm of the number of k-points, and this is easy to miss.
The quartic spread is more sensitive. We take the local spread $\rho(\mathbf k)$,
the contribution of each k-point to the spread, and average its square,

$$
Q_4 = \frac{1}{N_k}\sum_{\mathbf k}\rho(\mathbf k)^2 .
$$

If the Bloch functions have a singularity at one momentum, $\rho$ has a sharp
peak there. In two dimensions $Q_4$ then grows as the number of k-points $N_k$, while it
converges for localized functions. We minimize it with
`functional="quartic"`, with and without symmetries:

```python
import numpy as np
from pyqula import geometry
from pyqula.symmetrytk import pointgroup

theta = pointgroup.time_reversal_operation()
# spin along x on A, along -x on B, a start that breaks time reversal
broken = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,-1.]])/np.sqrt(2.)

h = geometry.honeycomb_lattice().get_hamiltonian()
h.add_kane_mele(-0.06*2/np.sqrt(3)) # lambda_SO=0.06
h.add_onsite([0.1,-0.1]) # small sublattice imbalance, a topological insulator
for nk in [6,12]:
    hs = h.get_wannier_hamiltonian(bands=[0,1],nk=nk,functional="quartic",
            symmetries=[theta],symmetric_functions=True)
    hf = h.get_wannier_hamiltonian(bands=[0,1],nk=nk,functional="quartic",
            trial_vectors=broken)
    print(nk,hs.wannier_quartic_spread,hf.wannier_quartic_spread)
```

From $6\times6$ to $12\times12$ k-points, $Q_4$ of the Kramers pair goes from
8.1 to 28.2, a factor 3.5, close to the factor 4 of the number of k-points. Without the
symmetry it goes from 4.7 to 8.4, and the growth slows down with a denser mesh.

![Quartic spread of the occupied bands of the Kane-Mele model as a function of the number of k-points.](img/wannier_quartic.png#only-light)
![Quartic spread of the occupied bands of the Kane-Mele model as a function of the number of k-points.](img/wannier_quartic-dark.png#only-dark)

The Kramers pair of the topological phase (orange) gives almost a straight line, up
to $Q_4=60$ with 324 k-points. The same bands without the symmetry (blue)
stay close to 10, so they have localized Wannier functions, but these are not
Kramers partners. In the trivial phase (green) the Kramers pair is localized,
with $Q_4$ about 4. The two Kramers pairs use the same start, the default one.

Is a growing $Q_4$ a proof of the topology? No. The minimization ends in the
minimum close to its start, and a different start can end in a different one. For
example, in the trivial phase with $m=0.5$, a start on the site A, the empty one,
gives $Q_4=30$ and 82 for `nk=9` and `nk=15`, although the pair on the site B is
localized. So compare several meshes and several `trial_vectors=`, and keep the
lowest $Q_4$. To know the phase, compute the invariant with
`topology.z2_invariant(h)`, see [Z2 invariant](topological-invariants.md#z2-invariant).

??? example "Code of this figure (documentation/figures/wannier_quartic.py)"

    ```python
    --8<-- "wannier_quartic.py"
    ```

The keywords are:

- `symmetric_functions`: `True` imposes the operations of `symmetries=` on the functions; the default `False` only on the Hamiltonian.
- `symmetries`: the list of operations, which are completed to a group. `"auto"` also takes time reversal when the Hamiltonian has it. It only looks for operations around the origin, and in 2D it finds the mirror $z\rightarrow-z$, which fixes $s_z$ of each function.
- `target_centres`: positions of the functions, one $s$-like orbital each (a Kramers pair with spin).
- `trial_vectors`: orbitals of the unit cell that go into each other under the group; by default the orbitals where the bands have most weight.
- `functional`: `"spread"` for $\Omega$ or `"quartic"` for $Q_4$.
- `num_starts`: number of starting points when the trial functions are orthogonal to the bands at some k-point (default 5).

The returned Hamiltonian also has the symmetries between the points of the
mesh. `wannier_quartic_spread` gives $Q_4$ and `wannier_converged` says if the
minimization converged. `wannier_smallest_overlap` is the smallest overlap of a function
between neighboring k-points. When it is far from 1 the spread is not reliable. You
get a warning to increase `nk` when it is below 0.1, or when the phase of an
overlap is close to $\pi$.

See `examples/wannier/symmetric_functions/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/wannierization/06_symmetric_wannier_functions.ipynb`
for the executed notebook.

## Disentanglement

A selection of bands only works if these bands are separated from all the
others by a gap in the whole Brillouin zone. Often they are not. The
simplest case is graphene: its two $p_z$ bands touch at K, so neither band
alone is a smooth set of states. Disentanglement solves this. From a larger
set of offered bands it extracts, at each k-point, the subspace of
`num_wann` states that changes most smoothly with k, meaning that it
minimizes the gauge-invariant part $\Omega_I$ of the spread. This is the
method of Souza, Marzari and Vanderbilt. It is switched on by giving a
`num_wann` smaller than the number of selected bands; then `bands=[a,b]`
only says which bands are offered.

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)

# one Wannier function out of both pz bands, with the deep part of the
# valence band frozen (kept exactly rather than optimized)
hwan = h.get_wannier_hamiltonian(bands=[0,1],num_wann=1,nk=12,
                                 dis_froz_max=-1.0,cutoff=0.0)

print("Wannier functions:",hwan.wannier_num_wann)
print("window used:",hwan.wannier_disentanglement_window)

f0,fw = h.get_hk_gen(),hwan.get_hk_gen()
k = [2./12.,1./12.,0.] # a wannierization-mesh k-point
e0 = np.sort(np.linalg.eigvalsh(f0(k))) ; ew = np.linalg.eigvalsh(fw(k))
print("frozen state reproduced to:",abs(ew[0]-e0[0]))
```

The model now reproduces exactly only the states inside the frozen window,
below $E=-1$ here, at every k-point of the mesh. Outside the frozen window
it does not reproduce the offered bands: it follows a smoother subspace
instead. So the last line prints a number at machine precision for the
frozen valence state, while the conduction band is not in the model at all.
This is the price of a smooth, localized orbital, not an error. With
`cutoff=0.0` all the real-space hoppings are kept; the default `cutoff=None`
drops the small ones and changes the last digits.

![Bands of graphene and the band of the disentangled one-orbital Wannier model, with the frozen window shaded.](img/wannier_disentangle.png#only-light)
![Bands of graphene and the band of the disentangled one-orbital Wannier model, with the frozen window shaded.](img/wannier_disentangle-dark.png#only-dark)

Below $E=-1$ (shaded, the frozen window) the Wannier band (orange) is on
top of the valence band of graphene (blue), from $-3$ at $\Gamma$ to $-1$ at
M. Above $E=-1$ it leaves the valence band. Near K and K' it does not follow
the kink of the Dirac cone; it goes smoothly through a maximum close to
$E=0$ instead. This smooth band is what makes the Wannier function
localized. With these keywords the minimization of $\Omega_I$ converges
within the default 200 iterations, so the call prints no warning. With
`dis_num_iter=150` it stops just before convergence and warns; the frozen
window is reproduced in both cases.

??? example "Code of this figure (documentation/figures/wannier_disentangle.py)"

    ```python
    --8<-- "wannier_disentangle.py"
    ```

The keywords are:

- `num_wann`: number of Wannier functions; smaller than the number of selected bands switches on disentanglement.
- `dis_froz_min`, `dis_froz_max`: the frozen (inner) window; states inside it are reproduced exactly. Give both, or only `dis_froz_max`. Only the part inside the outer window counts.
- `dis_win_min`, `dis_win_max`: the outer window; only the states inside it are offered at each k-point, so their number can change across the Brillouin zone.
- `dis_num_iter`: maximal number of iterations of the $\Omega_I$ minimization (default 200); if it is not converged you get a warning, and the frozen window is reproduced anyway.

The returned Hamiltonian has the attributes `wannier_num_wann` and
`wannier_disentanglement_window` (the four window values used, or `None`
without disentanglement), together with the centres and spreads.

A window without a smaller `num_wann`, `dis_froz_min` without
`dis_froz_max`, or a `num_wann` outside $1$ to the number of bands raises an
error, since the window would be ignored otherwise. Disentanglement does not
work together with a Nambu (BdG) Hamiltonian or with
`auto_split_clusters=True`, and with `symmetries=` it needs
`symmetric_functions=True`; the other combinations raise a
`NotImplementedError`. With symmetric functions the edges of the windows
cannot cut a group of levels related by symmetry, and the code raises a
`ValueError` if they do. Always give the window with the `dis_*` keywords and
not through `win_keywords=`, since this last one is passed on without any
check.

See `jupyter-notebooks/functionalities/wannierization/04_dimensionality_and_bdg.ipynb`
for Wannierization in other dimensions and in the Nambu basis, and
`05_band_disentanglement.ipynb` in the same folder for disentanglement.
