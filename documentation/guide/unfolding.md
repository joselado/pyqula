# Band unfolding

In this page we see how the band structure of a supercell is folded into
its smaller Brillouin zone, and how to unfold it back to the Brillouin zone
of the primitive cell, with `operator="unfold"`. We unfold band structures
along a k-path and Fermi surfaces over the Brillouin zone.

## Folding and unfolding

A supercell does not change the physics, but it changes how the bands are
drawn. A supercell of $N_c$ primitive cells has a Brillouin zone $N_c$ times
smaller, and the bands of the primitive cell fold into it, so the supercell
has $N_c$ times more bands, all of them copies of the same dispersion. We
use a supercell when there is a reason for it: a defect, a moire pattern, a
charge density wave. To compare with ARPES, we want the opposite operation.
ARPES measures the spectral weight on the Bloch states of the primitive
cell, so when the perturbation is weak it sees the bands of the primitive
cell, and only weak shadows of the folded copies.

Let $\mathbf R$ be the positions of the $N_c$ copies of the primitive cell
inside the supercell, and $\alpha$ the orbitals of the primitive cell. The
Bloch state of the primitive cell with momentum $\mathbf k$ is

$$
|\mathbf k,\alpha\rangle = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}\,|\mathbf R,\alpha\rangle ,
$$

and the unfolded spectral function is the spectral weight on these states,

$$
A(\mathbf k,\omega) = \sum_\alpha \langle \mathbf k,\alpha|\,\delta(\omega-H)\,|\mathbf k,\alpha\rangle ,
$$

where $H$ is the Hamiltonian of the supercell at the momentum of the
supercell that corresponds to $\mathbf k$. The Bloch states are not
normalized, so for a supercell without any perturbation $A(\mathbf k,\omega)$
is $N_c$ times the spectral function of the primitive cell. In pyqula this
projection is the operator `"unfold"`. It can be given to the observables
that are resolved in momentum, `h.get_bands()`, `h.get_kdos_bands()` and
`h.get_multi_fermi_surface()`. The supercell must be built with
`store_primal=True`, so that the primitive cell is known:

```python
from pyqula import geometry
import numpy as np
g = geometry.honeycomb_lattice() # primitive geometry
n = 3
gs = g.get_supercell(n,store_primal=True) # supercell, keeping the primitive cell info
h = gs.get_hamiltonian() # Hamiltonian of the supercell
kpath = gs.get_unfolded_kpath(nk=200) # primitive k-path, in supercell coordinates
(k,e,d) = h.get_kdos_bands(operator="unfold",delta=1e-1,kpath=kpath) # unfolded weight
```

`gs.get_unfolded_kpath()` gives the k-path of the primitive cell, written in
the coordinates of the supercell (see
[Which k-path to unfold along](#which-k-path-to-unfold-along) below). `d` is
the unfolded weight at each `(k,e)`. A scatter plot of `k,e` colored by `d`
gives the band structure of the primitive cell: the folded copies that a
plain `h.get_bands()` of the supercell shows have no weight, and the Dirac
cones of the honeycomb lattice appear at K, where they belong. To unfold a
constant-energy cut, give the same operator to `h.get_multi_fermi_surface()`
(see [Unfolded Fermi surface](#unfolded-fermi-surface)).

![Band structure of a 3x3 supercell of the honeycomb lattice, and the unfolded spectral function along the primitive k-path.](img/unfolding_honeycomb.png#only-light)
![Band structure of a 3x3 supercell of the honeycomb lattice, and the unfolded spectral function along the primitive k-path.](img/unfolding_honeycomb-dark.png#only-dark)

On the left, `h.get_bands(kpath=kpath)` of the supercell along the same path,
with nine times more bands. In a $3\times 3$ supercell K folds onto
$\Gamma$, so the folded bands also touch at zero energy at $\Gamma$. On the
right, the unfolded weight shows only the two bands of the primitive cell,
from $-3t$ to $3t$, with the Dirac points at K and K'. The weight under each
band is nine times the one of the primitive cell, since the Bloch states are
not normalized.

??? example "Code of this figure (documentation/figures/unfolding_honeycomb.py)"

    ```python
    --8<-- "unfolding_honeycomb.py"
    ```

See `examples/2d/unfolding/main.py`, `examples/1d/unfolding/main.py` and
`examples/readme_examples/unfolding_FS/main.py` for runnable scripts, and
`jupyter-notebooks/functionalities/single_particle_hamiltonians/08_unfolding_supercells.ipynb`
for an executed notebook.

Unfolding also works when sites are removed from the supercell, for example
a vacancy or a flake cut out of the supercell, with `gs = gs.remove([...])`
before `gs.get_hamiltonian()`. Each remaining site is matched to its copy of
the primitive cell by its position, so the sites must not be moved (for
example with `gs.center()` or a relaxation) between `gs.remove(...)` and
`gs.get_hamiltonian()`. If they are moved, the unfolding raises a
`ValueError`. A flake that is not periodic at all, with no supercell around it,
is unfolded as in [Unfolding a finite system](#unfolding-a-finite-system).

## General supercells

A supercell does not need to be $n\times n$. Its lattice vectors can be any
integer combinations of the primitive ones, $\mathbf A = M\mathbf a$, with
$M$ a 3x3 integer matrix, and $N_c=|\det M|$. Give $M$ to
`g.get_supercell()`, and the unfolding works in the same way:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # primitive geometry
M = [[2,1,0],[0,1,0],[0,0,1]] # non-diagonal supercell matrix, det(M)=2
gs = g.get_supercell(M,store_primal=True) # supercell, keeping the primitive cell info
h = gs.get_hamiltonian() # Hamiltonian of the supercell
kpath = gs.get_unfolded_kpath(nk=200) # primitive k-path, in supercell coordinates
(k,e,d) = h.get_kdos_bands(operator="unfold",delta=1e-1,kpath=kpath) # unfolded weight
```

A supercell of a supercell unfolds to the first cell. The second supercell
keeps the primitive geometry of the first one, and the matrices of the two
steps multiply, $M=M_2M_1$:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # primitive geometry
g1 = g.get_supercell(2,store_primal=True) # 2x2 supercell, keeping the primitive cell info
g2 = g1.get_supercell([[2,1,0],[-1,2,0],[0,0,1]]) # supercell of the supercell, 20 primitive cells
h = g2.get_hamiltonian() # Hamiltonian of the supercell
kpath = g2.get_unfolded_kpath(nk=200) # primitive k-path, in supercell coordinates
(k,e,d) = h.get_kdos_bands(operator="unfold",delta=1e-1,kpath=kpath) # unfolded weight
```

The unfolded weight is the same as for the primitive cell, with $N_c=20$.
The same holds for `h.get_supercell(M)` of a supercell Hamiltonian.

Nothing in the formula above depends on the dimension, so it works in the
same way for a chain, a two-dimensional lattice and a three-dimensional
crystal:

```python
from pyqula import geometry
g = geometry.cubic_lattice() # three dimensional primitive geometry
gs = g.get_supercell([2,2,2],store_primal=True) # supercell, keeping the primitive cell info
h = gs.get_hamiltonian() # Hamiltonian of the supercell
kpath = gs.get_unfolded_kpath(nk=200) # primitive k-path, in supercell coordinates
(k,e,d) = h.get_bands(operator="unfold",kpath=kpath) # unfolded band structure
```

![Unfolded spectral function of a non-diagonal supercell of the honeycomb lattice, and unfolded bands of a 2x2x2 supercell of the cubic lattice.](img/unfolding_general.png#only-light)
![Unfolded spectral function of a non-diagonal supercell of the honeycomb lattice, and unfolded bands of a 2x2x2 supercell of the cubic lattice.](img/unfolding_general-dark.png#only-dark)

On the left, the non-diagonal supercell with $\det M=2$ unfolds to the same
two bands of the honeycomb lattice as the $3\times 3$ one above. On the
right, the $2\times2\times2$ supercell of the cubic lattice has eight bands,
and the color is the unfolded weight of each state. One band has the full
weight $8=N_c$: it goes from $6t$ at $\Gamma$ to $2t$ at X, $-2t$ at M, back
to $6t$ at $\Gamma$ and to $-6t$ at R, which is the band
$2t(\cos k_x+\cos k_y+\cos k_z)$ of the primitive cell. The other bands are
the folded copies, with zero weight. Between X and M the band is degenerate
with a folded copy. The weight is not shared between the two: the state with
the momentum of the primitive cell takes the full weight 8, and the copy
takes zero. Inside a degenerate level the states are the eigenstates of the
operator, see [Operators](operators.md#operators-on-degenerate-states).

??? example "Code of this figure (documentation/figures/unfolding_general.py)"

    ```python
    --8<-- "unfolding_general.py"
    ```

See `examples/2d/unfolding_nonorthogonal/main.py` for a runnable script with
a defect in a non-diagonal supercell, and `examples/3d/unfolding/main.py` for
the three-dimensional case.

A supercell can also be asked for by its size only. The most common case is
the $\sqrt3\times\sqrt3$ supercell of a triangular or honeycomb lattice, the
unit cell of a charge order with three sublattices:

```python
from pyqula import geometry
import numpy as np
g = geometry.triangular_lattice() # primitive geometry
gs = g.get_supercell(np.sqrt(3),store_primal=True) # sqrt(3) x sqrt(3) supercell
```

A non-integer size $s$ means a cell $s^2$ times larger in area, here three
primitive cells. `g.get_supercell()` returns the most compact cell of this
size. For the triangular lattice it has $|\mathbf A_1|=|\mathbf A_2|=\sqrt3$
in units of the lattice constant, with 60 degrees between them, and it is
rotated so that $\mathbf A_1$ is along $x$. The matrix that was used is
`gs.supercell_matrix`. To choose the matrix and the orientation yourself,
give an explicit $M$.

## Which k-path to unfold along

The unfolded bands must be drawn along a path of the Brillouin zone of the
primitive cell. A momentum $\mathbf k_0$ of the primitive cell corresponds to
the momentum $\mathbf k = M\mathbf k_0$ in the reduced coordinates of the
supercell. For an $n\times n$ supercell this is the primitive path
multiplied by $n$. For the $\sqrt3\times\sqrt3$ supercell it is also a
rotation, which no multiplication by a number can give.
`gs.get_unfolded_kpath()` returns the right path for any supercell. Here we
add a three-sublattice charge order to the $\sqrt3\times\sqrt3$ supercell of
the triangular lattice:

```python
from pyqula import geometry
import numpy as np
g = geometry.triangular_lattice() # primitive geometry
gs = g.get_supercell(np.sqrt(3),store_primal=True) # sqrt(3) x sqrt(3) supercell
h = gs.get_hamiltonian() # Hamiltonian of the supercell
fons = lambda r: (np.sum((r - gs.r[0])**2)<1e-2)*0.6 # onsite in one of the three sites
h.add_onsite(fons) # three-sublattice charge order
kpath = gs.get_unfolded_kpath(nk=200) # primitive k-path, in supercell coordinates
(k,e,d) = h.get_kdos_bands(operator="unfold",delta=1e-1,kpath=kpath) # unfolded weight
```

The k-points are in the reduced coordinates of the supercell, which is what
`kpath=` takes. `gs.get_unfolded_kpath()` takes the same arguments as
`g.get_kpath()`, so the high-symmetry points can be named,
`gs.get_unfolded_kpath(["G","K","M","G"],nk=400)`, and they are the points
of the primitive cell. In the plot of `k,e` colored by `d` you see the
single band of the triangular lattice along $\Gamma$-K-M-K'-$\Gamma$, with a
gap opened at K by the charge order, and a weak shadow band, the folded copy,
with the small weight that the modulation gives it. Along the k-path of the
supercell, `gs.get_kpath()`, the same calculation goes along a path of the
primitive Brillouin zone that has no special meaning. See
`examples/2d/unfolding_sqrt3/main.py` for a runnable script.

![Unfolded spectral function of the triangular lattice with a three-sublattice charge order, on a logarithmic color scale.](img/unfolding_sqrt3.png#only-light)
![Unfolded spectral function of the triangular lattice with a three-sublattice charge order, on a logarithmic color scale.](img/unfolding_sqrt3-dark.png#only-dark)

For the figure we take `energies=np.linspace(-4,3,300)`, since the default
window starts at $-3$, the bottom of the band. The color scale is
logarithmic, so that the weak shadow band is visible. At K and K' the charge
order splits the bottom of the band into two states, at $-3.0t$ and $-2.6t$.
The shadow band is the faint line that rises from M up to about $-0.5t$, and
it crosses the main band at about $1.3t$, once between $\Gamma$ and K and
once between K' and $\Gamma$, where a small gap opens.

??? example "Code of this figure (documentation/figures/unfolding_sqrt3.py)"

    ```python
    --8<-- "unfolding_sqrt3.py"
    ```

## Unfolded Fermi surface

A defect or a charge order needs a supercell, and the Fermi surface of a
supercell is folded into its small Brillouin zone. With `operator="unfold"`,
the spectral weight is projected back onto the Brillouin zone of the
primitive cell, as ARPES sees it (the formula is in
[Folding and unfolding](#folding-and-unfolding)). The supercell must be
built with `store_primal=True`, and `nsuper` stretches the mesh over the
primitive Brillouin zone:

```python
import numpy as np
from pyqula import geometry
g0 = geometry.triangular_lattice()
n = 3 # size of the supercell
g = g0.get_supercell(n,store_primal=True)
h = g.get_hamiltonian()
h.add_onsite(lambda r: 100.0 if np.linalg.norm(r-g.r[0])<1e-1 else 0.0) # a point defect

out = h.get_multi_fermi_surface(nk=50,energies=np.linspace(-4,4,100),delta=0.1,
        nsuper=n,operator="unfold")
```

Here the momenta are in units of $2\pi/a$ with $a$ the shorter lattice vector
of the supercell, so `nsuper=n` gives the window of the primitive cell when
the supercell has the same shape. For any supercell, use `primal_mesh=True`
instead. The mesh is then drawn in the Brillouin zone of the primitive cell,
in units of $2\pi/a$ of the primitive cell, and each point is computed at the
equivalent momentum of the supercell:

```python
import numpy as np
from pyqula import geometry
g0 = geometry.triangular_lattice() # primitive geometry
g = g0.get_supercell(np.sqrt(3),store_primal=True) # sqrt(3) x sqrt(3) supercell
h = g.get_hamiltonian() # Hamiltonian of the supercell
h.add_onsite(lambda r: 0.6 if np.linalg.norm(r-g.r[0])<1e-1 else 0.0) # charge order
(kx,ky,fs) = h.get_fermi_surface(e=0.0,nk=50,delta=0.1,operator="unfold",
        primal_mesh=True) # unfolded Fermi surface, on the primitive mesh
```

The result is on the same mesh and in the same coordinates as the Fermi
surface of the primitive cell, so the two can be compared point by point.
For a supercell without any modulation, the two maps are the same, up to a
factor equal to the number of primitive cells in the supercell. Note that a supercell with a
non-integer size, as $\sqrt 3$ here, is rotated so that its first lattice
vector is along $x$, and its Fermi surface is drawn in this rotated frame.

![Unfolded Fermi surfaces at zero energy, of a point defect in a 3x3 supercell and of a three-sublattice charge order in a sqrt(3)xsqrt(3) supercell.](img/spectral_unfoldfs.png#only-light)
![Unfolded Fermi surfaces at zero energy, of a point defect in a 3x3 supercell and of a three-sublattice charge order in a sqrt(3)xsqrt(3) supercell.](img/spectral_unfoldfs-dark.png#only-dark)

Both maps are at zero energy, in units of $2\pi/a$ of the primitive cell.
On the left, the frame of `h.get_multi_fermi_surface()` closest to zero
energy, $\omega=-0.04t$, with the mesh divided by `n` to have the same
units. The point defect is strong, one site in nine, and the circle of the
clean lattice becomes a hexagon of about the same size, with weak shadow
lines of the folded copies around it. On the right, the charge order of
$0.6$ leaves the circle of radius $0.38$ almost unchanged at this energy.
The neighboring circles are around $(\pm 1.15,0)$ and $(\pm 0.58,\pm 1)$,
the reciprocal lattice of the rotated frame. For the figure we take `nk=100`
instead of `nk=50`, so that the circle is a smooth line. The largest weight
is $58$, three times the one of the primitive cell, as expected for three
primitive cells in the supercell.

??? example "Code of this figure (documentation/figures/spectral_unfoldfs.py)"

    ```python
    --8<-- "spectral_unfoldfs.py"
    ```

See `examples/readme_examples/unfolding_FS/main.py` for a runnable script.

## Unfolding a large supercell with the kernel polynomial method

The cases where unfolding matters most, a moire pattern or a disordered
region, have the largest supercells, and there diagonalizing the Hamiltonian
at each k-point is too expensive. With
`h.get_kdos_bands(operator="unfold",mode="KPM")`, each term
$\langle \mathbf k,\alpha|\delta(\omega-H)|\mathbf k,\alpha\rangle$ of the
formula of [Folding and unfolding](#folding-and-unfolding) is computed with
a Chebyshev expansion (see
[Kernel polynomial method](kpm.md)), started from the Bloch state
$|\mathbf k,\alpha\rangle$ itself. So no random vectors are needed, and the
result has no statistical noise:

```python
import numpy as np
from pyqula import geometry
from pyqula import potentials
g0 = geometry.triangular_lattice() # primitive geometry
g = g0.get_supercell(12,store_primal=True) # supercell of 144 primitive cells
h = g.get_hamiltonian() # Hamiltonian of the supercell
fmoire = potentials.commensurate_potential(g,n=3,minmax=[0,1]) # moire potential
h.add_onsite(fmoire) # onsite energy following the moire
kpath = g.get_unfolded_kpath(nk=300) # primitive k-path, in supercell coordinates
(k,e,d) = h.get_kdos_bands(operator="unfold",mode="KPM",delta=5e-2,kpath=kpath,
        energies=np.linspace(-3,-1,200)) # unfolded weight, with the KPM
```

![Unfolded spectral function of a triangular lattice with a moire potential, computed with the kernel polynomial method.](img/unfolding_kpm.png#only-light)
![Unfolded spectral function of a triangular lattice with a moire potential, computed with the kernel polynomial method.](img/unfolding_kpm-dark.png#only-dark)

The moire potential splits the bottom of the band into minibands. The lowest
state is at K and K', at about $-2.7t$, above the $-3t$ of the clean lattice
because the potential is positive. It is separated by a gap from the next
minibands, which start at about $-2.5t$. Around M you see several copies of
the band, shifted by the moire wavevectors, each one with a part of the
weight.

The k-path needs more points than for a band structure. Between two
neighboring k-points a steep band moves in energy, and if this step is
larger than `delta` the band shows up as a row of separate dots. With
`nk=100` the steep branches of the map break into such dots. With `nk=300`
they are continuous lines, and the map does not change any more when we go
to `nk=600`. There is no other convergence parameter: the expansion has no
random vectors, and the
number of polynomials follows from `delta`.

??? example "Code of this figure (documentation/figures/unfolding_kpm.py)"

    ```python
    --8<-- "unfolding_kpm.py"
    ```

The output is the same as with `mode="ED"`, with the same weight under each
band. Only the line shape is different: the Chebyshev expansion broadens each
band with its kernel, with a number of polynomials set by `delta`, and not
with a Lorentzian. The cost of each k-point grows linearly with the number of
sites of the supercell, not with its cube, so supercells with thousands of
sites are possible. A smaller `delta` needs proportionally more polynomials.

## Unfolding a finite system

A finite system, a flake or a quantum dot, has no Brillouin zone. When it is
cut from a lattice, we can still ask how much of each Bloch state of the
lattice it contains. This is the momentum-resolved spectral function of the
flake, and it shows how the bands of the infinite lattice survive in a finite
piece of it. Let $i$ be the sites of the flake, $\alpha(i)$ the orbital of the
primitive cell that site $i$ is a copy of, and $\mathbf n_i$ the integer
coordinates of its copy of the primitive cell. The Bloch states are plane waves
on the sites of the flake,

$$
|\mathbf k,\alpha\rangle = \sum_{i,\ \alpha(i)=\alpha} w(\mathbf r_i)\, e^{2\pi i\,\mathbf k\cdot\mathbf n_i}\,|i\rangle ,
$$

and the spectral function is the same as before,
$A(\mathbf k,\omega) = \sum_\alpha \langle \mathbf k,\alpha|\,\delta(\omega-H)\,|\mathbf k,\alpha\rangle$,
now with $H$ the Hamiltonian of the flake. Here $\mathbf k$ is in the reduced
coordinates of the primitive cell. $w(\mathbf r)$ is an envelope, equal to one
by default. The total weight at each $\mathbf k$ is
$\sum_i w(\mathbf r_i)^2$ times the number of orbitals on each site, which is
the number of orbitals of the flake when $w=1$, as for a supercell.

We give the primitive geometry `g0` to the operator `"unfold"`, and use the
k-path of the primitive cell:

```python
import numpy as np
from pyqula import geometry
from pyqula import islands
g0 = geometry.honeycomb_lattice() # primitive geometry, the lattice of the flake
g = islands.get_geometry(name="honeycomb",n=30,nedges=6) # hexagonal flake
h = g.get_hamiltonian() # Hamiltonian of the flake
kpath = g.get_unfolded_kpath(g0=g0,nk=200) # k-path of the primitive cell
op = h.get_operator("unfold",g0=g0) # Bloch states of the primitive cell
(k,e,d) = h.get_kdos_bands(operator=op,mode="KPM",delta=5e-2,
        kpath=kpath) # unfolded weight, with the KPM
```

The flake has 5400 sites. Each site is matched to its orbital of the primitive
cell by its position, so the flake can be shifted, but not rotated or strained
with respect to `g0`. With `mode="KPM"` the cost is the same as for a
supercell of the same size, and grows linearly with the number of sites. For a
small flake, `mode="ED"` gives the same result from the eigenstates.

The edge of the flake is sharp, and it adds its own physics. To remove it, or
to look at only one region of a large flake, we give an envelope:

```python
R = np.max(np.linalg.norm(g.r,axis=1)) # radius of the flake
w = lambda r: np.exp(-np.sum(r**2)/(R/2)**2) # smooth envelope
op = h.get_operator("unfold",g0=g0,envelope=w) # Bloch states, with the envelope
(k,e,d) = h.get_kdos_bands(operator=op,mode="KPM",delta=5e-2,
        kpath=kpath) # unfolded weight of the center of the flake
```

![Unfolded spectral function of a hexagonal graphene flake, with a sharp edge and with a smooth envelope.](img/unfolding_flake.png#only-light)
![Unfolded spectral function of a hexagonal graphene flake, with a sharp edge and with a smooth envelope.](img/unfolding_flake-dark.png#only-dark)

Both maps show the two bands of graphene, with the Dirac points at K and K'.
With the sharp edge, on the left, there is also a flat line of weight at zero
energy, between K and K'. These are the zero modes localized at the zigzag
edges of the flake, which exist only for momenta between the two Dirac points.
With the envelope, on the right, the weight comes from the center of the flake,
and the edge states are gone. The price is a broadening in momentum of the
order of the inverse width of $w(\mathbf r)$, which you see as slightly wider
bands. An envelope centered at another point $\mathbf r_0$ gives the spectral
function of the region around $\mathbf r_0$, for example of one domain of an
inhomogeneous system.

??? example "Code of this figure (documentation/figures/unfolding_flake.py)"

    ```python
    --8<-- "unfolding_flake.py"
    ```

See `examples/0d/unfolding/main.py` for a runnable script.
