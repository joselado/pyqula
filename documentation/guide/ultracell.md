# Long-range modulations

In this page we see how to compute a crystal whose potential, exchange field
or pairing changes slowly over many unit cells, with the ultracell. We first
compute the spectral function of graphene under a slow potential. Then we
compute the local density of states and the charge over a modulation. Then
we keep only the low-energy states of a unit cell with many orbitals, and
reach a much larger ultracell from the harmonics of the modulation. At the
end we compute a self-consistent mean field over the modulation.

## A modulation over many cells

A charge density wave, a superlattice defined by a gate or a magnetic texture
can repeat only every tens or hundreds of unit cells. The atoms are still
periodic, and only a slow envelope changes from cell to cell. The smallest
cell that holds the whole modulation is a supercell of $N=n_1n_2n_3$ unit
cells. This is what is called the ultracell.

Without the modulation, the eigenstates of the ultracell at a momentum
$\mathbf k_S$ are Bloch states of the unit cell. They have the $N$ momenta

$$
\mathbf p_{\mathbf q} = \frac{\mathbf k_S+\mathbf q}{\mathbf n},
\qquad \mathbf q\in\mathbb Z_{n_1}\times\mathbb Z_{n_2}\times\mathbb Z_{n_3},
$$

component by component, in reduced coordinates. We write the modulated
ultracell, $H_S=H_0+\delta H$, in these states:

$$
H_{\mathbf q m,\mathbf q'm'} = \delta_{\mathbf q\mathbf q'}\,\delta_{mm'}\,
\varepsilon_m(\mathbf p_{\mathbf q})
+ \langle \mathbf p_{\mathbf q},m|\,\delta H\,|\mathbf p_{\mathbf q'},m'\rangle .
$$

Here $\varepsilon_m(\mathbf p)$ are the bands of the unit cell,
$|\mathbf p,m\rangle$ its Bloch states, and $\delta H$ the modulation. The
diagonal is the band structure of the unit cell. The modulation couples two
momenta that differ by one of its wavevectors $\mathbf Q$. With every state
kept, this matrix is exactly the supercell, written in another basis. This is
the ultra long-range method of
[arXiv:2008.12573](https://arxiv.org/abs/2008.12573), written for a
tight-binding basis.

We build the ultracell as a supercell, and add the modulation to it with the
usual methods. Then `h.get_ultracell(hs)` solves it, with `h` the unit cell.
For concreteness we take graphene and a potential
$V(\mathbf r)=V_0\cos(2\pi x_1/n)$, with $x_1$ the coordinate along
$\mathbf a_1$ in units of the lattice vector. It has one period over $n=20$
cells and $V_0=0.3t$:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # unit cell of graphene
h = g.get_hamiltonian() # first-neighbor hopping, t=1
n = 20 # period of the modulation, in unit cells along a1
hs = h.get_supercell([n,1]) # the ultracell, written as a supercell
b1 = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T)[0] # b1.r is the coordinate along a1
V0 = 0.3 # amplitude of the potential, in units of t
hs.add_onsite(lambda r: V0*np.cos(2*np.pi*b1.dot(r)/n)) # one period over n cells
u = h.get_ultracell(hs) # hs solved in the Bloch states of graphene
(k,e,a) = u.get_kdos_bands(energies=np.linspace(-1.5,1.5,301),nk=400,delta=0.02)
```

`b1.dot(r)` is the coordinate $x_1$ of the position `r`. `u.get_kdos_bands()`
returns the unfolded spectral function $A(\mathbf k,\omega)$ along the k-path
of the unit cell, in the same form as `h.get_kdos_bands()`: `k` is the
position along the path, `e` the energy and `a` the spectral function. Each
basis state has one momentum of the unit cell, so the unfolded weight comes
directly from the coefficients of the states. It is the weight per unit cell:
without the potential, `a` is exactly `h.get_kdos_bands()` of graphene. This
is what ARPES measures on a crystal with a superlattice.

![Unfolded spectral function of graphene under a potential with one period over 20 unit cells.](img/ultracell_unfolding.png#only-light)
![Unfolded spectral function of graphene under a potential with one period over 20 unit cells.](img/ultracell_unfolding-dark.png#only-dark)

The potential mixes each Bloch state with the states at
$\mathbf k\pm\mathbf Q$, with $\mathbf Q=\mathbf b_1/n$. Between $\Gamma$ and
K each band keeps most of its weight, and gets weaker replicas on both sides,
about a third as bright. Near M the band of graphene, at $\omega=\pm t$,
spreads into a ladder of discrete levels from $0.72t$ to $1.28t$, just
inside $t\pm V_0$. At M the band is a saddle point and changes slowly with
momentum, so the potential, and not the kinetic energy, sets these levels.
Near K and K' the Dirac cone and its replicas cross.

??? example "Code of this figure (documentation/figures/ultracell_unfolding.py)"

    ```python
    --8<-- "ultracell_unfolding.py"
    ```

The keywords that change the result:

- `emax=None` in `h.get_ultracell()`: keep the states of the unit cell with
  energy up to `emax`; `None` keeps all of them, which is the supercell
  exactly (see [Keeping only the low-energy states](#keeping-only-the-low-energy-states))
- `window=None` in `h.get_ultracell()`: keep the states with energy between
  `emin` and `emax`, `window=(emin,emax)`. The states below `emin` are
  frozen: they are full, they enter the density as a density with the
  period of the lattice, and they do not respond to the modulation. This
  pays off for a wide multi-orbital model, where the deep bands are far
  from the modulated states. `emax=x` is the same as `window=(None,x)`
- `rebuild_basis=False` in `h.get_ultracell()`: with `True`, the states at
  each momentum are those of the lattice-periodic part of `hs` instead of
  those of `h`, which only matters with a cut and a modulation whose
  average over the cells is not zero
- `energies`, `delta`, `nk` and `kpath` in `u.get_kdos_bands()`: the same as
  in `h.get_kdos_bands()`, with the k-path of the unit cell

The modulation can be anything that pyqula adds to a supercell: an onsite
potential, an exchange field with `hs.add_exchange()`, a pairing with
`hs.add_swave()`, or hoppings that change from cell to cell. The supercell
must keep every site.

See `examples/2d/ultracell/main.py`.

## A supercell along other vectors: the Kekule order

The supercell does not have to be along the lattice vectors of the unit cell.
An example is the $\sqrt3\times\sqrt3$ cell of a Kekule order of graphene, a
modulation of the first-neighbor hoppings with the wavevector
$\mathbf K-\mathbf K'$. Its lattice vectors are $\mathbf A_S=M\mathbf A$ with an
integer matrix $M$, and the momenta that fold onto $\mathbf k_S$ are then
$\mathbf p_{\mathbf q}=M^{-1}(\mathbf k_S+\mathbf q)$. `h.get_supercell()` takes
the matrix $M$ in place of the number of repetitions:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # unit cell of graphene
h = g.get_hamiltonian(has_spin=False) # first-neighbor hopping, t=1
M = [[2,1,0],[-1,1,0],[0,0,1]] # the sqrt3 x sqrt3 cell, A_S = M A
hs = h.get_supercell(M) # the ultracell, written as a supercell
hs.add_kekule(0.1) # the Kekule modulation of the hoppings
u = h.get_ultracell(hs) # the momenta fold with the matrix of the cell
(k,e,a) = u.get_kdos_bands(energies=np.linspace(-1.,1.,301),nk=400,delta=0.01)
```

![The unfolded spectral function of graphene with a Kekule order, along the k-path of graphene.](img/ultracell_kekule.png#only-light)
![The unfolded spectral function of graphene with a Kekule order, along the k-path of graphene.](img/ultracell_kekule-dark.png#only-dark)

The Kekule order couples $\mathbf K$ and $\mathbf K'$, which both fold onto the
center of the small Brillouin zone, so it opens a gap at the Dirac point. The
unfolded spectral function shows this gap at $\mathbf K$ and at $\mathbf K'$:
the levels closest to zero energy are at $\pm0.1t$ for `add_kekule(0.1)`, a gap
of $0.2t$. Away from the Dirac points the weight follows the bands of graphene.
This is what ARPES sees on graphene with a Kekule order.

??? example "Code of this figure (documentation/figures/ultracell_kekule.py)"

    ```python
    --8<-- "ultracell_kekule.py"
    ```

See `examples/2d/ultracell_kekule/main.py`.

## Local density of states and charge

We will now see what STM sees over a modulation in two dimensions, and the
charge that the modulation induces. We take spinless graphene and a potential
with threefold symmetry and a period of $n=30$ cells along $\mathbf a_1$ and
$\mathbf a_2$,

$$
V(\mathbf r) = V_0\left[\cos\frac{2\pi x_1}{n}+\cos\frac{2\pi x_2}{n}
+\cos\frac{2\pi (x_1-x_2)}{n}\right],
$$

which goes from $-1.5V_0$ to $3V_0$, with $V_0=0.1t$:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # unit cell of graphene
h = g.get_hamiltonian(has_spin=False) # spinless, first-neighbor hopping t=1
n = 30 # period of the modulation, in unit cells along a1 and a2
hs = h.get_supercell([n,n]) # the ultracell, written as a supercell
B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T) # B@r are the coordinates along a1, a2
V0 = 0.1 # amplitude of each plane wave, in units of t
def V(r): # a potential with the period of the ultracell and threefold symmetry
    x1,x2 = 2*np.pi*(B@r)[0:2]/n
    return V0*(np.cos(x1) + np.cos(x2) + np.cos(x1-x2))
hs.add_onsite(V) # add it to the ultracell
u = h.get_ultracell(hs) # hs solved in the Bloch states of graphene
(x,y,d) = u.get_ldos(e=0.0,delta=0.03,nk=2) # LDOS at the Dirac energy
dn = u.get_vev(nk=2) - 0.5 # extra charge on each site, Fermi level at zero
(Q,f) = u.get_harmonics(dn) # its Fourier components, per unit-cell site
```

`u.get_ldos()` returns the positions `x`, `y` of the sites of the ultracell
and the local density of states `d` at the energy `e`. It has the
normalization of `h.get_ldos()` of the supercell. `u.get_vev()` returns the
occupation of each site with the Fermi level at zero energy, so `dn` is the
charge each site gains or loses with respect to half filling. With an
operator, for example `u.get_vev(operator="sz")`, it returns the expectation
value of that operator on each site. `u.get_harmonics()` gives the Fourier
components $n_{\mathbf Q}$ of a quantity over the cells, with one column per
site of the unit cell, and `Q` the wavevectors in reduced coordinates of the
unit cell.

![The potential and the local density of states at zero energy over four ultracells of graphene.](img/ultracell_ldos.png#only-light)
![The potential and the local density of states at zero energy over four ultracells of graphene.](img/ultracell_ldos-dark.png#only-dark)

The figure shows four ultracells. Locally, the electrons see graphene with
its Dirac point shifted to $V(\mathbf r)$, and the density of states of
graphene grows as $|\omega-V|$. The map follows this picture. The LDOS at
$\omega=0$ is 0.048 on the maxima of the potential, where $V=0.3t$. This is
about twice the 0.022 on its minima, where $V=-0.15t$. It is lowest, 0.020,
on the lines where $V$ vanishes, where only the broadening `delta` gives
weight. The extra charge follows $-V$: electrons gather where the potential
is low, and the correlation between `dn` and $-V$ is 0.997. Its six largest
harmonics are at the $\pm\mathbf Q$ of the three plane waves, all equal to
$9.6\times10^{-4}$, as the threefold symmetry requires. The ratio to the
amplitude $V_0/2$ of each wave, $0.019/t$, is at linear order the static
charge response of graphene at $\mathbf Q$ (see
[Charge response and RKKY](charge-response.md)).

??? example "Code of this figure (documentation/figures/ultracell_ldos.py)"

    ```python
    --8<-- "ultracell_ldos.py"
    ```

The keywords that change the result:

- `e` and `delta` in `u.get_ldos()`: the energy and the half width of the
  Lorentzian of each level
- `nk` in `u.get_ldos()`, `u.get_vev()` and `u.get_dos()`: the k-mesh of the
  ultracell, one number for every direction or one per direction. The
  momenta of the unit cell that it samples form a mesh $n$ times denser, so
  a long direction of the ultracell needs few points. For the
  state of a mean field, `u.get_vev()` takes by default the k-mesh of that
  calculation, on which the charge is the one of the filling
- `operator` in `u.get_vev()`: the operator resolved on each site, a name
  such as `"sz"` or a matrix of the supercell

`u.get_dos()` gives the density of states per unit cell, with the same
keywords as `h.get_dos()`.

## Keeping only the low-energy states

For a unit cell with few orbitals, the ultracell has the size of the
supercell. Then a supercell with the
[kernel polynomial method](kpm.md) is just as fast. The ultracell pays off
when the unit cell has many orbitals and the physics lives in a few bands, as
in a moire cell or a Wannier Hamiltonian of a real material. Then we keep only
the states of the unit cell with energy up to `emax`. The matrix becomes much
smaller, and the one approximation is that the states above `emax` do not
take part in the modulated states.

For concreteness we take a $4\times4$ cell of the triangular lattice with a
moire potential, 16 orbitals, and a slow modulation of at most $0.1t$ over
$9\times9$ of these cells:

```python
import numpy as np
from pyqula import geometry, potentials
g = geometry.triangular_lattice().get_supercell(4) # a 4x4 cell of the triangular lattice
h = g.get_hamiltonian(has_spin=False) # 16 orbitals per cell
h.add_onsite(potentials.commensurate_potential(g,n=3,minmax=[0,2])) # moire potential, periodic on the cell
n = 9 # period of the slow modulation, in moire cells
hs = h.get_supercell([n,n]) # the ultracell, 81 moire cells
B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T) # B@r are the coordinates along a1, a2
def V(r): # slow modulation, 0.1 t at most
    x1,x2 = 2*np.pi*(B@r)[0:2]/n
    return 0.05*(np.cos(x1) + np.cos(x2))
hs.add_onsite(V)
kS = [0.13,0.29,0.] # a Bloch momentum of the ultracell
e0 = np.linalg.eigvalsh(h.get_ultracell(hs).get_hk_gen()(kS)) # every state, exact
low = e0[e0<-1.9] # the levels we care about
for emax in [-1.8,-1.7,-1.5]:
    u = h.get_ultracell(hs,emax=emax) # keep the states up to emax
    m = u.get_hk_gen()(kS) # the ultracell matrix
    e = np.linalg.eigvalsh(m)
    print(emax,m.shape[0],np.max(np.abs(e[0:len(low)]-low)))
```

`u.get_hk_gen()` returns the function that gives the ultracell matrix at a
momentum of the ultracell. With every state the matrix has 1296 rows, the
size of the supercell. With `emax=-1.7` it has 150 rows, and the 89 levels
below $-1.9t$ agree with the full basis to $3\times10^{-4}t$. With
`emax=-1.8` they are off by $5\times10^{-3}t$, and with `emax=-1.5` by
$2\times10^{-4}t$. A state at a distance $\Delta E$ in energy enters the
modulated states with a weight of order $(\delta H/\Delta E)^2$. So we keep a
margin above the energies we look at, about twice the size of the modulation.
The cut is in energy and not in band index. Here the lowest band of the moire
cell reaches $-1.72t$ and the second one starts at $-1.95t$, so the levels
below $-1.9t$ need both bands. A degenerate level at the cut is kept whole.
You check the cut by raising `emax` until the numbers you need stop changing.

## A large ultracell from the harmonics of the modulation

We will now see how to reach a much larger ultracell, when the modulation is
an onsite potential or an exchange field. Such a modulation acts on each
site alone, so we do not need the supercell. We only need its Fourier
components over the cells,

$$
W_{\mathbf Q} = \frac1N\sum_{\mathbf R} e^{-i\mathbf Q\cdot\mathbf R}\,
W(\mathbf R),
$$

where $W(\mathbf R)$ is the potential $V(\mathbf r)$ plus the exchange field
$\mathbf B(\mathbf r)\cdot\boldsymbol\sigma$ on the sites of the cell
$\mathbf R$, and $\mathbf Q$ are the wavevectors of the ultracell. The matrix
of the ultracell is then

$$
H_{\mathbf q m,\mathbf q'm'} = \delta_{\mathbf q\mathbf q'}\,\delta_{mm'}\,
\varepsilon_m(\mathbf p_{\mathbf q})
+ u_m^\dagger(\mathbf p_{\mathbf q})\,
W_{\mathbf p_{\mathbf q}-\mathbf p_{\mathbf q'}}\,
u_{m'}(\mathbf p_{\mathbf q'}),
$$

with $u_m(\mathbf p)$ the Bloch eigenvectors of the unit cell. It is the
same matrix as before, written with the harmonics. A smooth modulation has
only a few harmonics, so each momentum couples to a few others and the
matrix is mostly zeros. Then we do not diagonalize it. We only multiply it
by vectors, with the [kernel polynomial method](kpm.md) for the spectral
function and with ARPACK for the states near one energy.

We take the moire cell of the previous section, now with the slow
modulation over $45\times45$ moire cells, 32400 orbitals:

```python
import numpy as np
from pyqula import geometry, potentials
g = geometry.triangular_lattice().get_supercell(4) # a 4x4 cell of the triangular lattice
h = g.get_hamiltonian(has_spin=False) # 16 orbitals per cell
h.add_onsite(potentials.commensurate_potential(g,n=3,minmax=[0,2])) # moire potential, periodic on the cell
n = 45 # period of the slow modulation, in moire cells
B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T) # B@r are the coordinates along a1, a2
def V(r): # slow modulation, 0.1 t at most
    x1,x2 = 2*np.pi*(B@r)[0:2]/n
    return 0.05*(np.cos(x1) + np.cos(x2))
u = h.get_ultracell([n,n],onsite=V,emax=-1.7) # only the harmonics of V are kept
energies = np.linspace(-2.25,-1.75,201)
(k,e,a) = u.get_kdos_bands(energies=energies,delta=0.005,nk=120,mode="KPM")
(x,y,d) = u.get_ldos(e=-1.9,delta=0.001,nk=1,num_bands=400)
```

The first argument of `h.get_ultracell()` is now the size of the supercell,
as `h.get_supercell()` takes it, and `onsite=V` is the modulation. The
function is evaluated on the same positions as in `hs.add_onsite(V)` on
`hs = h.get_supercell([n,n])`, and the result is the ultracell of that
supercell, to rounding. `exchange=` takes the exchange field in the same way
as `hs.add_exchange()`. This $V$ has four harmonics, $\pm\mathbf b_1/n$ and
$\pm\mathbf b_2/n$, and `u.modulation.nharmonics` gives that number.

![Unfolded spectral function and local density of states of a moire cell under a modulation over 45x45 moire cells.](img/ultracell_harmonics.png#only-light)
![Unfolded spectral function and local density of states of a moire cell under a modulation over 45x45 moire cells.](img/ultracell_harmonics-dark.png#only-dark)

On the left is the unfolded spectral function from `mode="KPM"`. Away from
the band edges each band keeps its dispersion, and near $\Gamma$ it is cut
into the discrete levels of the folding over $45\times45$ cells. At the bottom of the band,
near $-2.2t$, and near $-2.0t$ at M, the band breaks into a ladder of flat
levels. There the band is flat, so the potential and not the kinetic energy
sets the levels, as near M in graphene above. With `mode="KPM"` the
spectral function at each momentum takes about 0.2 seconds on one core. A
full diagonalization of the 3753 states kept takes about 30 seconds.

On the right is the local density of states at $\omega=-1.9t$, from the 400
states nearest this energy at the momentum $\mathbf k_S=0$. It is largest on
the lines where $V$ is close to zero, about twice its value where $|V|$ is
largest. This is what STM would see over the modulation. The states left out
still add the tails of their Lorentzians. If the kept states cover the
energies within $D$ of $\omega$, the tails miss about $2\delta/(\pi D)$ of
the local density of states. Here $D\approx0.02t$ and $\delta=0.001t$, and
the result is within 3% of the one with every state. So a small `delta`
needs few states, and a large `delta` needs many: with $\delta=0.005t$ the
same 400 states would miss about 15%.

??? example "Code of this figure (documentation/figures/ultracell_harmonics.py)"

    ```python
    --8<-- "ultracell_harmonics.py"
    ```

The keywords that change the result:

- `onsite=None` and `exchange=None` in `h.get_ultracell()`: the onsite
  potential and the exchange field, a function of the position, one value,
  or one value per site of the supercell
- `mode="ED"` in `u.get_kdos_bands()`: `"KPM"` expands the spectral
  function in Chebyshev polynomials. Each level is a peak with the shape of
  the Jackson kernel instead of a Lorentzian. Its half width is `delta` at
  the center $c$ of the energy range, and it narrows toward the edges as
  $\delta\sqrt{1-(E-c)^2/s^2}$, with $s$ half of the range. The weight of
  each level is right, so near the edges of the bands the peaks are too
  tall. In this example the half width is about $0.3\delta$ at the lowest level
  and $0.5\delta$ near $-2.2t$; use `mode="ED"` when the height matters there
- `scale=None` in `u.get_kdos_bands()`: with `mode="KPM"`, a bound of the
  energies of the ultracell about zero, so that $c=0$ and $s$ is `scale`;
  `None` finds the energy range of the ultracell
- `num_bands=None` in `u.get_ldos()`: keep only the `num_bands` states
  nearest the energy at each momentum, found with ARPACK

This ultracell has no supercell, so it has no `u.get_vev()` and no mean
field. A modulation of the hoppings or of the pairing also needs the
supercell, as in the sections above.

See `examples/2d/ultracell_harmonics/main.py`.

## Mean field over the modulation

We will now see how a self-consistent mean field responds to a slow
modulation. `u.get_mean_field_hamiltonian()` runs the mean field of the
supercell with the keywords of `h.get_mean_field_hamiltonian()` (see
[Mean-field Hubbard models](mean-field.md)). At each iteration the density
matrix, the Fermi level and the band energy come from the ultracell states.
With every state kept, it converges to the mean field of the supercell
itself. It returns the ultracell of the converged mean-field Hamiltonian, so
every method above applies to the interacting state.

For concreteness we take a paramagnetic insulator, the honeycomb lattice with
onsite energies $+1$ on A and $-1$ on B, a gap of $2t$. We apply an exchange
field $B_0\cos(2\pi x_1/n)\,\sigma_z$ with $B_0=0.05t$ and $n=24$, and see
how a Hubbard $U=1.5t$ changes the moment it induces:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # unit cell of the honeycomb lattice
h = g.get_hamiltonian() # spinful, first-neighbor hopping t=1
h.add_sublattice_imbalance(1.0) # +1 on A and -1 on B, a gap of 2t
n = 24 # period of the modulation, in unit cells along a1
hs = h.get_supercell([n,1]) # the ultracell, written as a supercell
b1 = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T)[0] # b1.r is the coordinate along a1
B0 = 0.05 # amplitude of the exchange field, in units of t
hs.add_exchange(lambda r: [0.,0.,B0*np.cos(2*np.pi*b1.dot(r)/n)]) # along z
u = h.get_ultracell(hs) # hs solved in the Bloch states of the unit cell
nk = [2,12] # k-mesh of the ultracell: the ultracell is 24 cells long along a1
m0 = u.get_vev(operator="sz",nk=nk) # induced moment without interaction
u2 = u.get_mean_field_hamiltonian(U=1.5,filling=0.5,mf="ferroZ",nk=nk) # Hubbard U
m = u2.get_vev(operator="sz",nk=nk) # induced moment with the Hubbard U
x = np.array([b1.dot(r) for r in u2.hs.geometry.r]) # coordinate along a1
```

`u2.hs` is the converged mean-field supercell, and `m0` and `m` are the
moments on each site without and with the interaction. The k-mesh has one
number per direction. The ultracell is 24 cells long along $\mathbf a_1$
and one cell along $\mathbf a_2$, so it needs few points along the first
and more along the second. The initial guess `mf="ferroZ"` is a moment
along $z$, the axis of the field, so the loop does not have to remove an
in-plane moment that the field cannot sustain.

![The moment induced by a slow exchange field on a gapped honeycomb lattice, without and with a Hubbard U.](img/ultracell_meanfield.png#only-light)
![The moment induced by a slow exchange field on a gapped honeycomb lattice, without and with a Hubbard U.](img/ultracell_meanfield-dark.png#only-dark)

The moment follows the field cell by cell, with the opposite sign, since
`add_exchange` adds $\mathbf B\cdot\boldsymbol\sigma$ and lowers the energy
of the spin opposite to $\mathbf B$. Without the interaction the largest
moment is $1.38\times10^{-4}$. With $U=1.5t$ it is $2.51\times10^{-4}$, a
factor 1.82 larger on both sublattices. The insulator stays paramagnetic,
and the Hubbard $U$ only enhances its spin response. At linear order, this
factor is the RPA enhancement of the spin response at the wavevector of the
field. The factor is 1.82 on the mesh `[2,12]` and on a mesh twice finer
along $\mathbf a_2$. As for any mean field, check the
k-mesh before trusting a number: on a lattice that the modulation dopes
locally, into a metal, the mesh along $\mathbf a_2$ has to be much finer.

??? example "Code of this figure (documentation/figures/ultracell_meanfield.py)"

    ```python
    --8<-- "ultracell_meanfield.py"
    ```

The keywords that change the result:

- `U`, `V1`, `V2`, `V3`, `filling`, `mf`, `T`, `mix` and `tol`: as in
  `h.get_mean_field_hamiltonian()`, for a normal-state Hamiltonian
- `J1`, `J2`, `J3` and `Jr`: the spin-spin exchange, as in
  `h.get_mean_field_hamiltonian()`, for a spinful Hamiltonian
- `nk=1`: the k-mesh of the ultracell, one number for every direction or
  one per direction
- `return_total_energy=False`: also return the total energy of the
  supercell
- `rebuild_basis=True`: with a cut, rebuild the basis at each iteration
  from the lattice-periodic part of the mean field. The states of the clean
  unit cell miss a uniform moment: for the antiferromagnet of graphene at
  $U=3t$ cut at `emax=0.5`, they left the moment 0.41 off, and the rebuilt
  basis 0.004 off

A superconducting mean field works the same way on a Hamiltonian with the
Nambu degree of freedom. There the cut `emax` keeps the Bogoliubov-de Gennes
(BdG) states with $|E|\le E_\mathrm{max}$, measured from the chemical
potential, and the deep states are frozen with their pairing. So a uniform
pairing is exact for any `emax`, also below the gap. The modulated part of
the pairing converges slowly with `emax`, because the frozen states do not
respond to the modulation, so we check it by raising `emax`. On a chain with
$U=-2t$ under a slow potential, `emax=2` gave a modulation of 0.047 against
0.032 with every state, and `emax=3` gave 0.036. A cut on a
Nambu Hamiltonian needs `rebuild_basis=True`, since the chemical potential
moves during the loop. `u.get_vev(operator="spair")` gives the complex expectation
value of the s-wave pairing on each site.

The pairing can also die in the loop, for example under a Zeeman field. The
state is then a metal, written as a BdG Hamiltonian. On a finite mesh the
levels of a metal are discrete, and some of them are degenerate at the Fermi
energy. The filling may ask to fill these levels only in part, and then no
Fermi energy gives the requested charge. In that case the loop fills these
levels in part, so the state holds the filling, as it does for a supercell.
With every state kept, the charge, the energy and the Fermi energy are those
of the supercell. With a cut, these levels can sit slightly away from the
Fermi energy. The charge then keeps a small error and the loop prints a
message; a larger `T` removes it, and on a chain of six cells `T=1e-3` was
enough. When the pairing is of the order of `T`, the loop can go round
between the paired state and the metal and not converge.
