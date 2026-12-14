# Spin susceptibility, RPA and magnons

In [Charge response and RKKY](charge-response.md) we computed the bare
response of non-interacting electrons. Now we add the interactions, in the
random phase approximation (RPA), and we find the collective modes of an
interacting state: magnons in a magnet and plasmons in the charge channel.
The interacting state is a mean-field Hamiltonian, obtained as in
[Mean-field Hubbard models](mean-field.md).

## Spin susceptibility in the RPA

When we perturb an interacting system, the perturbation moves some electrons,
this changes the mean field that the other electrons feel, and this moves
more electrons. Summing this series gives the RPA response,

$$
\chi_{\rm RPA}(q,\omega) = \chi_0(q,\omega)\,\left[1 - V(q)\,\chi_0(q,\omega)\right]^{-1},
$$

where $\chi_0$ is the bare response matrix of the mean-field Hamiltonian,
with one entry per site and per operator, and $V(q)$ is the interaction
vertex in the same channel. For the spin response the vertex is built from
the Hubbard $U$ stored on the mean-field Hamiltonian (see
[Spin and charge respond together](#spin-and-charge-respond-together)
below). In a magnetically
ordered state, the RPA response has the magnons, which the bare response does
not have. It is computed with

- `h.get_spinchi_ladder()`: the transverse response, between $S^+$ and $S^-$,
  where the magnons appear.
- `h.get_spinchi_full()`: the full tensor between $S_x$, $S_y$ and $S_z$.

We converge an antiferromagnetic chain and compute its transverse response at
a small momentum transfer:

```python
from pyqula import geometry
import numpy as np
g = geometry.bichain() # two sites per cell, so Neel order fits in the cell
h = g.get_hamiltonian(has_spin=True)
seed = h.copy() ; seed.add_antiferromagnetism(0.5) # symmetry-breaking seed
hmf = h.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf=seed,nk=40) # magnetic state
(es,chis) = hmf.get_spinchi_ladder(energies=np.linspace(0.,2.,400),q=[0.1,0.,0.],nk=40,delta=2e-2)
```

The imaginary part of `chis` has a sharp peak at the magnon energy at this
$q$. This is what inelastic neutron scattering measures in a magnet. Without
spin-orbit coupling the peak goes to zero energy at $q=0$: it is the
Goldstone mode of the broken spin-rotation symmetry.

The keywords are

- `q`: the momentum transfer, in units of the reciprocal lattice vectors.
  Without `q`, the response is dressed at every $q$ of the k-mesh and then
  averaged, which gives the local response, the one a probe on a single site
  sees.
- `RPA`: `True` (default) dresses the response with the interaction; `False`
  gives the bare response.
- `energies`, `delta`: frequencies and broadening, as for `h.get_chi()`.
- `nk`: the k-mesh. The dressed response takes the k-mesh of the mean-field
  calculation, and a different `nk` raises `ValueError`. The bare response
  takes 60 when `nk` is not given, as `h.get_chi()`.

Two related methods use the same response:

- `h.get_qdos_iets()` scans `get_spinchi_full` along a q-path, so it gives
  the dispersion of the spin excitations along high-symmetry directions.
- `h.get_iets_ldos()` computes the local response at one energy on every
  site, which is the map of the spin-flip signal that inelastic tunneling
  spectroscopy (IETS) measures with an STM. Together with `h.get_ldos()` it
  gives the elastic and inelastic STM maps.

The q-path labels `"G","K","M"` need a two-dimensional lattice. On the
antiferromagnetic honeycomb lattice, the dispersion along the path is

```python
g2 = geometry.honeycomb_lattice() # already two sublattices per cell
h2 = g2.get_hamiltonian(has_spin=True)
hmf2 = h2.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf="antiferro",nk=60)
qdisp = hmf2.get_qdos_iets(energies=np.linspace(0.,2.,250),qpath=["G","K","M"],nq=120,nk=60,delta=1e-2)
```

Before reading the spectrum, check that the mean-field state is really
ordered, with `hmf.get_vev("sz")`. An RPA calculation on a non-magnetic state
runs without problems, but it has no magnons. Two things decide whether the
state is ordered. First, the unit cell must be able to hold the order: a
`geometry.chain()` has one site per cell and cannot have Néel order, while
`bichain` and `honeycomb_lattice` have two sublattices. Second, $U$ must be
larger than the critical value: on the honeycomb lattice at half filling
$U=2$ gives a moment of 0.002, so no order, and $U=3$ gives 0.44. The cost of
`get_qdos_iets` grows with `nq`, with the number of energies and with the
number of k-points, $n_k^2$ in two dimensions: the grid above takes about
five minutes.

![Left: transverse spin response of the antiferromagnetic chain at one momentum, with and without RPA. Right: spin response of the antiferromagnetic honeycomb lattice along a q-path, as a heat map.](img/spin_rpa.png#only-light)
![Left: transverse spin response of the antiferromagnetic chain at one momentum, with and without RPA. Right: spin response of the antiferromagnetic honeycomb lattice along a q-path, as a heat map.](img/spin_rpa-dark.png#only-dark)

On the left is the first snippet, the chain at $q=0.1$, with the bare
response (`RPA=False`) added as a reference. Both are summed over the two
sites of the cell and plotted on a log scale. The RPA response has one sharp
peak, the magnon, at $\omega=0.39t$. The bare response has no peak there: it
has only the electron-hole continuum, which starts at the mean-field gap
$1.86t$ and peaks at $2t$, with a tail below the gap from the broadening.
With `nk=80` instead of 40, in the mean-field calculation and in the
response, the magnon peak does not move. The continuum moves by less than
$0.01t$, and its height changes by 10%. On the right is
`qdisp` of the honeycomb lattice, also on a log color scale. The bright line
is the magnon. It starts at zero at $\Gamma$, the Goldstone mode, rises to
$1.25t$ along $\Gamma$-K, is at $1.15t$ at K and at $1.45t$ at M. The weaker
signal above it is the electron-hole continuum. It starts at about $1.33t$ at
$\Gamma$ and at K, and its lower edge is a bright line. The magnon is the
same with `nk=30`, 40 and 60; the larger `nk` only makes the continuum
smoother, so we use `nk=60`.

??? example "Code of this figure (documentation/figures/spin_rpa.py)"

    ```python
    --8<-- "spin_rpa.py"
    ```

See `examples/1d/rpa/main.py` (RPA spin response against $q$ for an
antiferromagnetic chain), `examples/2d/rpa_triangular/main.py` and
`examples/2d/rpa_honeycomb/main.py` (dispersion along a q-path), and
`examples/0d/rpa_island/main.py` and `examples/0d/rpa_finite_chain/main.py`
(real-space IETS maps) for runnable scripts, and the notebooks
`09_rpa_beyond_onsite.ipynb` and `10_rpa_collective_modes.ipynb` in
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/`.

### Spin and charge respond together

Let us now look at which operators enter the series for a Hubbard $U$. The
mean field of $U n_\uparrow n_\downarrow$ has two parts, the Hartree term
and the exchange term. Its energy on one site is
$U\,[n^2/4 - \mathbf S^2]$, with $n$ the charge and $\mathbf S$ the spin
of the site. A small field changes both parts, so the charge and the spin
respond together. On every site we take four operators, the charge $n$ and
the spin $S_x,S_y,S_z$, and the series is

$$
\chi = \chi_0\,(1 - V\chi_0)^{-1},
\qquad
V = \mathrm{diag}\left(\tfrac{U}{2},-2U,-2U,-2U\right),
$$

with $\chi_0$ the bare response of the four operators and $V$ the second
derivative of the energy above. So $\chi$ is the derivative of the
self-consistent state with respect to a field. `h.get_spinchi_full()`
returns its spin block and `h.get_densitychi_RPA()` its charge block. The
example below keeps the chemical potential fixed, with `fermi=0.`; a
calculation that keeps the filling is in
[Fixed filling or fixed chemical potential](#fixed-filling-or-fixed-chemical-potential).

In a non-magnetic state $\chi_0$ has no element between the charge and the
spin. The same holds for a magnet at half filling with particle-hole
symmetry, when $q$ is a point of the k-mesh. The spin block is then the
series of the spin alone, with the vertex $-2U$. For a $q$ that is not on
the k-mesh the sum over k-points breaks the particle-hole symmetry, so the
charge and the spin mix a little, and less with a larger `nk`. In a magnet
away from half filling they always mix. A Zeeman
field along the magnetization moves the two spin bands in a different way,
so it also changes the density, and $S_z$ mixes with $n$. As an example we
take a ferromagnetic chain away from half filling:

```python
import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True)
h.add_onsite(1.0) # away from half filling
h = h.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=100,T=0.1,
                                 fermi=0.,tol=1e-10) # ferromagnetic metal
(es,chis) = h.get_spinchi_full(q=[0.,0.,0.],energies=[0.],
                               nk=100,delta=1e-9) # spin
(es,chin) = h.get_densitychi_RPA(q=[0.,0.,0.],energies=[0.],
                                 nk=100,delta=1e-9) # charge
```

`chis[0][2,2]` is the static response of $S_z$, $-0.0768$. This is the
longitudinal susceptibility: the change of the magnetization in a
calculation with a small Zeeman field along $z$, converged again. The
series of the spin alone gives $-0.1000$ for this state. `chin[0][0,0]` is
$-0.1896$, the compressibility $\partial n/\partial\mu$, and the series of
the charge alone gives $-0.1539$. The transverse response, where the
magnons are, does not mix with the charge in a collinear magnet, so the
magnons do not change.

- U: `h.get_densitychi_RPA()` takes the $U$ of the mean-field calculation
  when `U` is not given, and raises `ValueError` for a different one
- T: the temperature is the one of the mean-field calculation
- nk: the k-mesh of the response is the one of the mean-field calculation,
  and a different `nk` raises `ValueError`. The state is self-consistent
  only on that mesh, so only there the response is its derivative
- fermi=0.: the calculation keeps the chemical potential fixed, and the
  response does the same. A calculation at a fixed filling gives another
  response at $q=0$ (see
  [Fixed filling or fixed chemical potential](#fixed-filling-or-fixed-chemical-potential))

A Hamiltonian that is the same for the two spins keeps the series of the
spin alone, which gives the same numbers there. For the other
Hamiltonians the four operators make the calculation slower: for a large
unit cell the spin response costs about twice the series of the spin alone,
and the charge response up to 16 times the series of the charge alone.
An interaction between different sites is treated in the pair basis (see
[Which magnon method](#which-magnon-method)), and a superconductor has two
more operators (see
[Charge and spin response of a superconductor](#charge-and-spin-response-of-a-superconductor)).
See `examples/1d/ferromagnet_charge_spin_response` for a runnable version.

### Fixed filling or fixed chemical potential

A mean-field calculation keeps one of two things fixed. With `filling=`,
the default, it keeps the number of electrons and finds the chemical
potential at every step. With `fermi=` it keeps the chemical potential, and
the number of electrons is free. The response is the derivative of the
calculation that gave `h`, so it follows this choice.

The two responses differ only for a uniform field, $q=0$. With a fixed
chemical potential a uniform field can change the number of electrons. With
a fixed filling it cannot: the chemical potential moves with the field, by
the amount that keeps the total charge $N$ constant. The response is then

$$
\chi^{N}_{ab} = \chi_{ab} - \frac{\chi_{aN}\,\chi_{Nb}}{\chi_{NN}} ,
$$

with $\chi$ the response at a fixed chemical potential and $N$ the sum of
the charge over the sites of the cell. For $q\neq0$ the field changes sign
in space, so it moves charge from one region to another and does not change
the total. There the two calculations give the same response. We take the
ferromagnetic chain of the example above, now at a fixed filling:

```python
import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True)
h = h.get_mean_field_hamiltonian(U=4.0,mf="ferro",nk=100,T=0.1,
                                 filling=0.17,tol=1e-10) # the filling is held
(es,chi0) = h.get_spinchi_full(q=[0.,0.,0.],energies=[0.],
                               nk=100,delta=1e-9) # uniform field
(es,chi1) = h.get_spinchi_full(q=[0.01,0.,0.],energies=[0.],
                               nk=100,delta=1e-9) # slowly varying field
(es,chin) = h.get_densitychi_RPA(q=[0.,0.,0.],energies=[0.],
                                 nk=100,delta=1e-9) # charge
```

`chi0[0][2,2]` is $-0.0431$: this is the change of the magnetization in a
calculation at the same filling with a small uniform Zeeman field.
`chi1[0][2,2]`, at $q=0.01$, is $-0.0791$, and the same state from a
calculation with `fermi=` gives $-0.0793$ at $q=0$. So in a metal, and in a
magnet away from half filling, $q=0$ is a separate point of a q-path.
`chin[0][0,0]` is zero: with one site per cell the total charge cannot
respond. At $q=0.01$ it is $-0.1878$. With several sites per cell the
charge response at $q=0$ is the charge that moves between the sites.

What changes for a calculation at a fixed filling is then

- the longitudinal spin response at $q=0$ of a magnet away from half
  filling, as in the example
- the charge response at $q=0$ of any metal. For the compressibility
  $\partial n/\partial\mu$ use a calculation with `fermi=`, or a small $q$
- a finite system with a level at the Fermi energy, which loses the term
  that grows as $1/T$, the free occupation of that level

An insulator at low temperature has no such term, and its response is the
same in the two cases. At a finite frequency the difference between the
two decreases as `delta`$/\omega$, unless a level sits at the Fermi energy
at low temperature. There the term in $1/T$ is still large at frequencies
well above `delta`, and the two responses stay different. The bare response
(`RPA=False`),
`h.get_magnon_bands()` and `h.get_plasmon_bands()` always use the fixed
chemical potential.

### Precision on a GPU

The RPA functions can run on a GPU, after `gpu.set_gpu(True)` (see
[GPU](gpu.md)). On a GPU the sum of the bare response is done in single
precision by default, which changes the bare response by about $10^{-7}$.
Close to a pole, where $1-V\chi_0$ is almost singular, the RPA amplifies this
error: next to the Goldstone mode of a Néel state the dressed response
changes by a few parts in $10^4$. If you need the response at a pole with more
digits, use `chi_prec="double"`:

```python
from pyqula import geometry
from pyqula import gpu
import numpy as np
gpu.set_gpu(True) # run the GPU kernels of the package on the device
g = geometry.honeycomb_lattice() # two sites per cell
h = g.get_hamiltonian() # first-neighbor hopping
hmf = h.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf="antiferro",nk=10) # Neel mean field
es = np.linspace(0.01,1.0,50) # frequencies
(es,chi) = hmf.get_spinchi_full(q=[0.2,0.,0.],nk=10,energies=es,delta=0.05,
               chi_prec="double") # the response in double precision
```

On the CPU the default is already double precision.

## Collective modes and magnon bands

The RPA response diverges when the matrix $1-V(q)\chi_0(q,\omega)$ becomes
singular. The frequencies where this happens are the collective modes:
magnons in the spin channel, plasmons in the charge channel. If an eigenvalue
of the kernel crosses zero already at $\omega=0$, the state is unstable (a
Stoner or charge-order instability). `h.get_rpa_kernel_poles()` scans a
frequency window at fixed $q$ and returns all the poles, for any pair of
operators `A`, `B` and any interaction matrix `V`. By default it uses the
charge channel and $q=0$:

```python
from pyqula import geometry
import numpy as np
g = geometry.bichain() # two sites per cell, so Neel order fits in the cell
h = g.get_hamiltonian()
seed = h.copy() ; seed.add_antiferromagnetism(0.5) # symmetry-breaking seed
hmf = h.get_mean_field_hamiltonian(U=3.0,nk=80,mf=seed,filling=0.5)
N = len(g.r) # the response matrix is one entry per site
V = 3.0*np.identity(N) # charge-channel interaction, in site space
poles = hmf.get_rpa_kernel_poles(V=V,q=[0.1,0.,0.],
        energies=np.linspace(0.,4.,200),delta=2e-2,nk=40)
```

`V` must have the size of the response matrix. In the charge channel there is
one entry per site, so `V` is $N\times N$. It is not `hmf.V`, the mean-field
interaction in the space of sites and spins ($2N\times2N$), which gives a
dimension error here. For the spin channel use `h.get_magnon_bands()` below,
which builds the vertex from `hmf.V` itself.

`poles` is an array of shape `(npoles,2)`, one row per mode: the frequency of
the pole and the imaginary part of the kernel eigenvalue at the crossing. This
imaginary part can have either sign, so look at its absolute value: a small
value means a sharp mode, a large value means a damped mode or numerical
noise. The snippet above gives three poles, between $3.57t$ and $3.88t$, all
with an absolute value between 2.3 and 2.7, so they are all damped: in the
charge channel this state has no sharp collective mode at $q=0.1$.

### Magnon bands

For the magnons, `h.get_magnon_bands()` finds the poles in the spin channel,
between $S_x$, $S_y$ and $S_z$, with the interaction of the converged mean field, along a
q-path. The result is the magnon dispersion of the ordered state:

```python
qs,ws,gammas = hmf.get_magnon_bands(nq=200,energies=np.linspace(0.01,3.,600),delta=2e-2,nk=80)
```

Each q-point can have a different number of poles, so `qs`, `ws` and `gammas`
are flat arrays of the same length, ready for a scatter plot. `qs` is the
index of the q-point along the path, as in `h.get_bands()`, `ws` the
frequency of the pole and `gammas` its imaginary part; keep
`np.abs(gammas) < threshold` to see only the sharp branches. For the
antiferromagnetic chain you see an acoustic branch that goes to zero at
$q=0$, the Goldstone mode, and an optical branch above it.

![Magnon bands of the antiferromagnetic chain: sharp poles and damped poles of the RPA kernel against momentum.](img/spin_magnons.png#only-light)
![Magnon bands of the antiferromagnetic chain: sharp poles and damped poles of the RPA kernel against momentum.](img/spin_magnons-dark.png#only-dark)

Here we keep the poles with $|\gamma|<0.05$ as sharp. The acoustic branch
goes from zero at $q=0$ up to $1.28t$ at $q=\pi$, and back to zero at $2\pi$.
Above $2.06t$ the gray points are damped poles, the electron-hole continuum.
On a finite k-mesh the continuum is a set of discrete lines, and the poles
between them make the regular pattern of gray points; a finer `nk` makes it
denser, not smoother. The optical branch is the line of sharp points from
$2.35t$ to $2.74t$, between $q=\pi/2$ and $3\pi/2$, inside the continuum. The
two branches are converged: with `nk=40` instead of 80 they move by less
than $10^{-3}t$. The scan takes about half a minute.

??? example "Code of this figure (documentation/figures/spin_magnons.py)"

    ```python
    --8<-- "spin_magnons.py"
    ```

See `examples/1d/magnon_bands/main.py` for a runnable script.

### Interactions beyond onsite

The interaction `V` of `get_rpa_kernel_poles` can also have a range. It is
then given as a dictionary `{(n1,n2,n3): matrix}`, with the key the lattice
vector between the two unit cells, as for the hoppings in
`h.get_hopping_dict()`. It is Fourier transformed in the same way as a
hopping,

$$V(q) = \sum_{\mathbf R} V(\mathbf R)\, e^{2\pi i\, q\cdot \mathbf R},$$

with $q$ in units of the reciprocal lattice vectors. For a first-neighbor
$V_1$ on a chain this gives $V(q) = 2V_1\cos 2\pi q$, repulsive at $q=0$ and
attractive at the zone boundary $q=1/2$:

```python
import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=False)
N = h.intra.shape[0] # one site per cell here
I = np.identity(N)
V = {(0,0,0): 0.0*I, (1,0,0): 0.6*I, (-1,0,0): 0.6*I} # nearest-neighbor V1
poles = h.get_rpa_kernel_poles(V=V,q=[0.5,0.,0.],energies=np.linspace(0.,2.,60),
                                delta=2e-2,nk=200)
```

By default this is the charge channel, so `V` here is a density-density
interaction, one entry per site. At $q=1/2$ the snippet gives three poles, at
$0.011t$, $0.081t$ and $0.106t$. The lowest one, almost at zero frequency and
with a small imaginary part (0.03), is the soft charge mode: the half-filled
chain with this $V_1$ is close to a charge-density-wave instability.

### Which magnon method

In the spin channel, an interaction between different sites needs more care.
We write the interaction as $H_{\rm int} = \tfrac12\sum_{ij} V_{ij}\, n_i n_j$.
In the transverse channel, the electron-hole pair $(i,j)$ with the electron on
site $i$ and the hole on site $j$ is scattered by $-V_{ij}$, the Fock
(exchange) term, so the vertex is diagonal in the pair index $(i,j)$, not in
the site index. An onsite $U$ only has pairs with $i=j$, and then a vertex
with one index per site is exact. A neighbor interaction $V_{ij}$ acts on
pairs with $i\neq j$, which a vertex with one index per site does not
contain. For example, a ferromagnetic chain ordered only by $V_1$ would have
no magnon at all with a site vertex. For this reason the spin response
functions (`get_spinchi_full`, `get_spinchi_ladder`, `get_iets_ldos`,
`get_magnon_bands`) use the site vertex only for an onsite $U$, and sum the
series in the pair basis for any interaction between different sites. The
call is the same in both cases. The pair basis does not support Nambu
Hamiltonians, and `get_magnon_bands` raises for a superconductor (see
"Charge and spin response of a superconductor" below).

`h.get_magnon_bands()` takes a `method` keyword with three options:

| interaction | `"rpa"` | `"pair"` | `"tdhf"` |
|---|---|---|---|
| onsite Hubbard $U$ | yes | yes | yes |
| neighbour-shell density-density $V_1,V_2,\dots$ | through the pair basis | yes | yes |
| exchange $J_1,J_2,\dots$ (isotropic or anisotropic) | through the pair basis | yes | yes |
| metallic reference | yes | yes | with `metal=True` |
| non-collinear (canted, spiral) state | yes | yes | yes |
| frequency-resolved $\chi(\omega)$ | yes | yes | no (an eigenproblem) |

- `"rpa"` (default): poles of the RPA kernel on a frequency grid. Exact for
  an onsite $U$; for anything else it uses the pair basis.
- `"pair"`: the same series in the pair basis. Only the pairs that the
  interaction connects enter, so a short-range interaction is cheap. It works
  for metals, and for any spin structure.
- `"tdhf"`: time-dependent Hartree-Fock, an eigenvalue problem with no
  frequency grid and no broadening (see below).

`"pair"` and `"tdhf"` agree for every interaction in the table, and for an
onsite $U$ `"rpa"` gives the same magnons. This is true also at $Q=\Gamma$.
There the Goldstone mode has zero energy, and `"pair"` and `"rpa"` find it at
an energy equal to the broadening `delta`, because the broadening moves it
there. The list of `"rpa"` also has longitudinal modes, because it uses the
series of the charge and the spin together. In a magnet away from half
filling a longitudinal mode moves $S_z$ and the charge at the same time.
`get_magnon_bands` returns it when the spin moves more than the charge, and
`get_plasmon_bands` returns it otherwise. In a metal these longitudinal
entries are the electron-hole pairs of the k-mesh and not collective modes:
their number changes with `nk` and `delta`, and their `abs(gammas)` is
large, which tells them from a magnon. These modes are close to the ones
that `"pair"` gives with `channel="all"`. For a
collinear state `"pair"` keeps only the spin-flip pairs of the acoustic
channel (see [Acoustic and exchange magnons](#acoustic-and-exchange-magnons)),
so it gives the magnons and not the charge and longitudinal excitations. With
`channel="all"` it keeps all the pairs and gives those excitations too.
As an example, the honeycomb lattice with
an onsite $U$ and a first-neighbor $V_1$, its magnons and its transverse
response:

```python
import numpy as np
from pyqula import geometry
from pyqula.meanfield import VJinteraction
nk = 24                                 # the SCF and the magnon share this mesh
g = geometry.honeycomb_lattice()
hmf = VJinteraction(g.get_hamiltonian(),U=3.0,V1=0.5,filling=0.5,
                     mf="antiferro",nk=nk,mix=0.5,tol=1e-10).hamiltonian
qs,ws,gammas = hmf.get_magnon_bands(method="pair",nq=90,
                    energies=np.linspace(1e-3,3.,400),delta=1e-3,nk=nk)
es,chi = hmf.get_transverse_spinchi(energies=np.linspace(0.,2.,300),
                    q=[0.1,0.,0.],delta=1e-2,nk=nk)   # (Sx,Sy,Sz) x site chi(w)
```

The kernel has an exchange (Fock) term and a Hartree term. For a collinear
state the Hartree term does not enter the transverse response. For a
non-collinear state the spin sectors mix, and without the Hartree term the
spin-rotation symmetry is broken and the acoustic magnon gets a wrong gap. Both
terms are kept, so the Goldstone mode is at zero also for canted and spiral
states.

An exchange interaction $J\,\vec S_i\cdot\vec S_j$ is not a density-density
interaction. Its Ising part $J S^z_iS^z_j$ is, but its transverse part
$\tfrac{J}{2}(S^+_iS^-_j+{\rm h.c.})$ flips a spin on each site. The mean
field writes $S^x_iS^x_j$ and $S^y_iS^y_j$ as Ising terms in two rotated spin
frames, and records the three spin channels on the Hamiltonian it returns.
`"pair"` and `"tdhf"` read these channels, so they include the transverse part,
and for an isotropic $J$ the Goldstone mode is at zero. This needs a
Hamiltonian from `VJinteraction`, or from `h.get_mean_field_hamiltonian()`
with `J1`, `J2`, `J3` or `Jr`. The single-axis couplings `SzSz`, `SxSx` and
`SySy` are recorded as an anisotropic exchange. A global spin rotation keeps
an isotropic exchange, but would turn an anisotropic one into cross terms like
$S^x_iS^y_j$, so `h.global_spin_rotation()` refuses it (unless the rotation is
around the axis of a uniaxial exchange); rotate the Hamiltonian before the
mean-field calculation instead.

![Transverse spin response of the honeycomb antiferromagnet with U and V1 along the q-path, as a heat map, with the poles of the pair-basis magnon bands on top.](img/spin_pair.png#only-light)
![Transverse spin response of the honeycomb antiferromagnet with U and V1 along the q-path, as a heat map, with the poles of the pair-basis magnon bands on top.](img/spin_pair-dark.png#only-dark)

For the map we call `hmf.get_transverse_spinchi()` at 90 q-points of the
default path, which goes from next to $\Gamma$ through K, M and K' back to
$\Gamma$, and plot the trace of its imaginary part on a log color scale. The
circles are the lowest pole from `get_magnon_bands` at each q-point, and the
small gray dots are all the other poles. The lowest bright line is the
magnon: $0.11t$ at the first point of the path, $0.89t$ at K and $1.67t$ at
M, and the circles sit on it. At $q=(0.1,0,0)$, the call of the snippet, the
magnon peak of the response is at $0.57t$. At $\Gamma$, on the right edge,
the response is large at $\omega\to0$, the Goldstone mode, and the pole scan
lists it at $\omega=10^{-3}$, the broadening `delta`. Above the magnon is
the electron-hole continuum, which starts at about $0.9t$ to $1t$ near $\Gamma$ and K. On a
finite k-mesh it is a set of discrete lines, and the interaction shifts each
line that it couples into a pole, so the scan lists between 60 and 130 poles
at each q-point, the gray dots. They are not other collective modes. A
bare line that the interaction does not couple is not a pole: there the
kernel goes through infinity, not through zero, so it is not listed.

The mean field and the response use `nk=24`. For this state the error of the
self-consistent loop goes down slowly, so the figure takes `mix=0.5`. Then
`tol=1e-10` is reached in about 200 iterations.
With `nk=18` the magnon moves by at most $0.015t$, near K, and with `nk=30` it is at $0.89t$ at K too. The coarse
mesh `nk=6` gives a magnon that is wrong by up to $0.4t$ and a continuum of
a few separate lines. The figure takes about five minutes.

??? example "Code of this figure (documentation/figures/spin_pair.py)"

    ```python
    --8<-- "spin_pair.py"
    ```

See
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/19_magnons_pair_ladder.ipynb`
for an executed notebook that compares the pair basis with time-dependent
Hartree-Fock.

### Magnons from time-dependent Hartree-Fock

You can think of a magnon as an exciton of a mean-field state: a bound
electron-hole pair, where the electron and the hole have opposite spin. So the
Bethe-Salpeter equation of [Excitons](excitons.md), restricted to the
spin-flip pairs, describes it. This is `method="tdhf"`, time-dependent
Hartree-Fock. It works in the pair basis, so it includes interactions between
neighbors:

```python
import numpy as np
from pyqula import geometry
from pyqula.meanfield import VJinteraction
nk = 24                                 # the SCF and the magnon share this mesh
g = geometry.honeycomb_lattice()
scf = VJinteraction(g.get_hamiltonian(),U=3.0,V1=0.5,filling=0.5,
                     mf="antiferro",nk=nk,mix=0.5,tol=1e-10)
hmf = scf.hamiltonian
print(hmf.get_goldstone_residual(nk=nk))          # 3e-10: zero to the SCF tolerance
qs,es = hmf.get_magnon_bands(method="tdhf",nk=nk,nq=90,n=2)
```

`qs` and `es` are flat arrays, as for `"rpa"`, with `qs` the index along the
q-path. Without `qpath`, the path on the honeycomb lattice is the line from
$(0,0)$ to $(1,1)$ in units of the reciprocal lattice vectors, so it goes
$\Gamma$, K, M, K', $\Gamma$, and its first point is next to $\Gamma$, not
$\Gamma$ itself. `es` is complex when the mean-field state is unstable against some
excitation. `h.get_magnon_energies(q=...)` gives the magnon energies at a
single momentum.

The Goldstone theorem is the check. A magnetic state without spin-orbit
coupling breaks the spin-rotation symmetry, so a uniform rotation of all the
spins costs no energy, and there is a magnon at exactly zero energy at $Q=0$.
`h.get_goldstone_residual()` measures the distance from this. It is
proportional to the tolerance of the mean-field calculation, about $3\times10^{-10}$
for `tol=1e-10`, so check it before reading any dispersion. A small
imaginary part of the same size on the acoustic branch is expected.

Three things matter:

- The mean field and the magnons use the same `nk`. A mean field
  converged at `nk=20` is not self-consistent on a mesh of `nk=4`, and there
  the acoustic magnon gets a large wrong gap. So the magnons take the mesh of
  the mean-field calculation when `nk` is not given, and a different `nk`
  raises `ValueError`.
- A metal needs `metal=True`. By default the same number of bands is taken
  as occupied at every k-point, which is wrong for a metal. With `metal=True`
  the occupied states are chosen at each k-point, which is what an itinerant
  magnet needs; for an insulator it changes nothing. In a metal the magnon is
  inside the Stoner continuum and is not the lowest mode, so use
  `by="weight"` to select the branches by their spin weight instead of by
  energy. Also, $E(q)=E(-q)$ only if the occupied states are symmetric under
  $k\to-k$ on the mesh, so choose a mesh with this symmetry.
- An isotropic exchange (`J1`, `J2`, `J3`, `Jr`) from the mean field has its
  transverse part and its Goldstone mode. A hand-built exchange matrix has
  only the Ising part and no record of its channels, so it raises
  `ValueError` (with it, the magnon would get a wrong gap of order $J$). An
  anisotropic exchange (`J1x`, `J1y`, `J1z` not equal, or `SzSz`, `SxSx`,
  `SySy`) breaks the spin-rotation symmetry, so its magnon gap is physical
  and there is no Goldstone mode to check; it also raises `ValueError`, and
  `check_su2=False` computes its spectrum.

For a collinear state only the spin-flip pairs are needed, which is exact and
cheaper, and this is the default. For a canted or spiral state all the pairs
are used automatically (`channel="all"` forces it). This includes the
120-degree spiral of the triangular-lattice Hubbard model, whose Goldstone mode
is at zero to the tolerance of the mean field. For an onsite $U$, where both
are exact, `"tdhf"` and `"rpa"` give the same magnons.

![The two lowest magnon branches of the honeycomb antiferromagnet with U and V1, from time-dependent Hartree-Fock, along the q-path.](img/spin_tdhf.png#only-light)
![The two lowest magnon branches of the honeycomb antiferromagnet with U and V1, from time-dependent Hartree-Fock, along the q-path.](img/spin_tdhf-dark.png#only-dark)

The Goldstone residual is $3\times10^{-8}$, so the dispersion can be read.
The path starts next to $\Gamma$, not at it, and ends at $\Gamma$. There the
lowest mode is at zero, the Goldstone mode, and the second one is at
$0.91t$. At K the lowest mode is at $0.89t$, and at M the two modes are at
$1.67t$ and $2.41t$. The lowest mode has the same energies as the lowest
poles of the pair-basis map above, to $10^{-3}t$, as it should be. Both
branches are smooth along the path with `nk=24`. On a coarse mesh, such as
`nk=6`, they zigzag between neighboring $Q$, because the electron-hole pairs
of the mesh at $k$ and $k+Q$ change from one $Q$ to the next. The lowest mode
is converged: it moves by at most $0.015t$ from `nk=18` to 24, and by
$0.005t$ at K from `nk=24` to 30. The second mode near K and K' is the bottom
of the electron-hole continuum, not a second magnon, and it converges more
slowly: at K it is at $1.09t$, $1.01t$ and $0.97t$ for `nk=18`, 24 and 30.
Its limit is the bottom of the continuum at K, the smallest
$E_c(\mathbf k+\mathbf Q)-E_v(\mathbf k)$ of the mean-field bands, which is
$0.91t$, the mean-field gap, since the valence band has its maximum at K and
the conduction band its minimum at K'. On a finite mesh the lowest pair state
sits above this edge and comes down to it only slowly as `nk` grows, so the
second mode is a discrete level of the continuum and not a converged branch.
The magnon at K, $0.89t$, is just below the edge.
The figure takes about eight minutes.

??? example "Code of this figure (documentation/figures/spin_tdhf.py)"

    ```python
    --8<-- "spin_tdhf.py"
    ```

See `examples/2d/magnon_bands_tdhf/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/18_magnons_tdhf.ipynb`
for an executed notebook.

### Acoustic and exchange magnons

A collinear magnet has two spin-flip channels. For a state polarized along
$+z$, the operator $S^-$ lowers the total $S_z$ and $S^+$ raises it. The
acoustic magnon is in the $S^-$ channel, and it has the Goldstone mode at
$Q=0$. What is in the $S^+$ channel depends on the magnet. In a saturated
ferromagnet there is nothing, because there is no minority electron to
promote. In a ferrimagnet the two sublattices carry unequal moments, and the
$S^+$ channel has the exchange magnon: the two sublattices precess against
each other. This costs the exchange energy between them, so this mode is
gapped at $Q=0$. Inelastic neutron scattering sees both, the exchange magnon as
an optical branch. For a state polarized along $-z$ the two channels exchange
their roles.

The keyword `channel` selects them, with the same names for
`method="tdhf"` and `method="pair"`. `"acoustic"`, the default, is the
channel with the Goldstone mode, `"exchange"` is the other one, and `"both"`
gives the two together. `"pair"` scans a frequency grid, and the names hold
for positive frequencies. On a grid that goes below zero, each channel also
shows the modes of the other one with a minus sign. As an example, the Lieb lattice at
half filling with a Hubbard $U$ is a ferrimagnet, with a net spin $1/2$ per
unit cell:

```python
from pyqula import geometry
from pyqula.meanfield import VJinteraction
nk = 6                                  # the SCF and the magnon share this mesh
g = geometry.lieb_lattice()
hmf = VJinteraction(g.get_hamiltonian(),U=3.0,filling=0.5,mf="ferro",
                    nk=nk,mix=0.3,tol=1e-10).hamiltonian
q = [0.,0.,0.]
ea = hmf.get_magnon_energies(q=q,nk=nk,n=2)                    # acoustic
ee = hmf.get_magnon_energies(q=q,nk=nk,n=2,channel="exchange") # exchange
eb = hmf.get_magnon_energies(q=q,nk=nk,channel="both")         # both, sorted
```

The acoustic channel starts at zero, the Goldstone mode. The exchange channel
starts at $0.91t$, the exchange magnon, below the spin-flip continuum of its
channel at $1.32t$ on this mesh. `eb` holds the energies of the two channels
together, sorted, so with `n` it keeps the lowest ones of both. With
`get_magnon_bands(method="tdhf",channel=...)` it is the same at every point of
the q-path, and `get_magnon_bands(method="pair",channel=...)` gives the same
modes as poles, with the frequency grid and the broadening of the scan.

In an antiferromagnet the exchange channel has the second Goldstone branch,
the image of the first one under a spin flip. A saturated ferromagnet has no
exchange channel, so `channel="exchange"` raises `ValueError`, and `"both"`
gives the acoustic magnons alone. A canted or spiral state has no separate
spin-flip channels: `"acoustic"` then keeps all the pairs, and `"exchange"`
and `"both"` raise `ValueError`. `channel="all"` keeps all the pairs for any
state.

### Chern number of a magnon band

We will now see how to compute the Chern number of a magnon band, with
`h.get_magnon_chern()`. For an electron band the Chern number counts the
winding of the Bloch state over the Brillouin zone. What plays the role of
the Bloch state for a magnon? In time-dependent Hartree-Fock a magnon with
momentum $\mathbf Q$ is a sum of electron-hole pairs, an electron in an empty
band $c$ at $\mathbf k+\mathbf Q$ and a hole in an occupied band $v$ at
$\mathbf k$, with the amplitudes $X_{vc}(\mathbf k)$. The pairs are built
again at every $\mathbf Q$, so we write the magnon in the orbitals instead,

$$
\Phi_{\mathbf Q}(\mathbf k;\alpha,\beta)=\sum_{vc}X_{vc}(\mathbf k)\,
u_{c,\mathbf k+\mathbf Q}(\alpha)\,u^*_{v,\mathbf k}(\beta) ,
$$

where $u_{n,\mathbf k}(\alpha)$ is the Bloch state of band $n$ on the orbital
$\alpha$, spin included. This is the amplitude of the operator
$c^\dagger_{\alpha,\mathbf k+\mathbf Q}c_{\beta,\mathbf k}$ in the magnon, so
it does not depend on the phases of the Bloch states. A magnon with a
de-excitation part $Y$ gets a second block, built in the same way. The Chern
number of a group of magnon bands is then

$$
C=\frac{1}{2\pi}\sum_{\square}F_{\square} ,
$$

where $F_\square$ is the Berry flux of $\Phi_{\mathbf Q}$ through one
plaquette of a mesh of $\mathbf Q$, from the overlaps of the states at its
four corners. The sign is the one of `h.get_chern()`. The magnon bands are
what inelastic neutron scattering measures, and a band with a Chern number
gives chiral magnon states at the edges of the magnet.

We take a ferromagnet on the honeycomb lattice, with a second-neighbor
hopping $t'=0.3t$, a Kane-Mele spin-orbit coupling $\lambda=0.15t$ and a
Zeeman field $B=3t$, with $U=8t$ at half filling. The field polarizes the
magnet along $-z$ and gives the magnons a gap, and the product of $\lambda$
and $t'$ plays the role of a Dzyaloshinskii-Moriya interaction:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(tij=[1.0,0.3]) # first and second neighbor hopping
h.add_kane_mele(0.15) # spin-orbit coupling, conserves Sz
h.add_zeeman([0.,0.,3.0]) # a field, so that the magnon has a gap
nk = 8 # the mean field and the magnons share this mesh
hmf = h.get_mean_field_hamiltonian(U=8.0,filling=0.5,mf="ferro",nk=nk)
c0 = hmf.get_magnon_chern(bands=[0],nq=8,nk=nk) # the lower magnon band
c1 = hmf.get_magnon_chern(bands=[1],nq=8,nk=nk) # the upper magnon band
c01 = hmf.get_magnon_chern(bands=[0,1],nq=8,nk=nk) # the two together
```

The magnet is saturated, `hmf.get_vev("sz")` is $-1$ on both sites. Each
result is a float that is an integer up to roundoff: `c0` is $+1$, `c1` is
$-1$ and `c01` is $0$. With `add_kane_mele(-0.15)` the two signs flip. The
integers are the same with `nq=12`, and with a mean field and magnons at
`nk=12`. The snippet takes about 12 seconds.

The number alone does not say if it can be trusted. With `full_output=True`
the method returns a record instead:

```python
r = hmf.get_magnon_chern(bands=[0],nq=8,nk=nk,full_output=True)
print(r.chern,r.gap,r.bound,r.max_flux) # the integer and what it rests on
```

`r.energies` has the energies of the band at the points `r.qs` of the mesh,
from $4.55t$ to $4.80t$ here. `r.gap` is $0.33t$, the smallest distance to
the other magnon band on the mesh. `r.bound` is $2.75t$, the smallest
distance below the Stoner continuum, the electron-hole pairs with a spin
flip. `r.max_flux` is $0.54$, about $0.17\pi$, the largest Berry flux of one
plaquette, and `r.fluxes` has all of them.

![Berry curvature of the lower and the upper magnon band of the honeycomb ferromagnet over the Brillouin zone, from the fluxes of the record on a mesh of 12 by 12 points.](img/spin_magnonchern.png#only-light)
![Berry curvature of the lower and the upper magnon band of the honeycomb ferromagnet over the Brillouin zone, from the fluxes of the record on a mesh of 12 by 12 points.](img/spin_magnonchern-dark.png#only-dark)

The figure takes `nq=12` and shows `r.fluxes` divided by the area of a
plaquette, the Berry curvature, whose mean over the zone is $C$. The
curvature of the lower band is positive and sits around K and K', at
$(1/3,1/3)$ and $(2/3,2/3)$ in units of the reciprocal lattice vectors,
with a largest value of $7.3$. This is where the two magnon bands come
closest, $0.26t$ apart on this mesh. The upper band has the opposite
curvature at the same points, so the two together give zero. The largest
flux of a plaquette is $0.32$, about $0.10\pi$, so the mesh resolves the
bands.

??? example "Code of this figure (documentation/figures/spin_magnonchern.py)"

    ```python
    --8<-- "spin_magnonchern.py"
    ```

The integer is the Chern number of the band only under four conditions:

- The band is separated from the other magnon bands at every $\mathbf Q$,
  and it is below the Stoner continuum. A band that touches another one at a
  point of the mesh raises `ValueError`. A touching between two points of
  the mesh is not seen, also not in `r.gap`, which is measured on the points
  of the mesh, so a second `nq` is the check. The default `nq=12` holds
  $\Gamma$, M and K of a hexagonal zone, where a symmetry can force two
  bands to touch.
- The magnons are converged in `nk`, the mesh of the mean field and of the
  magnon problem, and the integer does not change with `nq`.
- The Berry flux of every plaquette is below $\pi$. A flux close to $\pi$ in
  `r.max_flux` means that `nq` has to grow. A group of $n$ bands that share
  one state, as a spin triplet, has $n$ times the flux of one band.
- The mean-field state is stable. A complex or a negative magnon energy
  raises `ValueError`. A magnet with no gap at $Q=0$ and no net moment, an
  antiferromagnet without a field, needs `shift=`, a mesh that avoids $Q=0$:
  its Goldstone mode has no eigenvector there, and whether the mesh with
  $Q=0$ raises depends on the sign of the small residual of the mean field.

The keywords are:

- `bands`: the group of bands, counted from the lowest magnon, a contiguous
  list; `[0]` by default.
- `nq`: the points of the mesh of $\mathbf Q$ along each reciprocal lattice
  vector, 12 by default.
- `shift`: the offset of the mesh, in units of the reciprocal lattice
  vectors.
- `nk`, `V`, `channel`, `metal`: as in `h.get_magnon_energies()`.
- `full_output`: return the record instead of the number.

See `examples/2d/magnon_chern/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/topological_characterization/15_magnon_exciton_chern.ipynb`
for an executed notebook.

### Spin waves of local moments

We will now see how to compute the magnons of a model of local moments, with
`spinwaves.SpinModel`. The model is

$$
H=\frac{1}{2}\sum_{i\neq j}\mathbf S_i^T J_{ij}\mathbf S_j
-\sum_i \mathbf h\cdot\mathbf S_i ,
$$

where $J_{ij}$ is a $3\times3$ exchange tensor for the pair of sites $i$ and
$j$, and $\mathbf h$ is the magnetic field. Each bond is counted once, and
$J>0$ is antiferromagnetic. The tensor holds the Heisenberg coupling, the
Kitaev and $\Gamma$ terms, and the Dzyaloshinskii-Moriya vector
$\mathbf D$ in its antisymmetric part, $J^{xy}=D_z=-J^{yx}$. We expand the
spins to linear order in Holstein-Primakoff bosons $a_i$ around a classical
state, each spin in its own frame. This gives

$$
H=\frac{1}{2}\sum_{\mathbf k}\Psi^\dagger_{\mathbf k}
\begin{pmatrix}A(\mathbf k) & B(\mathbf k)\\ B^\dagger(\mathbf k) & A^*(-\mathbf k)\end{pmatrix}
\Psi_{\mathbf k},\qquad
\Psi_{\mathbf k}=(a_{\mathbf k},a^\dagger_{-\mathbf k}) ,
$$

where $A$ moves a magnon from one site to another and $B$ creates or
destroys two magnons. $B$ is zero for a ferromagnet with a symmetry of
rotation around its moment, and not zero with a Kitaev term. The magnon
energies are the positive eigenvalues of $\sigma_3 M(\mathbf k)$, with
$\sigma_3=\mathrm{diag}(1,-1)$, from a bosonic Bogoliubov transformation.

We take the Kitaev model on the honeycomb lattice, $2K\,S_i^\gamma
S_j^\gamma$ on a bond of type $\gamma$, with spin $1/2$ and a field $h=3K$
along the cubic $[111]$ axis, perpendicular to the plane. The field
polarizes the moments. The coupling is given as a function of the two
positions, which returns the tensor:

```python
import numpy as np
from pyqula import geometry, spinwaves
g = geometry.honeycomb_lattice()
s3 = np.sqrt(3.)
bonds = [np.array([1.,0.,0.]),np.array([-.5,s3/2,0.]),np.array([-.5,-s3/2,0.])]
axes = [] # the cubic axes x, y, z, with [111] along -z
for angle in [-90.,30.,150.]:
    p = np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle)),0.])
    axes.append(np.sqrt(2./3.)*p-np.array([0.,0.,1.])/s3)
K = 1.0 # Kitaev coupling
def J(r1,r2): # the exchange tensor of a pair
    d = r2-r1
    for b,e in zip(bonds,axes):
        if np.linalg.norm(d-b)<1e-6 or np.linalg.norm(d+b)<1e-6:
            return 2*K*np.outer(e,e) # 2K S^g S^g on a g bond
    return 0.
sm = spinwaves.SpinModel(g)
sm.spins = 0.5*np.ones(2) # spin 1/2
sm.add_exchange(J,rcut=1.1)
sm.add_field([0.,0.,-3.0]) # h = 3 along [111]
c0 = sm.get_magnon_chern(bands=[0]) # the lower magnon band
c1 = sm.get_magnon_chern(bands=[1]) # the upper magnon band
```

`sm.get_magnon_energies([0.,0.,0.])` gives the two magnons at $\Gamma$, $K$
and $3K$. `c0` is $-1$ and `c1` is $+1$. The two bands are separated
everywhere, and only the $B$ term opens the gap between them: without the
Kitaev term, with a Heisenberg coupling only, they touch at the K point and the
method raises `ValueError`. This is the model of McClarty and coworkers,
whose bands have Chern numbers $\pm1$ for every $h/S$ above 4.

The reference state is along the field by default. Another state goes in
with `directions=`, one vector per site, for example a Néel state. It must
be a classical stationary state, and the matrix $M(\mathbf k)$ must be
positive definite. A magnon of zero energy, as the Goldstone mode of a
Heisenberg ferromagnet with no field, is refused, so add a small field.
`sm.spins` holds the spin length of each site, 1 by default.

### Thermal Hall conductivity of magnons

We will now see how to compute the thermal Hall conductivity of the magnons,
with `sm.get_magnon_thermal_hall()` for local moments and
`h.get_magnon_thermal_hall()` for an electronic mean field. A temperature
gradient along $y$ gives a heat current along $x$ when the magnon bands have
a Berry curvature. The conductivity is

$$
\kappa_{xy}=-\frac{k_B^2T}{\hbar}\sum_n\int\frac{d^2k}{(2\pi)^2}\,
c_2\big(\rho(E_n(\mathbf k))\big)\,\Omega_n(\mathbf k),\qquad
c_2(\rho)=\int_0^\rho \ln^2\!\left(1+\frac{1}{t}\right)dt ,
$$

where the sum runs over the magnon bands, $\rho$ is the Bose function at
zero chemical potential, and $\Omega_n$ is the Berry curvature of the band
$n$, with the sign of `h.get_chern()`. For bosons with a $B$ term the
curvature is taken with the metric $\sigma_3$. This is the formula of
Matsumoto and Murakami. We use $k_B=\hbar=1$, and $\kappa_{xy}$ is the one
of one layer, so $\kappa_{xy}/T$ is a pure number. It is measured in thermal
transport.

The curvature of a single point depends on where we put each magnon in the
unit cell, while the Chern number does not. We put every magnon at the
position of its own site, which is the convention of the papers. For the
Kitaev model of the previous section:

```python
T = [0.3,1.0,3.0] # temperatures, in units of K
kxy = sm.get_magnon_thermal_hall(T=T,nq=24)
```

`kxy` has $\kappa_{xy}$ at each temperature, and `kxy/np.array(T)` is
$0.0235$, $0.0635$ and $0.0272$. It vanishes at low temperature, where no
magnon is excited, and $\kappa_{xy}/T$ goes to zero again at high
temperature, because the Chern numbers of the two bands add up to zero.
Then $\kappa_{xy}$ itself goes to a constant, $0.082$ here. The plaquettes
converge as $1/n_q^2$: with `nq=48` the three numbers are $0.0231$,
$0.0623$ and $0.0267$. With `method="derivative"` the curvature is taken at
each point from the derivatives of $M(\mathbf k)$, which converges faster in
`nq`: $0.0229$, $0.0619$ and $0.0265$ already with `nq=24`. A field in the
opposite direction gives the opposite $\kappa_{xy}$.

![Thermal Hall conductivity of the magnons of the Kitaev model: kappa_xy/T over the plane of temperature and field, and against the temperature at h=3K with the two methods.](img/spin_magnonthermalhall.png#only-light)
![Thermal Hall conductivity of the magnons of the Kitaev model: kappa_xy/T over the plane of temperature and field, and against the temperature at h=3K with the two methods.](img/spin_magnonthermalhall-dark.png#only-dark)

The left panel shows $\kappa_{xy}/T$ for fields from $2.5K$ to $6K$, with
`method="derivative"` and `nq=36`. It is largest, $0.114$, near the lowest
field, at $T\approx0.5K$. A larger field pushes the magnons up in energy
and makes the gap between the two bands smaller, so the maximum moves to a
higher temperature and goes down. The right panel is the field $h=3K$ of the
snippet: $\kappa_{xy}/T$ has its maximum, $0.067$, at $T\approx0.76K$, and
the plaquettes at `nq=24` are above the converged curve by about $3\%$.

??? example "Code of this figure (documentation/figures/spin_magnonthermalhall.py)"

    ```python
    --8<-- "spin_magnonthermalhall.py"
    ```

For the magnons of time-dependent Hartree-Fock a magnon is an electron-hole
pair, and we put it at the center of the pair, the mean of the positions of
the electron and the hole. We take the honeycomb ferromagnet of the section
on the magnon Chern number:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(tij=[1.0,0.3]) # first and second neighbor hopping
h.add_kane_mele(0.15) # spin-orbit coupling, conserves Sz
h.add_zeeman([0.,0.,3.0]) # a field, so that the magnon has a gap
nk = 6 # the mean field and the magnons share this mesh
hmf = h.get_mean_field_hamiltonian(U=8.0,filling=0.5,mf="ferro",nk=nk)
T = [1.0,3.0,6.0]
kxy = hmf.get_magnon_thermal_hall(T=T,bands=[0,1],nq=12,nk=nk)
```

Here `kxy/np.array(T)` is $-0.0133$, $-0.0206$ and $-0.0122$, and $-0.0128$,
$-0.0198$, $-0.0117$ with `nq=24`. The snippet takes about 4 seconds. At
large $U$ the magnons are spin flips of local moments, with the exchange of
second order in the hopping. Then $\kappa_{xy}$ of the time-dependent
Hartree-Fock magnons approaches $\kappa_{xy}$ of the spin waves of that
model of local moments, with a difference that falls as $1/U^2$: $0.8\%$
at $U=40$ and $0.05\%$ at $U=160$, on a honeycomb lattice with three
different bonds. With `bands=None` the method takes every magnon band below
the Stoner continuum.

The keywords are:

- `T`: the temperatures, a number or a list.
- `nq`: the points of the mesh of $\mathbf k$ (or $\mathbf Q$) along each
  reciprocal lattice vector, 24 by default.
- `shift`: the offset of the mesh, in units of the reciprocal lattice
  vectors.
- `method`: `"plaquette"` (default) or `"derivative"`, for the spin model.
- `bands`, `nk`, `V`, `channel`: for the mean field, as in
  `h.get_magnon_chern()`.
- `convention`: for the mean field, where the pair sits, `"center"` by
  default; `"electron"` and `"hole"` put it at the electron or at the hole.
- `full_output`: return a record with `kappa`, `kappa_T`, the Chern number
  of each band in `chern`, the Berry fluxes in `fluxes` and the energies on
  the mesh in `energies`.

Each band needs a gap to the other bands at every point of the mesh,
otherwise the method raises `ValueError`. See
`examples/2d/magnon_thermal_hall/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/topological_characterization/18_magnon_thermal_hall.ipynb`
for an executed notebook.

## Charge response and plasmons

The same RPA can be done in the charge channel, with
`h.get_densitychi_RPA()` and `h.get_plasmon_bands()`. These are the
density-density versions of `get_spinchi_full` and `get_magnon_bands`. The
collective modes are now plasmons, or the modes of a charge order. The
interaction is a density-density interaction with an onsite `U`, neighbor
shells `V1`, `V2`, `V3`, and a general `Vr(r)`, as in `Vinteraction` and
`VJinteraction`. The interaction between sites is given as keywords, so no
mean-field calculation is needed: the bare response of the Hamiltonian you
give is dressed with this interaction. The onsite `U` follows the
Hamiltonian. For a converged mean-field Hamiltonian with a Hubbard $U$, `U`
is the one of the mean-field calculation when it is not given, and the
temperature is the one of that calculation. A different `U` raises
`ValueError`, because the result would not be the response of any
self-consistent state. In a magnetic state the charge is dressed together
with the spin (see
[Spin and charge respond together](#spin-and-charge-respond-together)).
For a Hamiltonian that does not come from a mean-field calculation, the `U`
that you give is used. The same holds for a mean-field calculation that
also had an interaction between sites, `V1` or `J1`: its $U$ is not taken,
and without `U` and `V1` in the call you get the bare response.

```python
import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True) # 1D chain at half filling
qs,ws,gammas = h.get_plasmon_bands(V1=0.6,qpath=[[0.3,0.,0.],[0.4,0.,0.],[0.5,0.,0.]],nq=3,
                                    energies=np.linspace(0.,1.,100),delta=2e-2,nk=2000)
```

`qs`, `ws` and `gammas` are as in `get_magnon_bands`. What matters here is the
wavevector. At half filling the chain has perfect nesting at $q=1/2$
($k=\pi$), so the static charge response is large there. A repulsive `V1`
gives $V(q)=2V_1\cos2\pi q<0$ at the zone boundary, so it pushes the charge
channel toward an instability at $q=1/2$, a charge-density wave. This is the
charge version of the Stoner instability of the spin channel.

![Imaginary part of the RPA charge response of the chain with a first-neighbor V1, over momentum transfer and frequency, with the edges of the electron-hole continuum.](img/spin_plasmon.png#only-light)
![Imaginary part of the RPA charge response of the chain with a first-neighbor V1, over momentum transfer and frequency, with the edges of the electron-hole continuum.](img/spin_plasmon-dark.png#only-dark)

The map is not in the snippet: we call `h.get_densitychi_RPA()` with the
same `V1=0.6` at 201 values of $q$ with `nk=1000`, and plot it on a log
color scale. With `nk=3000` the map is the same. The dashed lines are the
edges of the free electron-hole continuum, $2t\sin 2\pi q$ and $4t\sin\pi q$.
The circles are the poles of `get_plasmon_bands` at 50 values of $q$, with
`energies` from 0 to $4t$. At small $q$, where $V(q)>0$, the RPA moves the
weight to the upper edge and a little above it: this is the plasmon. Its
poles go from $0.28t$ at $q=0.02$, just above the edge, to $2.49t$ at
$q=0.21$, where it enters the continuum and the poles stop. Their $|\gamma|$
is between 0.11 and 0.3 from $q=0.04$ on, and 0.7 at $q=0.02$, so the
plasmon is damped most at the smallest $q$. Near $q=1/2$, where $V(q)<0$, the weight moves to
the lower edge and below it, toward zero frequency: this is the soft charge
mode of the charge-density wave. Its poles go from $1.26t$ at $q=0.39$ down
to $0.32t$ at $q=0.45$, below the edge, and they get sharper as the frequency
goes down, $|\gamma|=0.01$ at $q=0.45$. Closer to $q=1/2$ there is no pole.
At $q=1/2$ the real part of the kernel eigenvalue changes sign at $0.60t$,
but the eigenvalue stays at about 0.6 in absolute value, so the kernel never
comes close to zero. The window of the snippet, `energies` from 0 to 1,
misses the mode at $q=0.4$, at $1.115t$, just below the edge of the
continuum at $1.18t$; with `energies` up to $2t$ the same call finds it. The
figure takes about three and a half minutes.

??? example "Code of this figure (documentation/figures/spin_plasmon.py)"

    ```python
    --8<-- "spin_plasmon.py"
    ```

## Charge and spin response of a superconductor

Let us now look at the dressed response of a superconductor, a Nambu
Hamiltonian that comes from a mean-field calculation with an onsite $U$. The
mean field of a superconductor has three parts: the Hartree term, the
exchange term and the pairing. A small field changes the three of them, so
the charge, the spin and the pairing respond together. On every site we take
six operators: the charge $n$, the spin $S_x,S_y,S_z$, and the real and the
imaginary part of the onsite pairing,

$$
P_x = c^\dagger_\uparrow c^\dagger_\downarrow + c_\downarrow c_\uparrow ,
\qquad
P_y = i\,(c_\downarrow c_\uparrow - c^\dagger_\uparrow c^\dagger_\downarrow) .
$$

The dressed response is the RPA series of the six operators,

$$
\chi = \chi_0\,(1 - V\chi_0)^{-1},
\qquad
V = \mathrm{diag}\left(\tfrac{U}{2},-2U,-2U,-2U,\tfrac{U}{2},\tfrac{U}{2}\right),
$$

with $\chi_0$ the bare response of the six operators and $V$ in the order
$(n,S_x,S_y,S_z,P_x,P_y)$ on every site. $V$ is the second derivative of the
mean-field energy $U\,[n^2/4 - \mathbf S^2 + (P_x^2+P_y^2)/4]$. So $\chi$ is the
derivative of the self-consistent state with respect to a field, here at a
fixed chemical potential (`fermi=0.`). `h.get_densitychi_RPA()` returns its charge block and
`h.get_spinchi_full()` its spin block. The static charge response at $q=0$ is
the compressibility $\partial n/\partial\mu$, and the static spin response
is the spin susceptibility that the Knight shift measures.

```python
import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True)
h.add_onsite(0.4) # away from half filling
h.setup_nambu_spinor() # Nambu basis
h = h.get_mean_field_hamiltonian(U=-2.0,mf="swave",nk=100,T=0.1,
                                 fermi=0.,tol=1e-10) # attractive U
(es,chin) = h.get_densitychi_RPA(q=[0.,0.,0.],energies=[0.,0.3],
                                 nk=100,delta=1e-4) # charge
(es,chis) = h.get_spinchi_full(q=[0.,0.,0.],energies=[0.],
                               nk=100,delta=1e-4) # spin
```

`chin[0]` is the static charge response, $-0.594$. This is the
compressibility: the density that a calculation with the onsite energy
changed by a small amount gives, with the pairing converged again. The bare
response of the same state is $-0.370$. `chin[1]`, at $\omega=0.3$, is
$3\times10^{-6}$: the total charge is conserved, so at $q=0$ the charge
cannot respond at a finite frequency. The pairing channels are what makes
this true. A response dressed in the charge alone gives $0.685$ there.
`chis[0]` is a $3\times3$ matrix with $-0.0115$ on the diagonal, the same for
the three directions. It is small because the gap leaves few quasiparticles
at this temperature.

The rotation of the phase of the pairing costs no energy. For this reason
the series has a collective mode whose energy goes to zero at $q=0$, the
phase mode of the superconductor, and at small $q$ its energy is linear in
$q$. In a Zeeman field the response of $S_z$ mixes with the charge and with
the pairing, and in a spin-triplet superconductor the spin mixes with the
pairing at finite $q$. The same two calls account for this.

- U: `h.get_densitychi_RPA()` takes the $U$ of the mean-field calculation
  when `U` is not given, and raises `ValueError` for a different one
- T: the temperature is the one of the mean-field calculation
- nk: the k-mesh of the mean-field calculation, and a different `nk` raises
  `ValueError`. The charge is conserved only on that k-mesh
- fermi=0.: the calculation keeps the chemical potential fixed, and the
  response does the same. A superconductor from a calculation at a fixed
  filling holds the number of electrons in its static response at $q=0$,
  $\chi_{ab}-\chi_{an}\chi_{nb}/\chi_{nn}$, so its compressibility there
  is zero (see
  [Fixed filling or fixed chemical potential](#fixed-filling-or-fixed-chemical-potential))
- delta: at $q=0$ the value at $\omega=0$ is the static response for any
  `delta`. A static response at small $q$ needs `delta` far below the energy
  of the phase mode at that $q$
- q=None: the local response averages over $q$. At half filling the charge
  order has the energy of the superconductor, and the charge response at the
  zone boundary diverges
- V1, V2, V3, Vr: an interaction between sites raises `NotImplementedError`
  for a superconductor

The mean-field calculation and the response must also sum over the k-mesh
in the same way. The response sums over the k-mesh with the Fermi-Dirac
occupations, as the default calculation does. A calculation with
`integration="triangle"` or `integration="kpm"` fills the states in another
way, so its pairing is not a fixed point of that sum and the charge would
not be conserved. The same holds for an ultracell with an energy cut, where
the states outside the cut do not respond. For such a superconductor the
response raises `NotImplementedError`. Converge it again with the default
integration. An ultracell without a cut sums over every state, as the
supercell does, and its response is computed.
A pairing added by hand with `h.add_swave()` is an external field and not
the mean field of $U$. Then the $U$ given to `h.get_densitychi_RPA()` is
used, and the response does not conserve the charge. A pairing added by
hand after any mean-field calculation without pairing is computed in the
same way, also when that calculation had the Nambu basis. A Nambu Hamiltonian
without pairing is a normal state. It gives the same response as the
Hamiltonian without the Nambu basis: `U`, `T` and `nk` are those of the
mean-field calculation, and an interaction between sites is accepted.
`h.get_magnon_bands()`, `h.get_plasmon_bands()` and
`h.get_rpa_kernel_poles()` raise `NotImplementedError` for a superconductor.
Scan the frequency of the two response functions to find its collective
modes. The six operators make the calculation slower: for a large unit cell
the spin response costs 4 times more, and the charge response 36 times more.
See `examples/1d/superconductor_charge_response` for a runnable version.
