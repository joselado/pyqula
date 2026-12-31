# Spin and charge response in the RPA

In [Charge response and RKKY](charge-response.md) we computed the bare
response of non-interacting electrons. Now we add the interactions, in the
random phase approximation (RPA). The poles of the dressed response are the
collective modes of the interacting state: plasmons in the charge channel,
which we see here, and magnons in the spin channel, which are in
[Magnons](magnons.md). The interacting state is a mean-field Hamiltonian,
obtained as in [Mean-field Hubbard models](mean-field.md).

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
  where the magnons appear. Both are defined with respect to the $z$ axis.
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
  sees. At $\omega>0$ the response at $q$ shows the excitations of momentum
  $-q$, as for [`h.get_chi()`](charge-response.md#charge-charge-response-function).
- `RPA`: `True` (default) dresses the response with the interaction; `False`
  gives the bare response.
- `energies`, `delta`: frequencies and broadening, as for `h.get_chi()`.
- `nk`: the k-mesh. The dressed response takes the k-mesh of the mean-field
  calculation, and a different `nk` raises `ValueError`. The bare response
  takes 60 when `nk` is not given, as `h.get_chi()`.

The dressed response of a metal needs a mean field with the default
`integration="ed"`. The response sums over the k-mesh with the Fermi-Dirac
occupations, and `integration="triangle"` and `"qtci"` fill the states of a
metal in another way. The magnon at $q=0$ would then not be at zero, so the
dressed response raises `NotImplementedError`. For an insulator at low
temperature the filling is the same, and the response is computed.

Two related methods use the same response:

- `h.get_qdos_iets()` scans `get_spinchi_full` along a q-path, so it gives
  the dispersion of the spin excitations along high-symmetry directions. At
  the point $q$ of the path it takes the response at $-q$, so you read the
  excitations of momentum $q$.
- `h.get_iets_ldos()` computes the local response at one energy on every
  site, which is the map of the spin-flip signal that inelastic tunneling
  spectroscopy (IETS) measures with an STM. Together with `h.get_ldos()` it
  gives the elastic and inelastic STM maps. The energy is `e`, zero by default.
  With several energies, `energies=`, it returns one map per energy.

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
$U=2$ gives a moment of 0.004, so no order, and $U=3$ gives 0.44. The cost of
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
- a term that changes the occupied states goes in before the mean-field
  calculation. When it is added afterwards the state is not self-consistent
  any more, and the call raises `ValueError`
- fermi=0.: the calculation keeps the chemical potential fixed, and the
  response does the same. A calculation at a fixed filling gives another
  response at $q=0$ (see
  [Fixed filling or fixed chemical potential](#fixed-filling-or-fixed-chemical-potential))

A Hamiltonian that is the same for the two spins keeps the series of the
spin alone, which gives the same numbers there. For the other
Hamiltonians the four operators make the calculation slower: for a large
unit cell the spin response costs about twice the series of the spin alone,
and the charge response up to 16 times the series of the charge alone.
An interaction between different sites is treated in the pair basis, as we
see in the next paragraph, and a superconductor has two more operators (see
[Charge and spin response of a superconductor](#charge-and-spin-response-of-a-superconductor)).
See `examples/1d/ferromagnet_charge_spin_response` for a runnable version.

An interaction between different sites needs more care.
We write the interaction as $H_{\rm int} = \tfrac12\sum_{ij} V_{ij}\, n_i n_j$.
In the transverse channel, the electron-hole pair $(i,j)$ with the electron on
site $i$ and the hole on site $j$ is scattered by $-V_{ij}$, the Fock
(exchange) term, so the vertex is diagonal in the pair index $(i,j)$, not in
the site index. An onsite $U$ only has pairs with $i=j$, and then a vertex
with one index per site is exact. A neighbor interaction $V_{ij}$ acts on
pairs with $i\neq j$, which a vertex with one index per site does not
contain. For example, a ferromagnetic chain ordered only by $V_1$ would have
no magnon at all with a site vertex. In the charge channel $V_{ij}$ also
has its Hartree term, and the Fock term changes the hopping of the bond. For
this reason the spin response functions (`get_spinchi_full`,
`get_spinchi_ladder`, `get_iets_ldos`, `get_magnon_bands`) and the charge
ones (`get_densitychi_RPA`, `get_plasmon_bands`) use the site vertex only
for an onsite $U$. For a mean-field calculation with an interaction between
different sites they sum the series in the pair basis. The
call is the same in both cases. The pair basis is slower, because the matrix
of the response has the size of the number of bonds and not of the number of
sites, so with a large unit cell use few energies. For the charge response
of a state without magnetism the matrix is 4 times smaller. The pair basis does not
support Nambu Hamiltonians, and `get_magnon_bands` raises for a
superconductor (see
[Charge and spin response of a superconductor](#charge-and-spin-response-of-a-superconductor)).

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

## Collective modes

The RPA response diverges when the matrix $1-V(q)\chi_0(q,\omega)$ becomes
singular. The frequencies where this happens are the collective modes:
magnons in the spin channel, plasmons in the charge channel. If an eigenvalue
of the kernel crosses zero already at $\omega=0$, the state is unstable (a
Stoner or charge-order instability). `h.get_rpa_kernel_poles()` scans a
frequency window at fixed $q$ and returns all the poles, for any pair of
operators `A`, `B` and any interaction matrix `V`. The poles at
$\omega>0$ of the kernel at $q$ are the modes of momentum $-q$. By default it
uses the charge channel and $q=0$:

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
dimension error here. For the spin channel use `h.get_magnon_bands()` (see
[Magnons](magnons.md#magnon-bands)), which builds the vertex from `hmf.V`
itself.

`poles` is an array of shape `(npoles,2)`, one row per mode: the frequency of
the pole and the imaginary part of the kernel eigenvalue at the crossing. This
imaginary part can have either sign, so look at its absolute value: a small
value means a sharp mode, a large value means a damped mode or numerical
noise. The snippet above gives three poles, between $3.57t$ and $3.88t$, all
with an absolute value between 2.3 and 2.7, so they are all damped: in the
charge channel this state has no sharp collective mode at $q=0.1$.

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
interaction, one entry per site. At $q=1/2$ the snippet gives one pole, at
$0.08t$ and with an imaginary part of $0.16t$. This is the soft charge mode,
strongly damped by the electron-hole pairs: the half-filled chain with this
$V_1$ is close to a charge-density-wave instability. The energy of such a
damped mode depends on `delta` and `nk`, so read the pole as a sign of the
instability and not as the energy of a sharp excitation.

## Charge response and plasmons

The same RPA can be done in the charge channel, with
`h.get_densitychi_RPA()` and `h.get_plasmon_bands()`.
`h.get_densitychi_RPA()` is the density-density version of
`get_spinchi_full`, and `h.get_plasmon_bands()` scans the poles of the
kernel along a q-path. At each $q$ of the path it gives the modes of
momentum $q$, the poles of `h.get_densitychi_RPA()` at $-q$. The collective modes are now plasmons, or the modes of a charge order. The
interaction is a density-density interaction with an onsite `U`, neighbor
shells `V1`, `V2`, `V3`, and a general `Vr(r)`, as in `Vinteraction` and
`VJinteraction`.

For a converged mean-field Hamiltonian the interaction is the one of the
mean-field calculation, and you do not give it in the call. The temperature
and the k-mesh are also the ones of that calculation. The result is then the
derivative of the self-consistent state: at $\omega=0$ it is the change of
the density in a calculation with a small onsite potential, converged again.
This holds for a Hubbard $U$, and for an interaction between sites, `V1` or
`J1`, with its Hartree and its Fock term. A different `U` raises
`ValueError`, and so does a different interaction between sites when the
calculation had one, because the result would not be the response of any
self-consistent state. In a magnetic state the charge is dressed together
with the spin (see
[Spin and charge respond together](#spin-and-charge-respond-together)).

For a Hamiltonian that does not come from a mean-field calculation, the
interaction is given as keywords, and it dresses the bare response of the
Hamiltonian. Here the interaction between sites enters with its Hartree term
only. After a mean-field calculation with only a Hubbard $U$ you can add an
interaction between sites in the same way. A spinless Hamiltonian has no
onsite $U$, so a nonzero `U` raises `ValueError` there.

```python
import numpy as np
from pyqula import geometry
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True) # 1D chain at half filling
qs,ws,gammas = h.get_plasmon_bands(V1=0.6,qpath=[[0.3,0.,0.],[0.4,0.,0.],[0.5,0.,0.]],nq=3,
                                    energies=np.linspace(0.,1.,100),delta=2e-2,nk=2000)
```

`qs`, `ws` and `gammas` are flat arrays of the same length, one entry per
pole: the index of the q-point along the path, the frequency of the pole and
the imaginary part of the kernel eigenvalue. What matters here is the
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
not be conserved. The same holds for an [ultracell](ultracell.md) with an energy cut, where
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
mean-field calculation, and an interaction between sites given in the call
is accepted. When the mean-field calculation in the Nambu basis had an
interaction between sites, these functions raise `NotImplementedError`. For
a state without pairing, call `h.remove_nambu()` first, and they give the
response of the normal state.
`h.get_magnon_bands()`, `h.get_plasmon_bands()` and
`h.get_rpa_kernel_poles()` raise `NotImplementedError` for a superconductor.
Scan the frequency of the two response functions to find its collective
modes. The six operators make the calculation slower: for a large unit cell
the spin response costs 4 times more, and the charge response 36 times more.
See `examples/1d/superconductor_charge_response` for a runnable version.
