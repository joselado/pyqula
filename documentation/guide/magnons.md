# Magnons

A magnet has collective modes in which the spins precess together, the
magnons. They are the poles of the spin response of the ordered state, and
inelastic neutron scattering measures them. In this page we compute the
magnon bands of a mean-field magnet, first from the RPA of
[Spin and charge response in the RPA](spin-response.md) and then from
time-dependent Hartree-Fock. Then we compute the Chern number of a magnon
band, and at the end the spin waves of a model of local moments and their
thermal Hall conductivity.

## Magnon bands

The collective modes are the frequencies where the RPA kernel is singular
(see [Collective modes](spin-response.md#collective-modes)). We take the
antiferromagnetic chain, a Hubbard chain with two sites per cell at half
filling:

```python
from pyqula import geometry
import numpy as np
g = geometry.bichain() # two sites per cell, so Neel order fits in the cell
h = g.get_hamiltonian()
seed = h.copy() ; seed.add_antiferromagnetism(0.5) # symmetry-breaking seed
hmf = h.get_mean_field_hamiltonian(U=3.0,nk=80,mf=seed,filling=0.5)
```

`h.get_magnon_bands()` finds the poles in the spin channel,
between $S_x$, $S_y$ and $S_z$, with the interaction of the converged mean field, along a
q-path. The result is the magnon dispersion of the ordered state:

```python
qs,ws,gammas = hmf.get_magnon_bands(nq=200,energies=np.linspace(0.01,3.,600),delta=2e-2,nk=80)
```

Each q-point can have a different number of poles, so `qs`, `ws` and `gammas`
are flat arrays of the same length, ready for a scatter plot. `qs` is the
index of the q-point along the path, as in `h.get_bands()`, `ws` the
frequency of the pole and `gammas` its imaginary part; keep
`np.abs(gammas) < threshold` to see only the sharp branches. The magnon
of momentum $q$ moves an electron from $k$ to $k+q$ and flips its spin. For the
antiferromagnetic chain you see an acoustic branch that goes to zero at
$q=0$, the Goldstone mode, and a longitudinal branch above it.

![Magnon bands of the antiferromagnetic chain: sharp poles and damped poles of the RPA kernel against momentum.](img/spin_magnons.png#only-light)
![Magnon bands of the antiferromagnetic chain: sharp poles and damped poles of the RPA kernel against momentum.](img/spin_magnons-dark.png#only-dark)

Here we keep the poles with $|\gamma|<0.05$ as sharp. The acoustic branch
goes from zero at $q=0$ up to $1.28t$ at $q=\pi$, and back to zero at $2\pi$.
Above $2.06t$ the gray points are damped poles, the electron-hole continuum.
On a finite k-mesh the continuum is a set of discrete lines, and the poles
between them make the regular pattern of gray points; a finer `nk` makes it
denser, not smoother. The upper branch is the line of sharp points from
$2.35t$ to $2.74t$, between $q=\pi/2$ and $3\pi/2$. It is not a magnon. The
spins do not precess: the length of the moment oscillates, along $S_z$. It
is a bound state of an electron and a hole with the same spin. At each $q$
its energy is below the continuum of that $q$, which starts at $2.41t$ at
$q=\pi/2$ and at $3.14t$ at $q=\pi$, where the branch is at $2.73t$. The
two branches are converged: with `nk=40` instead of 80 they move by less
than $10^{-3}t$. By default `method="pair"` and `method="tdhf"` keep only the
spin-flip pairs of electron and hole. So the longitudinal branch is not in
their result, only the magnon and the spin-flip electron-hole continuum above
it. The scan takes about half a minute.

??? example "Code of this figure (documentation/figures/spin_magnons.py)"

    ```python
    --8<-- "spin_magnons.py"
    ```

See `examples/1d/magnon_bands/main.py` for a runnable script.

### Which magnon method

An interaction between different sites enters the spin response through the
pair basis (see
[Spin and charge response in the RPA](spin-response.md#spin-and-charge-respond-together)).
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
onsite $U$ `"rpa"` gives the same magnons. This is true at every $q$ of the
k-mesh, also when $E(q)$ and $E(-q)$ are different, and at $Q=\Gamma$.
Between the points of the k-mesh they agree when `nk` is large enough.
At $Q=\Gamma$ the Goldstone mode has zero energy, and `"pair"` and `"rpa"` find it at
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

At $\omega>0$ the response at $q$ shows the excitations of momentum $-q$ (see
[Charge response and RKKY](charge-response.md#charge-charge-response-function)).
So the magnon that `get_magnon_bands` gives at $q$ is a peak of
`get_transverse_spinchi` at $-q$. In this antiferromagnet $E(q)=E(-q)$, and the
two are at the same energy also at the same $q$. When $E(q)$ and $E(-q)$ are
different, call the response with `-q` to compare them.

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
default path, which goes from $\Gamma$ through K', M and K and ends one step
before the next $\Gamma$, and plot the trace of its imaginary part on a log color scale. The
circles are the lowest pole from `get_magnon_bands` at each q-point, and the
small gray dots are all the other poles. The lowest bright line is the
magnon: $0.11t$ one step away from $\Gamma$, $0.89t$ at K and $1.67t$ at
M, and the circles sit on it. At $q=(0.1,0,0)$, the call of the snippet, the
magnon peak of the response is at $0.57t$. At $\Gamma$, on the left edge,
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

You can think of a magnon as a bound electron-hole pair, where the electron
and the hole have opposite spin. `method="tdhf"`, time-dependent
Hartree-Fock, finds it as an eigenvalue problem in the basis of these
spin-flip pairs. The method works in the pair basis, so it includes
interactions between neighbors:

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
$\Gamma$, K', M, K, $\Gamma$, and its last point is one step
before the second $\Gamma$. `es` is complex when the mean-field state is unstable against some
excitation. `h.get_magnon_energies(q=...)` gives the magnon energies at a
single momentum.

The Goldstone theorem is the check. A magnetic state without spin-orbit
coupling breaks the spin-rotation symmetry, so a uniform rotation of all the
spins costs no energy, and there is a magnon at exactly zero energy at $Q=0$.
`h.get_goldstone_residual()` measures the distance from this. It is
proportional to the tolerance of the mean-field calculation, about $3\times10^{-10}$
for `tol=1e-10`, so check it before reading any dispersion. A small
imaginary part of the same size on the acoustic branch is expected.

Six things matter:

- The mean field and the magnons use the same `nk`. A mean field
  converged at `nk=20` is not self-consistent on a mesh of `nk=4`, and there
  the acoustic magnon gets a large wrong gap. So the magnons take the mesh of
  the mean-field calculation when `nk` is not given, and a different `nk`
  raises `ValueError`.
- Every term that changes the occupied states goes into the Hamiltonian before
  the mean-field calculation. When it is added afterwards, as a sublattice
  imbalance, the state is not self-consistent, and the magnon at $Q=0$ would
  get a wrong gap, so the call raises `ValueError`. A supercell, a rotation of
  the spins, a shift of the energy inside the gap, or a small Zeeman field along
  the moments of an antiferromagnet with a gap keeps the occupied states, and
  it can be used. The bands and the density of states accept any term.
- A metal needs the default `integration="ed"` in the mean field. With
  `integration="triangle"` or `"qtci"` the states of a metal are filled in
  another way than in the magnons, and the magnon at $Q=0$ would not be at
  zero, so the call raises `NotImplementedError`. For an insulator at low
  temperature the filling is the same, and any of them can be used.
- A metal needs `metal=True`. By default the same number of bands is taken
  as occupied at every k-point, which is wrong for a metal. With `metal=True`
  the occupied states are chosen at each k-point, which is what an itinerant
  magnet needs; for an insulator it changes nothing. In a metal the magnon is
  inside the Stoner continuum and is not the lowest mode, so use
  `by="weight"` to select the branches by their spin weight instead of by
  energy. Also, $E(q)=E(-q)$ only if the occupied states are symmetric under
  $k\to-k$ on the mesh, so choose a mesh with this symmetry.
- The temperature of the mean field has to be small against the gap. `"tdhf"`
  uses the occupations of $T=0$, so a mean field converged at a higher `T`
  raises `ValueError`. For its magnons use `method="pair"`, which takes the
  occupations of the mean field.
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

The Goldstone residual is $3\times10^{-11}$, so the dispersion can be read.
The path starts at $\Gamma$ and ends one step before the next $\Gamma$. At
$\Gamma$ the lowest mode is at zero, the Goldstone mode, and the second one is at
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
their roles. Without spin-orbit coupling the moments can point along any other
direction. The spin is then measured along that direction, and each channel has
the same magnons.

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

## Chern number of a magnon band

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
curvature of the lower band is positive and sits around K' and K, at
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
- The Berry flux of the band through every plaquette is below $\pi$. A flux
  close to $\pi$ in `r.max_flux` means that `nq` has to grow. For a group of
  bands `r.max_flux` is the sum over the group, which can be above $\pi$, so
  there a second `nq` is the check.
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

## Spin waves of local moments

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

The energies are computed in the same way for a finite cluster, a chain, a
layer or a three-dimensional magnet. In a simple cubic ferromagnet with a
first-neighbor coupling $J<0$ and a field $h$ along the moments, the magnon
energy is

$$
E(\mathbf k)=h+2|J|S\left(3-\cos k_x-\cos k_y-\cos k_z\right) ,
$$

a gap $h$ at $\Gamma$ and a band of width $12|J|S$. This is the dispersion
measured with inelastic neutron scattering:

```python
from pyqula import geometry, spinwaves
g = geometry.cubic_lattice()
sc = spinwaves.SpinModel(g)
J = lambda r1,r2: -1.0*(abs(((r1-r2)**2).sum()-1.)<1e-6) # first neighbors
sc.add_exchange(J,rcut=1.1)
sc.add_field([0.,0.,0.1])
e0 = sc.get_magnon_energies([0.,0.,0.]) # 0.1
e1 = sc.get_magnon_energies([0.5,0.5,0.5]) # 12.1
```

`e0` is the field, and `e1` is the top of the band. The Chern number and the
thermal Hall conductivity below are those of a two-dimensional magnet.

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
Kitaev model of [Spin waves of local moments](#spin-waves-of-local-moments):

```python
T = [0.3,1.0,3.0] # temperatures, in units of K
kxy = sm.get_magnon_thermal_hall(T=T,nq=24)
```

`kxy` has $\kappa_{xy}$ at each temperature, and `kxy/np.array(T)` is
$0.0229$, $0.0619$ and $0.0265$. It vanishes at low temperature, where no
magnon is excited, and $\kappa_{xy}/T$ goes to zero again at high
temperature, because the Chern numbers of the two bands add up to zero.
Then $\kappa_{xy}$ itself goes to a constant, $0.082$ here. The
curvature is taken at each point from the derivatives of $M(\mathbf k)$, and
`nq=24` is already converged. With `method="plaquette"` it is the Berry flux of
each plaquette of the mesh, which converges as $1/n_q^2$: the three numbers
are $0.0235$, $0.0635$ and $0.0272$ with `nq=24`, and $0.0231$, $0.0623$ and
$0.0267$ with `nq=48`. A field in the opposite direction gives the opposite
$\kappa_{xy}$.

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
the electron and the hole. We take the honeycomb ferromagnet of
[Chern number of a magnon band](#chern-number-of-a-magnon-band):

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
different bonds.

With `bands=None`, the default, the method takes every magnon band below the
Stoner continuum. A collinear magnet has two spin-flip channels (see
[Acoustic and exchange magnons](#acoustic-and-exchange-magnons)), and
$\kappa_{xy}$ is the sum over the two. This matters for an antiferromagnet,
which has one magnon branch in each channel, with opposite spin. When inversion
times time reversal is a symmetry, as in the honeycomb antiferromagnet, the two
contributions are opposite and $\kappa_{xy}$ is zero. With `bands=` the magnons
are counted inside one channel, the acoustic one if `channel` is not given. For
an antiferromagnet this is only one of the two parts.

The keywords are:

- `T`: the temperatures, a number or a list.
- `nq`: the points of the mesh of $\mathbf k$ (or $\mathbf Q$) along each
  reciprocal lattice vector, 24 by default.
- `shift`: the offset of the mesh, in units of the reciprocal lattice
  vectors.
- `method`: `"plaquette"` (default) or `"derivative"`, for the spin model.
- `bands`, `nk`, `V`: for the mean field, as in `h.get_magnon_chern()`.
- `channel`: for the mean field, `"acoustic"` or `"exchange"` give the part of
  one spin-flip channel. The default is the sum of the two, and `"acoustic"`
  when `bands` is given.
- `convention`: for the mean field, where the pair sits, `"center"` by
  default; `"electron"` and `"hole"` put it at the electron or at the hole.
- `full_output`: return a record with `kappa`, `kappa_T`, the Chern number
  of each band in `chern`, the Berry fluxes in `fluxes`, the energies on
  the mesh in `energies`, and for the mean field the channel of each band in
  `channels`.

Each band needs a gap to the other bands of its channel at every point of the
mesh, otherwise the method raises `ValueError`. See
`examples/2d/magnon_thermal_hall/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/topological_characterization/18_magnon_thermal_hall.ipynb`
for an executed notebook.
