# Optical conductivity

In this page we compute the response of a crystal to an electric field, the
optical conductivity tensor. We see the Kubo formula, the Hall response of a
Chern insulator, the temperature of a response, small broadenings, large
systems and the dielectric function. At the end we compute the second-order
response, second-harmonic generation. How the attraction between the excited
electron and the hole changes this response is in
[Excitonic effects](excitons.md#excitonic-effects).

## The Kubo formula

The optical conductivity tensor $\sigma_{ab}(\omega)$ of a periodic
Hamiltonian is computed with `h.get_optical_conductivity()`. It is given by
the Kubo-Greenwood formula,

$$
\sigma_{ab}(\omega) = \frac{i e^2 \hbar}{N_k V_{\rm cell}} \sum_{\mathbf k}
\sum_{n, m} \frac{f_n - f_m}{E_m - E_n}
\frac{v^a_{nm} v^b_{mn}}{\hbar\omega + i\eta - (E_m-E_n)} ,
$$

where $n,m$ are the bands at momentum $\mathbf k$, $E_n$ their energies,
$f_n$ their occupations at temperature $T$, $v^a_{nm}$ the matrix element of
the velocity along direction $a$, $N_k$ the number of k-points, $V_{\rm cell}$
the volume (area, length) of the unit cell, and $\eta$ a broadening. The
physical meaning is simple: light of frequency $\omega$ is absorbed when it
can move an electron from an occupied band to an empty band at energy
$\hbar\omega$ above, and the weight of this transition is given by the
velocity matrix element.

The terms with $E_n=E_m$ give the intraband (Drude) response. For them the
factor $(f_n-f_m)/(E_m-E_n)$ is replaced by its limit $-\partial f/\partial E$,
and the result is a peak at $\omega=0$,

$$
\sigma^{\rm intra}_{ab}(\omega) = \frac{i D_{ab}}{\omega + i\eta},
\qquad
D_{ab} = \frac{1}{N_k V_{\rm cell}} \sum_{\mathbf k,n}
\left(-\frac{\partial f}{\partial E}\right)_{E_n} v^a_{nn} v^b_{nn} ,
$$

with $D_{ab}$ the Drude weight, available as `h.get_drude_weight()`. The
velocity is the current operator of the tight-binding model,
$v_a = i[H, r_a]$, built from the full vector of each bond, also the bonds
inside the unit cell. Because of this the tensor has the symmetry of the
lattice: on the honeycomb lattice $\sigma_{xx}=\sigma_{yy}$ exactly, and
graphene gives its universal absorption $\pi e^2/4h$ per spin.

The full complex tensor is returned. $\mathrm{Re}\,\sigma_{xx}$ is the
optical absorption. $\sigma_{xy}$ is the magneto-optical (Kerr and Faraday)
response. Its $\omega\to0$ limit is the anomalous Hall conductivity, which
for a Chern insulator with Chern number $C$ is quantized to

$$\sigma_{xy}(0) = -C\,\frac{e^2}{h},$$

with $C$ as returned by `h.get_chern()`.

Units: $\hbar=e=1$, energies in units of the hopping $t$, lengths in units of
the lattice constant. The conductivity is returned in units of $e^2/\hbar$
(times $a^{2-d}$ in $d$ dimensions), so one conductance quantum
$e^2/h = e^2/(2\pi\hbar)$ is the value $1/(2\pi)$. The Fermi energy is at
zero, as everywhere in pyqula.

The absolute normalization is fixed by the f-sum rule,

$$\int_{-\infty}^{\infty} \mathrm{Re}\,\sigma_{aa}(\omega)\,d\omega = \pi W_{aa},$$

where $W_{ab}$ is the diamagnetic weight, the occupied average of
$\partial^2 H/\partial k_a\partial k_b$, available as
`h.get_sum_rule_weight()`. The weight is shared between the Drude peak and the
interband absorption, so $D_{ab}$ is what remains of $W_{ab}$ after
subtracting the interband weight. `h.get_drude_weight()` computes it in this
way. This is a sum over the occupied states, so it converges with fewer
k-points than the sum over the Fermi surface above. In a metal with a single
band $D_{ab}=W_{ab}$. In an insulator only the thermal carriers contribute, and
$D_{ab}=0$ at $T=0$.

## A Chern insulator

We take the honeycomb lattice with a Haldane term, a Chern insulator, and
compute its absorption and its Hall response:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # create a honeycomb lattice
h = g.get_hamiltonian(has_spin=False) # get the Hamiltonian
h.add_haldane(0.2) # Chern insulator
h.shift_fermi(0.3) # put the Fermi energy in the gap

(ws,s) = h.get_optical_conductivity(energies=np.linspace(0.,4.,401),
                                    nk=200,T=0.02,delta=0.05)
absorption = s[:,0,0].real # Re sigma_xx, the optical absorption

# the DC Hall response is quantized to the Chern number
(w0,s0) = h.get_optical_conductivity(energies=[0.],nk=40,T=0.01,delta=1e-3)
print("sigma_xy(0) in e^2/h:",2.*np.pi*s0[0,0,1].real) # -1
```

`ws` contains the frequencies and `s` the $3\times3$ tensor at each
frequency, so `s` has shape `(len(ws),3,3)`. The absorption is zero below
the gap and starts at the gap. The second call computes the tensor at zero
frequency with a small broadening, and $2\pi\sigma_{xy}$ comes out as $-1$,
one conductance quantum with the sign of $-C$.

![Real part of the longitudinal and Hall optical conductivity of the Haldane Chern insulator against frequency, with the band gap marked.](img/optical_chern.png#only-light)
![Real part of the longitudinal and Hall optical conductivity of the Haldane Chern insulator against frequency, with the band gap marked.](img/optical_chern-dark.png#only-dark)

The dashed line is the band gap, $1.8t$, from `h.get_gap()`. Below the gap
the absorption $\mathrm{Re}\,\sigma_{xx}$ is almost zero; the small tail
comes from the broadening `delta=0.05`. It rises at the gap and has its
maximum, $6.45\,e^2/h$, at $\omega=2.0t$. The Hall part
$\mathrm{Re}\,\sigma_{xy}$ starts at $-1.00\,e^2/h$ at $\omega=0$, the
quantized value, goes down to $-4.18\,e^2/h$ at the gap, and changes sign
at $\omega=2.03t$, next to the maximum of the absorption. With `delta=0.05`
the k-mesh has to be fine: at `nk=40` both curves have wiggles above the gap,
which are the separate k-points of the mesh. At `nk=200` they are gone, and
`nk=300` changes the curves by less than $2\times10^{-4}\,e^2/h$.

??? example "Code of this figure (documentation/figures/optical_chern.py)"

    ```python
    --8<-- "optical_chern.py"
    ```

The keywords are

- `energies`: the frequencies $\hbar\omega$.
- `nk`: number of k-points per direction, by default 100 in 1D, 58 in 2D and 28
  in 3D. A small `delta` needs a large `nk`, otherwise the absorption shows
  the discrete k-mesh. The error of the default is largest when bands touch
  close to the Fermi energy, up to about 2% in 2D and 3% in 3D. A supercell
  with a very coarse mesh can miss the Fermi surface, and the weight of the
  Drude peak can then come out negative. There is a warning, and the
  negative weight is set to zero. The f-sum rule does not hold on that mesh, so
  increase `nk` until the result does not change.
- `T`: temperature of the Fermi function, equal to `delta` by default, see
  [The temperature of a response](#the-temperature-of-a-response).
- `delta`: the broadening $\eta$, by default $0.1\,t$ with $t$ the largest
  hopping. When $t$ is much smaller than another term of the Hamiltonian, such as
  a Zeeman field, give `energies` and `delta`.
- `intraband`, `interband`: switch on or off the Drude part and the interband
  part.
- `integration`: how the k-integral is done, `"grid"` (the default), or
  `"triangle"` and `"qtci"` for a small broadening, see
  [Small broadening](#small-broadening).

The formula works for one-, two- and three-dimensional Hamiltonians. In
three dimensions $\sigma$ is a bulk conductivity, in units of
$e^2/(\hbar a)$. A stack of decoupled layers with spacing $c$ gives the
sheet conductance of one layer divided by $c$. Superconducting (Nambu)
Hamiltonians raise `NotImplementedError`: the hole block carries the
opposite charge, so the current is not $i[H,r]$.

## The temperature of a response

Every response routine takes a temperature `T`, the temperature of the
occupations $f_n$. When you do not give it, the routine uses a default, and
the default depends on what the routine needs from the occupations. There
are five families, one default each:

| Family | Methods | `T` when not given |
|---|---|---|
| Responses with a broadening $\delta$ | `h.get_optical_conductivity()`, `h.get_dc_conductivity()`, `h.get_shg_conductivity()`, `h.get_nonlinear_conductivity()`, `h.get_shift_current()`, `h.get_injection_current()`, `h.get_chi()`, `h.get_kpm_chi()`, and the spin responses of the next row with `RPA=False` | `delta` |
| Responses dressed on a mean field | `h.get_spinchi_full()`, `h.get_spinchi_ladder()`, `h.get_magnon_bands()`, `h.get_transverse_spinchi()`, and `h.get_densitychi_RPA()` and `h.get_plasmon_bands()` with the interaction of the mean-field calculation | the temperature of the mean-field calculation that gave `h`, and `delta` for any other `h` (a step for `h.get_transverse_spinchi()`) |
| Fermi-surface quantities without a broadening | `h.get_drude_weight()`, `h.get_sum_rule_weight()`, `h.get_berry_curvature_dipole()`, `h.get_nonlinear_dc_conductivity()`, `h.get_nonlinear_drude_conductivity()`, `h.get_rkky(mode="LR")` | $0.05\,t$, with $t$ the largest hopping of `h` |
| Fermi-sea quantities | `h.get_anomalous_hall_conductivity()`, `h.get_fermi4filling()` | $0$ |
| Ground-state expectation values | `h.get_density_matrix()`, `h.get_filling()`, `h.get_vev()`, `h.get_magnetization()` | the temperature of the mean-field calculation that gave `h`, and almost zero for any other `h` |
| Superfluid weight | `h.get_superfluid_weight()` | the temperature of the mean-field calculation that gave `h`, and $0$ for any other `h` |

The responses with a broadening use $T=\delta$ because their intraband
(Drude) part is weighted by $-\partial f/\partial E$, which at $T=0$ is a
delta function at the Fermi energy, and no point of a k-mesh falls on it. So
a metal at $T=0$ loses this part, while at $T=\delta$ the mesh that
resolves the broadening resolves it too. There is one exception to this
default: `h.get_dc_conductivity(mode="singleshot")` is at zero temperature when
`T` is not given.

The linear optical conductivity keeps its Drude peak also at $T=0$, because we
compute its weight as a sum over the occupied states. With a band window or
`integration="qtci"` the weight is a sum over the Fermi surface, and it needs a
finite $T$. At $T=0$ a metal has no Drude peak there, and there is a warning.

The spin responses dressed with the RPA on a mean field use the temperature
of the mean-field calculation that gave `h`, for an onsite $U$ and for an
interaction between different sites. Their Goldstone mode has zero energy
only when the bubble has the occupations of the self-consistent loop. In an
insulator the temperature changes no occupation, so the choice does not
matter. In a metal it does. The loop runs at almost zero temperature, and on
a k-mesh it can leave a group of degenerate k-points at the Fermi energy
partly filled. Any other temperature fills them differently, so the bubble
at $T=\delta$ has another magnetization, and the magnon at $\mathbf q=0$ keeps
a gap that does not close as $\delta\to 0$. There is a price. At the
temperature of the loop, these degenerate k-points give the longitudinal
response $\chi_{zz}$ a term of order $1/T$, at $\mathbf q=0$ and at every
momentum that joins two of them, for every frequency. The RPA then returns a
constant, $1/(2U)$, in place of $\chi_{zz}$ at these momenta. For the
longitudinal response of a metal, pass `T=delta` yourself. A finite system
whose filling is not a whole number of electrons is the same case: the loop
leaves a level at the Fermi energy partly filled, for example 0.6 electrons
in a doublet of a small island at filling 0.3. The converged `h` remembers
the filling of the loop, and the dressed response fills this level as the
loop did, so it has about nine digits at the default temperature. At a
temperature you give, the level is filled at that temperature with the same
number of electrons. The magnons of `method="tdhf"` and the excitons take
every level full or empty, so they refuse such a state: use the RPA routes,
or a filling that gives a whole number of electrons. If you change `h` after
the loop, for example with `h.shift_fermi()`, the occupations come again from
the energies. Without the RPA, `RPA=False`, the response uses $T=\delta$.

The Fermi-surface quantities have no broadening to follow, so they share one
value. A mesh resolves them when its energy spacing is below $T$: for a lower
temperature, increase `nk` with it. The Drude weight and the sum-rule weight
are sums over the occupied states, so a metal has the right weight also at a
lower $T$ on the same mesh. They need a larger `nk` for a small pocket, and
when two bands come very close at the Fermi energy. The Fermi-sea quantities have an exact limit at $T=0$, the
step. Apart from the dressed spin responses, and the dressed charge response
of a superconductor, the response routines do not read the temperature of a
mean-field calculation.
For a converged `h2`, `h2.get_magnetization()` is at the temperature of the self-consistent loop,
while `h2.get_optical_conductivity()` is at `T=delta`, unless you pass `T`.

## Small broadening

We will now see how to compute the absorption with a very small broadening
$\eta$. On a k-mesh, every k-point gives a Lorentzian of width $\eta$ at its
transition energy $E_m(\mathbf k)-E_n(\mathbf k)$. Two neighboring k-points
have transition energies that differ by roughly the velocity of
$E_m-E_n$ times the mesh spacing. When this difference is larger than
$\eta$, the Lorentzians do not overlap, and the spectrum shows every k-point
as a separate spike. For $\eta=10^{-3}t$ on the honeycomb lattice, the
grid sum needs thousands of k-points per direction.

The way we avoid this is by doing the k-integral differently. The
transition energies $E_m-E_n$ and the weights
$\frac{f_n-f_m}{E_m-E_n}v^a_{nm}v^b_{mn}$ are smooth functions of
$\mathbf k$. Only the resolvent $1/(\hbar\omega+i\eta-(E_m-E_n))$ is sharp.
We split the k-mesh into triangles, take the transition energy as linear
inside each triangle, and integrate the resolvent over the triangle exactly,

$$
\frac{1}{A}\int_{\triangle} \frac{d^2k}{z-E(\mathbf k)} =
2\,\psi[E_1,E_2,E_3],
\qquad
\psi(E) = -(E-z)\ln(E-z) + (E-z),
$$

where $z=\hbar\omega+i\eta$, $A$ is the area of the triangle, $E_1,E_2,E_3$
are the transition energies at its corners, and $\psi[E_1,E_2,E_3]$ is the
second divided difference of $\psi$. The weight is taken as its average over
the three corners. In one dimension the triangles are segments. This is the
two-dimensional version of the tetrahedron method of band structure codes.
As a result, the mesh only has to resolve the bands and not the broadening,
and all frequencies come from the same mesh.

We compare the two integrations on a gapped honeycomb lattice, on the same
mesh:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # create a honeycomb lattice
h = g.get_hamiltonian(has_spin=False) # get the Hamiltonian
h.add_sublattice_imbalance(0.3) # gapped honeycomb, gap 0.6

ws = np.linspace(0.,3.5,701) # frequencies
kw = dict(energies=ws,nk=256,T=1e-3,delta=1e-3) # broadening far below the mesh spacing
(ws,sg) = h.get_optical_conductivity(integration="grid",**kw) # sum over the k-mesh
(ws,st) = h.get_optical_conductivity(integration="triangle",**kw) # exact integral over triangles
```

`sg` and `st` are the conductivity tensors of the two integrations, with
the same shape as before.

![Real part of the optical conductivity of a gapped honeycomb lattice at a broadening of 0.001 t, from a plain sum over a 256 by 256 k-mesh, which is a set of spikes, and from the triangle integration on the same mesh, which is a smooth curve.](img/optical_triangle.png#only-light)
![Real part of the optical conductivity of a gapped honeycomb lattice at a broadening of 0.001 t, from a plain sum over a 256 by 256 k-mesh, which is a set of spikes, and from the triangle integration on the same mesh, which is a smooth curve.](img/optical_triangle-dark.png#only-dark)

With the grid sum the absorption is a set of spikes, the single k-points
of the mesh. With the triangle integration the curve is smooth. It is zero
below the gap $0.6t$, jumps at the gap, and has a sharp peak at
$\hbar\omega=2.09t$, the van Hove singularity of the transitions at the M
point. Doubling the mesh to `nk=512` changes the triangle curve by less
than $0.01\,e^2/h$, except exactly at the absorption edge. There the
transition energy has its minimum, and the linear interpolation is worst.

??? example "Code of this figure (documentation/figures/optical_triangle.py)"

    ```python
    --8<-- "optical_triangle.py"
    ```

The triangle result converges as $1/n_k^2$. For a smooth integrand, a
broadening larger than the band features or a frequency inside the gap,
the grid sum converges faster, so there `integration="grid"` is the better
choice. The triangle integration removes the mesh limit set by $\eta$, not
the one set by the temperature: in a metal the occupations jump at the
Fermi surface within a width $T$, and the Drude term is computed as in the
grid sum.

With `integration="qtci"` the same triangle integral runs on a mesh of
$2^R\times2^R$ points, with `nk` rounded up to a power of two. The
band energies and the velocities are not computed on every point of
this mesh. They are learned from a small set of k-points with a quantics
tensor cross interpolation, which works because they are smooth, and then
rebuilt on the whole mesh. The occupations are computed from the rebuilt
energies, so a small Fermi pocket is included as in the triangle
integration on the same mesh:

```python
(ws,sq) = h.get_optical_conductivity(energies=[1.0,2.0],nk=1024,T=1e-3,
                                     delta=1e-3,integration="qtci")
```

On the gapped honeycomb, the number of diagonalizations stops growing with
the mesh: `nk=1024` needs about $4.5\times10^4$ of them instead of
$1.0\times10^6$. On the same mesh the result agrees with
`integration="triangle"` to about $10^{-5}$ relative, and to $10^{-3}$ at
the absorption edge. This helps when one
diagonalization is expensive, for a Hamiltonian with many orbitals. For a
two-band model the triangle integration on a plain mesh is already cheap.
Band crossings are not smooth, and they make the interpolation more
expensive. A metal at low temperature needs more accurate energies, so it
also takes more diagonalizations.

The keywords of the two integrations are

- `integration`: `"grid"`, `"triangle"` or `"qtci"`.
- `nk`: for `"triangle"`, the mesh that resolves the bands; for `"qtci"`, the
  fine mesh, rounded up to a power of two and the same in both directions.
- `delta`: must be positive for `"triangle"` and `"qtci"`.
- `tolerance`: relative accuracy of the interpolation, only for `"qtci"`.

`"qtci"` works for two-dimensional Hamiltonians only; in one dimension
`"triangle"` on a fine mesh is already cheap. In three dimensions
`"triangle"` cuts each cube of the mesh into six tetrahedra and integrates
the resolvent exactly over each one. At $\eta=10^{-2}t$ on a stack of
Chern insulators it needs about 100 times fewer k-points than the grid for
the same accuracy at the absorption edge. Most of the work is done once for
all frequencies, so 400 frequencies cost two to four times as much as 40,
not ten times. A full script is in
`examples/2d/optical_conductivity_triangle/main.py`.

## Large systems

We will now see how to compute the conductivity of a system that is too
large for a band structure: a disordered supercell with $10^4$ to $10^6$
orbitals, or a big flake. The way we do this is by never diagonalizing.
The absorptive part of the tensor, the part that takes energy from the
field, is written with two delta functions of the Hamiltonian,

$$
\sigma^{H}_{ab}(\omega) = \frac{\pi}{V}\int dE\,\frac{f(E)-f(E+\omega)}{\omega}\,
{\rm Tr}\left[v_b\,\delta(E-H)\,v_a\,\delta(E+\omega-H)\right] ,
$$

with $V$ the volume of the supercell. In the eigenbasis this is the
delta-function part of the Kubo formula above. Each delta function is
expanded in Chebyshev polynomials of $H$, as in
[Kernel polynomial method](kpm.md), and the trace is estimated with a few
random vectors. Then the cost and the memory grow linearly with the number
of orbitals. The reactive part follows from the absorption at all
frequencies, by the Kramers-Kronig relation,

$$
\sigma_{ab}(\omega) = \frac{i}{\pi}\int d\omega'\,
\frac{\sigma^{H}_{ab}(\omega')}{\omega+i0^+-\omega'} ,
$$

meaning that the full complex tensor is fixed by the absorption, as it is
in an experiment. This is `integration="kpm"`:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice().get_supercell(30) # 1800 sites
h = g.get_hamiltonian(has_spin=False,is_sparse=True)
h.add_sublattice_imbalance(0.5) # gap of 1
h.add_onsite(lambda r: 0.6*(np.random.random()-0.5)) # onsite disorder
ws = np.linspace(0.,4.,100) # frequencies
(ws,s) = h.get_optical_conductivity(energies=ws,integration="kpm",
                                    delta=0.05,ntries=4)
```

`s` is the same complex array of shape `(nw,3,3)` as in the band modes,
here at the Gamma point of the supercell. The Fermi function is taken at the
temperature `T`, which is `delta` by default, and any `T` works, also one
much smaller than `delta`.

![Real and imaginary part of the optical conductivity of a disordered gapped honeycomb supercell of 1800 sites against frequency, from the Chebyshev expansion.](img/optical_kpm.png#only-light)
![Real and imaginary part of the optical conductivity of a disordered gapped honeycomb supercell of 1800 sites against frequency, from the Chebyshev expansion.](img/optical_kpm-dark.png#only-dark)

${\rm Re}\,\sigma_{xx}$ is zero below the gap, starts at $\omega\approx0.9$
and has its maximum, $0.37\,e^2/\hbar$, at $\omega=2.2$. The wiggles are
the levels of a finite cell seen with four random vectors.
${\rm Im}\,\sigma_{xx}$ is negative below the gap, as for a dielectric,
with its minimum at the absorption edge, and it changes sign near the
maximum of the absorption. With `kernel="lorentz"` the line of each
transition is the Lorentzian of the band modes, and on a small cell the two
agree to a few percent, for the real and the imaginary part, with the Fermi
level in a gap or in a band. A full script, with the DC conductivities
below, is `examples/2d/kpm_conductivity/main.py`, and an executed notebook is
`jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/06_kpm_conductivity.ipynb`.

??? example "Code of this figure (documentation/figures/optical_kpm.py)"

    ```python
    --8<-- "optical_kpm.py"
    ```

The keywords of this mode are

- `nk=1`: k-points per direction. A large supercell at the Gamma point is
  the usual choice.
- `delta`: the half width of the line of one transition, by default $0.1\,t$
  with $t$ the largest hopping. It sets the number
  of polynomials, and the cost grows as $1/\delta^2$.
- `kernel`: `"jackson"` (default), a Gaussian line, or `"lorentz"`, a
  Lorentzian line. The Jackson line is higher and it is narrower towards the
  band edges, so in a clean metal the peak at $\omega=0$ is above $D/\delta$, 1.5
  times at the center of the spectrum. The DC tensor below does not have this
  excess.
- `ntries`: the number of random vectors. At $10^5$ orbitals one or two are
  enough, because the trace of a large cell self-averages.
- `trace`: `"exact"` uses every basis vector, for a small system. It is the
  default for a cell with at most `ntries` orbitals.
- `return_error`: also return the statistical error over the random vectors.
- `reactive`: `False` returns only the absorptive part, at a lower cost.
- `kpm_prec`: on a GPU, `"double"` (default) or `"single"`, which is
  several times faster and changes the absorption by about $3\times10^{-7}$
  of its maximum.

The DC tensor of a large system is `h.get_dc_conductivity()`. By default it
uses the Kubo-Bastin formula, which keeps the states of the Fermi sea. So
with the Fermi level in the gap of a Chern insulator it gives the quantized
Hall conductivity:

```python
g = geometry.honeycomb_lattice().get_supercell(10) # 200 sites
h = g.get_hamiltonian(has_spin=False,is_sparse=True)
h.add_haldane(0.2) # Chern insulator, C=1
s = h.get_dc_conductivity(fermi=0.,delta=0.1,ntries=2) # 3x3 tensor
print(2*np.pi*s[0,1]) # -C, the Hall conductivity in units of e^2/h
```

This prints $-0.96$, which is $-C$ within the error of two random vectors
on 200 sites. The same plateau is the $\omega\to0$ limit of
${\rm Re}\,\sigma_{xy}(\omega)$ from `integration="kpm"`, which never uses
the Kubo-Bastin formula, so the two are an independent check of each other.

The Chebyshev expansions of `integration="kpm"` and of the Kubo-Bastin
formula also run on a GPU, after `gpu.set_gpu(True)`, see
[Running on a GPU](gpu.md). They use double precision by default. With
`kpm_prec="single"` a consumer card is several times faster, but the Hall
conductivity moves by about $10^{-5}\,e^2/\hbar$, the same at every Fermi
level in the gap. So for the plateau of a Chern insulator double precision
is the safe choice.

For the longitudinal conductivity of a metal, `mode="singleshot"` uses the
Kubo-Greenwood formula, at zero temperature by default,

$$
\sigma_{aa}(E_F) = \frac{1}{\pi V}\,
{\rm Tr}\left[v_a\,{\rm Im}\,G\,v_a\,{\rm Im}\,G\right] ,
\qquad G = \left(E_F + i\delta/2 - H\right)^{-1} ,
$$

with one Chebyshev series of $G$ for each Fermi level. Each delta function
is a Lorentzian of half width $\delta/2$, so $\delta$ keeps its meaning, and
a clean metal gives the Drude value $D/\delta$. The cost grows as $1/\delta$
and not as $1/\delta^2$, so this mode reaches the small broadening that a
weakly disordered metal needs:

```python
np.random.seed(1)
g = geometry.honeycomb_lattice().get_supercell(40) # 3200 sites
h = g.get_hamiltonian(has_spin=False,is_sparse=True)
h.add_onsite(lambda r: 3.0*(np.random.random()-0.5)) # Anderson disorder
s = h.get_dc_conductivity(fermi=[0.,1.],delta=0.05,mode="singleshot",
                          component="xx",ntries=16,seed=1) # sigma_xx at two E_F
```

This gives $\sigma_{xx}=0.11$ at $E_F=0$ and $0.15$ at $E_F=1$, with an
error of about 10% from the 16 random vectors, and the Kubo-Bastin mode
gives the same numbers. What matters is that the result no longer changes
with $\delta$. At $E_F=1$ the values for $\delta=0.1$, $0.05$ and $0.02$
agree within the error. At the Dirac point $\delta=0.02$ gives $0.10$ with
this disorder and $0.07$ with another one, so there one cell of this size is
not enough, and you have to average over several disorders. If the result still changes, the broadening is larger than
the scattering rate, and $\delta$ has to go down, with a larger cell to
keep the level spacing below $\delta$. This mode returns only the diagonal
of the tensor, the off-diagonal entries are NaN. With a temperature `T` it
gives the average of the formula over the thermal window,

$$
\sigma_{aa}(E_F,T) = \int dE \left(-\frac{\partial f}{\partial E}\right)
\sigma_{aa}(E) ,
$$

with $f$ the Fermi function at $E_F$.

## Dielectric function

We will now see how to obtain the dielectric function from the
conductivity. An oscillating current is the time derivative of a
polarization, $J=\partial_t P$, so the two responses are the same
information. The relative dielectric tensor is

$$
\varepsilon_{ab}(\omega) = \varepsilon_\infty\,\delta_{ab}
+ \frac{i\,\sigma_{ab}(\omega)}{\varepsilon_0\,\omega} ,
$$

where $\varepsilon_\infty$ is the background of the bands that are not in
the model and $\varepsilon_0$ is the vacuum permittivity. In the band modes
the symmetric part of the interband conductivity is divided by $\omega+i\eta$
instead of $\omega$, with
$\eta$ the broadening `delta`. The reason is that the Lorentzian tails of
the interband lines give a small real conductivity even at $\omega\to0$,
and divided by $\omega$ it would become a large absorption inside the gap.
With $\omega+i\eta$ the limit $\omega\to0$ of an insulator is finite, and
it is the static dielectric constant. The Drude part keeps $\omega$, so a
metal has the usual form
$1-\omega_p^2/[\omega(\omega+i\eta)]$, with $\omega_p$ the plasma
frequency and $\eta$ the relaxation rate. The antisymmetric part, the Hall
conductivity, also keeps $\omega$. Below the gap of a Chern insulator it is
the real constant $\sigma_{xy}=-C\,e^2/h$. So
$\varepsilon_{xy}=i\sigma_{xy}/(\varepsilon_0\omega)$ is purely imaginary
there, which rotates the polarization of the light without absorption.
${\rm Im}\,\varepsilon_{aa}$ is the absorption, and
${\rm Re}\,\varepsilon_{aa}$ is the dispersion, the quantity that
ellipsometry measures together with it.

The dielectric function is dimensionless, so it needs the physical units
of the model. `length_unit` is the length unit of the geometry in
Angstrom, and `energy_unit` is the energy unit of the Hamiltonian in eV. A
2D layer gives a sheet conductivity, and a dielectric function needs a
volume. So in 2D we give `thickness`, the effective thickness of the layer
in units of the geometry, for example the interlayer distance of the bulk
crystal. This is `h.get_dielectric_function()`, here for a layer like
hexagonal boron nitride:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_sublattice_imbalance(1.0) # gap of 2t
ws = np.linspace(0.,8.,161) # frequencies in units of t
(ws,eps) = h.get_dielectric_function(energies=ws,nk=60,delta=0.1,
          thickness=3.3/1.45,length_unit=1.45,energy_unit=2.3,component="xx")
```

Here the bond length is 1.45 Angstrom, $t=2.3$ eV and the layers are 3.3
Angstrom apart. `eps` is a complex array with one value per frequency. At
$\omega=0$ it is real, $\varepsilon=1.84$, the static constant of the
layer. Below the gap, at $\omega<2t$, the absorption is small and
${\rm Re}\,\varepsilon$ grows towards the gap, to 3.4 at $\omega=2t$.
${\rm Im}\,\varepsilon$ has its maximum at $\omega=2.8t$, the transitions
at the M point of the Brillouin zone. Just above it
${\rm Re}\,\varepsilon$ goes below zero. Far above the bands
$\varepsilon$ goes back to $\varepsilon_\infty=1$ from below, as for free
charges. For a metal $\omega=0$ gives an error, because there the
dielectric function diverges. With a Hall conductivity $\sigma_{xy}$ also
$\varepsilon_{xy}$ diverges at $\omega=0$. So there the full tensor and
`component="xy"` give an error. The components without a Hall part, for
example `component="xx"`, give the static constant. A thermal occupation
of the bands also gives a Drude part. So for an insulator at $\omega=0$ keep
$T$ at least 7 times smaller than the distance from the Fermi energy to the
closest band edge. A semimetal such as graphene has no static constant,
and $\omega=0$ gives an error at any $T$.

Every keyword of `h.get_optical_conductivity()` works, so
`integration="kpm"` gives the dielectric function of a large disordered
supercell. The Chebyshev conductivity has no real part inside the gap, so
there the whole conductivity is divided by $\omega$, and $\omega=0$ is not
accepted. Below the gap it agrees with the band modes within 5 to 10%,
because the line shapes of the two are different. The keywords that change
the result are

- `thickness`: the effective thickness of a 2D layer. The result goes as
  its inverse.
- `eps_inf`: the background $\varepsilon_\infty$, 1 by default.
- `length_unit`, `energy_unit`: the units of the model.

## Second-harmonic generation

We will now see the response at second order in the field. A crystal
without inversion symmetry, driven by light of frequency $\omega$, emits
light at $2\omega$. This is second-harmonic generation (SHG). The current
at $2\omega$ is

$$
J_a(2\omega) = \sigma_{abc}(2\omega;\omega,\omega)\,E_b(\omega)\,E_c(\omega),
$$

and $\sigma_{abc}$ is computed with `h.get_shg_conductivity()`. It is
symmetric in $b$ and $c$. Experiments quote the susceptibility instead,
$P_a(2\omega) = \epsilon_0 \chi_{abc} E_b E_c$. Since $J = dP/dt$, the two
are related by

$$
\chi_{abc} = \frac{i\,\sigma_{abc}}{2(\omega+i\eta)\,\epsilon_0} ,
$$

and `h.get_shg_susceptibility()` returns $\chi_{abc}$ in SI units, in
nm$^2$/V for a two-dimensional system. This is the sheet susceptibility.
Divide it by a thickness to get a bulk value in nm/V.

The response has two kinds of resonances. One appears when $2\hbar\omega$
matches a transition $E_m-E_n$ between an occupied and an empty band, and
the other appears when $\hbar\omega$ matches it. So the SHG spectrum shows
the absorption features of the linear spectrum at half their energy, and
also at their own energy. Every frequency has the same broadening,
$\omega\to\omega+i\eta$, so the $2\omega$ poles have the broadening $2\eta$.

Under inversion $\mathbf r\to-\mathbf r$ the current and the field change
sign, so $\sigma_{abc}$ changes sign too, and it is exactly zero in a
centrosymmetric crystal. This is why SHG is used to count layers in 2H
stacks of transition metal dichalcogenides: an odd number of layers gives a
signal, an even number gives almost none.

The second harmonic is one case of the second-order response. The dc
current under light (the shift and injection currents), the sum and
difference frequencies, the nonlinear transport of a metal and the third
harmonic are in [Nonlinear response](nonlinear-response.md).

The calculation uses the velocity operator of the tight-binding model, the
same as in [The Kubo formula](#the-kubo-formula), and also the second and
third derivatives of $H(\mathbf k)$ with respect to $\mathbf k$. With these
terms the result is exact for the tight-binding model with any number of
bands, and it does not depend on the gauge of the field.

We take the honeycomb lattice with a staggered onsite energy, a two-band
model of hexagonal boron nitride (hBN), with onsite energies
$\pm3.9$ eV, hopping $t=2.33$ eV and bond length 1.45 Å:

```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_lattice() # honeycomb lattice, x is the armchair direction
h = g.get_hamiltonian(has_spin=True) # spinful, so both spins are counted
h.add_sublattice_imbalance(3.9/2.33) # onsite +-3.9 eV with t = 2.33 eV, as hBN

# sheet susceptibility chi_xxx in nm^2/V, bond length 1.45 A and t = 2.33 eV
(ws,chi) = h.get_shg_susceptibility(energies=np.linspace(0.,4.,401),
                                    nk=200,T=0.,delta=0.02,components="xxx",
                                    length_unit=1.45,energy_unit=2.33)
print("static chi_xxx in nm^2/V:",chi[0].real)
```

`chi` is an array with one value per frequency. With `components` a list,
for example `["xxx","xyy"]`, the result is a dictionary with one array per
component. The point group of hBN is $D_{3h}$. With $x$ along the
armchair direction, as in pyqula's honeycomb lattice, the only nonzero
components are $\chi_{xxx}=-\chi_{xyy}=-\chi_{yxy}=-\chi_{yyx}$, and
$\chi_{yyy}=0$.

![Real and imaginary part of the second-harmonic sheet susceptibility of a two-band hBN model against frequency, with half the gap and the gap marked.](img/optical_shg.png#only-light)
![Real and imaginary part of the second-harmonic sheet susceptibility of a two-band hBN model against frequency, with half the gap and the gap marked.](img/optical_shg-dark.png#only-dark)

The static value is $\chi_{xxx}=2.6\times10^{-3}$ nm$^2$/V. The gap is
$3.35t$, at the K point. The real part has its maximum,
$2.1\times10^{-2}$ nm$^2$/V, at $\hbar\omega=1.67t$, half the gap: this is
the $2\omega$ resonance with the band edge. The imaginary part has its
maximum, $2.3\times10^{-2}$ nm$^2$/V, at $\hbar\omega=1.95t$, half of the
transition at the M point, $3.90t$, where the density of states of the
transitions is largest. The $\omega$ resonances start at the gap, where
$\mathrm{Im}\,\chi_{xxx}$ changes sign, and they are weaker. The M transition
appears again at $\hbar\omega=3.90t$, as a small dip. Here `nk=100` already gives the curves to 1%, and
`nk=300` changes the curves by less than $2\times10^{-4}$ of their maximum
compared with `nk=200`.

??? example "Code of this figure (documentation/figures/optical_shg.py)"

    ```python
    --8<-- "optical_shg.py"
    ```

The keywords are

- `energies`: the fundamental frequencies $\hbar\omega$.
- `nk`: number of k-points per direction, with the default of the linear
  conductivity. At the default `T` and `delta` its error is up to about 2% in
  2D and 7% in 3D, and `nk=40` in 2D gives 7%. The shift and the injection
  currents have more, up to 10% in 2D and 8% in 3D, and up to 16% in a magnetic
  metal. A supercell of $n\times n$ cells has the same error at `nk/n`. A
  small `delta` needs a large `nk`. In a magnet the error of the k-mesh is
  also multiplied by $1/\omega^2$ (by $1/\delta^2$ at $\omega=0$), so at low
  frequency converge `nk` again for each `delta`.
- `T`: temperature of the Fermi function, equal to `delta` by default. A metal
  needs $T>0$.
- `delta`: the broadening $\eta$ of each frequency, by default $0.1\,t$ with $t$
  the largest hopping.
- `components`: one component such as `"xxx"`, or a list of them. Components
  along $z$ of a two-dimensional system are allowed, since the positions of
  the orbitals give the dipole along $z$.
- `length_unit`, `energy_unit` (only for `h.get_shg_susceptibility()`): the
  length unit of the geometry in Å and the energy unit of the Hamiltonian in
  eV, used to convert to SI units.
- `gauge`: `"velocity"` (the default) or `"length"`. The length gauge gives the
  same result for an insulator at $T=0$ with no degenerate bands, and is
  there as a check.

For a TMD monolayer, the three-band model of
[Transition metal dichalcogenides](hamiltonian.md#transition-metal-dichalcogenides)
gives for MoS$_2$ a static sheet susceptibility $|\chi_{yyy}|=0.59$
nm$^2$/V, with $x$ along the zigzag direction, of the same order as the
$0.3$ nm$^2$/V of a model with more orbitals (Trolle et al., PRB **89**,
235410 (2014)). With $x$ along zigzag the nonzero components are
$\chi_{yyy}=-\chi_{yxx}=-\chi_{xxy}=-\chi_{xyx}$.

The result counts the spin as the Hamiltonian does: a spinless Hamiltonian
gives the response of one spin. Excitonic effects are not included here, and
in a TMD they move the resonances and change their weight (see
[Excitonic effects](excitons.md#excitonic-effects)).
`h.get_shg_conductivity()` returns $\sigma_{abc}$ in units of
$e^3 a^{3-d}/(\hbar t)$, with $a$ the length unit of the geometry and $d$
the dimension. The second harmonic works in one, two and three
dimensions, and in three dimensions it is a bulk quantity, as the linear
conductivity.

See `examples/2d/optical_conductivity/main.py`,
`examples/1d/optical_conductivity_chain/main.py` and
`examples/2d/second_harmonic_generation/main.py` for runnable scripts (and
`examples/2d/shift_current/main.py` and `examples/2d/third_harmonic/main.py`
for the photocurrents and the third harmonic), and
`01_optical_conductivity.ipynb` and `02_drude_weight_f_sum_rule.ipynb` in
`jupyter-notebooks/functionalities/response_functions/` for executed
notebooks.
