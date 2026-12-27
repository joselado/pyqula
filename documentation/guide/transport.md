# Quantum transport

In this page we compute the conductance of junctions. We start with two
normal leads, then a normal lead and a superconductor, and we end with the
current through a junction between two superconductors at finite voltage.

A transport calculation has a scattering region between two semi-infinite
leads. Each lead is a periodic Hamiltonian, of the kind built in
[Building a Hamiltonian](hamiltonian.md). The leads enter through their
self-energies $\Sigma_L(E)$ and $\Sigma_R(E)$, computed from the surface
Green's function of each lead (the decimation of
[Spectral functions](spectral-functions.md#surface-spectral-function)), and
the Green's function of the scattering region is

$$G(E) = \left[E + i\delta - H_C - \Sigma_L(E) - \Sigma_R(E)\right]^{-1}.$$

For normal leads, the zero-temperature conductance is the Landauer formula,

$$G = \frac{e^2}{h}\, T(E), \qquad
T(E) = {\rm Tr}\left[\Gamma_L\, G\, \Gamma_R\, G^\dagger\right], \qquad
\Gamma_{L,R} = i\left(\Sigma_{L,R} - \Sigma_{L,R}^\dagger\right),$$

where $T(E)$ is the transmission, the sum of the transmission probabilities
of all the channels. pyqula gives conductances in units of $e^2/h$, and
counts the two spins as two channels, so a perfect spinful chain has $G=2$.
This is the differential conductance $dI/dV$ at bias $V=E/e$ that a
two-terminal measurement gives.

When one lead is superconducting, the Hamiltonian is written in the Nambu
basis (see [Superconductivity](superconductivity.md)), and the conductance
is computed from the scattering matrix with the Blonder-Tinkham-Klapwijk
formula,

$$G(E) = \frac{e^2}{h}\left[N - R_{ee}(E) + R_{he}(E)\right],$$

where $N$ is the number of channels of the normal lead,
$R_{ee}={\rm Tr}\, r_{ee}^\dagger r_{ee}$ is the probability that an electron
is reflected as an electron, and $R_{he}={\rm Tr}\, r_{he}^\dagger r_{he}$
the probability that it is reflected as a hole. The second process is
Andreev reflection: an electron from the normal side is reflected as a hole,
and a Cooper pair enters the superconductor. It transfers a charge $2e$, so
it adds to the conductance.

## Magnetoresistance in metal-metal transport

We now compute the conductance of a spin valve, a junction between two
magnetic metals, with `HT.didv()`. We make two copies of the same chain and
add an exchange field $J$ to each of them. The first lead is magnetized
along $z$. In the second lead we rotate the magnetization in the $xz$
plane, by an angle $\theta$ from the first one, so $\theta=0$ is the
parallel and $\theta=\pi$ the antiparallel configuration:

```python
from pyqula import geometry
from pyqula import heterostructures
import numpy as np
g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # create the Hamiltonian
h.add_onsite(1.0) # the band is now [-1,3], and E=0 is close to its bottom
thetas = np.linspace(0.,np.pi,61) # angles between the two magnetizations
def conductance(J,theta): # conductance at E=0 for exchange J and angle theta
    h1 = h.copy() ; h1.add_exchange([0.,0.,J]) # first lead, magnetization along z
    h2 = h.copy() ; h2.add_exchange([J*np.sin(theta),0.,J*np.cos(theta)]) # rotated in the xz plane
    HT = heterostructures.create_leads_and_central(h1,h2,h1) # create the junction
    return HT.didv(energy=0.0) # calculate conductance
Js = [0.3,0.6,0.9,1.5] # exchange strengths, the last one is a half metal
Gs = {J:np.array([conductance(J,t) for t in thetas]) for J in Js}
```

`Gs[J]` is the conductance $G(\theta)$ at $E=0$ for each angle, in units
of $e^2/h$. The onsite energy moves the Fermi energy close to the bottom of
the band, so that a moderate exchange field changes the bands a lot. The
exchange field splits the band into a majority band, $[-1-J,3-J]$, and a
minority band, $[-1+J,3+J]$. For $J<1$ both cross the Fermi energy, and the
chain is a magnetic metal. For $J>1$ the minority band is above the Fermi
energy, and only one spin is a metal: this is a half metal.

In the parallel configuration each spin sees the same band on both sides,
so it is transmitted perfectly. Then $G(0)$ is 2 for $J<1$, one per spin,
and 1 for a half metal. When the second magnetization rotates, an electron
in the majority band of the first lead has to enter the majority band of
the second one, with its spin along the new direction. The overlap of the
two spinors is $\cos(\theta/2)$, so the transmission goes down with the
angle. The magnetoresistance is

$$\mathrm{MR} = \frac{G_P - G_{AP}}{G_{AP}} ,$$

with $G_P=G(0)$ and $G_{AP}=G(\pi)$. This is what a spin valve
measures: its resistance depends on the angle between the two
magnetizations.

![Conductance of a spin valve against the angle between the magnetizations of the two leads, for several exchange fields, and as a map over angle and exchange field.](img/transport_magnetoresistance.png#only-light)
![Conductance of a spin valve against the angle between the magnetizations of the two leads, for several exchange fields, and as a map over angle and exchange field.](img/transport_magnetoresistance-dark.png#only-dark)

On the left, every curve starts at its parallel value and goes down
smoothly to its minimum at $\theta=\pi$. For $J=0.3$ the antiparallel
conductance is $1.92$, so the magnetoresistance is only 4%, because the two
spin bands are almost the same. It grows with the exchange field: $G_{AP}$
is $1.65$ for $J=0.6$ and $0.99$ for $J=0.9$, where the minority band is
close to leaving the Fermi energy, and the magnetoresistance is 103%. For
the half metal, $J=1.5$, the conductance goes from 1 at $\theta=0$ to
exactly zero at $\theta=\pi$, so the magnetoresistance is infinite. An
electron of the first lead has no state with its spin in the second lead,
and the minority band of the second lead is above the Fermi energy. The curve is
close to $\cos^2(\theta/2)$ (dotted), the square of the overlap of the two
spinors, but it is flatter near $\theta=0$. The overlap alone is the answer
of a tunnel contact, and this junction is a transparent one, so it does not
have to follow it. The map on the right shows the conductance for
all the exchange fields from 0 to 2. The dashed line, $J=1$, separates the
magnetic metal (below), where $G(0)=2$, from the half metal (above), where
$G(0)=1$ and $G(\pi)=0$.

??? example "Code of this figure (documentation/figures/transport_magnetoresistance.py)"

    ```python
    --8<-- "transport_magnetoresistance.py"
    ```

See
`jupyter-notebooks/functionalities/quantum_transport/01_metal_metal_transport.ipynb`
for an executed notebook.

### Transmission between chosen channels

The conductance adds the transmission of all the channels. We now ask how
much of it goes from one spin to the other. The transmission from the
channels $a$ of the left lead to the channels $b$ of the right lead is

$$T_{ba} = {\rm Tr}\left[P_b\, t\, P_a\, t^\dagger\right],$$

where $t$ is the matrix of the transmission amplitudes from left to right,
and $P_a$ and $P_b$ are the projectors on the channels of each lead. This is
what `HT.landauer()` computes with `left_channel` and `right_channel`:

```python
from pyqula import geometry
from pyqula import heterostructures
import numpy as np
g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # the leads, a normal metal
hc = h.copy() ; hc.add_rashba(0.4) # the central region has Rashba coupling
hc.add_exchange([0.3,0.,0.]) # and an exchange field along x
HT = heterostructures.build(h,h,central=[hc,hc,hc]) # create the junction
s = ["up","dn"] # the two spin channels
T = np.array([[HT.landauer(energy=0.3,left_channel=a,right_channel=b)
                for a in s] for b in s]) # spin-resolved transmission
Ttot = HT.landauer(energy=0.3) # total transmission
```

`T[0,0]` and `T[1,1]` are the transmissions that keep the spin, and `T[1,0]`
and `T[0,1]` the ones that flip it. Here the spin flips more than half of the
time: `T[1,0]` is 0.59, `T[0,1]` is 0.58 and the other two are 0.41. The four
numbers add up to `Ttot`, up to a difference of the order of the broadening
`HT.delta`. With no central region only `T[0,0]` and `T[1,1]` are finite, and
each of them is 1.

- `left_channel`, `right_channel`: a projector, as the name of an operator
  (`"up"`, `"dn"`) or as a matrix of the size of the unit cell of the lead.
  By default all the channels.
- The lead has to conserve the channels. With Rashba coupling in the lead an
  electron does not keep its spin, and the call raises a `ValueError`.
- `HT.didv(opl=...,opr=...)` takes the same projectors, for normal leads only.
- `nk`: for two 2D leads the transmission is averaged over the momentum along
  the interface, as in `didv`. By default the average is adaptive, and `nk`
  selects a uniform k-mesh.

### Leads with hoppings beyond the neighboring cell

A hopping to second neighbors changes how many channels are open at each
energy. The simplest case is a chain with first- and second-neighbor
hoppings $t_1$ and $t_2$, whose band is

$$E(k) = 2t_1\cos k + 2t_2\cos 2k.$$

A clean junction gives one conductance quantum per channel, and the channels
are the values of $k$ with $E(k)=E$ and positive velocity. We compute it with
`heterostructures.build()`, and then we add impurities to the central region:

```python
from pyqula import geometry
from pyqula import heterostructures
g = geometry.chain() # create the geometry
h = g.get_hamiltonian(has_spin=False,tij=[1.0,0.6]) # t1=1.0 and t2=0.6
HT = heterostructures.build(h,h) # clean junction
G2 = HT.didv(energy=-0.9) # two open channels
G1 = HT.didv(energy=2.0) # one open channel
hc = h.get_supercell(4) # central region, 4 cells of the lead
hc.add_onsite(lambda r: 0.5*r[0]) # an onsite energy that changes from site to site
HTc = heterostructures.build(h,h,central=[hc]) # junction with the scatterer
Gc = HTc.didv(energy=-0.9) # conductance with scattering
```

`G2` is 2 and `G1` is 1, because close to the bottom of the band $E(k)=E$ has
two solutions with positive velocity and at high energy only one. With the
onsite energies in the central region, `Gc` goes down to 0.99.

- With hoppings that reach $R$ cells, the junction is written in layers of
  $R$ cells of the lead. The conductance does not depend on this choice.
- Each central Hamiltonian is a supercell of $L$ cells, with $L$ a multiple of
  $R$: `h.get_supercell(L)` in 1D and `h.get_supercell((1,L))` in 2D. The
  central region cannot have a longer range than the leads.
- In 2D only the range along the junction counts, which is the direction of
  $\vec a_2$.
- The matrices of `left_channel` and `right_channel`, and the density of
  states of a cell, are those of a layer.
- The tip of a `LocalProbe` can only have hoppings to the neighboring cell.
  The sample can have any range.

## Superconductor-metal transport

We now compute the conductance between a normal metal and a superconductor,
with `heterostructures.build()` and `HT.set_coupling()`. There are two
limits. At a transparent contact, an electron with energy inside the gap
cannot enter the superconductor as a quasiparticle, so it is Andreev
reflected as a hole with probability one, and the conductance below the gap
is twice the normal one. At a tunneling contact Andreev reflection is
suppressed, because it needs two electrons to tunnel. Then the conductance
follows the density of states of the superconductor: zero inside the gap,
and coherence peaks at $\pm\Delta$.

`HT.set_coupling(T)` multiplies the hopping between the two sides of the
junction by $T$, so $T=1$ is a perfect contact and $T\ll 1$ is a tunnel
contact. The loop goes from one limit to the other:

```python
from pyqula import geometry
from pyqula import heterostructures
import numpy as np
g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # create the Hamiltonian
h1 = h.copy() # first lead
h2 = h.copy() # second lead
h2.add_swave(.01) # the second lead is superconducting
es = np.linspace(-.03,.03,100) # set of energies for dIdV
for T in np.linspace(1e-3,1.0,6): # loop over transparencies
    HT = heterostructures.build(h1,h2) # create the junction
    HT.set_coupling(T) # set the coupling between the leads
    Gs = [HT.didv(energy=e) for e in es] # calculate conductance
```

`Gs` is the conductance at each energy, for the last transparency of the
loop. Compare it with its value outside the gap, $|E|>\Delta=0.01$. At
`T=1.0` the conductance inside the gap is twice the one outside. At the
smallest transparencies it goes to zero inside the gap and has peaks at the
gap edges. This is the spectroscopy of a normal STM tip on a superconductor,
and the transparency is what the experiment changes with the distance
between the tip and the sample.

![Conductance of a normal-superconductor junction against energy and transparency, normalized to its value outside the gap.](img/transport_andreev.png#only-light)
![Conductance of a normal-superconductor junction against energy and transparency, normalized to its value outside the gap.](img/transport_andreev-dark.png#only-dark)

For the map we take 101 transparencies instead of 6, in steps of 0.01, and
201 energies, and we divide each curve by its value at $E=-3\Delta$,
outside the gap. With 16 transparencies the map had visible steps along $T$.
At $T=1$ (top of the map, green curve) the conductance inside the gap is
1.94 times the one outside, close to the doubling of perfect Andreev
reflection. When $T$ goes down, the inside of the gap becomes dark: at
$T=0.331$ the conductance at $E=0$ is 0.25, and at $T=0.001$ it is
$2\times10^{-6}$. At the same time the coherence peaks at $E=\pm\Delta$
appear, so the small-$T$ curve (blue) is the BCS density of states. The
color scale is cut at 2.5, so the peaks are saturated.

??? example "Code of this figure (documentation/figures/transport_andreev.py)"

    ```python
    --8<-- "transport_andreev.py"
    ```

See `examples/transport/andreev_reflection/main.py` for a runnable script,
and
`jupyter-notebooks/functionalities/quantum_transport/02_metal_superconductor_transport.ipynb`
for an executed notebook.

## Transport through an arbitrary finite region

In the two examples above, the scattering region is made of copies of the
unit cell of the leads. We now use any finite (0d) Hamiltonian as the
scattering region, for example a molecule or a quantum dot, with two
semi-infinite chains attached at sites `i` and `j`, with
`h.get_central_heterostructure(i,j,left=None,right=None)`:

```python
from pyqula import geometry

g = geometry.chain()
gc = g.get_supercell(5)
gc.dimensionality = 0 # a finite, 5-site cluster (no periodicity)
hc = gc.get_hamiltonian() # the central region, can be any 0d Hamiltonian

h_normal = g.get_hamiltonian() # normal lead
h_sc = g.get_hamiltonian(); h_sc.add_swave(0.05) # superconducting lead

ht = hc.get_central_heterostructure(0,4,left=h_normal,right=h_sc)
G = ht.didv(energy=0.02) # Andreev conductance, via the BdG scattering-matrix formula
```

`G` is the conductance at $E=0.02$, inside the gap $\Delta=0.05$ of the
right lead, so it comes only from Andreev reflection. The result is a normal
junction object, so `didv`, `get_dos` and `get_kappa` all work on it.

- `left`, `right`: the two leads. By default each is a spinless chain.
- `j`: the site of the second contact. By default the last site.
- At most one of `hc`, `left` and `right` can be superconducting. With two
  superconductors there is no normal lead to define the reflection, and the
  call raises a `ValueError`; use `get_dc_current` (below) instead.
- `ht.landauer()` only works for normal junctions, since the Landauer formula
  counts single electrons. With a superconductor use `ht.didv()`.

![Conductance of the normal lead, five-site cluster and superconducting lead against energy, with the gap shaded.](img/transport_central.png#only-light)
![Conductance of the normal lead, five-site cluster and superconducting lead against energy, with the gap shaded.](img/transport_central-dark.png#only-dark)

For the figure we compute the conductance on a grid of energies, besides
the single value `G` at $E=0.02$ (orange dot). Here the normal lead is
spinful, so it has two channels, and the conductance far from the gap goes
to 2. Inside the gap (shaded, $|E|<0.05$) it is 4.00, exactly two times 2:
the cluster is a piece of the same chain, so nothing reflects the electrons
at the contacts, and Andreev reflection is perfect. Just outside the gap the
conductance decays slowly back to 2, it is still 2.06 at $E=0.15$.

??? example "Code of this figure (documentation/figures/transport_central.py)"

    ```python
    --8<-- "transport_central.py"
    ```

Only finite (0d) scattering regions are possible for now. See
`examples/transport/central_region_ij/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/quantum_transport/03_finite_central_region_two_leads.ipynb`
for an executed notebook.

## Long disordered regions and localization

We will now see how the conductance of a disordered wire goes down with its
length. The scattering region is a piece of the same ribbon as the leads,
$L$ unit cells long. Every site gets a random onsite energy $\epsilon_i$,
uniform in $[-W/2,W/2]$. This is the Anderson model of disorder. Each
realization of the disorder gives a different conductance, so we average
over realizations, as a measurement on many samples does.

The way we do this is by building the scattering region as a supercell of
the lead, with `h.get_supercell(L)`, and by giving the unit cell itself as
the lead:

```python
from pyqula import geometry
from pyqula import heterostructures
import numpy as np
g = geometry.honeycomb_armchair_ribbon(4) # the unit cell of the leads
h = g.get_hamiltonian() # the leads, a clean ribbon
W = 0.5 # strength of the disorder
def conductance(L): # conductance of a disordered region of L cells
    hc = h.get_supercell(L) # the scattering region, L cells of the lead
    hc.add_onsite(lambda r: W*(np.random.random()-0.5)) # Anderson disorder
    HT = heterostructures.build(h,h,central=[hc]) # the leads are the unit cell
    return HT.didv(energy=0.3) # conductance at E=0.3
Ls = [10,20,40,80,160,320,640] # lengths of the disordered region
Gs = np.array([[conductance(L) for i in range(20)] for L in Ls]) # 20 realizations
Gmean = np.mean(Gs,axis=1) # mean conductance
Gtyp = np.exp(np.mean(np.log(Gs),axis=1)) # typical conductance
```

pyqula cuts the scattering region into slices of the unit cell of the lead.
The Green's function from one end to the other is then built slice by
slice, so the cost grows linearly with $L$. A region of 320 cells, 5120
sites, takes 0.1 s per conductance. This needs the lead as the unit cell:
with the supercell as the lead, the whole region is one block, and the cost
grows as $L^3$. A list of $L$ Hamiltonians of the size of the lead cell,
`central=[h1,h2,...]`, gives the same junction. Build the region with
`h.get_supercell(L)` rather than from the geometry, because it stays a
sparse matrix for thousands of sites.

At $E=0.3$ the clean ribbon has one channel per spin, so $G=2$. The disorder
is random, so each run gives slightly different numbers. In one run, `Gmean`
is about 1.85 at $L=10$, 1.2 at $L=80$ and 0.13 at $L=640$. `Gtyp`, the
typical conductance $\exp\langle\ln G\rangle$, goes from about 1.85 to 0.24
at $L=320$ and 0.02 at $L=640$. For a short region the electrons cross the region with a
few scattering events, and the conductance goes down slowly. For a long
region the typical conductance decays as $e^{-L/\xi}$, with $\xi$ the
localization length, here roughly 150 cells. This is Anderson localization:
in a wire with a few channels every state is localized by the disorder,
regardless of how weak it is. The mean and the typical conductance separate
at large $L$, because the distribution of $G$ becomes very broad and a few
rare samples dominate the mean. With $W=1$ the typical conductance at
$L=320$ is $5\times10^{-4}$ and $\xi$ is roughly 30 cells. So $\xi$ goes
down about as $1/W^2$, as expected for weak disorder.

See `examples/transport/disordered_ribbon_length/main.py` for a runnable
version.

## Landauer transmission through a real-space device

There is a second way to build a junction, with `multiterminal.Device`. Here
the leads and the scattering region are given as geometries, and the
hoppings between them come from the real distances between the atoms. The
transmission is the Landauer formula above,
$T_{ij}={\rm Tr}[\Gamma_i G \Gamma_j G^\dagger]$ between leads $i$ and $j$.
This is useful for a disordered or irregular conductor, which has no unit
cell to repeat.

```python
import numpy as np
from pyqula import geometry
from pyqula import multiterminal

def lead_cell(x): # a one-site chain unit cell sitting at x
    g = geometry.chain() ; g.r = np.array([[x,0.,0.]]) ; g.r2xyz()
    return g

gc = geometry.chain().supercell(4) # the scattering region
xs = gc.r[:,0]
d = multiterminal.Device()
d.biterminal(left_g=lead_cell(min(xs)-1.),right_g=lead_cell(max(xs)+1.),
             central_g=gc,disorder=0.0)
print("ballistic transmission:",d.transmission(energy=0.0)[0])
```

A perfect chain has one open channel and nothing to scatter, so the
transmission is 1 for every energy inside the band. With `disorder` larger
than zero, random onsite energies are added in the scattering region, and
the transmission goes below 1. Its value depends on the random
configuration, so a disorder average needs several configurations.
`d.transmission(energy=e)` returns a list with one value per pair of leads,
by default only the pair `(0,1)`. `multiterminal.landauer(d,energy,ij=[(i,j)])`
gives the same with the pairs written explicitly. The same disorder physics,
with a chain of disordered cells between two clean leads, is in
`examples/transport/disordered_transport/main.py`.

![Transmission of the four-site chain against energy, clean and with disorder, and its disorder average against energy and disorder strength.](img/transport_device.png#only-light)
![Transmission of the four-site chain against energy, clean and with disorder, and its disorder average against energy and disorder strength.](img/transport_device-dark.png#only-dark)

For the figure we compute the transmission at 81 energies, and we repeat it
for 41 disorder strengths from 0 to 4, in steps of 0.1. Each point is the
average over 400 random configurations, and the script takes about 17
minutes. The clean chain (blue) transmits 1 inside the band, $|E|<2$, and 0
outside it; at the band edge $E=\pm2$ it is 0.49. With disorder the
transmission goes down, faster near the band edges than at the centre of
the band. At $E=0$ the average is $0.74$ for a disorder 2 (green) and $0.41$
for a disorder 4 (orange). The shaded bands are the statistical error of
the average, the standard deviation over the configurations divided by
$\sqrt{400}$. It is at most $0.015$, and it is what you still see as
horizontal stripes in the map at strong disorder. With 100 configurations
and another seed the error is twice as large, and the values at $E=0$ are
$0.75\pm0.02$ and $0.38\pm0.03$, the same within the error.


??? example "Code of this figure (documentation/figures/transport_device.py)"

    ```python
    --8<-- "transport_device.py"
    ```

## Multiple Andreev reflection and AC-Josephson current

So far all the conductances are at zero temperature and in linear response.
We now apply a finite voltage $V$ to a junction between two superconductors,
with `HT.get_dc_current()`. With a voltage, the phase difference of the two
superconductors grows in time, $\dot\phi = 2eV/\hbar$, so the problem is
periodic in time with the Josephson frequency. Two things appear. The first
is the AC Josephson effect. The second is multiple Andreev reflection (MAR):
a quasiparticle is Andreev reflected many times between the two
superconductors, and it gains an energy $eV$ at each crossing, until it can
leave above the gap. The process of order $n$ opens when $neV = 2\Delta$, so
the current shows features at $eV = 2\Delta/n$. What a measurement sees is
the time-averaged current $I_{dc}(V)$, and this is what is computed.

The voltage is moved by a gauge transformation into a time-dependent phase
of the hopping between the two leads,
$t \to t\, e^{ieVt'/\hbar}$, and the problem is solved in Floquet space, with
sidebands at energies $\epsilon + n eV$. The DC current is

$$I_{dc}(V) = \frac{e}{h}\int_0^{eV} d\epsilon\;
\sum_n {\rm Re}\,{\rm Tr}\left\{\left[G^r \Sigma_L^< + G^< \Sigma_L^a\right]_{nn}
\tau_z\right\},$$

where $G^r$ and $G^<$ are the retarded and lesser Floquet Green's functions,
$\Sigma_L^<$ and $\Sigma_L^a$ the lesser and advanced self-energies of the
left lead, and $\tau_z$ is $+1$ for electrons and $-1$ for holes. This is the
formalism of San-Jose, Cayao, Prada and Aguado,
[arXiv:1301.4408](https://arxiv.org/abs/1301.4408). This formula counts the
charge that leaves a normal lead. The pairs of a superconducting lead carry
charge too. So for any pair of leads the current is computed as the
derivative of the energy of the junction with respect to the phase
$\phi = eVt'/\hbar$, and for a normal left lead this is the formula above.
The current is in units
of $e/h$ times energy (in units of $t$), so that for two normal leads
$dI_{dc}/dV$ is the conductance in units of $e^2/h$. It works for any pair of
normal and superconducting leads, also for two superconductors, where the
scattering formula of `didv` above cannot be used.

The pairing can also be on the bonds, as in a p-wave wire or with an extended
s-wave order. Then the bond between the two leads has a pairing too, and each
pairing has the phase of the superconductor it comes from. The one of the left
lead gets the same phase as the hopping, and the one of the right lead gets the
opposite phase.

```python
from pyqula import geometry
from pyqula import heterostructures
import numpy as np
g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # create the Hamiltonian
h1 = h.copy() ; h1.add_swave(0.1) # left superconducting lead
h2 = h.copy() ; h2.add_swave(0.1) # right superconducting lead
HT = heterostructures.build(h1,h2) # junction between the two superconductors
HT.set_coupling(0.5) # hopping of the weak link, 0.5t, a normal transparency of 0.64
vs = np.linspace(0.02,1.5,40)*0.1 # bias voltages
Is = HT.get_iv_curve(vs) # MAR/AC-Josephson dc current
```

`Is` is the DC current at each voltage in `vs`, from $0.02\Delta$ to
$1.5\Delta$, so all the voltages are below $2\Delta=0.2$. There the current
is carried by multiple Andreev reflections, and it shows steps at
$eV = 2\Delta/n$, sharper for a small transparency; the steps $n=2,3,4$ are
inside the window. Above $2\Delta$, outside this window, the current grows
roughly linearly with the voltage, as in a normal junction.

![DC current of the junction between two superconductors against the bias voltage, with the voltages 2Delta/n of multiple Andreev reflection.](img/transport_mar.png#only-light)
![DC current of the junction between two superconductors against the bias voltage, with the voltages 2Delta/n of multiple Andreev reflection.](img/transport_mar-dark.png#only-dark)

The figure is the snippet, with its 40 voltages from $0.02\Delta$ to
$1.5\Delta$, and it runs in about two minutes. Below
$0.2\Delta$ the current is smaller than $10^{-3}$. Then it grows in steps.
It rises fast just below each voltage $2\Delta/n$ and becomes flatter just
above it. Across $2\Delta/3$ it goes from $0.053$ at $0.63\Delta$ to $0.066$
at $0.67\Delta$, and then only to $0.068$ at $0.70\Delta$. Across
$2\Delta/2=\Delta$ it goes from $0.133$ at $0.97\Delta$ to $0.149$ at
$1.01\Delta$, and above $\Delta$ it grows almost linearly, to $0.219$ at
$1.5\Delta$. The step at $2\Delta/4$ is weaker, a kink at $0.48\Delta$. The
current is in units of $et/h$. At the two lowest voltages the sidebands
reach `nmax_max` and a warning says that these points are not converged.

??? example "Code of this figure (documentation/figures/transport_mar.py)"

    ```python
    --8<-- "transport_mar.py"
    ```

This is one of the most expensive calculations in the guide. A call first
builds the self-energy of the leads up to the largest voltage, in about ten
seconds, and then each voltage takes from a fraction of a second to a few
seconds, so give all the voltages in one call: the 40 voltages of the
snippet take about two minutes. The number of Andreev reflections that
matter is about $2\Delta/eV$, and each one needs a Floquet sideband, so small
voltages need more sidebands. The sidebands are added until $I_{dc}$
converges. In the snippet this gives `nmax=14` above $0.5\Delta$, and the cap
`nmax_max=40` at $0.13\Delta$ and below. This does not make small voltages slower,
because the energy integral runs only from $0$ to $eV$, and a short window
needs fewer energy points. In the snippet every voltage costs less than one
second, at low and at high voltage. If a voltage is very small, the number of
sidebands can reach `nmax_max`, and a warning says that this point is not
converged. Starting the voltages a bit higher is the cheap solution; a larger
`nmax_max` is the expensive one.

At a finite temperature there is a second source of current. Some
quasiparticles are excited above the gap, with a weight $e^{-\Delta/k_BT}$, and
at a small voltage they carry most of the current. The sidebands must reach
their energy, so about $(\Delta+7k_BT)/eV$ of them are needed at least. The
default takes them, for `HT.get_dc_current(V,temperature=T)` and for
`HT.didv(energy=V,temp=T)`. The price is that a small voltage is now slow. At
$k_BT=\Delta/2$ and $V=\Delta/100$ a chain needs about 1000 sidebands, and one
$dI/dV$ takes tens of seconds. A voltage that needs more than 5000 stops with an
error. With a central region the limit is 40. The error tells you the
smallest voltage that is possible.

For two superconductors with the same gap, the thermal $dI/dV$ has no simple
value at zero bias. The peaks of the two densities of states are at the same
energy. In a weak link the conductance then grows as $\ln(1/V)$ until the
broadening stops it, and with a larger transparency it grows faster. So
`HT.didv(energy=0.,temp=T)` gives $I(V)/V$ at a small voltage, by default
$\Delta/100$, and `dv` changes this voltage.

Only 1D leads are possible. A central region between the leads, for example a
quantum dot, can be added with `heterostructures.build(h1,h2,central=[hc])`,
and it is slower. A finite island from
`h.get_central_heterostructure()` works too. The voltage drops at the last bond on the right, so the
central region is at the potential of the **left** lead. To move its levels,
use `hc.shift_fermi(eps)`, which keeps it a valid BdG Hamiltonian, and do not
add to its diagonal by hand. See `examples/transport/floquet_keldysh_mar/main.py`
for a runnable script.

### Conductance at finite voltage

`HT.didv()` chooses between the two formalisms with `method`:

- `method="smatrix"`: the zero-temperature scattering formula above. The
  normal lead is grounded and all the voltage drops on the other lead.
- `method="keldysh"`: the derivative of $I_{dc}$ at voltage `energy`. Both
  leads are biased rigidly.
- `method="auto"` (default): `"keldysh"` if both leads are superconducting,
  and `"smatrix"` otherwise.

The two methods apply the voltage in a different way, so on a junction with
one normal lead they do not give the same number, even when the pairing of
the other lead goes to zero. Leave the default.

The voltage axis can also turn around between the two methods. With
`"smatrix"` the bands of both leads stay fixed, and a peak in the density of
states of any of the two leads at energy $E$ appears at `energy` $=E$. With
`"keldysh"` the voltage raises the bands of the left lead. So a peak of the
right lead at $E$ appears at $V=E$, and a peak of the left lead at $E$
appears at $V=-E$. This matters when the bands of the left lead are not
symmetric around the Fermi level. For example, let us take a superconducting
left lead with the bottom of its band just below the Fermi level. With a
normal right lead the conductance is large at positive voltage. With a very
small pairing in the right lead, `"auto"` changes to `"keldysh"`, and the
conductance is large at negative voltage. To compare the two cases, change
the sign of the voltage in one of them.

`didv` takes a single `energy` and returns a number, or an array
`energies=[...]` and returns an array, but not both. For the junction between
two superconductors above, this is the $dI/dV$ curve in the MAR regime:

```python
es = np.linspace(0.15,0.25,40)*0.1 # bias energies
Gs = HT.didv(energies=es, nmax_max=40) # dI/dV curve
```

![Conductance dI/dV of the junction between two superconductors at small bias voltage, with the voltages 2Delta/n of multiple Andreev reflection of order 8 to 13.](img/transport_finitev.png#only-light)
![Conductance dI/dV of the junction between two superconductors at small bias voltage, with the voltages 2Delta/n of multiple Andreev reflection of order 8 to 13.](img/transport_finitev-dark.png#only-dark)

The figure is the snippet, with its 40 voltages, and it runs in about five
minutes. The window from $0.15\Delta$ to $0.25\Delta$ is deep inside the
gap, where the current is carried by Andreev processes of order $n=8$ to
$13$. The conductance is small, from $0.02$ to $0.29$ in units of $e^2/h$,
and it oscillates with the voltage. It has peaks at $0.232\Delta$,
$0.206\Delta$, $0.183\Delta$ and $0.168\Delta$, just above $2\Delta/9$,
$2\Delta/10$, $2\Delta/11$ and $2\Delta/12$, with a minimum between each two.
At the right edge it rises again towards $2\Delta/8=0.25\Delta$. So each
order $n$ gives a peak close to $2\Delta/n$, where a new Andreev process
starts to carry current. The peaks are broad because the normal transparency
is not small: a weak link with a hopping $ct$ between two equal chains has
$4c^2/(1+c^2)^2$ at half filling, which is $0.64$ for $c=0.5$.

??? example "Code of this figure (documentation/figures/transport_finitev.py)"

    ```python
    --8<-- "transport_finitev.py"
    ```

### A superconducting STM tip

A `LocalProbe` is an STM tip, a semi-infinite chain coupled to one site of an
infinite sample. The tip and the sample play the role of the two leads, and
`T` is the hopping between them. The choice of method is the same as above:
the scattering formula by default, and the Floquet-Keldysh current when both
tip and sample are superconducting. For a normal tip the two methods agree,
because the tip is grounded in both. A superconducting tip on a normal sample
also uses the scattering formula, and $dI/dV$ shows the gap of the tip. A
positive energy reads the empty states of the sample, as with a normal tip. The
sample can be written without spin and without the Nambu basis.

Besides the conductance, we compute the decay rate $\kappa$. In STM, the
conductance changes with the tip height through the transparency $T$, and
the exponent of this power law depends on how many electrons are transferred
in each process. pyqula computes

$$\kappa = \frac{d\ln G_S/d\ln T}{d\ln G_N/d\ln T},$$

the ratio between the exponent with the superconductor and the exponent of
the same junction with the pairing removed. In the tunnel limit
$G_N\propto T^2$. A single quasiparticle also gives $G_S\propto T^2$, so
$\kappa=1$, while Andreev reflection transfers two electrons,
$G_S\propto T^4$, and $\kappa=2$. So $\kappa$ tells you which process carries
the current at each energy, and it is measured by changing the tip height.

```python
from pyqula import geometry
from pyqula.transporttk.localprobe import LocalProbe

g = geometry.chain()
h = g.get_hamiltonian() ; h.shift_fermi(1.) ; h.add_swave(0.1) # SC sample
lead = geometry.chain().get_hamiltonian() ; lead.shift_fermi(1.) ; lead.add_swave(0.1) # SC probe
lp = LocalProbe(h,lead=lead,delta=1e-3)
lp.T = 0.3 # reference transparency
G = lp.didv(energy=0.25,nmax=4,nmax_max=60,tol=5e-4) # routed through Keldysh automatically
k = lp.get_kappa(energy=0.25,nmax=4,nmax_max=60,tol=5e-4)
```

`G` is the conductance and `k` the decay rate at voltage $0.25$, which is
above the combined gap $2\Delta=0.2$ of tip and sample. The snippet takes
about a minute, much more than with a normal tip, because each `didv` or
`get_kappa` call solves several Floquet-Keldysh problems, and it is slowest
deep inside the gap at small transparency. See
`examples/transport/decay_constant_keldysh/main.py` for a runnable script
with a coarse energy grid and few sidebands, and the notebooks
`08_tunneling_contact_probe.ipynb` (normal tip) and
`09_mar_ac_josephson_sc_probe.ipynb` (superconducting tip) in
`jupyter-notebooks/functionalities/quantum_transport/`.

![Conductance and decay rate of a superconducting STM tip on a superconducting sample against the bias voltage.](img/transport_stmtip.png#only-light)
![Conductance and decay rate of a superconducting STM tip on a superconducting sample against the bias voltage.](img/transport_stmtip-dark.png#only-dark)

The figure repeats the snippet at 41 voltages from $\Delta=0.1$ to $0.4$,
in steps of $0.0075$, and at 11 more voltages between $0.19$ and $0.21$,
around the peak at $2\Delta$. It takes about 15 minutes. On the left, the
conductance has its largest peak, $2.23\,e^2/h$, at $eV=0.2$, the sum of the
gaps of tip and sample, where the coherence peaks of the two densities of
states meet. The peak is narrow, its half width is about $0.008$, so it
needs the finer grid. A second peak, $0.93\,e^2/h$, is at $eV=\Delta$, the
voltage $2\Delta/2$ of the first Andreev reflection. Between the two the
conductance is small, $0.08$ to $0.45\,e^2/h$. Above $2\Delta$ it goes down
to $0.27\,e^2/h$ at $eV=0.4$, the tunneling between the two continua.

On the right, $\kappa$ is between $0.99$ and $1.02$ above $eV=0.22$, so a
single quasiparticle carries the current there. Between $\Delta$ and
$2\Delta$, $\kappa$ grows to $1.88$ at $eV\approx0.13$, close to 2: the
current comes from Andreev reflection, which transfers two electrons. Near
$2\Delta$ it drops, and at $2\Delta$ itself $\kappa=0.26$, below one,
because the peak of the conductance there grows more slowly with $T$ than
the normal conductance.

These values need converged sidebands. With `tol=5e-4` and `nmax_max=60`,
as in the snippet, the conductance and $\kappa$ change by less than $0.2\%$
with respect to `tol=2e-3` and `nmax_max=40`. From $\Delta$ up, a looser
tolerance gives the same values: with `tol=5e-2` and `nmax_max=12` the
conductance and $\kappa$ are the ones of `tol=2e-3` at every voltage of the
figure. At a loose tolerance, `get_kappa` can still stop with an error,
when the conductance changes sign between the
two transparencies it needs, and the error asks for a tighter `tol` or a
larger `nmax_max`. The figure starts at $\Delta$: below it
the higher orders of multiple Andreev reflection need more sidebands, and we
did not converge those points.

??? example "Code of this figure (documentation/figures/transport_stmtip.py)"

    ```python
    --8<-- "transport_stmtip.py"
    ```

`get_kappa` also takes a temperature `temp`, and then every conductance is
the thermal average at that temperature. Like `didv`, it takes a single
`energy` or an array `energies=[...]`:

```python
k = lp.get_kappa(energies=[0.1,0.25,0.4],temp=0.02,nmax=4,nmax_max=12,tol=5e-2)
```

`HT.get_kappa()` of a junction takes the same `temp` and `energies`.
