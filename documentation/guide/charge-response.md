# Charge and generic response functions

A response function tells how a system reacts to a weak perturbation. A
field couples to an operator $B$, we measure the change of an operator $A$,
and the ratio, as a function of frequency $\omega$ and momentum transfer
$q$, is the response function $\chi_{AB}(q,\omega)$. Its imaginary part is
what a spectroscopy measures. In this page we compute the bare response of a
single-particle Hamiltonian: first the charge response, then the response of
any pair of operators, and finally the RKKY coupling between two magnetic
moments, which is a static response. The same response dressed with the
interaction is in [Spin and charge response in the RPA](spin-response.md),
and the response to an electric field in
[Optical conductivity](optical-conductivity.md).

## Charge-charge response function

We put a small potential on site $j$ and look at the change of the density
on site $i$. This is the charge-charge response function, computed with
`h.get_chi()`. For a periodic system at momentum transfer $q$ it is the
Lindhard function

$$
\chi_{ij}(q,\omega) = \frac{1}{N_k}\sum_{\mathbf k}\sum_{n,m}
\left[f(\epsilon_{\mathbf k,n}) - f(\epsilon_{\mathbf k+q,m})\right]
\frac{
\Psi^*_{\mathbf k,n}(i)\,\Psi_{\mathbf k+q,m}(i)\;
\Psi^*_{\mathbf k+q,m}(j)\,\Psi_{\mathbf k,n}(j)
}
{
\epsilon_{\mathbf k,n} - \epsilon_{\mathbf k+q,m} - \omega + i\delta
} ,
$$

where $\Psi_{\mathbf k,n}(i)$ is the amplitude of the eigenstate $n$ at
momentum $\mathbf k$ on site $i$ (summed over spin), $\epsilon_{\mathbf k,n}$
its energy, $f$ the Fermi-Dirac distribution and $\delta$ a broadening. A pair
of states contributes only if one is occupied and the other is empty, and it
resonates at the energy difference of the two states. A transition from an
occupied state to an empty state at energy $\omega$ above gives a positive
$\mathrm{Im}\,\chi_{ii}$ at $\omega>0$, and a negative one at $\omega<0$. The
static limit is negative: a positive potential pushes electrons away.

Note the sign of the momentum. At $\omega>0$ the formula resonates when the
occupied state is at $\mathbf k+q$ and the empty one at $\mathbf k$. So
$\chi(q,\omega>0)$ shows the excitations of momentum $-q$, and the ones of
momentum $q$ are in $\chi(-q,\omega)$. The two have the same energies in a
crystal with inversion or time reversal symmetry. They can be different in a
magnet without inversion symmetry, for example with spin-orbit coupling.

`h.get_chi()` returns $\chi_{ii}(q,\omega)$ averaged over the sites $i$ of
the unit cell. For the chain at $q=0$:

```python
from pyqula import geometry
g = geometry.chain() # create a chain
h = g.get_hamiltonian() # create hamiltonian of the system
(es,chis) = h.get_chi(q=[0.,0.,0.]) # get response function
```

`es` contains the frequencies and `chis` one complex number per frequency.
The imaginary part is what inelastic scattering (electron energy loss,
inelastic x-rays) measures. At $q=0$ the chain has a single band, so there is
no other state at the same momentum to scatter into, and the response
vanishes at any finite frequency. Only the static limit survives,

$$\chi(\omega\to0) = -N(0),$$

with $N(0)=1/(\pi t)$ the density of states per site at the Fermi energy,
counting both spins, so $-0.32$ here. With a finite broadening this appears as
a peak of width $\delta$ around $\omega=0$. This static limit comes from pairs
of states with the same energy, which are treated with $-\partial f/\partial
\epsilon$, the limit $\delta\to0$ of the occupation factor over the energy
difference. When $\delta$ is larger than the spacing of the energies on the
k-mesh, these pairs give an error of order $1/n_k$, so for a converged
calculation at finite $\delta$ use an odd `nk`.

The broadening $\delta$ also changes the static value itself, because every
denominator above carries $i\delta$. Mermin's form of the response removes
both problems (N. D. Mermin, Phys. Rev. B 1, 2362). Here $\delta$ is
a relaxation rate: the electrons relax toward a local equilibrium that has
the same density on every site, so that no charge is lost. With
$z=\omega-i\delta$,

$$\chi_M(\omega) = z\,\chi_s\left[\omega\,\chi_s+(z-\omega)\,\chi(z)\right]^{-1}\chi(z),$$

where $\chi(z)$ is the response above, a matrix over the sites of the unit
cell, and $\chi_s$ is the exact static response, at $\delta\to0$. At
$\omega=0$ it gives $\chi_s$ for any $\delta$ and any `nk`, and for
$|\omega|\gg\delta$ it gives $\chi(z)$. It is chosen with
`broadening="mermin"`:

```python
from pyqula import geometry
h = geometry.chain().get_hamiltonian()
(es,chi) = h.get_chi(q=[0.5,0.,0.],energies=[0.,0.2],nk=200,delta=0.1,broadening="mermin")
```

`chi` holds the response at the two frequencies. At $\omega=0$ it is
$-1.2135$, the static response of the half-filled chain at $q=\pi$, and it
does not change with `delta` or with `nk`. With the default broadening the
same call gives $-1.151$ at `nk=200` and $-1.103$ at `nk=201`. The Mermin form needs a density that the Hamiltonian
conserves: the charge (the default), or `A="sz"`, `B="sz"` without
spin-orbit coupling.

The keywords are

- `q`: the momentum transfer, in units of the reciprocal lattice vectors.
- `energies`: array of frequencies $\omega$.
- `delta`: the broadening $\delta$, by default $0.1\,t$ with $t$ the largest
  hopping. The temperature `T` is equal to `delta`
  unless given.
- `broadening`: `"lorentzian"` (default) or `"mermin"`, how $\delta$ enters.
- `nk`: number of k-points per direction for the sum over the Brillouin zone.

Scanning over $q$ gives a $\chi(q,\omega)$ map:

```python
import numpy as np
g = geometry.chain()
h = g.get_hamiltonian()
qs = np.linspace(-1.,1.,401)
es = np.linspace(-3.,3.,301) # frequencies
chis = [h.get_chi(q=[q,0.,0.],energies=es,nk=401,delta=0.05)[1] for q in qs]
```

In this map you see the particle-hole continuum of the band: all the
energies $\epsilon_{k}-\epsilon_{k+q}$ that it costs to move an electron from an
occupied state $k+q$ to an empty state $k$. In the chain this is the same as
moving it from $k$ to $k+q$, because $\epsilon_k=\epsilon_{-k}$.

![Imaginary part of the charge response of the chain over momentum transfer and frequency.](img/charge_map.png#only-light)
![Imaginary part of the charge response of the chain over momentum transfer and frequency.](img/charge_map-dark.png#only-dark)

For the chain $\epsilon_k=2t\cos k$, and at half filling the continuum at
momentum transfer $q$ goes from $2t|\sin 2\pi q|$ up to $4t|\sin\pi q|$.
The weight is largest at the upper edge, the dark red lines. At small $q$ the continuum
is a narrow line, $\omega\approx 4\pi t\,q$, set by the Fermi velocity. At
$q=1/2$ it goes from zero up to $4t$, above the window of the plot, which
stops at $3t$. The sign follows the frequency: red for $\omega>0$, blue for
$\omega<0$. The k-mesh is converged: with `nk=801` instead of 401 the map
changes by less than $0.01$, for a maximum of $3.7$. The width of the edges
is the broadening `delta=0.05`. A k-mesh that is too coarse for this
broadening gives horizontal stripes inside the continuum, so when you make
`delta` smaller, make `nk` larger too. The map takes about 20 seconds.

??? example "Code of this figure (documentation/figures/charge_map.py)"

    ```python
    --8<-- "charge_map.py"
    ```

See `examples/1d/charge_response/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/response_functions/03_charge_response.ipynb`
for an executed notebook.

## Response of any pair of operators

The same formula works for any two operators $A$ and $B$,

$$
\chi_{AB}(q,\omega) = \frac{1}{N_k}\sum_{\mathbf k,n,m}
\left[f(\epsilon_{\mathbf k,n}) - f(\epsilon_{\mathbf k+q,m})\right]
\frac{
\langle \Psi_{\mathbf k,n}|A|\Psi_{\mathbf k+q,m}\rangle
\langle \Psi_{\mathbf k+q,m}|B|\Psi_{\mathbf k,n}\rangle
}
{
\epsilon_{\mathbf k,n} - \epsilon_{\mathbf k+q,m} - \omega + i\delta
} ,
$$

where the perturbation couples to $B$ and we measure $A$. Taking $A=B=S_x$
gives the transverse spin susceptibility. We put the chain in a Zeeman field
along $z$, so that the spin and the charge responses are different:

```python
from pyqula import geometry
import numpy as np
g = geometry.chain()
h = g.get_hamiltonian(has_spin=True)
h.add_zeeman([0.,0.,0.5]) # Zeeman field along z, splits the bands by 1.0
sx = h.get_operator("sx") # any of the operators from the "Operators" section
es = np.linspace(0.,2.,401)
(es,chi) = h.get_chi(A=sx,B=sx,q=[0.02,0.,0.],energies=es,nk=2001,delta=0.02)
```

By default $A=B$ is the identity, which gives the charge response above. For
a Nambu Hamiltonian the charge is $\tau_z$ and not the identity, so there the
default is $\tau_z$. Every response of a Nambu Hamiltonian comes with a
factor $1/2$, because the sum over the Bogoliubov-de Gennes states counts
each transition twice, once as an electron and once as a hole. This is the
bare response. The response dressed with the interaction is in
[Spin and charge response in the RPA](spin-response.md#charge-response-and-plasmons),
and the one of a superconductor in
[Spin and charge response in the RPA](spin-response.md#charge-and-spin-response-of-a-superconductor). Any
operator of the [Operators](operators.md) page (spin, valley, sublattice,
position), and the electron and hole projectors of
[Superconductivity](superconductivity.md#nambu-operators), can be used,
which gives the corresponding susceptibility.
Note that the operator `"sx"` is the Pauli matrix $\sigma_x$, without the
factor $1/2$. The operator `"sz"` would not show anything new here: it does
not flip the spin, so with the field along $z$ its response is exactly the
charge response.

![Imaginary part of the transverse spin response and of the charge response of the chain in a Zeeman field, at one momentum transfer, against frequency.](img/charge_operator.png#only-light)
![Imaginary part of the transverse spin response and of the charge response of the chain in a Zeeman field, at one momentum transfer, against frequency.](img/charge_operator-dark.png#only-dark)

The field moves the two spin bands apart in energy by $1.0t$,
so flipping a spin costs the Zeeman splitting $1.0t$. The charge response,
in orange, does not flip the spin. An electron goes from $k+q$ to $k$ in the
same band, which costs the Fermi velocity times $q$, so there is one line at
$0.245t$. The spin response, in blue, has nothing there. A $S_x$ perturbation
moves an electron from one spin band to the other, so it costs the Zeeman
splitting plus or minus the Fermi velocity times $q$, and there are two lines, at
$0.75t$ and $1.245t$, one for the electrons that move to the right and one
for those that move to the left. At $q=0$ the two lines merge into one at
exactly $1.0t$: this is the precession of the spins in the field, the line
that electron spin resonance measures. The lines are sharp because at small
$q$ all the electron-hole pairs at this $q$ have about the same energy. The
k-mesh is converged: with `nk=4001` the positions and the heights of the
lines do not change. A finer `delta` makes the lines narrower and higher, and
then `nk` has to grow with it.

??? example "Code of this figure (documentation/figures/charge_operator.py)"

    ```python
    --8<-- "charge_operator.py"
    ```

See
`jupyter-notebooks/functionalities/response_functions/04_operator_response.ipynb`
for an executed notebook.

## Response of a large system

We will now see how to compute a response function of a system that is too
large to diagonalize, such as a disordered supercell with $10^4$ sites or
more. `h.get_kpm_chi()` computes the formula above for the total operators
$A$ and $B$, summed over every site of the unit cell. It never diagonalizes:
it writes the response with two delta functions, one of $H(\mathbf k)$ and
one of $H(\mathbf k+q)$, and expands both in Chebyshev polynomials, as in
[Kernel polynomial method](kpm.md). The trace is estimated with a few
random vectors, so the cost grows linearly with the number of sites. The
sign is the one of `h.get_chi()`. The normalization is not:
`h.get_chi()` gives the response of one site, averaged over the sites,
while `h.get_kpm_chi()` gives the response of the whole cell. For a chain
with one site per cell, the two are the same after dividing by the number
of sites.

In a supercell we take the Gamma point, and a momentum of the original
lattice enters through the operator. The density at momentum $q$ is
$\rho_q=\sum_j e^{iqx_j}n_j$, and its response is the dynamical charge
response, the quantity that inelastic X-ray and electron energy loss
measure. Here for a chain of 2000 sites with Anderson disorder:

```python
import numpy as np
import scipy.sparse as sp
from pyqula import geometry
g = geometry.chain().get_supercell(2000) # 2000 sites
q = 2*np.pi*0.1 # momentum transfer, 0.1 of the Brillouin zone of the chain
rhoq = sp.diags(np.exp(1j*q*g.r[:,0])) # density at q
h = g.get_hamiltonian(has_spin=False,is_sparse=True)
h.add_onsite(lambda r: 1.0*(np.random.random()-0.5)) # Anderson disorder
ws = np.linspace(0.,3.,61)
(ws,chi) = h.get_kpm_chi(energies=ws,A=rhoq,B=rhoq.conj(),delta=0.05,ntries=4)
chi = chi/2000 # per site
```

`chi` is complex, with one value per frequency. Without disorder it is the
response of the clean chain at $q$, and per site it agrees with
`h.get_chi(q=[0.1,0.,0.])` within a few percent. All the weight of
${\rm Im}\,\chi$ is then in one sharp line near the top of the
electron-hole continuum, at $\omega\approx1.2t$. With the disorder the
momentum is no longer conserved. The line becomes lower and wider, and part
of its weight moves to lower frequencies. The real part changes much less.

The line shape is the one of the kernel: `kernel="jackson"` gives a
Gaussian line, and `kernel="lorentz"` a Lorentzian line, closer to
`h.get_chi()`. The same kernels are used for the
[conductivity of a large system](optical-conductivity.md#large-systems). Quantities that do not depend on
the line shape, such as the static response or the weight in a window of
frequencies, agree with `h.get_chi()` to better than one percent. The
keywords are

- `A`, `B`: a name of `h.get_operator()`, an operator or a matrix of the
  unit cell. A spin operator needs a spinful Hamiltonian.
- `q`: a momentum transfer between $\mathbf k$ and $\mathbf k+q$, for
  `nk` larger than one.
- `delta`: the half width of the line of one transition, by default $0.1\,t$
  with $t$ the largest hopping. It sets the number
  of polynomials.
- `ntries`: the number of random vectors. A large cell needs few, because
  the trace self-averages. A cell with at most `ntries` orbitals gets the exact
  trace.
- `return_error`: also return the statistical error over the random vectors.

## RKKY interaction

Now we use the static response to couple two magnetic impurities. A magnetic
moment in a metal polarizes the conduction electrons around it, and a second
moment at some distance feels this polarization. The result is an effective
exchange coupling between the two moments, the
Ruderman-Kittel-Kasuya-Yosida (RKKY) interaction,

$$H_{\rm RKKY} = -J_{\rm RKKY}(\mathbf r)\, \vec S_i\cdot\vec S_j ,$$

where $J_{\rm RKKY}(\mathbf r)$ is proportional to $J_K^2$, with $J_K$ the
local exchange between each moment and the electrons, times the static spin
response $\chi_{ij}(\omega=0)$ of the electrons between the two sites at
distance $\mathbf r$. `rkky.rkky_map` computes it between a reference site
and every other site up to some distance:

```python
from pyqula import geometry
from pyqula import rkky
g = geometry.chain()
h = g.get_hamiltonian()
h.add_onsite(1.)
m = rkky.rkky_map(h,n=10,mode="LR",nk=200) # linear-response RKKY vs distance
```

The keywords are

- `mode`: `"LR"` computes the static response function above, for a host that
  is the same for the two spins. `"pm"` puts a small magnetic field along $z$
  on each site and computes the change of the total energy, which is slower
  but needs no response function. It also takes a magnetic host, and gives the
  coupling of the $z$ components of the two moments.
- `n`: up to how many unit cells away the coupling is computed.
- `nk`: number of k-points per direction for the sum over the Brillouin zone.
- `T`: temperature of the electrons, for `mode="LR"`. The default is
  $0.05\,t$, with $t$ the largest hopping. The
  coupling decays beyond a distance of about $v_F/(\pi T)$, with $v_F$ the
  Fermi velocity, and the sum converges when `nk` is a few times $v_F/T$.

`m` has one row per site. The first three columns are the position
$(x,y,z)$ of the site relative to the reference site, and the last column is
the RKKY coupling:

```python
x,e = m[:,0],m[:,3]
```

The coupling alternates in sign with the distance and decays, with a period
$\pi/k_F$ set by the Fermi wavevector $k_F$. This is why the code moves the
Fermi energy away from half filling with an onsite energy first. With the
sign of $H_{\rm RKKY}$ above, a positive value is a ferromagnetic coupling and
a negative value an antiferromagnetic one. As a reference: for the chain at
half filling, without the onsite energy, the coupling is negative
(antiferromagnetic) at odd distances, between the two sublattices, and
positive (ferromagnetic) at even distances, as expected for a bipartite
lattice at half filling.

![RKKY coupling of the chain against the distance from the reference site, ferromagnetic and antiferromagnetic values in two colors.](img/charge_rkky.png#only-light)
![RKKY coupling of the chain against the distance from the reference site, ferromagnetic and antiferromagnetic values in two colors.](img/charge_rkky-dark.png#only-dark)

The onsite energy moves the band to $2t\cos k+1$, so the Fermi energy is at
$\cos k_F=-1/2$, $k_F=2\pi/3$, and the period $\pi/k_F$ is $1.5$ sites.
On the lattice this gives a pattern that repeats every three sites: two
antiferromagnetic values and one ferromagnetic value. The coupling is
$-0.025$, $-0.025$ and $+0.028$ at distances 1, 2 and 3, and it decays to
$-0.0025$ at distance 10. Only the sites on one side are plotted, the other
side is the same.

??? example "Code of this figure (documentation/figures/charge_rkky.py)"

    ```python
    --8<-- "charge_rkky.py"
    ```

See `examples/1d/RKKY/main.py` and `examples/1d/rkky_minimal/main.py`, which
compares `"pm"` and `"LR"` on the same system, with `"LR"` at a low
temperature since `"pm"` is a total energy at $T=0$, for runnable scripts, and
`jupyter-notebooks/functionalities/response_functions/05_rkky.ipynb` for an
executed notebook.
