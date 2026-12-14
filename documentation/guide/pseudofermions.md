# Spinon mean field

In this page we treat models of local spins with the same mean-field method
as electrons. Each spin one half is written with an auxiliary fermion, the
Abrikosov pseudofermion,

$$
\vec S_i=\tfrac12 \sum_{ss'} f^\dagger_{i,s}\vec\sigma_{ss'} f_{i,s'},
\qquad
\sum_s f^\dagger_{i,s} f_{i,s}=1 ,
$$

with exactly one fermion on each site, because a spin one half has no charge
fluctuations. You can think of the pseudofermion as the spin part of an
electron, with the charge frozen. We use it for the Heisenberg model, where
it gives spinons. Then we keep the mean field in a chosen spin liquid, compute
its spin response, and compute what a tunneling microscope measures. The same
pseudofermion gives the heavy fermions of
[Kondo and Anderson lattices](kondo-lattice.md).

## Spinon mean field for Heisenberg models

We take a spin-$\tfrac12$ Heisenberg model,

$$
H=J\sum_{\langle ij\rangle}\vec S_i\cdot\vec S_j ,
$$

where no electron hops. With the pseudofermions, the exchange term is quartic
in $f$. Its mean-field decoupling gives a bond order parameter

$$
\chi_{ij}=\langle f^\dagger_i f_j\rangle ,
$$

which acts as a hopping for the pseudofermions, so they get a dispersion.
These dispersing fermions are the spinons, and this is the
resonating-valence-bond ansatz. The decoupling is the same one that the $J$
channel of `h.get_combined_mean_field_hamiltonian()` does (see
[Exchange interactions](exchange.md)), with two differences: the bare hopping
is zero, and the constraint of one fermion is imposed on every site, not only
on average. Each site gets its own Lagrange multiplier $\lambda_i$, a local
chemical potential, chosen so that $\langle n_i\rangle = 1$. The construction
follows section 4 of arXiv:1601.03742. `SpinonHamiltonian` (in
`pyqula.spinon`) builds it:

```python
from pyqula import geometry
from pyqula.spinon import SpinonHamiltonian

g = geometry.triangular_lattice() # a canonical frustrated-Heisenberg lattice
h = SpinonHamiltonian(g) # zero bare hopping, couplings come from J1/J2/...
h2 = h.get_mean_field_hamiltonian(J1=1.0,nk=12,mix=0.1,tol=1e-4)

h2.local_occupation   # <n_i> per site, exactly 1.0 at convergence
h2.constraint_lambda  # converged per-site Lagrange multiplier (local chemical potential)
h2.get_bands()        # spinon dispersion
```

The result is a spinon Hamiltonian:

- `local_occupation`: the occupation of each site, equal to one at
  convergence.
- `constraint_lambda`: the Lagrange multiplier $\lambda_i$ of each site.
- `h2.get_bands()`: the spinon dispersion. In a quantum spin liquid these
  spin-$\tfrac12$ excitations replace the magnons of an ordered magnet, and
  they appear as a continuum in inelastic neutron scattering.

The keyword `filling` is not accepted here, because the representation is only
valid with exactly one fermion per site. Only the U(1) ansatz, with the bond
order $\chi_{ij}$ alone, is implemented. The Z2 ansatz, which also includes
the pairing of spinons that $J$ can induce, is not.

On a frustrated lattice (triangular, kagome) the converged state is not
unique. Several self-consistent states, with different fluxes of $\chi_{ij}$
around a plaquette, can exist at the same $J$, and a random guess can land on
any of them. This is part of the physics of the mean-field ansatz, not a
problem of the loop. On a chain with one site per unit cell there is no
frustration and the solution is unique, so repeated runs agree within
`tol`. On a frustrated lattice, give an explicit `mf` to choose the
ansatz you want.

A Zeeman field is already bilinear in $f$, so it enters exactly, without any
decoupling. We add it with `h.add_zeeman()` or `h.add_exchange()` on the
`SpinonHamiltonian`, before the mean-field calculation:

```python
h = SpinonHamiltonian(g)
h.add_zeeman([0., 0., 0.3])            # or h.add_exchange([0.,0.,0.3])
h2 = h.get_mean_field_hamiltonian(J1=1.0, nk=12)
h2.get_magnetization()                 # induced <sigma> per site, twice <S>
```

The vector $\vec b$ given to `h.add_zeeman()` multiplies the Pauli matrices,
not $\vec S=\vec\sigma/2$. The term is $+\vec b\cdot\vec\sigma=2\vec
b\cdot\vec S_i$, so the induced $\langle\vec S_i\rangle$ points opposite to
$\vec b$. This is the same convention as for electrons in
[Building a Hamiltonian](hamiltonian.md). The constraint fixes the total
occupation, not the spin, so it stays exact in a field, and
$\langle \vec S_i\rangle$ grows with the field until it saturates when the
field is large compared with $J$.

In a field the loop is fragile. With the snippet above, only 2 of 5 random
seeds converge, and the converged state has a different bond order
$\chi_{ij}$ from the state without field, so its spinon band has another
shape.

![Spinon bands of the triangular lattice without and with a Zeeman field, colored by the spin of each state.](img/pseudofermions_spinon.png#only-light)
![Spinon bands of the triangular lattice without and with a Zeeman field, colored by the spin of each state.](img/pseudofermions_spinon-dark.png#only-dark)

The script fixes the random seed, so that the figure is reproducible. On the left, the
spinon band without field goes from $-0.47$ to $0.57$ in units of $J$. It is
half filled, so the spinons have a Fermi surface. On the right, with
$b_z=0.3$, the two spin bands are split by $0.1$ and
$\langle\sigma_z\rangle=-1/6$, so $\langle S_z\rangle=-1/12$ per site, against
the field vector. The splitting is much smaller than the bare $2b_z=0.6$. The
reason is the exchange with the six neighbors, which adds a field
$6J\langle S_z\rangle=-0.5$ on $S_z$ and cancels most of it. The band also
changes its shape, because the bond order in the field is another one.

??? example "Code of this figure (documentation/figures/pseudofermions_spinon.py)"

    ```python
    --8<-- "pseudofermions_spinon.py"
    ```

See `examples/spinon/heisenberg_chain/main.py` and
`examples/spinon/heisenberg_chain_zeeman_field/main.py` for runnable scripts,
and the notebook
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/13_spinon_rvb.ipynb`.

## Spin liquid ansatz and its spin response

We will now see how to keep the mean field in a chosen spin liquid, and how
to compute its dynamical spin response. The mean field of the previous
section has a magnetic channel. When the unit cell allows a magnetic order,
the loop usually finds it, and the spin liquid is lost. To study the liquid
itself we keep only the bond channel. With one fermion per site the exchange
is exactly

$$
\vec S_i\cdot\vec S_j=-\tfrac12\,\hat\chi^\dagger_{ij}\hat\chi_{ij}+\tfrac14 ,
\qquad
\hat\chi_{ij}=\sum_s f^\dagger_{i,s}f_{j,s} ,
$$

and its decoupling gives spinons that hop between the sites with the
amplitude

$$
|t_{ij}|=\tfrac12 J_{ij}\,|\chi_{ij}| ,\qquad \chi_{ij}=\langle\hat\chi_{ij}\rangle ,
$$

meaning that there is no magnetic mean field at all. This is the mean field
of arXiv:2503.13831, and we select it with `decoupling="bond"`. In the first
neighbor chain it gives $|t|=J/\pi$, where the default decoupling gives
$3J/(4\pi)$.

The bond mean field alone does not fix the spin liquid either. A free loop
goes to the state of lowest mean-field energy, which is often not the one we
want: in the chain with two sites per cell it is a dimerized state, and in
the triangular lattice it is a state that breaks time reversal. So we give
the hopping pattern of the liquid with `ansatz`. Every hopping keeps the
phase that it has in the ansatz, a hopping that is zero in the ansatz stays
zero, and the loop converges the amplitudes. The amplitudes are free. When
all the bonds of the pattern are equivalent they stay equal, as below. In a
cell with inequivalent sites or bonds the loop can still go to a dimerized
state. With `hold="pattern"` the relative amplitudes are held too. The
hoppings are then

$$
t_{ij}=c\,J_{ij}\,P_{ij} ,
$$

with $P_{ij}$ the ansatz, and the loop converges only the amplitude $c$ and
the Lagrange multiplier of each site. This is the choice for a large cell
with inequivalent sites.

As an example we take the $J_1$-$J_2$ Heisenberg model in the triangular
lattice, and the $\pi$-flux pattern, which has flux $\pi$ in the up triangles
and zero in the down ones. Its spinons have Dirac cones, so this is a Dirac
spin liquid. The pattern needs two sites per cell:

```python
import numpy as np
from pyqula import geometry
from pyqula.spinon import SpinonHamiltonian

g0 = geometry.triangular_lattice()
g = g0.get_supercell((2,1)) # two sites, the cell of the pi-flux pattern
a = g.get_hamiltonian(has_spin=True) # first-neighbor hoppings, all +1
ansatz = dict()
for (d,m) in a.get_dict().items(): # put the signs of the pi-flux pattern
    m = np.array(m)
    for i in range(2):
        for j in range(2):
            dr = g.r[j] + d[0]*g.a1 + d[1]*g.a2 - g.r[i] # the bond
            if abs(dr[1])<1e-6: continue # a bond along a1 keeps +1
            p = i if dr[1]>0 else i + int(round(dr[0]-0.5)) # its lower end
            m[2*i:2*i+2,2*j:2*j+2] *= (-1)**p
    ansatz[d] = m

h = SpinonHamiltonian(g)
h2 = h.get_mean_field_hamiltonian(J1=1.0,J2=0.125,decoupling="bond",
        ansatz=ansatz,gutzwiller=2.0,nk=20,T=0.02)
```

The converged hoppings are real and all have the same modulus, $0.395J$. The
second-neighbor bonds are zero in the ansatz, so $J_2$ does not change the
spinon bands. It enters in the spin response below. The keywords are:

- `decoupling`: `"hartree-fock"` (the default, with the magnetic channel) or
  `"bond"`. The bond one takes an isotropic exchange.
- `ansatz`: the hopping pattern to hold, a Hamiltonian or a dictionary of
  hopping matrices. Without it the pattern can change during the loop.
- `hold`: `"phases"` (the default) holds the phases of the ansatz and leaves
  the amplitudes free. `"pattern"` holds the relative amplitudes too.
- `gutzwiller`: a factor that multiplies the exchange everywhere. Without the
  constraint the local moment is $\langle\vec S_i^2\rangle=3/8$ instead of
  $3/4$, and a factor of 2 accounts for this in an approximate way. It
  doubles the energies and does not change the stability.
- `T`: the temperature of the loop. For Dirac spinons a small temperature,
  as here, keeps the two sites equivalent on a k-mesh.

The spinons of the mean field do not interact. The exchange between them
comes back in the spin response, in the random phase approximation,

$$
\chi(\vec q,\omega)=\chi_0(\vec q,\omega)
\left[1+J(\vec q)\,\chi_0(\vec q,\omega)\right]^{-1} ,
$$

where $\chi_0$ is the response of the free spinons, the two-spinon continuum,
and $J(\vec q)$ is the Fourier transform of the exchange. Both are matrices
in the sites of the cell. `h2.get_spinchi_full()` returns $\chi$, and
$\chi_0$ with `RPA=False`:

```python
energies = np.linspace(0.,3.,100)
K = [2/3,1/3,0.] # the K point of the lattice, in the vectors of the supercell
(es,chi0) = h2.get_spinchi_full(q=K,energies=energies,delta=0.05,nk=31,RPA=False)
(es,chi) = h2.get_spinchi_full(q=K,energies=energies,delta=0.05,nk=31)
r = h2.get_rpa_stiffness(K,nk=31,delta=1e-3,T=2e-3)
```

Each `chi[n]` is a matrix between $S_x$, $S_y$ and $S_z$ of every site, as in
[Spin and charge response in the RPA](spin-response.md). Its imaginary part is what
inelastic neutron scattering measures. `h2.get_rpa_stiffness(q)` is the
smallest eigenvalue of the static kernel $1+J(\vec q)\chi_0(\vec q,0)$. It is
1 without exchange, and it goes to zero when the liquid becomes unstable to
magnetic order with wavevector $\vec q$. A negative value means that the
liquid is not a stable state of the model. Here it is $0.12$ at K. Use an odd
`nk` in the response, so that the Dirac points are not on the k-mesh.

![Imaginary part of the spin response of the Dirac spin liquid of the triangular lattice along Gamma, K, M, Gamma, for free spinons and in the random phase approximation.](img/pseudofermions_spinliquid.png#only-light)
![Imaginary part of the spin response of the Dirac spin liquid of the triangular lattice along Gamma, K, M, Gamma, for free spinons and in the random phase approximation.](img/pseudofermions_spinliquid-dark.png#only-dark)

On the left, the free spinons give only a continuum, with most of its weight
above $1.5J$. On the right, the exchange pulls the weight down into a sharp
mode below the continuum, a bound state of two spinons with spin one. Its
energy is $0.64J$ at K. It gets softer towards M, where the continuum reaches
zero energy because of the Dirac cones. When $J_2$ decreases the mode at K
goes down, and it reaches zero at $J_2=0.0716J_1$, the transition to the
$120^\circ$ order. At M it reaches zero at $J_2=0.176J_1$, the transition to
the stripe order. Between the two values the liquid is stable in this
approximation. The figure shows the response at each momentum of the
lattice, which is a plane wave on the two sites of the cell.

??? example "Code of this figure (documentation/figures/pseudofermions_spinliquid.py)"

    ```python
    --8<-- "pseudofermions_spinliquid.py"
    ```

A Zeeman field enters as in the previous section, with `h.add_zeeman()`
before the mean-field calculation. The loop then adds the field of the
neighboring moments, the Weiss field
$\sum_j J_{ij}\langle\vec S_j\rangle$ acting on $\vec S_i$, so that the
induced moment feels the exchange:

```python
h = SpinonHamiltonian(g)
h.add_zeeman([0.,0.,0.1])
h2 = h.get_mean_field_hamiltonian(J1=1.0,J2=0.125,decoupling="bond",
        ansatz=ansatz,nk=20,T=0.02)
m = h2.get_magnetization() # induced <sigma> per site
(es,chi) = h2.get_spinchi_full(q=[0.,0.,0.],energies=np.linspace(0.,0.6,121),
        delta=0.01,nk=31,T=0.02)
```

The induced moment is $\langle\sigma_z\rangle=-0.010$ on each site. Without
the Weiss field (`weiss=False`) it would be $-0.013$, so the antiferromagnetic
exchange reduces it. The uniform transverse response, the $S_x$ elements of
`chi` summed over the two sites, has its peak at $0.2$. This is the Zeeman
energy $2b_z$, as it must be: the total spin commutes with the exchange, so
the exchange cannot move this mode. For this the response needs the
temperature of the loop, `T=0.02`. Without the Weiss field the peak is at
$0.24$. The keyword `weiss` is `True` by default when there is a field and
`False` when there is none, so that without a field the loop cannot leave
the liquid for a magnetic order. If the stiffness is negative, a field with
the Weiss field drives the loop to a magnetic order, so check the stiffness
first. In a field the response along the field is
only approximate: a perturbation along the moment also changes the
hoppings, and the approximation does not include this. The transverse
response does not have this problem.

The random phase approximation is uncontrolled, like the mean field. It keeps
the constraint of one fermion per site only on average, so the free spinons
have half of the total weight of a spin one half. On a lattice with nesting,
like the antiferromagnetic chain at $q=\pi$, the kernel is negative at low
temperature and the approximation cannot be used. `h2.get_magnon_bands()` gives
the energy of the sharp mode along a q-path. See
`examples/spinon/dirac_spin_liquid_rpa/main.py` for a runnable script, and
`examples/spinon/spin_liquid_large_cell/main.py` for a cell of 36
inequivalent sites with `hold="pattern"` and a Zeeman field.

## Tunneling spectrum of the spinons

We will now see what a tunneling microscope measures above one site of the
spin model, when the spins sit on a metallic substrate. The electron that
tunnels can flip the spin of the site, and it pays the energy of the spin
excitation with the bias. We follow the perturbation theory of
arXiv:1505.04430 in the exchange between the tunneling electron and the
spin. To second order the conductance is

$$
\frac{dI}{dV}(eV)\propto\int d\omega\, S_i(\omega)
\left[\Theta(eV-\omega)+\Theta(-eV-\omega)\right],
\qquad
S_i(\omega)=\sum_a\int\frac{dt}{2\pi}e^{i\omega t}
\langle S^a_i(t)S^a_i(0)\rangle ,
$$

where $S_i(\omega)$ is the local spin spectrum of site $i$ and $\Theta$ is a
step broadened by the temperature. So each spin excitation of energy $\omega$
opens a step at $eV=\pm\omega$, and $dI/dV$ is the integral of the spin
spectrum up to the bias. This is inelastic tunneling spectroscopy. For
spinons a spin flip moves a spinon from an occupied state to an empty one,
so $S_i(\omega)$ is the convolution of the occupied and the empty local
density of states of the site.

To third order the electron also scatters with the electrons of the
substrate before or after the spin flip. This adds to each step a logarithm,

$$
J\rho_s\,\ln\frac{\omega_0}{|eV-\omega|} ,
$$

with $J\rho_s$ the dimensionless exchange with the substrate and $\omega_0$
its band cutoff. If the spin can flip at no cost, $\omega=0$, the logarithm
is at zero bias. This is what is called the Kondo peak. With spinons the
three spin operators of this term are again products of the local density
of states, so the method only needs the spinon states on the site of the tip.
`h2.get_kondo_spectrum()` computes both orders for a converged spinon
Hamiltonian `h2`.

The simplest case is one site without exchange. Its spinon level is at the
Fermi energy and holds one fermion, so this is a free spin:

```python
import numpy as np
from pyqula import geometry
from pyqula.spinon import SpinonHamiltonian
g = geometry.chain()
g.dimensionality = 0 # one isolated site
h1 = SpinonHamiltonian(g)
kT = 8.617333262e-2 # 1 K in meV
(es,didv) = h1.get_kondo_spectrum(np.array([0.,4.]),site=0,Jrho_s=-0.05,T=kT,
        omega0=20.,Gamma0=5e-3)
```

Here the energies are in meV, with the parameters of the spin one half of
arXiv:1505.04430. `didv` is in units of $e^2T_0^2/\hbar$, with $T_0$ the
tunneling strength. Twice `didv` divided by $2\pi$ is $1.137$ at zero bias
and $0.884$ at 4 mV, and the paper has $1.13$ and $0.886$. The factor of two
is the price of the mean field: the free fermion can also be empty or doubly
occupied, these two states carry no spin, and the local moment is
$\langle S^2\rangle=3/8$ instead of $3/4$. Without the Kondo term
(`order=2`) the spectrum is flat, $0.75$ in the same units.

We now take two chains. The first one is the uniform Heisenberg chain. The
second one is a chain of trimers, with exchange $1$ inside a trimer and
$0.1$ between two trimers:

```python
energies = np.linspace(-1.5,1.5,301)
h = SpinonHamiltonian(geometry.chain())
h2 = h.get_mean_field_hamiltonian(J1=1.0,decoupling="bond",nk=400,T=0.01)
(es,dchain) = h2.get_kondo_spectrum(energies,site=0,Jrho_s=-0.05,T=0.005,
        omega0=2.0)

g = geometry.chain().get_supercell(3) # the sites are at x = -1, 0, 1
def J(r1,r2):
    if abs(np.linalg.norm(r1-r2)-1.)>1e-3: return 0. # first neighbors only
    inside = abs((r1[0]+r2[0])/2.)<1. # a bond inside the cell
    return 1.0 if inside else 0.1
h = SpinonHamiltonian(g)
h2 = h.get_mean_field_hamiltonian(Jr=J,rcut=1.5,decoupling="bond",
        ansatz=g.get_hamiltonian(has_spin=True),hold="phases",nk=400,T=0.01)
(es,dtrimer) = h2.get_kondo_spectrum(energies,Jrho_s=-0.05,T=0.005,
        omega0=2.0)
```

`dchain` is one array, and `dtrimer` has one row for each site of the cell.
In the uniform chain the spinon band crosses the Fermi energy, so the spin
spectrum grows linearly from zero energy. The conductance then starts as the
square of the bias: it is $0.0012$ at zero bias and $0.015$ at $eV=0.1J$.
There is no spin flip at zero energy, and the third order adds no peak. You
can think of it this way: in the mean field the other spinons already screen
the spin of the site.

The trimers are different. A trimer has three spinon levels and three
spinons, so its middle level, at the Fermi energy, holds one spinon. This
spinon can flip at no cost. On the two end sites `dtrimer` has a maximum at
zero bias, $0.805$ against $0.727$ at $eV=0.1J$, and the second order alone
is flat there, $0.589$. On the middle site the spectrum is zero at low bias,
because the level at the Fermi energy has no weight on it. So a zero-bias
peak in this approximation says that the site has a spinon level at the
Fermi energy, a free moment, and a continuum of spinons gives none. At a
bias above the spinon bandwidth every spin flip is open and all the sites
reach $2\pi\cdot 3/8$.

Note that the level has to be sharper than the temperature. Here the
mean-field loop decouples the trimers completely: the hopping between two
of them converges to $1.5\times10^{-5}$, so these are isolated trimers. With
an exchange of $0.3$ between the trimers the hopping is $0.054$, the level
becomes a narrow band, and the end sites have no maximum at zero bias:
$0.05$ there against $0.64$ at $eV=0.1J$.

The keywords are:

- `site`: the site under the tip, or a list of sites. By default every site
  of the cell, one row each.
- `Jrho_s`: the dimensionless exchange with the substrate, negative for an
  antiferromagnetic one, as in the paper.
- `order`: 2 for the steps alone, 3 (default) to add the Kondo term.
- `T`: the temperature of the tip and the substrate, in the units of the
  exchange. `Ts` is the temperature of the spinon occupations. By default it
  is the temperature of the mean-field loop, so the spinons keep the
  occupations of the converged state.
- `omega0`, `Gamma0`: the band cutoff and the lifetime broadening of the
  logarithm.
- `nk`: the k-mesh. The spectrum takes the k-mesh of the mean-field loop,
  and a different `nk` raises `ValueError`. The spacing of the spinon levels
  must be smaller than `T`, so the loop itself needs a fine mesh, as
  `nk=400` above.
- `de`: the step of the energy grid, `T/4` by default.

A Zeeman field, added with `h.add_zeeman()` before the mean-field
calculation, splits the peak, as it does for a spin. This is perturbation
theory in $J\rho_s$, on top of the mean field: it does not describe the
screening of the moment below the Kondo temperature, and the Gutzwiller
projection is not included. See `examples/spinon/kondo_spectrum/main.py` for
a runnable script, and the executed notebook
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/24_kondo_tunneling.ipynb`,
with the peak of a free spin in a Zeeman field and of the trimers against the
exchange between them.
