# Single defects in infinite systems

We now see how to compute the effect of a single defect, an impurity or a
vacancy, in an infinite crystal, with `embedding.Embedding`. A supercell
calculation cannot do this exactly: the defect is repeated in every
supercell, and it interacts with its own copies. The Green's function
embedding keeps the infinite pristine crystal and changes only one cell.

Let $H_0$ be the pristine periodic Hamiltonian, and $G_0(E)$ its local Green's
function on one unit cell,

$$G_0(E) = \frac{1}{N_k}\sum_k \left[E + i\delta - H_0(k)\right]^{-1}.$$

The rest of the infinite crystal acts on this cell as a self-energy
$\Sigma(E)$, defined by

$$G_0(E) = \left[E + i\delta - H_0^{\rm cell} - \Sigma(E)\right]^{-1},$$

where $H_0^{\rm cell}$ is the pristine intracell Hamiltonian. The defect
changes the Hamiltonian of this cell to $V$, and the rest of the crystal is
not changed, so the Green's function of the defective cell is the Dyson
equation

$$G(E) = \left[E + i\delta - V - \Sigma(E)\right]^{-1}.$$

This is exact for a defect inside one cell, in a crystal that is infinite in
all directions. The local density of states is
$\rho_n(E) = -\frac{1}{\pi}\,{\rm Im}\, G_{nn}(E)$, and around the defect it
is what STM measures near a single adatom or vacancy.

In pyqula, `h` is the pristine Hamiltonian and `m` is a Hamiltonian with the
defect; only its intracell matrix is used as $V$. Its hoppings to the other
cells have to be the ones of `h`. For a defect that changes them, take a larger
cell with the changed bonds inside. Here the defect is an onsite energy $1.0$
on one site of a chain:

```python
from pyqula import geometry
from pyqula import embedding
g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # pristine, infinite Hamiltonian
hv = h.copy()
hv.add_onsite(lambda r: 1.0 if r[0]<0.01 else 0.0) # a single-site onsite defect
eb = embedding.Embedding(h,m=hv) # embed the defect in the infinite system
(x,y,d) = eb.get_ldos(energy=0.0,delta=1e-2,nsuper=200,nk=400) # LDOS around the defect
```

`eb.get_ldos()` returns the positions `x`, `y` of the sites in a window of
`nsuper` unit cells around the defect, and the LDOS `d` on each of them, at
the energy `energy`. The positions are those of the crystal, from $-100$ to $99$
here, and the defect is the site at $x=0$. In a metal, as this chain, you
see Friedel oscillations: the LDOS oscillates with wavevector $2k_F$ around
the defect. At $E=0$ we have $k_F=\pi/2$, so the LDOS alternates from one
site to the next, between $0.38$ and $0.26$ next to the defect. In one
dimension the oscillation at a single energy does not decay with the distance. Here it decays slowly, to $0.34$
and $0.29$ at 90 sites from the defect, only because of the broadening
$\delta$, over a length of about $v_F/(2\delta)=100$ sites. In a gapped
system, a strong enough defect gives a bound state inside the gap, and its
LDOS is localized around the defect.

In one dimension the Green's function of the window is computed exactly, so
the result does not depend on `nk`. In two dimensions we sum over the
momentum along one lattice vector. A small `delta` makes the Green's
function sharp in momentum, so by default this sum is an adaptive
integration, which puts more points where the function is sharp, and `nk`
is not used. The sum is on a fixed mesh of `nk` points only with
`eb.gf_mode = "renormalization"` or `"full"`. By default the mesh has $8t/\delta$
points, with $t$ the largest hopping, and at least 100. This gives the Green's
function to about $10^{-3}$, and a value of `nk` that you pass is used as it
is. The default broadening is $\delta=0.01\,t$. The call also writes
`LDOS.OUT`; pass `write=False` to avoid it.

![Local density of states around a single onsite defect in an infinite chain, as a function of position and energy.](img/embedding_ldos.png#only-light)
![Local density of states around a single onsite defect in an infinite chain, as a function of position and energy.](img/embedding_ldos-dark.png#only-dark)

For the figure we compute the same LDOS at 105 energies, on the 40 sites
around the defect. The defect is at $x=0$. Inside the band,
between $-2$ and $2$, you see the Friedel oscillations as a checkerboard. At
$E=0$ the Fermi momentum is $k_F=\pi/2$, so the period is two sites,
$2k_F=\pi$, and at other energies the period follows $k_F$. Over these 40
sites the amplitude decays only a little, as we saw above. Above the
band, at $E=2.25$, there is a bright spot on the defect: the repulsive
onsite energy $V=1$ pulls one state out of the band, a bound state at
$\sqrt{4t^2+V^2}=2.24$.

??? example "Code of this figure (documentation/figures/embedding_ldos.py)"

    ```python
    --8<-- "embedding_ldos.py"
    ```

The other methods of the embedding object:

- `eb.get_dos()`: the total DOS of the window around the defect, at one
  `energy`, or at a list of `energies`, which returns the energies and the
  DOS.
- `eb.multildos()`: the LDOS at many energies, written to the folder
  `MULTILDOS/`, with the DOS of the defective cell in `MULTILDOS/DOS.OUT`.
- `eb.get_gf()`: the Green's function $G(E)$ of the defective cell.
- `eb.get_didv()`: the differential conductance of an STM tip on the
  defect.

The momentum-space picture of the same defect is
[Quasiparticle interference](qpi.md). See
`examples/embedding/single_impurity_1D/main.py` and
`examples/embedding/honeycomb_vacancy/main.py` for runnable scripts, the other
scripts in `examples/embedding/` for vacancies, boundaries and
Yu-Shiba-Rusinov states, and
`jupyter-notebooks/functionalities/spectral_functions/04_single_impurities_infinite.ipynb`
for an executed notebook.

## Mean field of an embedded cell

An impurity with a repulsion $U$ between its electrons can have a magnetic
moment in a metal without order. We take the simplest case, a repulsion only
in the embedded cell,

$$H = H_{\rm def} + U\sum_{i} n_{i\uparrow}n_{i\downarrow},$$

with $H_{\rm def}$ the infinite crystal with the defect, and $i$ the sites of the
embedded cell. In the mean-field approximation each
electron feels the average density of the other ones. An up electron has the
additional energy $U\langle n_{i\downarrow}\rangle$, and a down electron
$U\langle n_{i\uparrow}\rangle$. The densities follow from the Green's
function of the embedded cell,

$$\langle n_{is}\rangle = -\frac{1}{\pi}\int_{-\infty}^{\mu}
{\rm Im}\,G_{is,is}(E)\,dE,$$

and we iterate until they do not change. [Mean-field Hubbard
models](mean-field.md) explains this approximation for a periodic system.
Here the crystal is infinite, so it sets the chemical potential $\mu$, and
one gives `fermi=` and not a filling. For concreteness we take $U=5$ on one
site of a metallic chain, with the level of this site at $-U/2$:

```python
import numpy as np
from pyqula import geometry
from pyqula import embedding
from pyqula import meanfield
h = geometry.chain().get_hamiltonian() # pristine, infinite Hamiltonian
hd = h.copy()
U = 5.0
hd.add_onsite(-U/2) # the level of the impurity
eb = embedding.Embedding(h,m=hd) # embed the impurity in the infinite system
scf = meanfield.VJinteraction(eb,U=U,mf="ferro",fermi=0.0) # mean field of the impurity
n = np.diag(scf.dm[(0,0,0)]).real # densities of the up and the down electrons
```

`n` is `[0.2,0.8]`, so the impurity has a magnetic moment of $0.6$ electrons.
The two spins feel the energies $-U/2+4=1.5$ and $-U/2+1=-1.5$. With $U=2$ we
get `[0.5,0.5]`, meaning that there is no moment. The hopping to the chain
moves the electrons away from the site, and this wins for a small $U$. In this
chain the moment appears at $U=4$. Close to this value the loop needs many
iterations. The initial guess `mf="ferro"` has a small moment, since a loop
that starts without one stays in the state without a moment.

`scf.hamiltonian` is again an embedding, with the mean field in its cell, so
the methods above work on it. Let us compute the DOS of the impurity:

```python
es = np.linspace(-3.0,3.0,301) # energies
(es,d) = scf.hamiltonian.get_dos(energies=es,delta=2e-2) # DOS of the impurity
```

You see two sharp peaks at $E=-2.5$ and $E=2.5$, outside the band of the chain,
which goes from $-2$ to $2$. They are the bound states of the two spins, at
$\pm\sqrt{4t^2+1.5^2}$. In an STM experiment this splitting is a signature of
the magnetic moment.

The mean field changes only the embedded cell, and the rest of the crystal
stays as it is. When the defect also changes its neighbors, take a larger cell
with `g.get_supercell()`. The loop gives no total energy, `scf.total_energy`
is `None`, since the energy of the infinite crystal around the cell is not
computed. See `examples/2d/embedding_scf/main.py` for a repulsion in one cell
of the honeycomb lattice, where $U=3$ gives no moment.
