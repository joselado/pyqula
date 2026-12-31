# Excitons

When a semiconductor absorbs a photon, an electron goes to the conduction
band and leaves a hole in the valence band. The electron and the hole
attract each other, and they can form a bound state, the exciton. Its energy
is below the band gap by the binding energy, so in an optical absorption
measurement it is a peak below the absorption edge. A single-particle band
structure cannot give this peak. We compute it here by solving the
Bethe-Salpeter equation (BSE), the eigenvalue problem of an electron-hole
pair, with `h.get_bse()` and `h.get_exciton_energies()`. At the end we see
how the excitons change the optical absorption and the second harmonic.

## Excitons and the Bethe-Salpeter equation

An exciton with center-of-mass momentum $Q$ is a superposition of
electron-hole pairs of the mean-field ground state $|MF\rangle$,

$$|X\rangle_Q = \sum_{v,c,k} A_{vc}(k)\, c^\dagger_{c,k+Q}\, c_{v,k}\, |MF\rangle ,$$

where $v$ runs over the valence bands, $c$ over the conduction bands, and $k$
over a k-mesh of $N$ points. The amplitudes $A_{vc}(k)$ are the
wavefunction of the exciton in momentum space. They are the eigenvectors of
the BSE Hamiltonian

$$H^{\rm BSE}_{vck,v'c'k'} =
\left(\epsilon_{c,k+Q} - \epsilon_{v,k}\right)\delta_{vv'}\delta_{cc'}\delta_{kk'}
+ \frac{1}{N}\left(X_{vck,v'c'k'} - D_{vck,v'c'k'}\right).$$

The first term is the energy of a free electron-hole pair. The kernel has two
terms. With $C^{n,k}_a$ the coefficient of band $n$ at $k$ on orbital $a$,
the direct term is

$$D = \sum_{ab} C^{c,k+Q\,*}_a C^{c',k'+Q}_a\, W_{ab}(k-k')\, C^{v,k}_b C^{v',k'\,*}_b ,$$

the attraction between the electron and the hole through the interaction
$W$. It binds the exciton. The exchange term is

$$X = \sum_{ab} C^{c,k+Q\,*}_a C^{v,k}_a\, V_{ab}(Q)\, C^{c',k'+Q}_b C^{v',k'\,*}_b ,$$

the interaction between the charge densities of the two pairs. It is
repulsive, it splits singlet and triplet excitons, and alone it gives the
RPA. The orbitals are treated as point-like, as in the localized-orbital BSE
of the Xatu code, [arXiv:2307.01572](https://arxiv.org/abs/2307.01572). By
default pyqula solves the full problem, which also couples the absorption
pairs to the emission pairs (beyond the Tamm-Dancoff approximation).

By default the interaction is the one of a converged mean-field Hamiltonian,
`h.V`. So the same interaction gives the Fock self-energy in `h` and the BSE
kernel, and nothing is counted twice: this is time-dependent Hartree-Fock on
top of Hartree-Fock. As an example, we converge a mean field on the gapped
honeycomb lattice and compute its lowest excitons. Note that with these
parameters the converged state is not magnetic: `hmf.get_vev("sz")` is of
order $10^{-5}$, so it is the band insulator of the sublattice imbalance.
At this imbalance, $0.6$, and with `nk=6`, the staggered moment appears only
at about $U=3.2$, where it is $0.06$, and it is $0.46$ at $U=3.3$:

```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=True)
h.add_sublattice_imbalance(0.6)
hmf = h.get_mean_field_hamiltonian(U=1.5,filling=0.5,mf="antiferro",nk=6) # converge a mean field
es = hmf.get_exciton_energies(n=8) # the eight lowest excitons
```

`es` contains the eight lowest exciton energies at $Q=0$. Without `nk`, the
k-mesh is the one of the mean field, here `nk=6`. The state is
self-consistent only on that mesh, so only there the Goldstone mode of a
magnet is at zero energy. You can give another `nk` to converge the
energy of an exciton with the k-mesh. Note that a term that changes the
occupied states has to be in `h` before the mean field is converged. When it
is added after it, the state is no longer self-consistent, and pyqula raises
an error. With an interaction given by `V=`, as in the next example, the
default is `nk=10`.

An onsite Hubbard $U$ has a too short range to bind a Wannier-Mott exciton
in two dimensions, so a realistic calculation needs a long-range
interaction. `bsetk.interaction.density_interaction` builds a
density-density interaction with the same parameters as the mean-field
calculation (`U`, `V1`, `V2`, `V3`, or a function `Vr` of the two
positions), and it is given to every exciton method with `V=`. The function
`Vr` is also evaluated for a site with itself. As in the mean-field
calculation, the value $V_r(0)$ is then an onsite Hubbard $U=V_r(0)$. In a
spinless Hamiltonian it has no effect. A tail between different sites only
is therefore zero at $r=0$. Here it is a Coulomb tail
$V(r)=0.8/\sqrt{r^2+0.25}$ between different sites, on a gapped honeycomb
lattice:

```python
import numpy as np
from pyqula.bsetk.interaction import density_interaction
h2 = g.get_hamiltonian()
h2.add_sublattice_imbalance(1.0) # a gapped semiconductor
W = density_interaction(h2,Vr=lambda r1,r2: 0. if np.allclose(r1,r2) else 0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25)) # Coulomb tail
bse = h2.get_bse(V=W,nk=21)
print(bse.get_energies()[0], bse.get_binding_energies()[0]) # lowest exciton, and how far below the gap
```

The binding energy is the lowest free electron-hole transition on the mesh
minus the exciton energy, so a positive value means a bound exciton. With
the Coulomb tail the lowest exciton separates from the band edge.

![Left: exciton levels and free electron-hole pair levels of the gapped honeycomb lattice with a Coulomb tail. Right: weight of the lowest exciton over the Brillouin zone.](img/excitons_bse.png#only-light)
![Left: exciton levels and free electron-hole pair levels of the gapped honeycomb lattice with a Coulomb tail. Right: weight of the lowest exciton over the Brillouin zone.](img/excitons_bse-dark.png#only-dark)

The figure is for the second snippet, with the Coulomb tail. On the left,
each line is one energy and its height the number of states there. With
`nk=21` the mesh contains K and K', because 21 is a multiple of 3, so the
lowest free pair is at the true gap $2t$, with eight states: K and K', times four
spin states. The next free pairs are at $2.087t$ (48 states) and $2.207t$ (24
states). The lowest exciton is at $1.8445t$, so its binding energy is
$0.1555t$. It has eight states, two valleys times four spin states. The next
excitons are at $2.015t$ (eight states), $2.016t$ (one state) and $2.058t$
(three states), already above the gap. On the right is the weight
$\sum_{vc}|A_{vc}(k)|^2$ of the lowest exciton on the k-mesh, averaged over
its eight states, with $k_1,k_2$ in units of the reciprocal lattice vectors.
The weight is a peak at K and K', where the gap is smallest, and it falls to
almost zero within three or four points of the mesh. The binding energy is
converged: it is $0.1558t$ with `nk=18`, and the
[Large k-meshes](#large-k-meshes) section below finds $0.1553t$ on meshes up
to 30x30 in the Tamm-Dancoff approximation. A coarse mesh such as `nk=8`,
which does not contain K, gives $0.309t$, measured from its own band edge
at $2.165t$. The calculation takes about a minute.

??? example "Code of this figure (documentation/figures/excitons_bse.py)"

    ```python
    --8<-- "excitons_bse.py"
    ```

- `h.get_exciton_energies()`: the exciton energies.
- `h.get_exciton_binding_energies()`: the binding energies (positive means
  bound).
- `h.get_exciton_states()`: the energies and the amplitudes $A_{vc}(k)$.
- `h.get_excitonic_optical_conductivity()`, `h.get_excitonic_shg_conductivity()`:
  the optical absorption and the second harmonic with the excitons, see
  [Excitonic effects](#excitonic-effects).
- `h.get_bse()`: the solved problem; its `pairs` attribute gives the k-point
  and the two bands of each pair, to resolve the amplitudes in momentum or
  by band.
- `Q=[qx,qy,qz]`: excitons with finite center-of-mass momentum.
- `nv`, `nc`: keep only the `nv` highest valence and the `nc` lowest
  conduction bands.
- `kernel`: `"full"` (default) uses both terms; `"direct"` only the
  attraction, so no singlet-triplet splitting; `"exchange"` only the
  exchange, which is exactly the RPA; `"none"` no interaction, so the
  energies are the free transitions.
- `tda=True`: the Tamm-Dancoff approximation, which keeps only the
  absorption pairs. The matrix is four times smaller and Hermitian, and it
  is a good approximation at weak coupling.

The Hamiltonian is spinful, so the spin is part of the orbital index, and
singlet and triplet excitons come from the same calculation. In a system
with spin-rotation symmetry each free electron-hole transition is four times
degenerate in spin. The full kernel can split it into a triplet, three times
degenerate, and a singlet; neither of the two terms alone gives this 3+1
pattern. Not every level splits, and the singlet is not always the higher
one. For the gapped honeycomb lattice with the Coulomb tail above, the
lowest exciton stays eight times degenerate at $1.8445t$, two valleys times
four spin states. The 3+1 pattern appears higher up, with a singlet at
$2.016t$ below a triplet at $2.058t$. With only an onsite term,
`density_interaction(h2,U=1.0)` at `nk=6`, the singlet is above the triplet,
at $2.917t$ against $2.704t$.

The mean field can also have an exchange
$J\,\vec S_i\cdot\vec S_j$ between the spins, from `J1`, `J2` or `J3`
(see [Exchange interactions](exchange.md)). Its $z$ part is a
density-density interaction between spin-orbitals, and its $x$ and $y$ parts
flip the spins. With `V=None` the kernel contains the three parts. So with
`kernel="full"` and without spin-orbit coupling, the energies do not depend
on the direction of the magnetization. In a magnetic state the magnons and
the excitons come out together (see [Magnons](magnons.md)).

With `kernel="full"` and without spin-orbit coupling, a magnetic state has its
Goldstone mode, a magnon, at zero energy for $\mathbf Q=0$. In an
antiferromagnet this needs the full equation, `tda=False`, which is the
default. There the zero mode mixes the absorption and the emission pairs, and
`tda=True` drops the emission pairs. For the honeycomb lattice with `U=5`,
`J1=0.4` and `nk=4` the mode is at zero with `tda=False`,
and at $1.26t$ with `tda=True`. So use `tda=False` for the magnons of an
antiferromagnet, which leaves out the solvers for
[Large k-meshes](#large-k-meshes). In a fully polarized ferromagnet the mode
stays at zero also with `tda=True`.

With `tda=False` you get one energy per electron-hole pair, the modes at zero
included. In an antiferromagnet a mode at zero comes out as a small number,
about the square root of the tolerance of the mean field, and it can be
imaginary. A negative energy, or an imaginary part that stays when the
tolerance is smaller, means that the mean field is unstable.
`h.get_goldstone_residual()` checks the zero mode directly.

With an exchange in the mean field, `screening=` and `solver="qtt"` are
refused, since they take only a density-density interaction, which you can
give with `V=`. A matrix given with `V=` is always a density-density
interaction.

The reference state must have a gap: a metal has no well-defined
electron-hole pairs, and it is refused. The gap is checked at $\mathbf k$ and
at $\mathbf k+\mathbf Q$. The excitons use the occupations of $T=0$. So a mean
field converged at a temperature `T` that is not small against the gap is
refused, and you have to converge it at a lower `T`. Nambu (BdG) Hamiltonians
are refused too. The problem has $N_{\rm pair} = n_v n_c N$ pairs and a dense
matrix of size $2N_{\rm pair}$, so the k-mesh sets the cost. A calculation that needs
more memory than `max_memory` (default 2 GB) is refused before it starts.

See
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/17_excitons_bse.ipynb`
for an executed notebook.

### Large k-meshes

The k-mesh that an exciton needs depends on how strongly it is bound. A
strongly bound exciton is small in real space, so it is spread over the
Brillouin zone, and a coarse mesh is enough. A weakly bound Wannier-Mott
exciton is large in real space, so its amplitude $A(k)$ is a sharp peak at
the band edge, and only a fine mesh resolves it. `solver=` chooses how to
reach a fine mesh:

```python
import numpy as np
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian()
h.add_sublattice_imbalance(1.0) # a gapped semiconductor
W = density_interaction(h,Vr=lambda r1,r2: 0. if np.allclose(r1,r2) else 0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25))
h.get_bse(V=W,nk=1024,tda=True,solver="iterative",neig=4)
h.get_bse(V=W,nk=65536,tda=True,solver="qtt",neig=1)
```

- `solver="dense"` (default): the whole exciton spectrum. The only one that
  works without the Tamm-Dancoff approximation. Good up to a few thousand
  pairs.
- `solver="iterative"`: the same energies on much finer meshes, but only the
  `neig` lowest excitons.
- `solver="qtt"`: for the very fine meshes of a weakly bound exciton. Only
  the lowest exciton.

`"iterative"` and `"qtt"` need `tda=True`, which is accurate for the weakly
coupled systems where bound excitons appear. `"qtt"` works best on a fine
mesh with few bands, which is the case of a Wannier-Mott exciton, and it is
the best choice in 1D. In 2D use it on a primitive cell with small `nv` and
`nc`; on a supercell, `"iterative"` is better. It needs `nk` to be a power of
two, and it cannot take an RPA-screened interaction directly; give it one
with `ScreenedInteraction.get_dict()`.

See `examples/1d/exciton_qtt/main.py` and `examples/2d/exciton_qtt/main.py`
for runnable comparisons of the three solvers, the second one plotting
$|A(k)|^2$ over the Brillouin zone, and `examples/2d/excitons_bse/main.py`
for the lowest exciton of a gapped honeycomb lattice as the Coulomb tail
grows. See
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/20_bse_matrix_free_qtt.ipynb`
for an executed notebook.

![Left: binding energy of the lowest exciton of the gapped honeycomb lattice against the k-mesh. Right: weight of the lowest exciton over the Brillouin zone on the 30x30 mesh.](img/excitons_largek.png#only-light)
![Left: binding energy of the lowest exciton of the gapped honeycomb lattice against the k-mesh. Right: weight of the lowest exciton over the Brillouin zone on the 30x30 mesh.](img/excitons_largek-dark.png#only-dark)

The figure uses the first solver of the snippet, `solver="iterative"`, on
meshes from 6x6 to 30x30 instead of `nk=1024`, so that it runs in about
three minutes. Every mesh is a multiple of 3, so it contains K and K', the
lowest free pair is at the true gap $2t$, and the binding energy is measured
from it. On the left, the binding energy is $0.270t$ on the 6x6 mesh,
$0.162t$ on 12x12 and $0.1553t$ on 30x30. From 21x21 on it changes by
less than $10^{-4}t$. On a coarse mesh the attraction is sampled on too few
points, and the binding is overestimated. On the right is the weight
$\sum_{vc}|A_{vc}(k)|^2$ of the lowest exciton on the 30x30 mesh, averaged
over the four states that the solver returns. It is a peak at K and K', the
same in the two valleys, and it is close to zero at about $0.15$ reciprocal
lattice vectors from them, four or five points of the mesh. This exciton is
strongly bound, so about 20x20 is enough. A weakly bound exciton has a
narrower peak, and it needs the much finer meshes of the snippet.

??? example "Code of this figure (documentation/figures/excitons_largek.py)"

    ```python
    --8<-- "excitons_largek.py"
    ```

### Exciton band structure

An exciton moves through the crystal with center-of-mass momentum $Q$, so it
has its own dispersion $E_X(Q)$, the exciton band structure. It is not the
difference of two band energies, because the electron-hole interaction
changes it. Its curvature gives the effective mass of the exciton, and a flat
exciton band means a strongly bound, compact exciton. `h.get_exciton_bands()`
solves one BSE for each $Q$ on a path, and returns the result in the same
form as `h.get_bands()`:

```python
# h2 and W as in the section above
import numpy as np
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
g = geometry.honeycomb_lattice()
h2 = g.get_hamiltonian()
h2.add_sublattice_imbalance(1.0) # a gapped semiconductor
W = density_interaction(h2,Vr=lambda r1,r2: 0. if np.allclose(r1,r2) else 0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25))
# nv=nc=2 keeps both members of each spin-degenerate pair
opts = dict(V=W,nq=20,nk=8,nv=2,nc=2,n=4)
qs,es = h2.get_exciton_bands(**opts) # the four lowest excitons along the path
qs0,es0 = h2.get_exciton_bands(kernel="none",**opts) # the bare continuum
```

`qs` is the index of the q-point along the path and `es` the exciton energy,
both flat arrays for a scatter plot. `n` keeps the `n` lowest excitons at
each q-point, and the other arguments go to `h.get_bse()`. `qpath` takes the
same input as in `h.get_bands()`, and $Q$ does not have to be on the k-mesh.
The second call, with `kernel="none"`, gives the bottom of the free
electron-hole continuum. The exciton band runs below this continuum along the
whole path, and the distance between them is the binding energy at each $Q$.
If the mean-field state is unstable at some $Q$, `es` is complex there. Each
q-point is one full BSE, so small `nv`, `nc` and `tda=True` make a long path
affordable.

The window `nv`, `nc` must not cut a degenerate pair of bands in half. In a
spinful Hamiltonian without spin-orbit coupling or magnetic order, every
band is two times degenerate. With `nv=1` the calculation keeps an arbitrary
state of the pair, and the exciton energies become arbitrary too: in a
time-reversal symmetric model $E_X(Q)$ is then not even in $Q$. pyqula gives
a warning in this case. Use even `nv` and `nc` for a spin-degenerate
Hamiltonian.

![Exciton band structure of the gapped honeycomb lattice along the q-path, below the lowest free electron-hole pairs.](img/excitons_bands.png#only-light)
![Exciton band structure of the gapped honeycomb lattice along the q-path, below the lowest free electron-hole pairs.](img/excitons_bands-dark.png#only-dark)

The default path goes from $\Gamma$ through K', M and K, and it ends one step
before the next $\Gamma$. The excitons (blue) are below the free pairs (gray) at every $Q$.
At $\Gamma$ the lowest exciton is at $1.856t$ and the lowest free pair at
$2.165t$; at M they are at $2.42t$ and $2.83t$. So the binding energy is
between $0.3t$ and $0.4t$ along the whole path. Near K and K' the exciton
band has a second minimum, $1.864t$, almost as low as at $\Gamma$: this is
the exciton made of an electron in one valley and a hole in the other.
Each blue point is close to a second one, the members of the spin
multiplets.

??? example "Code of this figure (documentation/figures/excitons_bands.py)"

    ```python
    --8<-- "excitons_bands.py"
    ```

See `examples/2d/exciton_bands/main.py` for a runnable script, with the
exciton band of a gapped honeycomb lattice below its electron-hole
continuum.

### Chern number of an exciton band

We will now see how to compute the Chern number of an exciton band, with
`h.get_exciton_chern()`. The exciton at momentum $\mathbf Q$ is a sum of
electron-hole pairs, an electron in the empty band $c$ at $\mathbf k+\mathbf Q$
and a hole in the occupied band $v$ at $\mathbf k$, with the amplitudes
$A_{vc}(\mathbf k)$. As for a magnon in
[Magnons](magnons.md#chern-number-of-a-magnon-band),
we write it in the orbitals,

$$
\Phi_{\mathbf Q}(\mathbf k;\alpha,\beta)=\sum_{vc}A_{vc}(\mathbf k)\,
u_{c,\mathbf k+\mathbf Q}(\alpha)\,u^*_{v,\mathbf k}(\beta) ,
$$

with $u_{n,\mathbf k}(\alpha)$ the Bloch state of band $n$ on the orbital
$\alpha$. This state does not depend on the phases of the Bloch states, so it
plays the role of a Bloch state for the exciton. The Chern number is the sum
of its Berry fluxes through the plaquettes of a mesh of $\mathbf Q$, over
$2\pi$, with the sign of `h.get_chern()`. Here the position of the exciton is
the one of its electron. The Chern number does not depend on this choice,
the flux of a single plaquette does.

The simplest exciton with a Chern number is a Frenkel exciton, an excitation
that hops from molecule to molecule. We take the kagome lattice and keep only
the hoppings inside the up triangles, so each triangle is a molecule with
three levels, with a flux $\phi=0.3$ through it. The lowest level is filled.
A density interaction $V_1=1$ between neighbors binds the electron and the
hole on one molecule, and moves the bound pair to the next molecules:

```python
import numpy as np
from pyqula import geometry
from pyqula.multihopping import MultiHopping
from pyqula.bsetk.interaction import density_interaction
phi = 0.3 # flux through each up triangle
H = np.zeros((3,3),dtype=np.complex128) # one up triangle, a molecule
for (i,j) in [(0,1),(1,2),(2,0)]:
    H[j,i] = -np.exp(1j*phi/3.) # hopping with a Peierls phase
    H[i,j] = np.conj(H[j,i])
H += 0.5*np.identity(3) # one level below the Fermi energy, two above
g = geometry.kagome_lattice()
h = g.get_hamiltonian(has_spin=False)
h.set_multihopping(MultiHopping({(0,0,0):H})) # only the hopping in the cell
W = density_interaction(h,V1=1.0) # density interaction between neighbors
c = h.get_exciton_chern(bands=[0],nq=8,V=W,nk=6,tda=True) # lowest exciton
```

The levels of the molecule are $-1.49t$, $1.32t$ and $1.67t$, and `c` is
$-1$ for the lowest exciton band. It is the same at `nq=6` with `nk=4` and
`nk=6`, at `nq=12`, and with the full Bethe-Salpeter equation, `tda=False`.
The opposite flux gives $+1$. With no flux the molecule has time-reversal
symmetry, the two lowest excitons touch at $\mathbf Q=0$, and the method
raises `ValueError`, since the lowest band is not separated from the next
one. `full_output=True` returns the record of `h.get_magnon_chern()`: here
the band goes from $1.48t$ to $1.81t$, `gap` is $0.35t$, the distance to the
next exciton, and `bound` is $1.00t$, the distance below the lowest
electron-hole transition. The conditions on the integer are the ones of the
magnon band: a band isolated over the zone and bound, converged in `nk` and
`nq`, and a stable mean-field state.

![Energy and Berry curvature of the lowest Frenkel exciton of the kagome lattice with a flux, over the Brillouin zone, on a mesh of 12 by 12 points.](img/excitons_chern.png#only-light)
![Energy and Berry curvature of the lowest Frenkel exciton of the kagome lattice with a flux, over the Brillouin zone, on a mesh of 12 by 12 points.](img/excitons_chern-dark.png#only-dark)

The figure takes `nq=12` and reads the energies and the fluxes of the
record. The exciton band goes from $1.48t$ at $\Gamma$, the corners of the
map, to $1.82t$, and it has a second minimum around $(2/3,1/3)$. The Berry
curvature is negative in a broad region around $\Gamma$, at the corners and
along the edges of the map, and weakly positive around $(2/3,1/3)$. The
total is $C=-1$, as on the coarser mesh of the snippet, and the largest
flux of a plaquette is $0.20$, far below $\pi$.

??? example "Code of this figure (documentation/figures/excitons_chern.py)"

    ```python
    --8<-- "excitons_chern.py"
    ```

Each point of the mesh is one dense Bethe-Salpeter calculation, so the cost
grows as `nq` squared. Only the dense solver is built for this, and
`solver="iterative"` and `solver="qtt"` raise `NotImplementedError`. The
keywords are `bands`, `nq`, `shift` and `full_output`, as in
`h.get_magnon_chern()`, and `V`, `nk`, `nv`, `nc`, `kernel` and `tda`, as in
`h.get_bse()`. See `examples/2d/exciton_chern/main.py` for a runnable script,
and
`jupyter-notebooks/functionalities/topological_characterization/15_magnon_exciton_chern.ipynb`
for an executed notebook.

### Exciton spectral functions

We will now see how to compute the exciton bands as a spectral function, in
the same way as `h.get_kdos_bands()` does it for electrons. `h.get_exciton_bands()`
diagonalizes the whole BSE matrix at each $\mathbf Q$, so the k-mesh has to
stay small. For a map over $(\mathbf Q,\omega)$ we do not need every
eigenvector. We need the exciton spectral function

$$
A(\mathbf Q,\omega) = -\frac{1}{\pi N}\,\text{Im}\,\text{Tr}
\left[ O\,(\omega + i\delta - H_{\mathbf Q})^{-1} \right] ,
$$

where $H_{\mathbf Q}$ is the BSE matrix at center-of-mass momentum
$\mathbf Q$ in the Tamm-Dancoff approximation, $N$ is the number of
k-points, $\delta$ the broadening and $O$ an optional operator. Without an
operator, $A$ is the exciton density of states, the number of excitons per
unit cell and per energy, and it integrates to $n_v n_c$. pyqula computes
it with a Chebyshev expansion, as in [the KPM page](kpm.md), so the BSE
matrix is never built nor diagonalized. The trace is taken with `ntries`
random vectors.

The operator acts on the electron or on the hole of each pair. For a
projector on a set of atoms, $A$ is weighted by the probability that the
electron (`particle="electron"`) or the hole (`particle="hole"`) of the
exciton sits on those atoms. Every operator of `h.get_bands(operator=...)`
can be used, for example `"sublatticeA"` or `"Sz"`. The projections on all
the atoms add up to the total.

The second quantity is the excitonic dynamical structure factor

$$
S(\mathbf Q,\omega) = -\frac{1}{\pi N}\,\text{Im}\,
\langle \rho_{\mathbf Q}|(\omega + i\delta - H_{\mathbf Q})^{-1}
|\rho_{\mathbf Q}\rangle ,
$$

where $|\rho_{\mathbf Q}\rangle$ is the density fluctuation at momentum
$\mathbf Q$, written in the basis of electron-hole pairs. This is what
momentum-resolved electron energy loss spectroscopy (EELS) and inelastic
x-ray scattering measure. An exciton that does not couple to the density
is dark, and it does not appear in $S$.

```python
# h2 and W as in the section above
import numpy as np
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
g = geometry.honeycomb_lattice()
h2 = g.get_hamiltonian()
h2.add_sublattice_imbalance(1.0) # a gapped semiconductor
W = density_interaction(h2,Vr=lambda r1,r2: 0. if np.allclose(r1,r2) else 0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25))
ws = np.linspace(1.7,3.0,300) # energy grid
opts = dict(V=W,nq=20,nk=18,nv=2,nc=2,energies=ws,delta=0.05)
qs,es,ds = h2.get_exciton_kdos_bands(**opts) # exciton density of states
qs,es,da = h2.get_exciton_kdos_bands(operator="sublatticeA",**opts) # electron on A
qs,es,ss = h2.get_exciton_structure_factor(**opts) # what EELS measures
```

This takes a few minutes on one core; with `nk=12` and `delta=0.1` it is
faster, but the continuum splits into lines. The three arrays are flat, as
in `h.get_kdos_bands()`: `qs` is the index of
the q-point along the path, `es` the energy and `ds` the spectral weight.
The ratio `da/ds` is the probability that the electron sits on sublattice
A. At the bottom of the exciton band, $\omega=1.86t$, it is 0.95 at
$\Gamma$ and at K, and the hole sits on sublattice B with the same
probability, because the conduction band lives on A and the valence band
on B. In the continuum, at $\omega=2.8t$, it goes down to 0.85.

- `nk`: the k-mesh. The continuum is a smooth band only when `delta` is
  larger than its level spacing on the mesh, otherwise it splits into lines.
- `delta`: the broadening, $0.05\,t$ by default with $t$ the largest hopping. The
  cost grows as one over `delta`.
- `ntries`: the number of random vectors of the trace, 20 by default. The
  noise goes down as one over the square root of `ntries`, and with `ntries`
  at least the number of pairs the trace is exact.
- `energies`: the energy grid, by default 200 points over the whole
  spectrum along the path. The default builds the BSE at every q-point two
  times, so give the grid when you know the energy window.
- `operator`, `particle`: the projection, only in
  `h.get_exciton_kdos_bands()`.
- `method="dense"`: the same quantities from the full diagonalization, as a
  reference on a small mesh.

Both functions use the Tamm-Dancoff approximation, while
`h.get_exciton_bands()` solves the full BSE by default. The two agree at weak
coupling, which is the regime of bound excitons.

![Exciton density of states and structure factor of the gapped honeycomb lattice along the q-path.](img/excitons_spectral.png#only-light)
![Exciton density of states and structure factor of the gapped honeycomb lattice along the q-path.](img/excitons_spectral-dark.png#only-dark)

The figure uses `nq=40` for a smoother map, and a square-root color scale,
because the continuum holds most of the states. In the density of states
(left), the lower edge is the exciton band of the previous figure: $1.85t$
at $\Gamma$ and $1.86t$ at K and K'. Above it, from about $2.2t$, the
continuum starts. The structure factor (right) goes to zero at $\Gamma$,
since a uniform density change creates no electron-hole pair between two
bands. Away from $\Gamma$, the bound exciton is the bright line that rises
to $2.2t$ on the way to K and K', where it enters the continuum.

??? example "Code of this figure (documentation/figures/excitons_spectral.py)"

    ```python
    --8<-- "excitons_spectral.py"
    ```

See `examples/2d/exciton_kdos_bands/main.py` for a runnable script with the
projected map.

### The screened interaction

So far the interaction in the kernel is the bare one. But an electron and a
hole in a solid do not feel the bare interaction: the other electrons move
around them and screen it. The mean-field calculation gives the bands
$\epsilon_{nk}$ and the coefficients $C^{n,k}_a$ on a k-mesh, so the static
RPA screening can be computed from them. The bare polarizability is

$$\chi^0_{ab}(q) = \frac{1}{N}\sum_k \sum_{n,m} (f_{nk}-f_{m,k+q})\,
\frac{\rho^{nm}_a(k,q)\, \rho^{nm*}_b(k,q)}{\epsilon_{nk}-\epsilon_{m,k+q}},
\qquad \rho^{nm}_a(k,q) = C^{n,k*}_a C^{m,k+q}_a ,$$

where $f$ is the occupation and $a,b$ run over the spin-orbitals of the unit
cell. The dielectric function and the screened interaction are

$$\varepsilon(q) = 1 - v(q)\chi^0(q), \qquad W(q) = \varepsilon^{-1}(q)\, v(q),$$

with $v(q)$ the bare interaction. `screening="rpa"` puts $W$ in the direct
term:

```python
import numpy as np
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction

h = geometry.honeycomb_lattice().get_hamiltonian()
h.add_sublattice_imbalance(1.0) # a gapped semiconductor

# a BARE interaction: an onsite term plus a soft-cutoff Coulomb tail
coulomb = lambda r1,r2: 0. if np.allclose(r1,r2) else 0.6/np.sqrt((r1-r2).dot(r1-r2)+0.25)
V = density_interaction(h,U=1.0,Vr=coulomb)

bare = h.get_bse(V=V,nk=8) # time-dependent Hartree-Fock
screened = h.get_bse(V=V,nk=8,screening="rpa") # GW-BSE style
```

Compare the binding energies of `bare` and `screened`. With screening the
binding is weaker, and the exciton is closer to the band edge, because the
other electrons partly cancel the attraction between the electron and the
hole.

The exchange term keeps the bare interaction for any `screening`. This is
the usual GW-BSE choice: screening the exchange term too would count the
same polarization bubbles twice. So `kernel="exchange"` does not change with
`screening`, and pyqula gives a warning if both are set.

Do not screen a fitted Hubbard $U$. A $U$ chosen to describe a material is
already a screened interaction, and screening it again makes it too weak.
Screening is for a bare interaction: a Coulomb tail from
`density_interaction(Vr=...)`, or bare `V1`, `V2`, `V3`. The dangerous case
is the default `V=h.V` of a Hubbard calculation.

`screening="crpa"` is the constrained RPA
([arXiv:0710.4013](https://arxiv.org/abs/0710.4013)): the transitions inside
the `nv`, `nc` window are left out of the polarizability. Use it when the
bands of the window are a downfolded model that will be solved exactly
later. It screens less than the full RPA. It needs a real subset of the
bands: with the default `nv=nc=None` the window is the whole spectrum,
nothing is left to screen, and the call is refused.

The screened interaction is also available alone, as a `ScreenedInteraction`:

```python
W = h.get_screened_interaction(V=V,nk=8)
print(W.epsmin) # smallest dielectric eigenvalue over the mesh
Wq = W.at(W.qs[3]) # the screened interaction at one q-point
d = W.get_dict() # ... and back in real space, usable at any q
```

$W(q)$ exists only on the q-points of the mesh where it was computed, which
are the ones the kernel needs; asking for another $q$ raises an error.
`W.get_dict()` gives $W$ in real space, which can be evaluated at any $q$
and used to see how far the screened interaction reaches.
`nkW` sets a finer mesh for the screening than for the exciton, and must be
an integer multiple of `nk`.

![Left: exciton levels with the bare and with the screened interaction. Right: bare and screened interaction between opposite spins against distance.](img/excitons_screening.png#only-light)
![Left: exciton levels with the bare and with the screened interaction. Right: bare and screened interaction between opposite spins against distance.](img/excitons_screening-dark.png#only-dark)

The figure uses the two snippets above. On the left, the lowest exciton
moves up from $1.943t$ to $1.959t$ with screening, so the binding energy
goes from $0.221t$ to $0.205t$. The higher excitons hardly move. On the
right we take the interaction between opposite spins from `V` and from
`W.get_dict()`, against the distance between the two sites; the
first-neighbor distance is 1. The onsite term goes from $1.0$ to $0.94$,
the first-neighbor term from $0.537$ to $0.50$, and the reduction becomes
smaller at larger distance. So the screening is weak, a few percent,
because the gap is large. `W.epsmin` is $0.90$, below 1: along one
direction the interaction becomes a little stronger, the case explained
at the end of this section. The tail of `V` stops at distance 5, and $W$
from an 8x8 mesh repeats every 8 unit cells, so we do not plot it further.

??? example "Code of this figure (documentation/figures/excitons_screening.py)"

    ```python
    --8<-- "excitons_screening.py"
    ```

Screening acts on the charge. The total density polarizes the medium, and the
induced charge acts back on the total density. So with `channel="charge"`
(default) the dielectric matrix is built on the sites,

$$\varepsilon_{ij}(q) = \delta_{ij} - \sum_k v^c_{ik}(q)\,\chi^c_{kj}(q), \qquad
\chi^c_{ij} = \sum_{\sigma\sigma'}\chi^0_{(i\sigma)(j\sigma')}, \qquad
v^c_{ij} = \tfrac{1}{4}\sum_{\sigma\sigma'} v_{(i\sigma)(j\sigma')},$$

and the correction, which does not depend on spin, is added to the bare
interaction,

$$W_{(i\sigma)(j\sigma')} = v_{(i\sigma)(j\sigma')} + \left[v^c \chi\, v^c\right]_{ij},
\qquad \chi = \chi^c(1-v^c\chi^c)^{-1}.$$

Note one convention: between two sites $v^c_{ij}=V_{ij}$, but on the same
site $v^c_{ii}=U/2$ and not $U$, because a Hubbard term couples only opposite
spins, so only half of the density of a site acts on an electron there.

In the charge channel, spin-rotation symmetry is kept exactly. The other
choice, `channel="orbital"`, uses $W=\varepsilon^{-1}v$ on the full
spin-orbital matrix. It screens charge and spin with the same kernel, so it
breaks spin-rotation symmetry, and an exciton multiplet that should be
degenerate splits. Use the default. For a spinless Hamiltonian the two are
the same.

Screening does not always make the interaction weaker. It does when the
charge interaction $v^c(q)$ is positive definite at every $q$, as a
physical repulsion is: the static charge response is negative, so
$\varepsilon = 1 - v^c\chi^c$ only reduces it. Without an onsite term, the
interaction matrix has zero trace and has negative eigenvalues, and along
them screening makes the interaction stronger. So include a realistic $U$.
$U>0$ is not enough: the eigenvalues of $v^c(q)$ are $U/2$ plus those of the
Fourier transform of the intersite interaction, which averages to zero over
the Brillouin zone and so is negative somewhere. For example, on the square
lattice a first-neighbor $V_1$ gives $U/2-4V_1$ at the corner of the zone,
and $U/2$ has to be larger than the most negative one.

If an eigenvalue of $\varepsilon(q)$ reaches zero, the RPA diverges. This is
a charge or spin instability of the mean-field state at this $q$, the same
condition $1-V\chi=0$ that `h.get_rpa_kernel_poles()` gives as a collective
mode (see [Collective modes](spin-response.md#collective-modes)), and the call raises
an error.

- `screening`: the interaction of the direct term. `None` for the bare one,
  `"rpa"` for the screened $W$, `"crpa"` for the constrained RPA.
- `channel`: where the dielectric matrix is built. Keep `"charge"`, which
  keeps spin-rotation symmetry.
- `nkW`: the k-mesh of the screening, an integer multiple of `nk`. Increase
  it when the screening needs more k-points than the exciton.

See `examples/2d/screened_bse/main.py` for a runnable script, and
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/21_screened_interaction.ipynb`
for an executed notebook.

## Excitonic effects

We will now see how the attraction between the electron and the hole
changes the optical response of an insulator. In a two-dimensional
semiconductor this attraction binds excitons below the gap, and both the
absorption and the second harmonic change. We solve the BSE at zero
momentum in the Tamm-Dancoff approximation, which gives the exciton energies
$E_n$ and their amplitudes $A^n_{vc}(\mathbf k)$ on the electron-hole pairs. The
dipole of exciton $n$ is

$$
R^a_{0n} = \sum_{vc\mathbf k} A^n_{vc}(\mathbf k)\, r^a_{vc}(\mathbf k),
$$

with $r^a_{vc}$ the interband dipole of the tight-binding model. The linear
susceptibility is a sum over excitons,

$$
\chi_{ab}(\omega) = \frac{q^2}{N_k V_{\rm cell}} \sum_n \left[
\frac{R^a_{0n} R^b_{n0}}{E_n-\omega} + \frac{R^b_{0n} R^a_{n0}}{E_n+\omega} \right],
\qquad \sigma_{ab} = -i\omega\chi_{ab},
$$

computed with `h.get_excitonic_optical_conductivity()`, so a bright
exciton is a peak in the absorption at $E_n$. The Hall part at zero
frequency, which is fixed by the Chern number, is taken from the bands, as
in [The Kubo formula](optical-conductivity.md#the-kubo-formula).

The second harmonic also needs the dipole between two excitons,
$R_{nm}=\langle n|\mathbf r|m\rangle$. It contains the derivative of the
exciton amplitude with respect to $\mathbf k$, so the exciton has to be
smooth on the k-mesh. With it, the susceptibility is a sum over pairs of
excitons (Ruan, Chan and Louie, arXiv:2310.09674),

$$
\chi_{abc} = \frac{q^3}{2N_kV_{\rm cell}} \sum_{nm} \left[
\frac{R^a_{0n}R^b_{nm}R^c_{m0}}{(2\omega-E_n)(\omega-E_m)}
+ \frac{R^b_{0n}R^c_{nm}R^a_{m0}}{(2\omega+E_m)(\omega+E_n)}
- \frac{R^c_{0n}R^a_{nm}R^b_{m0}}{(\omega-E_m)(\omega+E_n)}\right]
+ (b\leftrightarrow c),
$$

with $\omega\to\omega+i\eta$ in every frequency. It is computed with
`h.get_excitonic_shg_conductivity()` and `h.get_excitonic_shg_susceptibility()`.
The first term shows the two resonances of the second harmonic: an exciton
at $2\hbar\omega=E_n$ and an exciton at $\hbar\omega=E_m$. Without the
interaction, `kernel="none"`, the excitons are free electron-hole pairs,
and both functions give back the results without excitons of
[Optical conductivity](optical-conductivity.md).

We take the gapped honeycomb lattice with the Coulomb tail of
[Excitons and the Bethe-Salpeter equation](#excitons-and-the-bethe-salpeter-equation),
which binds an exciton at $1.845t$, below the gap
$2t$:

```python
import numpy as np
from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False) # spinless, one spin species
h.add_sublattice_imbalance(1.0) # gapped honeycomb lattice, gap 2t at K
W = density_interaction(h,Vr=lambda r1,r2: 0. if np.allclose(r1,r2) else 0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25)) # Coulomb tail
zero = {(0,0,0):np.zeros(h.intra.shape,dtype=np.complex128)} # no interaction

kw = dict(energies=np.linspace(0.,2.6,261),nk=30,delta=0.04)
(ws,s) = h.get_excitonic_optical_conductivity(V=W,component="xx",**kw)
(ws,s0) = h.get_excitonic_optical_conductivity(V=zero,kernel="none",component="xx",**kw)
(ws,chi) = h.get_excitonic_shg_susceptibility(V=W,components="xxx",**kw)
(ws,chi0) = h.get_excitonic_shg_susceptibility(V=zero,kernel="none",components="xxx",**kw)
```

![Left: optical absorption of the gapped honeycomb lattice with and without the electron-hole interaction. Right: second-harmonic susceptibility with and without the interaction.](img/optical_excitonic.png#only-light)
![Left: optical absorption of the gapped honeycomb lattice with and without the electron-hole interaction. Right: second-harmonic susceptibility with and without the interaction.](img/optical_excitonic-dark.png#only-dark)

On the left, without the interaction the absorption starts at the gap.
With it, the exciton at $1.845t$ is a peak of $6.9\,e^2/h$, below the gap.
On the right, the exciton gives two peaks in the second harmonic. The
first is at $\hbar\omega=0.92t$, half the exciton energy, where
$|\chi_{xxx}|$ is $0.24$ nm$^2$/V against $0.055$ nm$^2$/V without the
interaction. The second is at $\hbar\omega=1.84t$, the exciton energy itself.
Even the static value grows, from $0.018$ to $0.028$ nm$^2$/V. Here the
default units are used, a length unit of 1 Å and an energy unit of 1 eV.
Above the gap both curves oscillate: these are the separate k-points of
the $30\times30$ mesh, which does not resolve the broadening
$\eta=0.04t$ there.

??? example "Code of this figure (documentation/figures/optical_excitonic.py)"

    ```python
    --8<-- "optical_excitonic.py"
    ```

The keywords are those of `h.get_optical_conductivity()` (see
[The Kubo formula](optical-conductivity.md#the-kubo-formula)) and of
`h.get_shg_conductivity()` (see
[Second-harmonic generation](optical-conductivity.md#second-harmonic-generation)):
`energies`, `nk`, `delta`, `component` or `components`. The BSE adds the
interaction `V` (by default `h.V` from a mean field), `nv` and `nc` to keep
a window of bands, `kernel`, `screening` and `gauge`. A few things to keep
in mind:

- The default `nk=20` is a coarse mesh. Without interaction its error is 20 to
  30% of the maximum at the default `delta`, and about 5% at `nk=40`.
- The BSE is solved with all its excitons, so the cost grows as the cube of
  the number of electron-hole pairs, $N_k$ times the number of valence
  and conduction bands. A $30\times30$ mesh of a spinless two-band model
  (900 pairs) takes a few seconds. For spinful MoS$_2$ in the three-band
  model (eight pairs per k-point) it takes $3$ s on a $12\times12$ mesh,
  $23$ s on $18\times18$ and $2$ minutes on $24\times24$. A $30\times30$
  mesh needs about 3.3 GB, above the default limit of the BSE, which is
  raised with `max_memory=4`.
- For finer meshes use `method="kpm"`. Then the sums over excitons are
  done with a Chebyshev expansion of the BSE matrix at the complex energy
  $\hbar\omega+i\eta$, and the matrix is never diagonalized. The result
  is the same as with the default `method="dense"`, to $10^{-8}$ of its
  maximum. The cost grows only linearly with the number of pairs, and as
  $1/\eta$. It does not depend on the range of the interaction, and a
  screened interaction (`screening="rpa"`) works as well. For spinful
  MoS$_2$ with the interaction, 16 frequencies of one second-harmonic
  component take $0.3$ s on an $18\times18$ mesh and $3$ s on
  $60\times60$. A TMD tetralayer with every band takes less than a
  minute on $48\times48$.
- With `method="kpm"` the calculation also runs on a GPU. Call
  `gpu.set_gpu(True)` first (`from pyqula import gpu`). It runs in double
  precision. With `kpm_prec="single"` it is faster, and the result changes
  by up to $5\times10^{-5}$ of its maximum.
- Near a resonance the electron-hole pairs change over a momentum
  $\eta/v$, with $v$ the band velocity, and the second harmonic needs this
  change. So the broadening has to be at least $v\Delta k/2$, with
  $\Delta k$ the mesh spacing. For a three-band TMD tetralayer,
  $\eta=0.1$ eV on a $24\times24$ mesh is within 3% of the converged
  result without interaction, and $\eta=0.05$ eV needs a $48\times48$ mesh.
  The components that the symmetry forbids are zero on every mesh.
- Above the gap, keep all the conduction bands in `nc`. A narrow window
  misses transitions in the frequency range, and two close conduction
  bands at the edge of the window make the result jump from one k-point to
  the next.
- The excitons are in the Tamm-Dancoff approximation, which keeps only the
  absorption pairs. This is the usual choice and is accurate for bound
  excitons well below the gap.
- The band structure is used as it is. For a real material the gap
  should include the correction of a GW calculation. The simplest way is a
  scissor shift, `scissor=0.3`, which adds $0.3$ to the energy of every
  electron-hole pair and keeps the dipoles of the bands. So every exciton
  and every resonance moves up by $0.3$, and the binding energies do not
  change.

See `examples/2d/excitonic_optics/main.py` for a runnable script.
