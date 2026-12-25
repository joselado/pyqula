# Entanglement

In this page we compute the entanglement entropy of a region of a ground
state, with `h.get_entanglement_entropy()`, and its entanglement spectrum,
with `h.get_entanglement_spectrum()`.

## Entanglement entropy and entanglement spectrum

The ground state of a non-interacting or mean-field Hamiltonian is a Slater
determinant. For a Slater determinant, the reduced density matrix of a region
$A$ is the exponential of a single-particle operator, so it is fixed by the
correlations inside $A$ only. We compute the correlation matrix restricted to
the region,

$$
C_{ij} = \langle c_i^\dagger c_j\rangle, \qquad i,j \in A ,
$$

and diagonalize it. Its eigenvalues $\zeta_n$ are between 0 and 1, and they
give

$$
S = -\sum_n \left[ \zeta_n \ln \zeta_n + (1-\zeta_n)\ln(1-\zeta_n)\right],
\qquad
\xi_n = \ln\frac{1-\zeta_n}{\zeta_n} ,
$$

the entanglement entropy $S$ and the single-particle entanglement spectrum
$\xi_n$. An eigenvalue at 0 or 1 is a state fully outside or fully inside the
region, and it does not contribute to the entropy. An eigenvalue at $1/2$,
$\xi_n=0$, is a state shared equally between the region and the rest, and it
contributes the most, $\ln 2$. Only a matrix of the size of the region is
diagonalized, never the reduced density matrix itself, so large regions are
cheap.

The region is given as a list of site indices, a boolean mask, a function of
the position, or a fraction of the cells. Spin, sublattice and Nambu
components are orbitals of a site, so a region is always a set of sites. A
periodic Hamiltonian is first folded into a ring of `nsuper` unit cells, so
the region $A$ has two boundaries, not one. Its entropy is then twice the
entropy of a single cut. Keep this in mind when comparing with a formula
written for one boundary.

### The entanglement spectrum as a topological probe

In a two-dimensional system cut along one direction, the momentum
$k_\parallel$ parallel to the cut is still a good quantum number, and
$\xi_n(k_\parallel)$ is the Li-Haldane entanglement spectrum. For a Chern
insulator, it has branches that cross $\xi=0$ inside its gap, $2|C|$ of them:
$|C|$ chiral modes for each of the two boundaries. This is the same as the
edge spectrum of the model. For a trivial insulator, the entanglement
spectrum has a gap around $\xi=0$. This is a calculation of the bulk ground
state only: no ribbon and no open boundary is built, and the edge states are
read from the bulk.

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create a honeycomb lattice
h = g.get_hamiltonian(has_spin=False) # get the Hamiltonian
h.add_haldane(0.1) # Chern insulator, C = 1
print(h.get_chern(nk=20)) # 1.0

# Li-Haldane entanglement spectrum xi_n(k_par) across the BZ
(ks,xis) = h.get_entanglement_spectrum(nsuper=10,nk=101)

# entanglement entropy, per parallel unit cell, averaged over the BZ
print(h.get_entanglement_entropy(nsuper=10,nk=20))
```

`ks` are the `nk` parallel momenta across the Brillouin zone. `xis` has one
row per momentum and one column per orbital of the region, ten here (half of
a ring of ten cells, with two sites per cell). If you plot every column
against `ks`, you see the levels of the Chern insulator crossing $\xi=0$. The
same plot for the honeycomb lattice gapped by a sublattice imbalance shows a
spectrum that never comes close to zero. The entropy is given per parallel
unit cell, averaged over `nk` momenta, and it counts both boundaries of the
region.

![Li-Haldane entanglement spectrum of the Haldane model and of a trivial insulator, against the momentum parallel to the cut.](img/entanglement_spectrum.png#only-light)
![Li-Haldane entanglement spectrum of the Haldane model and of a trivial insulator, against the momentum parallel to the cut.](img/entanglement_spectrum-dark.png#only-dark)

On the left is the spectrum of the snippet. On the right is the same lattice
with a sublattice imbalance of $0.3$ instead of the Haldane coupling, a
trivial insulator. In the Chern insulator two levels cross $\xi=0$ at
$k_\parallel=1/2$, in opposite directions: one for each boundary of the
region, so $2|C|=2$ crossings. In the trivial insulator no level comes closer
to zero than $0.59$. The plot is cut at $\pm8$; the levels beyond are states
almost fully inside or fully outside the region, which do not contribute to
the entropy.

??? example "Code of this figure (documentation/figures/entanglement_spectrum.py)"

    ```python
    --8<-- "entanglement_spectrum.py"
    ```

In three dimensions the cut is a plane, and $\mathbf k_\parallel$ has two
components. For a topological insulator the entanglement spectrum has the
Dirac cones of its surface states. We take the diamond lattice with a
Kane-Mele spin-orbit coupling. Each site has four first neighbors, and we
make the hopping to one of them stronger, which gives a strong topological
insulator:

```python
from pyqula import geometry
g = geometry.diamond_lattice_minimal() # diamond lattice, two sites per cell
h = g.get_hamiltonian()
h.add_kane_mele(0.05) # spin-orbit coupling
m = h.intra.copy() ; m[0:2,2:4] *= 1.3 ; m[2:4,0:2] *= 1.3
h.intra = m # the bond inside of the cell is stronger
for k in [[0.,0.],[0.5,0.],[0.,0.5],[0.5,0.5]]:
    xi = h.get_entanglement_spectrum(kpar=k) # cut normal to a3
    print(k,abs(xi).min()) # zero at a Dirac point
```

The four momenta are the time-reversal-invariant ones of the surface. The
spectrum reaches $\xi=0$ only at $(1/2,1/2)$, with four levels, a Kramers
pair for each of the two boundaries. At the other three the lowest $|\xi|$ is
$2.96$ or larger. An odd number of such momenta is the signature of a strong
topological insulator, and ARPES measures the same Dirac cones at the
surface. In a weak topological insulator the number is even.

The pair `kpar` follows the lattice vectors other than `direction`, in
increasing order. Without `kpar`, `ks` has shape `(nk*nk,2)` and `xis` has one
row per momentum.

Keywords:

- `region`: the region $A$, in one of the four forms above. `None` takes half
  of the system. For a ring, half and any other fraction are rounded up to
  whole cells, so half of 11 cells is 6 cells.
- `nsuper`: number of unit cells of the ring, for a periodic Hamiltonian.
- `direction`: the lattice direction normal to the cut, by default the last
  periodic one.
- `kpar`: a single parallel momentum, a number in two dimensions and a pair
  in three. With `None`, the spectrum is swept and the entropy is averaged
  over `nk` momenta.
- `nk`: number of parallel momenta, along each direction of the boundary.
- `fermi`: the states with $E<$ `fermi` are occupied, zero by default.

### Remarks

For a Bogoliubov-de Gennes Hamiltonian, the correlation matrix includes the
anomalous correlations $\langle c_i c_j\rangle$, and the doubling of the Nambu
basis is divided out. `fermi` must stay at zero in this case, because the
chemical potential is already in the Hamiltonian.

The occupation is taken at zero temperature. A level exactly at the Fermi
energy makes the ground state degenerate, and then the entropy depends on
which state is chosen, so the call raises an error. On a ring this happens
for some values of `nsuper`, for example for a half-filled chain with
`nsuper` divisible by four. Changing the size of the ring by one solves it.

As a reference, the critical chain gives the conformal field theory result
with central charge $c=1$,

$$
S = \frac{c}{3}\ln\left[\frac{L}{\pi}\sin\frac{\pi l}{L}\right] ,
$$

for a region of $l$ cells in a ring of $L$ cells. A gapped two-dimensional
insulator follows the area law instead, the entropy proportional to the
length of the boundary.

See `examples/1d/entanglement_entropy_chain/main.py` (the central charge from
a fit of the entropy against the size of the region) and
`examples/2d/entanglement_spectrum_haldane/main.py` (the spectrum of the
Haldane model next to the one of a trivial insulator) for scripts that make
the plots, and
`jupyter-notebooks/functionalities/topological_characterization/12_entanglement.ipynb`.
