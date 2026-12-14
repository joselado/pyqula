# Exchange interactions

The interactions of [Mean-field Hubbard models](mean-field.md) are of
density-density type: they couple the charge on one site to the charge on
another. In a magnet made of local moments the natural interaction is instead
an exchange coupling between the spins of two sites. In this page we treat it
at the mean-field level, alone or together with the density-density
interactions. What decides whether a self-consistent calculation converges,
and how to treat large systems, is in
[Convergence and large systems](mean-field-convergence.md).

## Spin-spin exchange

The exchange Hamiltonian is

$$
H_J = J_z\sum_{\langle ij\rangle} S^z_i S^z_j
+ J_x\sum_{\langle ij\rangle} S^x_i S^x_j
+ J_y\sum_{\langle ij\rangle} S^y_i S^y_j ,
\qquad
\vec S_i = \frac{1}{2}\sum_{ss'} c^\dagger_{i,s}\vec\sigma_{ss'}c_{i,s'} ,
$$

where $\vec S_i$ is the spin-1/2 operator of the electrons on site $i$,
$\vec\sigma$ are the Pauli matrices, and each bond $\langle ij\rangle$ is
counted once. $J>0$ is antiferromagnetic and $J<0$ is ferromagnetic. With
$S^z_i=(n_{i,\uparrow}-n_{i,\downarrow})/2$ we get

$$
S^z_i S^z_j = \tfrac14\left(
n_{i,\uparrow}n_{j,\uparrow} - n_{i,\uparrow}n_{j,\downarrow}
- n_{i,\downarrow}n_{j,\uparrow} + n_{i,\downarrow}n_{j,\downarrow}
\right),
$$

so $S^z_iS^z_j$ is a density-density interaction between spin-orbitals, and
it is decoupled in the same way as $U$ and $V_1$, with all the Hartree and
Fock terms. The $S^x_iS^x_j$ and $S^y_iS^y_j$ terms are the same after a
rotation of the spin axis.

The methods are

- `h.get_szsz_mean_field_hamiltonian()`: the $S^zS^z$ coupling only.
- `h.get_sxsx_mean_field_hamiltonian()`, `h.get_sysy_mean_field_hamiltonian()`:
  the same along $x$ and $y$.
- `h.get_exchange_mean_field_hamiltonian()`: different couplings along the
  three axes, an anisotropic exchange.
- `h.get_combined_mean_field_hamiltonian()`: exchange and density-density
  interactions together.

The couplings are `J1`, `J2`, `J3` for first, second and third neighbors, and
`Jr` for a general function of the two positions, in the same convention as
`V1`, `V2`, `V3` and `Vr`. Like `Vr`, `Jr` is evaluated on every pair of sites
up to `rcut`, including the pair of a site with itself. So a coupling meant
only for bonds must return zero at zero distance; a value $J_r(0)$ is an
onsite term $\frac{1}{2}J_r(0)\,\vec S_i\cdot\vec S_i$, which at the mean-field
level acts as a Hubbard $U=-\frac{3}{4}J_r(0)$. As for `Vr`, `Jr` must give
the same number from the two ends of a pair, so a modulation of the exchange
must have the period of the unit cell.

As an example, a ferromagnetic $S^zS^z$ coupling on a chain away from half
filling:

```python
from pyqula import geometry
g = geometry.chain() # a chain, prone to ferromagnetic order away from half filling
h = g.get_hamiltonian(has_spin=True)
h = h.get_szsz_mean_field_hamiltonian(J1=-2.0,filling=0.2,
                                       mf="ferroZ", # ferromagnetic Sz-Sz coupling
                                       nk=10,mix=0.3,maxiter=300)
m = h.get_magnetization() # uniform moment along z
```

The loop converges, and every site gets the same moment along $z$, which
`h.get_magnetization()` returns as one vector per site. But this moment is not
a converged ferromagnet. It is $-0.2$ with `nk=10`, $-0.1$ with `nk=20`,
$-0.05$ with `nk=40` and $-0.02$ with `nk=100`, so it scales as $2/n_k$: one
electron on the k-mesh flips its spin, and the moment goes to zero for a fine
mesh. So at $J_1=-2$ the chain is not a ferromagnet at the mean-field level. A
real ferromagnet needs a larger coupling and a stronger guess. With $J_1=-6$,
`nk=40` and a guess with an exchange field of 1 instead of the 0.1 of
`"ferroZ"`, the loop converges to a fully polarized state, with moment $-0.4$,
and its total energy is lower than the one of the unpolarized solution. On a
finer mesh, `nk=60` or `nk=100`, this state needs a small temperature,
`T=0.01`, for the reason given in
[Convergence](mean-field-convergence.md#convergence). With
the weak `"ferroZ"` guess the same $J_1=-6$ still gives $-0.05$, because the
unpolarized state is also a self-consistent solution. In both cases the
exchange field is found by the calculation, it is not added by hand with
`h.add_exchange()`.

### Anisotropic exchange

Different couplings along the three axes are given in one calculation with
`h.get_exchange_mean_field_hamiltonian()`, here $J_z=-1$ and $J_x=-0.5$ on
first neighbors:

```python
h = g.get_hamiltonian(has_spin=True)
h = h.get_exchange_mean_field_hamiltonian(J1z=-1.0,J1x=-0.5,
                                            filling=0.2,mf="ferroZ",
                                            nk=10,mix=0.3,maxiter=300)
```

As for $S^zS^z$ above, the moment of this chain is $-0.2$ with `nk=10` and
$-0.05$ with `nk=40`, so it scales as $2/n_k$ and is not a converged
ferromagnet.

### Exchange and density-density interactions together

A model with both charge and magnetic correlations needs density-density
interactions and exchange together. `h.get_combined_mean_field_hamiltonian()`
solves them in one self-consistent calculation. Its exchange keywords are

- `J1`, `J2`, `J3`, `Jr`: isotropic Heisenberg couplings
  $J(S^x_iS^x_j+S^y_iS^y_j+S^z_iS^z_j)$ on the first, second and third
  neighbors, and as a function of the positions.
- `J1x`, `J1y`, `J1z`: an anisotropy added to `J1` for first neighbors only,
  so the first-neighbor coupling along $z$ is $J_1+J_{1z}$.

All of them are zero by default, and `U`, `V1`, `V2`, `V3`, `Vr` are as in
[Mean-field Hubbard models](mean-field.md).

```python
h = g.get_hamiltonian(has_spin=True)
h = h.get_combined_mean_field_hamiltonian(U=5.0,J1=-1.0,
                                            filling=0.2,mf="ferroZ")
```

This snippet runs with the default `nk=8` and gives a moment of $-0.4$, the
fully polarized value at this filling. With `nk=40` it gives only $-0.05$,
again $2/n_k$, and with `nk=100` it gives $-0.4$ again. With $U=10$ or
$J_1=-3$ at `nk=40` the moment is also $-0.4$. So on this chain the result
jumps with the k-mesh, and the snippet shows how to call the method, not a
converged ordered state.

### Superconductivity from exchange

All the exchange methods also work on a Bogoliubov-de Gennes (BdG)
Hamiltonian, after `h.turn_nambu()` or `h.setup_nambu_spinor()`. Then the
exchange is decoupled in the normal and in the anomalous channels, as $U$ and
$V_1$ are. So exchange alone can give superconductivity. An antiferromagnetic
isotropic $J$, without any $U$ or $V$, can decouple into a singlet paired
state: this is the resonating-valence-bond mechanism of exchange-driven
superconductivity. A ferromagnetic $J$ does not do this and stays magnetic.
This paired state must be seeded: pass as `mf` a Hamiltonian with a small
pairing, for example with `h.add_swave(0.1)`. A random guess has little
overlap with it and usually goes back to zero pairing.

A state with both magnetic and superconducting order can come from an
exchange field together with an attractive $V_1$:

```python
h = g.get_hamiltonian(has_spin=True)
h.add_exchange([0.,0.,0.3])
h.turn_nambu()
h = h.get_combined_mean_field_hamiltonian(V1=-1.0,J1z=-0.3,
                                            filling=0.3,mf="random")
```

With the default `nk=8` this result is not converged in the k-mesh: the loop
converges, but the BdG bands have no gap. With `nk=20` and `nk=40` the gap is
0.16 and 0.14, and the moment is $-0.14$ and $-0.15$, so here a k-mesh of at
least `nk=20` gives a state with both magnetic and superconducting order.

With `return_total_energy=True` the method also returns the mean-field total
energy, with the double counting of both the normal and the pairing mean
field removed. Comparing this energy with the one of an unpaired solution of
the same interaction tells you which of the two is the ground state at the
mean-field level.

See the notebook `03_spin_spin_exchange.ipynb` in
`jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/` for
an executed version.
