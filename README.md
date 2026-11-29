# SUMMARY #
pyqula is a **Py**thon library for **qu**antum **la**ttice tight-binding
models, in zero to three dimensions. With it we compute band structures,
spectral functions, self-consistent mean-field states, superconductivity,
topological invariants, response functions and quantum transport.

The user guide is at <https://joselado.github.io/pyqula/>. It has one page per
topic (Hamiltonians, spectral functions, superconductivity, mean field,
topology, response functions, transport, Wannierization, KPM, classical spin
and lattice-gas models), each with the formula, the physical meaning, runnable
code and computed figures, and a reference of the `Geometry` and `Hamiltonian`
methods and their arguments. The whole guide is also available as one
[PDF](https://joselado.github.io/pyqula/user_guide.pdf).


# INSTALLATION #
## With pip (release version) ##
```bash
pip install --upgrade pyqula
```

## Manual installation (most recent version) ##
To use the newest version, clone the GitHub repository

```bash
git clone https://github.com/joselado/pyqula
```

and add its `src` folder to the Python path of your script

```python
import sys
sys.path.append(PATH_TO_PYQULA+"/src")
```

## Optional dependencies ##
A few features need libraries that are not installed by default. They come
with these extras:
```bash
pip install pyqula[mpi]        # MPI-parallel routines (mpi4py)
pip install pyqula[dataframe]  # pandas-based data export
pip install pyqula[images]     # Pillow-based image export
pip install pyqula[all]        # all of the above
```

## Recommended library versions
pyqula needs at least these versions, and `pyproject.toml` enforces them:
- numpy >= 2.1
- scipy >= 1.13.1
- matplotlib >= 3.10.0
- numba >= 0.60.0
- multiprocess >= 0.70.19
- dill >= 0.4.1
- threadpoolctl >= 3.5.0
- jax >= 0.8.1


# Documentation #
`examples/` contains several hundred runnable scripts, ordered by dimension
(`0d/ 1d/ 2d/ 3d/`) and by topic (`transport/`, `embedding/`, `wannier/`,
`classicalspin/`, `latticegas/` and others).


# Tutorials #
These Jupyter notebooks are tutorials that use pyqula.

In this repository:
- [`jupyter-notebooks/`](jupyter-notebooks): eleven notebooks, step by step,
  from the lattice and its band structure to self-consistent calculations,
  Chern insulators, Jackiw-Rebbi solitons and the modes of a quantum dot
- [`jupyter-notebooks/functionalities/`](jupyter-notebooks/functionalities):
  one executed notebook for each entry of the FUNCTIONALITIES list below

From the ["Advanced Quantum Materials course at Aalto University 2025"](https://github.com/joselado/Advanced_Quantum_Materials_2025)
- [Electronic structure theory](https://github.com/joselado/Advanced_Quantum_Materials_2025/blob/main/jupyter-notebooks/session3.ipynb)
- [Topological band structure theory](https://github.com/joselado/Advanced_Quantum_Materials_2025/blob/main/jupyter-notebooks/session4.ipynb)
- [The Quantum Hall state](https://github.com/joselado/Advanced_Quantum_Materials_2025/blob/main/jupyter-notebooks/session5.ipynb)
- [Superconductivity and Majorana physics](https://github.com/joselado/Advanced_Quantum_Materials_2025/blob/main/jupyter-notebooks/session6.ipynb)
- [Interactions and magnetism](https://github.com/joselado/Advanced_Quantum_Materials_2025/blob/main/jupyter-notebooks/session7.ipynb)
- [Excitations and defects in quantum materials](https://github.com/joselado/Advanced_Quantum_Materials_2025/blob/main/jupyter-notebooks/session8.ipynb)


From the [Jyvaskyla Summer School 2022](https://github.com/joselado/jyvaskyla_summer_school_2022) 
- [Electronic structure](https://github.com/joselado/jyvaskyla_summer_school_2022/blob/main/sessions/session1.ipynb)
- [Superconductivity](https://github.com/joselado/jyvaskyla_summer_school_2022/blob/main/sessions/session2.ipynb)
- [Magnetism](https://github.com/joselado/jyvaskyla_summer_school_2022/blob/main/sessions/session3.ipynb)
- [Moire physics](https://github.com/joselado/jyvaskyla_summer_school_2022/blob/main/sessions/session4.ipynb)
- [Topological matter](https://github.com/joselado/jyvaskyla_summer_school_2022/blob/main/sessions/session5.ipynb)


# FUNCTIONALITIES #
## Single particle Hamiltonians ##
- Spinless, spinful and Nambu basis for orbitals [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/01_spinless_spinful_nambu_basis.ipynb)
- Full non-collinear electron and Nambu formalism [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/02_noncollinear_nambu_formalism.ipynb)
- Include magnetism, spin-orbit coupling and superconductivity [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/03_magnetism_soc_superconductivity.ipynb)
- Band structures with state-resolved expectation values [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/04_state_resolved_bands.ipynb)
- Momentum-resolved spectral functions [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/05_momentum_resolved_spectral_functions.ipynb)
- Local and full operator-resolved density of states [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/06_operator_resolved_dos.ipynb)
- 0d, 1d, 2d and 3d tight binding models [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/07_0d_1d_2d_3d_models.ipynb)
- Electronic structure unfolding in supercells [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/08_unfolding_supercells.ipynb)
- Non-Hermitian Hamiltonians [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/09_non_hermitian_hamiltonians.ipynb)
- Structural relaxation of twisted bilayer graphene [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/10_twisted_bilayer_relaxation.ipynb)
- Spin splitting of collinear magnets and altermagnets [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/11_altermagnet_spin_splitting.ipynb)
- Nonlinear spin conductivity and the X-wave index of altermagnets [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/12_nonlinear_spin_conductivity.ipynb)
- Three-band model of transition metal dichalcogenides [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/13_three_band_tmdc.ipynb)
- Ultra long-range modulations of the electronic structure [[notebook]](jupyter-notebooks/functionalities/single_particle_hamiltonians/14_ultracell_long_range.ipynb)

## Interacting mean-field Hamiltonians ##
- Selfconsistent mean-field calculations with local/non-local interactions [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/01_local_nonlocal_scf.ipynb)
- Both collinear and non-collinear formalism [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/02_collinear_noncollinear.ipynb)
- Spin-spin exchange mean field, including anisotropic exchange [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/03_spin_spin_exchange.ipynb)
- Anomalous mean-field for non-collinear superconductors [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/04_anomalous_mf_sc.ipynb)
- Full selfconsistency with all Wick terms for non-collinear superconductors [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/05_full_wick_noncollinear_sc.ipynb)
- Constrained and unconstrained mean-field calculations [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/06_constrained_unconstrained.ipynb)
- Automatic identification of order parameters for symmetry broken states [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/07_order_parameter_identification.ipynb)
- Hermitian and non-Hermitian mean-field calculations [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/08_hermitian_nonhermitian.ipynb)
- Random phase approximation many-body response functions [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/09_rpa_beyond_onsite.ipynb)
- RPA collective modes and instability detection [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/10_rpa_collective_modes.ipynb)
- Chebyshev-based mean-field calculations for large systems [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/11_kpm_scf.ipynb)
- Mean-field solvers with automatic differentiation [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/12_jax_scf_solvers.ipynb)
- Spinon mean-field theory of quantum spin models [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/13_spinon_rvb.ipynb)
- Mean-field theory of Kondo lattices and heavy fermions [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/14_kondo_lattice.ipynb)
- Tunneling spectra with a Kondo peak [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/24_kondo_tunneling.ipynb)
- Composite fermions and spin response of Kondo lattices [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/25_kondo_composite_fermion.ipynb)
- Superfluid weight of superconductors and its quantum geometry [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/15_superfluid_weight.ipynb)
- Non-unitarity of spin-triplet superconductors [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/16_dvector_nonunitarity.ipynb)
- Excitons from the Bethe-Salpeter equation [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/17_excitons_bse.ipynb)
- Exciton bands as spectral functions [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/23_exciton_spectral_functions.ipynb)
- Magnons from time-dependent Hartree-Fock [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/18_magnons_tdhf.ipynb)
- Magnons from a pair-basis ladder [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/19_magnons_pair_ladder.ipynb)
- Matrix-free and tensor-network Bethe-Salpeter solvers [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/20_bse_matrix_free_qtt.ipynb)
- Static RPA screened interaction [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/21_screened_interaction.ipynb)
- GPU execution of the heavy kernels [[notebook]](jupyter-notebooks/functionalities/interacting_mean_field_hamiltonians/22_gpu_execution.ipynb)

## Topological characterization ##
- Berry phases, Berry curvatures, Chern numbers and Z2 invariants [[notebook]](jupyter-notebooks/functionalities/topological_characterization/01_chern_z2.ipynb)
- Operator-resolved Chern numbers and Berry density [[notebook]](jupyter-notebooks/functionalities/topological_characterization/02_operator_resolved_chern.ipynb)
- Frequency resolved topological density [[notebook]](jupyter-notebooks/functionalities/topological_characterization/03_frequency_resolved_topological_density.ipynb)
- Spatially resolved topological flux [[notebook]](jupyter-notebooks/functionalities/topological_characterization/04_spatially_resolved_topological_flux.ipynb)
- Real-space Chern density for amorphous systems [[notebook]](jupyter-notebooks/functionalities/topological_characterization/05_real_space_chern_amorphous.ipynb)
- Non-Abelian quantum geometric tensor and quantum metric [[notebook]](jupyter-notebooks/functionalities/topological_characterization/06_quantum_geometric_tensor.ipynb)
- Wilson loop and Green's function formalism [[notebook]](jupyter-notebooks/functionalities/topological_characterization/07_wilson_green_formalism.ipynb)
- Spin Chern and mirror Chern numbers [[notebook]](jupyter-notebooks/functionalities/topological_characterization/08_spin_mirror_chern.ipynb)
- Quadrupole moment of higher-order topological insulators [[notebook]](jupyter-notebooks/functionalities/topological_characterization/09_quadrupole_moment.ipynb)
- Strong and weak Z2 indices in three dimensions [[notebook]](jupyter-notebooks/functionalities/topological_characterization/10_z2_three_dimensions.ipynb)
- Winding numbers and Z2 invariants in one dimension [[notebook]](jupyter-notebooks/functionalities/topological_characterization/11_one_dimensional_invariants.ipynb)
- Entanglement entropy and entanglement spectrum [[notebook]](jupyter-notebooks/functionalities/topological_characterization/12_entanglement.ipynb)
- Bott and spin Bott indices of disordered systems [[notebook]](jupyter-notebooks/functionalities/topological_characterization/13_bott_index.ipynb)
- Invariants from symmetry eigenvalues [[notebook]](jupyter-notebooks/functionalities/topological_characterization/14_symmetry_eigenvalues.ipynb)
- Chern numbers of magnon and exciton bands [[notebook]](jupyter-notebooks/functionalities/topological_characterization/15_magnon_exciton_chern.ipynb)
- Thermal Hall conductivity of magnons [[notebook]](jupyter-notebooks/functionalities/topological_characterization/18_magnon_thermal_hall.ipynb)
- Anomalous Hall conductivity of metals [[notebook]](jupyter-notebooks/functionalities/topological_characterization/16_anomalous_hall.ipynb)
- Multipole chiral number of higher-order insulators [[notebook]](jupyter-notebooks/functionalities/topological_characterization/17_multipole_chiral_number.ipynb)

## Response functions ##
- Optical conductivity from the Kubo-Greenwood formula [[notebook]](jupyter-notebooks/functionalities/response_functions/01_optical_conductivity.ipynb)
- Drude weight and the optical f-sum rule [[notebook]](jupyter-notebooks/functionalities/response_functions/02_drude_weight_f_sum_rule.ipynb)
- Charge-charge response function and its RPA form [[notebook]](jupyter-notebooks/functionalities/response_functions/03_charge_response.ipynb)
- Response functions between arbitrary operators [[notebook]](jupyter-notebooks/functionalities/response_functions/04_operator_response.ipynb)
- RKKY interaction between magnetic impurities [[notebook]](jupyter-notebooks/functionalities/response_functions/05_rkky.ipynb)
- Second-harmonic generation in crystals without inversion [[notebook]](jupyter-notebooks/functionalities/response_functions/06_second_harmonic_generation.ipynb)
- Excitonic optical absorption and second-harmonic generation [[notebook]](jupyter-notebooks/functionalities/response_functions/07_excitonic_optics.ipynb)
- Nonlinear transport, photocurrents and higher harmonics

## Spectral functions ##
- Spectral functions in infinite geometries [[notebook]](jupyter-notebooks/functionalities/spectral_functions/01_spectral_infinite.ipynb)
- Surface spectral functions for semi-infinite systems [[notebook]](jupyter-notebooks/functionalities/spectral_functions/02_surface_spectral_semiinfinite.ipynb)
- Interfacial spectral function in semi-infinite junctions [[notebook]](jupyter-notebooks/functionalities/spectral_functions/03_interfacial_spectral_junctions.ipynb)
- Single impurities in infinite systems [[notebook]](jupyter-notebooks/functionalities/spectral_functions/04_single_impurities_infinite.ipynb)
- Quasiparticle interference maps [[notebook]](jupyter-notebooks/functionalities/spectral_functions/07_qpi_maps.ipynb)
- Green's function renormalization algorithm [[notebook]](jupyter-notebooks/functionalities/spectral_functions/05_green_renormalization.ipynb)
- Operator and momentum resolved spectral functions [[notebook]](jupyter-notebooks/functionalities/spectral_functions/06_operator_momentum_resolved.ipynb)

## Chebyshev kernel polynomial based-algorithms ##
- Local and full spectral functions [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/01_local_full_spectral_functions.ipynb)
- Non-local correlators and Green's functions [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/02_nonlocal_correlators_greens_functions.ipynb)
- Locally resolved expectation values [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/03_locally_resolved_expectation_values.ipynb)
- Operator resolved spectral functions [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/04_operator_resolved_spectral_functions.ipynb)
- Reaching system sizes up to 10000000 atoms on a single-core laptop [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/05_kpm_large_systems.ipynb)
- Kubo conductivity of large disordered systems [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/06_kpm_conductivity.ipynb)
- Orbital magnetization of large flakes [[notebook]](jupyter-notebooks/functionalities/chebyshev_kpm_algorithms/07_kpm_orbital_magnetization.ipynb)

## Wannierization ##
- Maximally-localized Wannier functions for a selected range of bands [[notebook]](jupyter-notebooks/functionalities/wannierization/01_maximally_localized_wannier.ipynb)
- Exact reproduction of the selected bands on the Wannier mesh [[notebook]](jupyter-notebooks/functionalities/wannierization/02_exact_reproduction.ipynb)
- Band disentanglement with outer and frozen energy windows [[notebook]](jupyter-notebooks/functionalities/wannierization/05_band_disentanglement.ipynb)
- Point-group symmetry-enforced Wannierization [[notebook]](jupyter-notebooks/functionalities/wannierization/03_symmetry_enforced_wannierization.ipynb)
- Works for 0d, 1d, 2d and 3d periodic Hamiltonians, including Nambu/BdG [[notebook]](jupyter-notebooks/functionalities/wannierization/04_dimensionality_and_bdg.ipynb)

## Quantum transport ##
- Metal-metal transport [[notebook]](jupyter-notebooks/functionalities/quantum_transport/01_metal_metal_transport.ipynb)
- Metal-superconductor transport [[notebook]](jupyter-notebooks/functionalities/quantum_transport/02_metal_superconductor_transport.ipynb)
- Transport through a finite central region between two leads [[notebook]](jupyter-notebooks/functionalities/quantum_transport/03_finite_central_region_two_leads.ipynb)
- Fully non-collinear Nambu basis [[notebook]](jupyter-notebooks/functionalities/quantum_transport/04_noncollinear_nambu_basis.ipynb)
- Non-equilibrium Green's function formalism [[notebook]](jupyter-notebooks/functionalities/quantum_transport/05_negf_formalism.ipynb)
- Operator-resolved transport [[notebook]](jupyter-notebooks/functionalities/quantum_transport/06_operator_resolved_transport.ipynb)
- Differential decay rate [[notebook]](jupyter-notebooks/functionalities/quantum_transport/07_differential_decay_rate.ipynb)
- Tunneling and contact scanning probe spectroscopy [[notebook]](jupyter-notebooks/functionalities/quantum_transport/08_tunneling_contact_probe.ipynb)
- Multiple Andreev reflection and the AC Josephson effect [[notebook]](jupyter-notebooks/functionalities/quantum_transport/09_mar_ac_josephson_sc_probe.ipynb)

## Classical spin models and lattice-gas Monte Carlo ##
- Classical Heisenberg spin models with arbitrary exchange couplings [[notebook]](jupyter-notebooks/functionalities/classical_spin_models_monte_carlo/01_classical_heisenberg.ipynb)
- Local energy minimization and magnetization textures [[notebook]](jupyter-notebooks/functionalities/classical_spin_models_monte_carlo/02_magnetization_textures.ipynb)
- Lattice-gas Monte Carlo with configurable interactions [[notebook]](jupyter-notebooks/functionalities/classical_spin_models_monte_carlo/03_lattice_gas_monte_carlo.ipynb)
- Ising model Monte Carlo [[notebook]](jupyter-notebooks/functionalities/classical_spin_models_monte_carlo/04_ising_monte_carlo.ipynb)
- Correlators, structure factors and thermodynamics from sampling [[notebook]](jupyter-notebooks/functionalities/classical_spin_models_monte_carlo/05_correlators_thermodynamics.ipynb)

# EXAMPLES #
Some short examples are below, each with the figure it gives. Many more are
in `examples/`.


## Band structure of a Kagome lattice
```python
from pyqula import geometry
g = geometry.kagome_lattice() # get the geometry object
h = g.get_hamiltonian() # get the Hamiltonian object
(k,e) = h.get_bands() # compute the band structure
```
![Alt text](images/kagome.png?raw=true "Band structure of a Kagome lattice")


## Valley-resolved band structure of a honeycomb superlattice
```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # get the geometry object
g = g.get_supercell(7) # create a supercell
h = g.get_hamiltonian() # get the Hamiltonian object
(k,e,v) = h.get_bands(operator="valley") # compute the band structure
```
![Alt text](images/valley_supercell.png?raw=true "Valley-resolved band structure of a honeycomb superlattice")




## Interaction-driven spin-singlet superconductivity
```python
from pyqula import geometry
import numpy as np
g = geometry.triangular_lattice() # geometry of a triangular lattice
h = g.get_hamiltonian()  # get the Hamiltonian
h.setup_nambu_spinor() # setup the Nambu form of the Hamiltonian
# perform SCF, on a k-mesh that resolves the superconducting gap
h = h.get_mean_field_hamiltonian(U=-2.0,filling=0.45,mf="swave",nk=40)
# electron spectral-function
h.get_kdos_bands(operator="electron",nk=400,energies=np.linspace(-2.0,2.0,200),delta=0.03)
```

![Alt text](images/scf_SC.png?raw=true "Interaction-driven superconductivity")


## Interaction driven non-unitary spin-triplet superconductor
```python
import numpy as np
from pyqula import geometry
g = geometry.triangular_lattice() # generate the geometry
h = g.get_hamiltonian() # create Hamiltonian of the system
h.add_exchange([0.,0.,1.]) # add exchange field
h.setup_nambu_spinor() # initialize the Nambu basis
# perform a superconducting non-collinear mean-field calculation,
# on a k-mesh that resolves the superconducting gap
h = h.get_mean_field_hamiltonian(V1=-1.5,filling=0.3,mf="random",nk=40)
# compute the non-unitarity of the spin-triplet superconducting d-vector
d = h.get_dvector_non_unitarity(nk=40) # non-unitarity of spin-triplet
# electron spectral-function
h.get_kdos_bands(operator="electron",nk=400,energies=np.linspace(-2.0,2.0,200),delta=0.03)
```

![Alt text](images/scf_SC_triplet.png?raw=true "Interaction driven non-unitary spin-triplet superconductor")





## Mean-field with local interactions of a zigzag honeycomb ribbon
```python
from pyqula import geometry
g = geometry.honeycomb_zigzag_ribbon(10) # create geometry of a zigzag ribbon
h = g.get_hamiltonian() # create hamiltonian of the system
h = h.get_mean_field_hamiltonian(U=1.0,filling=0.5,mf="ferro")
(k,e,sz) = h.get_bands(operator="sz") # calculate band structure
```
![Alt text](images/scf_zigzag.png?raw=true "Mean-field with local interactions of a zigzag honeycomb ribbon")


## Non-collinear mean-field with local interactions of a square lattice
```python
from pyqula import geometry
g = geometry.square_lattice() # geometry of a square lattice
g = g.get_supercell([2,2]) # generate a 2x2 supercell
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_zeeman([0.,0.,0.1]) # add out-of-plane Zeeman field
h = h.get_mean_field_hamiltonian(U=2.0,filling=0.5,mf="random") # perform SCF
(k,e,c) = h.get_bands(operator="sz") # calculate band structure
m = h.get_magnetization() # get the magnetization
```

![Alt text](images/scf_square.png?raw=true "Non-collinear mean-field interactions with local interactions of a square lattice")


## Interaction-induced non-collinear magnetism in a defective square lattice with spin-orbit coupling
```python
from pyqula import geometry
g = geometry.square_lattice() # geometry of a square lattice
g = g.get_supercell([7,7]) # generate a 7x7 supercell
g = g.remove(i=g.get_central()[0]) # remove the central site
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_rashba(.4) # add Rashba spin-orbit coupling
h = h.get_mean_field_hamiltonian(U=2.0,filling=0.5,mf="random") # perform SCF
(k,e,c) = h.get_bands(operator="sz") # calculate band structure
m = h.get_magnetization() # get the magnetization
```

![Alt text](images/scf_square_vacancy.png?raw=true "Interaction-induced non-collinear magnetism in a defective square lattice with spin-orbit coupling")


## RPA many-body response function in an antiferromagnet
```python
from pyqula import geometry
import numpy as np
g = geometry.bisquare_ribbon(2) # square bipartite ribbon
h = g.get_hamiltonian() # generate Hamiltonian
h = h.get_mean_field_hamiltonian(U=3.,nk=10,mf="antiferro",filling=0.5) # SCF
energies=np.linspace(.0,1.6,400) # energies
# RPA many-body spin spectral function
(qs,es,chis) = h.get_qdos_iets(energies = energies,nq=100,nk=10,
                               delta=1e-2,qpath=["G","X"])

```

![Alt text](images/spin_chi_rpa.png?raw=true "RPA many-body spin response function, showing the appearance of linearly-dispersing magnons")




## RPA many-body response function in a ferromagnet
```python
from pyqula import geometry ; import numpy as np
g = geometry.lieb_ribbon(2) # Lieb lattice ribbon
h = g.get_hamiltonian() # generate Hamiltonian
h = h.get_mean_field_hamiltonian(U=3.,mf="antiferro",filling=0.5) # perform SCF
energies=np.linspace(.0,1.,400) # energies
# RPA many-body spin spectral function
(qs,es,chis) = h.get_qdos_iets(energies = energies,nq=100,nk=10,
                               delta=1e-2,qpath=["G","X"])

```

![Alt text](images/spin_chi_rpa_ferro.png?raw=true "RPA many-body spin response function of ferromagnetic lattice, showing the appearance of quadratically-dispersing magnons")



## Band structure of twisted bilayer graphene
```python
from pyqula import specialhamiltonian # special Hamiltonians library
h = specialhamiltonian.twisted_bilayer_graphene() # TBG Hamiltonian
(k,e) = h.get_bands() # compute band structure
```

![Alt text](images/tbg.png?raw=true "Band structure of twisted bilayer graphene")

## Band structure of monolayer NbSe2
```python
from pyqula import specialhamiltonian # special Hamiltonians library
h = specialhamiltonian.NbSe2(soc=0.5) # NbSe2 Hamiltonian
(k,e,c) = h.get_bands(operator="sz",kpath=["G","K","M","G"]) # compute bands
```

![Alt text](images/NbSe2.png?raw=true "Band structure of monolayer NbSe2")




## Chern number of an artificial Chern insulator
```python
from pyqula import geometry
g = geometry.honeycomb_lattice()
h = g.get_hamiltonian()
h.add_rashba(0.2) # Rashba spin-orbit coupling
h.add_zeeman([0.,0.,0.6]) # Zeeman field
from pyqula import topology
(kx,ky,omega) = h.get_berry_curvature() # compute Berry curvature
c = h.get_chern() # compute the Chern number
```

![Alt text](images/berry_curvature.png?raw=true "Chern number of an artificial Chern insulator")

## Topological phase transition in an artificial topological superconductor
```python
import numpy as np
from pyqula import geometry
g = geometry.chain() # create a chain
g = g.supercell(100) # create a large supercell
g.dimensionality = 0 # make it finite
for J in np.linspace(0.,0.2,50): # loop over exchange couplings
    h = g.get_hamiltonian() # create a new hamiltonian
    h.add_onsite(2.0) # shift the chemical potential
    h.add_rashba(.3) # add rashba spin-orbit coupling
    h.add_exchange([0.,0.,J]) # add exchange coupling
    h.add_swave(.1) # add s-wave superconductivity
    edge = h.get_operator("location",r=g.r[0]) # projector on the edge
    energies = np.linspace(-.2,.2,200) # set of energies
    (e0,d0) = h.get_dos(operator=edge,energies=energies,delta=2e-3) # edge DOS
```

![Alt text](images/TSC.png?raw=true "Topological phase transition in an artificial topological superconductor")


## Spatial distribution of Majorana modes in an artificial topological superconductor
```python
import numpy as np
from pyqula import geometry
g = geometry.chain() # create a chain
g = g.supercell(100) # create a large supercell
g.dimensionality = 0 # make it finite
h = g.get_hamiltonian() # create a new hamiltonian
h.add_onsite(2.0) # shift the chemical potential
h.add_rashba(.3) # add rashba spin-orbit coupling
h.add_exchange([0.,0.,0.15]) # add exchange coupling
h.add_swave(.1) # add s-wave superconductivity
energies = np.linspace(-.15,.15,200) # set of energies
for ri in g.r: # loop over sites
    edge = h.get_operator("location",r=ri) # projector on that site
    (e0,d0) = h.get_dos(operator=edge,energies=energies,delta=2e-3) # local DOS
```

![Alt text](images/TSC_spatial.png?raw=true "Spatial distribution of Majorana modes in an artificial topological superconductor")






## Unfolded electronic structure of a supercell with a defect
```python
from pyqula import geometry
import numpy as np
g = geometry.honeycomb_lattice() # create a honeycomb lattice
n = 3 # size of the supercell
g = g.get_supercell(n,store_primal=True) # create a supercell
h = g.get_hamiltonian() # get the Hamiltonian
fons = lambda r: (np.sum((r - g.r[0])**2)<1e-2)*100 # onsite in the impurity
h.add_onsite(fons) # add onsite energy
kpath = np.array(g.get_kpath(nk=200))*n # enlarged k-path
h.get_kdos_bands(operator="unfold",delta=1e-1,kpath=kpath) # unfolded bands
```
![Alt text](images/unfolded.png?raw=true "Unfolded electronic structure of a supercell with a defect")


## Moire band structure of a moire superlattice
```python
from pyqula import geometry
from pyqula import potentials
g = geometry.triangular_lattice() # create geometry
g = g.get_supercell([7,7]) # create a supercell
h = g.get_hamiltonian() # get the Hamiltonian
fmoire = potentials.commensurate_potential(g,n=3,minmax=[0,1]) # moire potential
h.add_onsite(fmoire) # add onsite energy following the moire
h.get_bands(operator=fmoire) # project on the moire
```

![Alt text](images/moire_bands.png?raw=true "Moire band structure of a moire superstructure")


## Unfolded electronic structure of a moire superstructure
```python
from pyqula import geometry
from pyqula import potentials
import numpy as np
g0 = geometry.triangular_lattice() # create geometry
n = 5 # supercell
g = g0.get_supercell(n,store_primal=True) # create a supercell
h = g.get_hamiltonian() # get the Hamiltonian
fmoire = potentials.commensurate_potential(g,n=3,minmax=[0,1]) # moire potential
h.add_onsite(fmoire) # add onsite energy following the moire
kpath = np.array(g.get_kpath(nk=400))*n # enlarged k-path
h.get_kdos_bands(operator="unfold",delta=2e-2,kpath=kpath,
                  energies=np.linspace(-3,-1,300)) # unfolded bands

```

![Alt text](images/unfolding_moire.png?raw=true "Unfolded electronic structure of a moire superstructure")






## Band structure of a nodal line semimetal slab
```python
from pyqula import geometry
from pyqula import films
g = geometry.diamond_lattice()
g = films.geometry_film(g,nz=20)
h = g.get_hamiltonian()
(k,e) = h.get_bands()
```

![Alt text](images/NLSM.png?raw=true "Band structure of a nodal line semimetal slab")


## Band structure of a three dimensional topological insulator slab
```python
from pyqula import geometry
from pyqula import films
import numpy as np
g = geometry.diamond_lattice() # create a diamond lattice
g = films.geometry_film(g,nz=60) # create a thin film
h = g.get_hamiltonian() # generate Hamiltonian
h.add_strain(lambda r: 1.+abs(r[2])*0.8,mode="directional") # add axial strain
h.add_kane_mele(0.1) # add intrinsic spin-orbit coupling
(k,e,c)= h.get_bands(operator="surface") # compute band structure
```

![Alt text](images/3DTI.png?raw=true "Band structure of a three dimensional topological insulator")



## Surface spectral function of a 2D quantum spin-Hall insulator

```python
from pyqula import geometry
g = geometry.honeycomb_lattice() # create a honeycomb lattice
h = g.get_hamiltonian() # generate Hamiltonian
h.add_soc(0.15) # add intrinsic spin-orbit coupling
h.add_rashba(0.1) # add Rashba spin-orbit coupling
(es,ks,ds,db) = h.get_surface_kdos(delta=1e-2) # compute surface spectral function
```

![Alt text](images/2DTI.png?raw=true "Surface spectral function of a 2D quantum spin-Hall insulator")



## Local density of states with atomic orbitals of a honeycomb nanoisland
```python
from pyqula import islands
g = islands.get_geometry(name="honeycomb",n=3,nedges=3) # get an island
h = g.get_hamiltonian() # get the Hamiltonian
h.get_multildos(projection="atomic") # get the LDOS
```
![Alt text](images/ldos_island.png?raw=true "Local density of states with atomic orbitals of a honeycomb nanoisland")



## Interaction-driven magnetism in a honeycomb nanoisland
```python
from pyqula import islands
g = islands.get_geometry(name="honeycomb",n=3,nedges=3) # get an island
h = g.get_hamiltonian() # get the Hamiltonian
h = h.get_mean_field_hamiltonian(U=1.0,filling=0.5,mf="ferro") # perform SCF
m = h.get_magnetization() # get the magnetization in each site
```

![Alt text](images/scf_island.png?raw=true "Interaction-driven magnetism in a honeycomb nanoisland")

## Hofstadter's butterfly of a square lattice
```python
import numpy as np
from pyqula import geometry
g = geometry.square_ribbon(40) # create square ribbon geometry

for B in np.linspace(0.,1.0,300): # loop over magnetic field
    h = g.get_hamiltonian() # create a new hamiltonian
    h.add_orbital_magnetic_field(B) # add an orbital magnetic field
    # calculate DOS projected on the bulk
    (e,d) = h.get_dos(operator="bulk",energies=np.linspace(-4.5,4.5,200))
```

![Alt text](images/hofstadter.png?raw=true "Hofstadter's butterfly of a square lattice")


## Landau levels of a Dirac semimetal
```python
import numpy as np
from pyqula import geometry
g = geometry.honeycomb_ribbon(30) # create a honeycomb ribbon

for B in np.linspace(0.,0.02,100): # loop over magnetic field
    h = g.get_hamiltonian() # create a new hamiltonian
    h.add_orbital_magnetic_field(B) # add an orbital magnetic field
    # calculate DOS projected on the bulk
    (e,d) = h.get_dos(operator="bulk",energies=np.linspace(-1.0,1.0,200),
                       delta=1e-2)
```

![Alt text](images/LL_Dirac.png?raw=true "Landau levels of a Dirac semimetal")



## Surface spectral function of a Chern insulator
```python
from pyqula import geometry
from pyqula import kdos
g = geometry.honeycomb_lattice() # create honeycomb lattice
h = g.get_hamiltonian() # create hamiltonian of the system
h.add_haldane(0.05) # Add Haldane coupling
kdos.surface(h) # surface spectral function
```

![Alt text](images/kdos.png?raw=true "Surface spectral function of a Chern insulator")


## Surface states and Berry curvature of a artificial 2D topological superconductor
```python
from pyqula import geometry
import numpy as np
g = geometry.triangular_lattice() # get the geometry
h = g.get_hamiltonian() # get the Hamiltonian
h.add_onsite(2.0) # shift chemical potential
h.add_rashba(1.0) # Rashba spin-orbit coupling
h.add_zeeman([0.,0.,0.6]) # Zeeman field
h.add_swave(.3) # add superconductivity
(kx,ky,omega) = h.get_berry_curvature() # compute Berry curvature
(es,ks,ds,db) = h.get_surface_kdos(energies=np.linspace(-.4,.4,300)) # surface spectral function
```

![Alt text](images/2DTSC.png?raw=true "Surface states and Berry curvature of a artificial 2D topological superconductor")



# Surface states in a topological superconductor nanoisland

```python
from pyqula import islands
g = islands.get_geometry(name="triangular",shape="flower",
                           r=14.2,dr=2.0,nedges=6) # get a flower-shaped island
h = g.get_hamiltonian() # get the Hamiltonian
h.add_onsite(3.0) # shift chemical potential
h.add_rashba(1.0) # Rashba spin-orbit coupling
h.add_zeeman([0.,0.,0.6]) # Zeeman field
h.add_swave(.3) # add superconductivity
h.get_ldos() # Spatially resolved DOS
```

![Alt text](images/island_TSC.png?raw=true "Surface states in a topological superconductor nanoisland")





## Antiferromagnet-superconductor interface
```python
from pyqula import geometry
g = geometry.honeycomb_zigzag_ribbon(20) # create geometry of a zigzag ribbon
h = g.get_hamiltonian(has_spin=True) # create hamiltonian of the system
h.add_antiferromagnetism(lambda r: (r[1]>0)*0.5) # add antiferromagnetism
h.add_onsite(lambda r: (r[1]>0)*0.3) # add chemical potential
h.add_swave(lambda r: (r[1]<0)*0.3) # add superconductivity
(k,e,sz) = h.get_bands(operator="sz") # calculate band structure
```



![Alt text](images/AF_SC.png?raw=true "Antiferromagnet-superconductor interface")

## Fermi surface of a triangular lattice supercell
```python
from pyqula import geometry
import numpy as np
g = geometry.triangular_lattice() # create geometry of the system
g = g.get_supercell(2) # create a supercell
h = g.get_hamiltonian() # create hamiltonian of the system
h.get_multi_fermi_surface(energies=np.linspace(-4,4,100),delta=1e-1)
```

![Alt text](images/fermi_surface.png?raw=true "Fermi surface of a triangular lattice supercell")



## Unfolded Fermi surface of a supercell with a defect
```python
from pyqula import geometry
import numpy as np
g0 = geometry.triangular_lattice()
n = 3 # size of the supercell
g = g0.get_supercell(n,store_primal=True) # create a supercell
h = g.get_hamiltonian() # get the Hamiltonian
fons = lambda r: (np.sum((r - g.r[0])**2)<1e-2)*100 # onsite in the impurity
h.add_onsite(fons) # add onsite energy
kpath = np.array(g.get_kpath(nk=200))*n # enlarged k-path
h.get_multi_fermi_surface(nk=50,energies=np.linspace(-4,4,100),
        delta=0.1,nsuper=n,operator="unfold")
```

![Alt text](images/unfolded_FS.png?raw=true "Unfolded Fermi surface of a supercell with a defect")



## Tunneling and Andreev reflection in a metal-superconductor junction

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

![Alt text](images/andreev.png?raw=true "Tunneling and Andreev reflection in a metal-superconductor junction")




## From tunneling to contact transport of a topological superconductor

```python
from pyqula import geometry
from pyqula import heterostructures
import numpy as np

g = geometry.chain() # create the geometry
h = g.get_hamiltonian() # create teh Hamiltonian
h1 = h.copy() # first lead
h2 = h.copy() # second lead
h2.add_onsite(2.0) # shift chemical potential in the second lead
h2.add_exchange([0.,0.,.3]) # add exchange in the second lead
h2.add_rashba(.3) # add Rashba SOC in the second lead
h2.add_swave(.05) # add s-wave SC in the second lead
es = np.linspace(-.1,.1,100) # grid of energies
for T in np.linspace(1e-3,0.5,10): # loop over transparencies
    HT = heterostructures.build(h1,h2) # create the junction
    HT.set_coupling(T) # set the coupling between the leads
    Gs = [HT.didv(energy=e) for e in es] # calculate transmission
```

![Alt text](images/dIdV_TSC.png?raw=true "From tunneling to contact transport of a topological superconductor")




## Single impurity in an infinite honeycomb lattice
```python
from pyqula import geometry
import numpy as np
from pyqula import embedding
g = geometry.honeycomb_lattice() # create geometry 
h = g.get_hamiltonian() # get the Hamiltonian
hv = h.copy() # copy Hamiltonian to create a defective one
hv.add_onsite(lambda r: (np.sum((r - g.r[0])**2)<1e-2)*100) # add a defect
eb = embedding.Embedding(h,m=hv) # create an embedding object
(x,y,d) = eb.ldos(nsuper=19,energy=0.,delta=1e-2,nk=400) # compute LDOS
```

![Alt text](images/single_vacancy.png?raw=true "Single impurity in an infinite honeycomb lattice")



## Bound state of a single magnetic impurity in an infinite superconductor
```python
from pyqula import geometry
import numpy as np
from pyqula import embedding
g = geometry.square_lattice() # create geometry
h = g.get_hamiltonian() # get the Hamiltonian
h.add_swave(0.1) # add s-wave superconductivity
h.add_onsite(3.0) # shift chemical potential
hv = h.copy() # copy Hamiltonian to create a defective one
hv.add_exchange(lambda r: [0.,0.,(np.sum((r - g.r[0])**2)<1e-2)*6.]) # add magnetic site
eb = embedding.Embedding(h,m=hv) # create an embedding object
ei = eb.get_energy_ingap_state() # get energy of the impurity state
(x,y,d) = eb.ldos(nsuper=19,energy=ei,delta=1e-3,nk=400) # compute LDOS
```

![Alt text](images/single_YSR.png?raw=true "Single magnetic impurity in an infinite superconductor")



## Parity switching of a magnetic impurity in an infinite superconductor

```python
from pyqula import geometry
from pyqula import embedding
import numpy as np

g = geometry.square_lattice() # create geometry
for J in np.linspace(0.,4.0,100): # loop over exchange
    h = g.get_hamiltonian() # get the Hamiltonian,spinless
    h.add_onsite(3.0) # shift chemical potential
    h.add_swave(0.2) # add s-wave superconductivity
    hv = h.copy() # copy Hamiltonian to create a defective one
    # add magnetic site
    hv.add_exchange(lambda r: [0.,0.,(np.sum((r - g.r[0])**2)<1e-2)*J])
    eb = embedding.Embedding(h,m=hv) # create an embedding object
    energies = np.linspace(-0.4,0.4,100) # energies
    d = [eb.dos(nsuper=2,delta=1e-2,energy=ei,nk=400) for ei in energies] # compute DOS
```

![Alt text](images/YSR.png?raw=true "Parity switching of a magnetic impurity in an infinite superconductor")

