# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# An open Kondo chain with a p-wave form factor and with holes, and its
# tunneling spectra site by site.
# Each moment m is coupled to one combination of conduction orbitals,
#     psi_m = (c_{m+1} - c_{m-1})/sqrt(2) ,
# its two neighbors with opposite signs. This is what an f orbital gives
# when its hopping to the two neighbors has opposite signs. It is the
# p-wave Kondo chain of arXiv:1403.6819. The Kondo term is
#     J' (psi^dag sigma psi).S ,
# and the loop of pyqula takes J = 2 J'. The moment has one hybridization
# field V_m, and the hopping from the moment to each neighbor is V_m times
# the amplitude of that neighbor in psi_m.

import numpy as np
from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

n = 10 # number of sites of the open chain
g = geometry.chain().get_supercell(n)
g.dimensionality = 0 # a finite chain
hc = g.get_hamiltonian(has_spin=True) # conduction electrons
h = KondoLatticeHamiltonian(hc) # one moment on each site

def form_factor(rc, rm):
    """Amplitude of the conduction site at rc in the channel of the moment
    at rm: the two first neighbors, with opposite signs"""
    d = rc[0] - rm[0]
    if abs(abs(d) - 1.0) < 1e-6: return np.sign(d)/np.sqrt(2.)
    return 0.0

Jp = 1.5 # J' in units of the hopping
mu = -0.6 # chemical potential of the conduction electrons: holes
h2 = h.get_mean_field_hamiltonian(J=2*Jp, form_factor=form_factor, fermi=mu,
        mf=(1.0, 0.0), T=1e-2, tol=1e-7, maxiter=40000)
# An end moment has one neighbor only, so its Kondo temperature is lower.
# At the temperature T of this loop its field vanishes: the end moment is
# not screened, it is a free spin. A lower T, or a larger coupling at the
# ends (J as a function, read at the site of the moment), screens it.
print("hybridization of each moment (zero on the two end moments)")
print(np.round(np.abs(h2.hybridization), 3))
print("number of conduction electrons, 10 at half filling")
print(np.round(np.sum(h2.conduction_occupation), 3))
print("largest deviation of the f occupation from one")
print(np.max(np.abs(h2.local_occupation - 1.0)))

# Local spectral functions of every site: A_cc of the conduction electron
# and A_FF of the composite fermion F = (2/3)(sigma.S) psi, an electron
# together with a spin flip of the moment. A tip that tunnels into the
# conduction orbital sees A_cc, and a tip that tunnels through the moment
# sees A_FF. J= gives F its weight |4V/(3J)|^2, and gamma_f is a width of
# the f orbitals, as a metallic substrate under the chain would give.
energies = np.linspace(-1.5, 1.5, 601)
(ks, es, A) = h2.get_composite_spectral_function(energies=energies,
        delta=0.02, J=2*Jp, gamma_f=0.05, site=list(range(n)))
print("shape of A_FF: (sites, one k-point, energies)")
print(A["FF"].shape)
print("weight of F on each site, |4V/(3J)|^2")
print(np.round(np.abs(2*h2.hybridization/(3*Jp))**2, 3))
print("energy of the largest A_FF on each site, from the chemical potential")
print(np.round(energies[np.argmax(A["FF"][:, 0, :], axis=1)], 3))
print("A_FF at the chemical potential on each site")
print(np.round(A["FF"][:, 0, len(energies)//2], 3))
print("A_cc at the chemical potential on each site")
print(np.round(A["cc"][:, 0, len(energies)//2], 3))

# The same chain with a number of conduction electrons in place of the
# chemical potential: one hole, 9 electrons on 10 sites. The loop finds the
# chemical potential that holds this number, and the energy is then the free
# energy F = Omega + mu N, whose derivative in the number is mu.
h3 = h.get_mean_field_hamiltonian(J=2*Jp, form_factor=form_factor,
        conduction_electrons=9, mf=(1.0, 0.0), T=1e-2, tol=1e-7)
print("chemical potential that holds 9 conduction electrons")
print(np.round(h3.fermi, 4))
print("hybridization of each moment at 9 electrons")
print(np.round(np.abs(h3.hybridization), 3))
print("conduction electrons on each site, the hole spreads over the chain")
print(np.round(h3.conduction_occupation, 3))
