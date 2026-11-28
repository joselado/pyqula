# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Dielectric function of a gapped honeycomb layer, like hexagonal boron
# nitride, from its optical conductivity,
# epsilon(w) = 1 + i sigma(w)/(epsilon_0 w), with w + i delta for the
# interband part so that the static limit of an insulator is finite.
# The bond length is 1.45 Angstrom, t = 2.3 eV, and the layers of the bulk
# crystal are 3.3 Angstrom apart, which is the thickness of one layer.
# At w = 0 epsilon is real, the static dielectric constant. Im epsilon, the
# absorption, starts at the gap 2t and has its maximum at the transitions of
# the M point, and just above it Re epsilon goes below zero.
import numpy as np
from pyqula import geometry

g = geometry.honeycomb_lattice()
h = g.get_hamiltonian(has_spin=False)
h.add_sublattice_imbalance(1.0) # gap of 2t
ws = np.linspace(0.,8.,161) # frequencies in units of t
(ws,eps) = h.get_dielectric_function(energies=ws,nk=60,delta=0.1,
          thickness=3.3/1.45,length_unit=1.45,energy_unit=2.3,component="xx")

import matplotlib.pyplot as plt
plt.plot(ws,eps.real,label="Re $\\varepsilon_{xx}$")
plt.plot(ws,eps.imag,label="Im $\\varepsilon_{xx}$")
plt.xlabel("$\\omega/t$") ; plt.legend() ; plt.show()
