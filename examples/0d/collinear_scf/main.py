# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





from pyqula import geometry
import numpy as np
# A honeycomb island with a Hubbard interaction. Its antiferromagnet is
# collinear, so the mean-field Hamiltonian is one Hamiltonian per spin.
g = geometry.honeycomb_lattice().get_supercell(6) # 72 sites
g.set_finite() # make it an island
h = g.get_hamiltonian() # get the Hamiltonian
# collinear=True takes every spin along z and diagonalizes each spin alone
hc,ec = h.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf="antiferro",
        collinear=True,return_total_energy=True)
# the default loop also keeps the spin-flip terms of the mean field
h0,e0 = h.get_mean_field_hamiltonian(U=3.0,filling=0.5,mf="antiferro",
        return_total_energy=True)
m = hc.get_magnetization() # one vector per site, along z
print("Total energy, collinear and default",ec,e0)
print("Largest moment along z",np.max(np.abs(m[:,2])))
print("Largest moment in the plane",np.max(np.abs(m[:,0:2])))
