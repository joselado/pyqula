# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Spin susceptibility of an open Anderson chain with one hole, in the
# slave-rotor mean field. The f electron is a spinon times a rotor,
# f = s exp(-i theta), and the rotor carries only the charge. So the spin of
# the f orbital is the spin of its spinon, and the spin response is the
# bubble of the spinons and the conduction electrons, without a factor Z.
#
# With an odd number of electrons one spinon level holds one fermion, and it
# is a free moment. Its weight at zero frequency, the Curie weight C, is in
# chi as a peak of width delta, and with curie=True it is returned apart from
# chi. Then the isothermal static response is chi(0) - C/T. The Curie weight
# is computed with a small delta, below the spacing of the levels.
# Since the constraint of the spinons holds on average, a free orbital has
# C = 1/8 for S_zz, half of the 1/4 of a free spin 1/2.

import numpy as np
from pyqula import geometry
from pyqula.andersonlattice import AndersonLatticeHamiltonian

L = 6 # sites of the open chain, each with a conduction and an f orbital
g = geometry.chain().get_supercell(L)
g.dimensionality = 0 # a finite chain
h = AndersonLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
h2 = h.get_mean_field_hamiltonian(U=4.0, V=1.0, electrons=2*L-1, T=5e-3)
print("Z of every f orbital:", np.round(h2.quasiparticle_weight, 3))

es = np.linspace(0., 3., 601)
(es, chi, c) = h2.get_moment_spinchi(energies=es, component="zz",
        orbitals="f", delta=0.02, curie=True)
szz = np.array([chi[:, i, i].imag/np.pi for i in range(L)]) # S_zz(i,w), w>0
de = es[1] - es[0]
print("inelastic weight below w=3:", np.round(np.sum(szz, axis=1)*de, 4))

# the free moment: its Curie weight, and the static response chi(0) - C/T
(e0, chi0, curie) = h2.get_moment_spinchi(energies=[0.], component="zz",
        orbitals="f", delta=1e-4, curie=True)
print("Curie weight of every f orbital:", np.round(np.diag(curie).real, 4))
static = chi0[0] - curie/h2.temperature
print("static isothermal response of the f orbitals:",
        np.round(np.diag(static).real, 2))

# the transverse response is twice the longitudinal one without a field
(es, chip, c) = h2.get_moment_spinchi(energies=es, component="+-",
        orbitals="f", delta=0.02, curie=True)
print("chi^{+-} = 2 chi^zz:", np.allclose(chip, 2*chi))

import matplotlib.pyplot as plt
plt.imshow(szz.T, aspect="auto", origin="lower", cmap="inferno",
        extent=[-0.5, L-0.5, es[0], es[-1]],
        vmax=np.percentile(szz, 99))
plt.xlabel("f orbital")
plt.ylabel("frequency w")
plt.title("S_zz(i,w) of the open Anderson chain with one hole")
plt.colorbar()
plt.show()
