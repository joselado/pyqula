# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Anderson lattice with a finite Hubbard U on the localized f orbitals, in the
# slave-rotor mean field of Florens and Georges, arXiv:cond-mat/0404334.
# The f electron is a spinon times a rotor, f = s exp(-i theta). The spinons
# hybridize with the conduction electrons into the heavy bands, with a weight
# Z = |<exp(-i theta)>|^2 for the f electron. The rotor carries the charge gap,
# and gives the rest of the weight, 1 - Z, to two Hubbard bands at about
# -U/2 and +U/2 from the level of the f orbital.
#
# We check three things:
#  1) the f spectral function integrates to one, with 1 - Z in the Hubbard bands;
#  2) at large U the hybridization of the spinons, t X, goes to the one of the
#     Kondo lattice mean field with J = 8 t^2/U;
#  3) a doped chain moves weight of the f orbital below the Fermi level.

import numpy as np
from pyqula import geometry
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.kondolattice import KondoLatticeHamiltonian

hc = geometry.chain().get_hamiltonian(has_spin=True) # conduction electrons
h = AndersonLatticeHamiltonian(hc) # one f orbital on every site

# 1) the half-filled chain, U and V in units of the hopping
h2 = h.get_mean_field_hamiltonian(U=4.0, V=0.8, nk=60, T=1e-2)
print("Z =", h2.quasiparticle_weight[0], " n_f =", h2.f_occupation[0])
es = np.linspace(-30., 30., 12001)
(ks, es, A) = h2.get_composite_spectral_function(nk=21, energies=es,
        delta=0.02)
de = es[1] - es[0]
print("weight of f at every k:", np.round(np.sum(A["ff"], axis=1)*de, 4))
hub = A["ff_incoherent"][0] # the Hubbard bands, the same at every k
print("weight of the Hubbard bands:", np.sum(hub)*de, " 1 - Z =",
        1 - h2.quasiparticle_weight[0])
print("Hubbard bands at", es[es < 0][np.argmax(hub[es < 0])],
        "and", es[es > 0][np.argmax(hub[es > 0])])

# 2) large U at a fixed Kondo coupling J = 8 t^2/U
J = 2.0
hK = KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(J=J, fermi=0.0,
        nk=60, T=1e-2, mf=(0.5, 0.0), tol=1e-8)
print("Kondo lattice V =", abs(hK.hybridization[0]))
for U in (10., 20., 40., 80.):
    t = np.sqrt(J*U/8.)
    h2 = h.get_mean_field_hamiltonian(U=U, V=t, nk=60, T=1e-2, tol=1e-8)
    print("U =", U, " t X =", abs(t*h2.rotor[0]), " Z =",
            h2.quasiparticle_weight[0])

# 3) the doped chain, 1.8 electrons per cell (c and f together)
h2 = h.get_mean_field_hamiltonian(U=4.0, V=0.8, electrons=1.8, nk=60, T=1e-2)
print("doped: mu =", h2.fermi, " n_f =", h2.f_occupation[0], " Z =",
        h2.quasiparticle_weight[0])
(ks, es, A) = h2.get_composite_spectral_function(nk=21, energies=es,
        delta=0.02)
loc = np.mean(A["ff"], axis=0) # the f spectral function summed over k
print("f weight below and above the Fermi level:", np.sum(loc[es < 0])*de,
        np.sum(loc[es > 0])*de)

# 4) an odd hybridization, t (c_{j+1} - c_{j-1}), vanishes at k=0 and k=pi, so
#    there the heavy band has no gap. A hopping tff between the f orbitals, of the
#    sign opposite to the conduction hopping, opens it, but the spinons hop with
#    Z tff, so the gap is 4 Z |tff| and not 4 |tff|.
def odd(rc, rm):
    d = rc[0] - rm[0]
    if abs(abs(d) - 1.) < 1e-3: return 0.8*np.sign(d)
    return 0.0
for tff in (0.0, -0.2):
    h2 = h.get_mean_field_hamiltonian(U=4.0, V=odd, tff=tff, rcut=1.1, nk=60,
            T=1e-2)
    Z = h2.quasiparticle_weight[0]
    es = np.array([np.linalg.eigvalsh(h2.get_hk_gen()([k, 0., 0.]))
        for k in np.linspace(0., 1., 401)]) # two bands below, two above
    print("odd hybridization, tff =", tff, " Z =", Z, " 4 Z |tff| =",
            4*Z*abs(tff), " gap:", np.min(es[:, 2]) - np.max(es[:, 1]))
