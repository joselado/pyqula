import numpy as np
import style
from pyqula import geometry
from pyqula.andersonlattice import AndersonLatticeHamiltonian

hc = geometry.chain().get_hamiltonian(has_spin=True) # conduction electrons
h = AndersonLatticeHamiltonian(hc) # one f orbital on every site
energies = np.linspace(-4., 4., 801)
out = []
for N in (2.0, 1.8): # half filling, and 0.2 holes per cell
    h2 = h.get_mean_field_hamiltonian(U=4.0, V=0.8, electrons=N, nk=60,
            T=1e-2)
    (ks, es, A) = h2.get_composite_spectral_function(nk=101,
            energies=energies, delta=0.03)
    out.append(A["ff"])
    de = es[1] - es[0]
    loc = np.mean(A["ff"], axis=0)
    print("N", N, "mu", round(h2.fermi, 4), "Z",
          np.round(h2.quasiparticle_weight, 4), "n_f",
          np.round(h2.f_occupation, 4))
    print("  Hubbard bands at", es[es < -1][np.argmax(loc[es < -1])],
          es[es > 1][np.argmax(loc[es > 1])])
    print("  f weight below and above mu", round(np.sum(loc[es < 0])*de, 3),
          round(np.sum(loc[es > 0])*de, 3))

def draw(ax, c):
    for a, Aff, title in zip(ax, out, ("half filling", "0.2 holes per cell")):
        vmax = np.percentile(Aff, 99) # clip the heavy band, see the Hubbard bands
        im = a.pcolormesh(np.linspace(0, 1, len(Aff)), energies, Aff.T,
                cmap=c.cmap, vmin=0, vmax=vmax, shading="nearest",
                rasterized=True)
        a.set_xlabel("momentum $k/2\\pi$")
        a.set_ylabel("energy [$t$]")
        a.set_title(title)
    style.colorbar(im, ax[1], "$A_{ff}$")

style.save(draw, "pseudofermions_anderson", npanels=2)
