import numpy as np
import style
from pyqula import geometry
from pyqula.kondolattice import KondoLatticeHamiltonian

n = 10 # sites of the open chain
g = geometry.chain().get_supercell(n)
g.dimensionality = 0 # a finite chain
hc = g.get_hamiltonian(has_spin=True) # conduction electrons
x = np.array(g.r)[:, 0] # positions along the chain

def form_factor(rc, rm): # the two first neighbors, with opposite signs
    d = rc[0] - rm[0]
    if abs(abs(d) - 1.0) < 1e-6: return np.sign(d)/np.sqrt(2.)
    return 0.0

Jp = 1.5 # J' of the Kondo term J'(psi^dag sigma psi).S, in units of t
energies = np.linspace(-1.5, 1.5, 601)
out = []
for alpha in (1.0, 2.0): # the coupling of the two end moments is alpha J
    def J(rc, rm): # read at the site of the moment
        end = min(abs(rm[0] - x.min()), abs(rm[0] - x.max())) < 1e-6
        return 2*Jp*alpha if end else 2*Jp
    h = KondoLatticeHamiltonian(hc)
    h2 = h.get_mean_field_hamiltonian(J=J, form_factor=form_factor,
            fermi=-0.6, mf=(1.0, 0.0), T=1e-2, tol=1e-7, maxiter=40000)
    (ks, es, A) = h2.get_composite_spectral_function(energies=energies,
            delta=0.02, J=J, gamma_f=0.05, site=list(range(n)))
    out.append(A["FF"][:, 0, :])
    print("alpha", alpha, "V", np.round(np.abs(h2.hybridization), 3))
    print("  conduction electrons", np.round(np.sum(h2.conduction_occupation), 3))
    w = np.abs(4*h2.hybridization/(3*np.array([J(r, r) for r in g.r])))**2
    print("  weight of F", np.round(w, 3))
    print("  maximum of A_FF at", np.round(es[np.argmax(A["FF"][:, 0, :], axis=1)], 3))
    print("  A_FF(0)", np.round(A["FF"][:, 0, len(es)//2], 3))

def draw(ax, c):
    for a, AFF, title in zip(ax, out, ("the same $J$ on every moment",
                                       "twice the $J$ on the end moments")):
        im = a.pcolormesh(np.arange(n), energies, AFF.T, cmap=c.cmap, vmin=0,
                          vmax=0.5, shading="nearest", rasterized=True)
        a.set_xlabel("site")
        a.set_ylabel("energy [$t$]")
        a.set_title(title)
    style.colorbar(im, ax[1], "$A_{FF}$")

style.save(draw, "pseudofermions_kondoformfactor", npanels=2)
