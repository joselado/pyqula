import numpy as np
import style
from pyqula import geometry
from pyqula import islands
g0 = geometry.honeycomb_lattice() # primitive geometry, the lattice of the flake
g = islands.get_geometry(name="honeycomb",n=30,nedges=6) # hexagonal flake
h = g.get_hamiltonian() # Hamiltonian of the flake
kpath = g.get_unfolded_kpath(g0=g0,nk=200) # k-path of the primitive cell
R = np.max(np.linalg.norm(g.r,axis=1)) # radius of the flake
w = lambda r: np.exp(-np.sum(r**2)/(R/2)**2) # smooth envelope
ds = [] # spectral function without and with the envelope
for envelope in [None,w]:
    op = h.get_operator("unfold",g0=g0,envelope=envelope) # Bloch states
    (k,e,d) = h.get_kdos_bands(operator=op,mode="KPM",delta=5e-2,
            kpath=kpath) # unfolded weight, with the KPM
    ds.append(d)

nk, ne = len(np.unique(k)), len(np.unique(e)) # k is the outer index
(k,e) = [a.reshape(nk,ne) for a in (k,e)]
ds = [d.reshape(nk,ne)/np.max(d) for d in ds] # each one normalized to one

def draw(ax, c):
    titles = ["sharp edge", "smooth envelope"]
    for (axi,d,t) in zip(ax,ds,titles):
        im = axi.pcolormesh(k/k.max(), e, d, cmap=c.cmap, shading="auto",
                vmax=np.percentile(d,99))
        axi.set_title(t)
        axi.set_xticks([0,1/3,1/2,2/3,1]) # the default path
        axi.set_xticklabels([r"$\Gamma$", "K", "M", "K'", r"$\Gamma$"])
        axi.set_xlabel("momentum along the k-path")
    ax[0].set_ylabel(r"energy $\omega$ [$t$]")
    style.colorbar(im, ax[1], r"$A(\mathbf{k},\omega)$, normalized")

style.save(draw, "unfolding_flake", npanels=2)
