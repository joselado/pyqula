import style
import numpy as np
from pyqula import geometry

g = geometry.square_ribbon(40) # square ribbon, 40 sites wide
h = g.get_hamiltonian(has_spin=False) # generate the Hamiltonian
B0,y0,w = 0.03,5.,1.5 # field, position of the reversal, its width
h.add_peierls(lambda r: B0*np.tanh((r[1]-y0)/w)) # non-uniform field
(k,e,y) = h.get_bands(operator="yposition") # bands and position of states

def draw(ax, c):
    sc = ax.scatter(k, e, c=y, s=5, cmap=c.diverging, vmin=-20, vmax=20)
    style.colorbar(sc, ax, r"position across the ribbon $\langle y\rangle$")
    style.kpath(ax, k, ["0", r"$\pi$", r"$2\pi$"])
    ax.set_xlabel("momentum along the ribbon")
    ax.set_ylabel("energy [$t$]")
    ax.set_ylim(-4, -3)

style.save(draw, "hamiltonian_snake")
