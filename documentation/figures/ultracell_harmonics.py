import numpy as np
import style
from pyqula import geometry, potentials

g = geometry.triangular_lattice().get_supercell(4) # a 4x4 cell of the triangular lattice
h = g.get_hamiltonian(has_spin=False) # 16 orbitals per cell
h.add_onsite(potentials.commensurate_potential(g,n=3,minmax=[0,2])) # moire potential, periodic on the cell
n = 45 # period of the slow modulation, in moire cells
B = np.linalg.inv(np.array([g.a1,g.a2,g.a3]).T) # B@r are the coordinates along a1, a2
def V(r): # slow modulation, 0.1 t at most
    x1,x2 = 2*np.pi*(B@r)[0:2]/n
    return 0.05*(np.cos(x1) + np.cos(x2))
u = h.get_ultracell([n,n],onsite=V,emax=-1.7) # only the harmonics of V are kept
energies = np.linspace(-2.25,-1.75,201)
(k,e,a) = u.get_kdos_bands(energies=energies,delta=0.005,nk=120,mode="KPM")
(x,y,d) = u.get_ldos(e=-1.9,delta=0.001,nk=1,num_bands=400)

print("harmonics kept:",u.modulation.nharmonics)
nk, ne = len(np.unique(k)), len(energies) # k is the outer index
(k,e,a) = [z.reshape(nk,ne) for z in (k,e,a)]
uc = h.get_ultracell([n,n],emax=-1.7) # the same without the modulation
a0 = uc.get_kdos_bands(energies=energies,delta=0.005,nk=120,mode="KPM")[2]
print("total weight on the path, with and without the modulation:",a.sum(),a0.sum())
v = np.array([V(r) for r in u.geometry.r]) # the modulation on each site
d0 = u.get_ldos(e=-1.9,delta=0.001,nk=1)[2] # from every state
print("error of the LDOS from 400 states:",np.max(np.abs(d-d0))/np.max(d0),
      "of its mean:",abs(d.mean()-d0.mean())/d0.mean())
for lo,hi in [(-0.1,-0.05),(-0.05,-0.02),(-0.02,0.02),(0.02,0.05),(0.05,0.1)]:
    s = (v>=lo)&(v<hi)
    print("mean LDOS where",lo,"<= V <",hi,":",d[s].mean())

def draw(axs, c):
    im = axs[0].pcolormesh(k, e, a, cmap=c.cmap, shading="auto", vmax=np.percentile(a,99))
    style.colorbar(im, axs[0], r"spectral function $A(k,\omega)$")
    style.kpath(axs[0], k, [r"$\Gamma$", "K", "M", "K'", r"$\Gamma$"], at=[0,1/3,1/2,2/3,1])
    axs[0].set_xlabel("momentum along the k-path")
    axs[0].set_ylabel(r"energy $\omega$ [$t$]")
    s = axs[1].scatter(x, y, c=d, s=0.3, lw=0, cmap=c.cmap, vmax=np.percentile(d,99.5))
    style.colorbar(s, axs[1], r"LDOS at $\omega=-1.9t$")
    axs[1].set_aspect("equal")
    axs[1].set_xlabel(r"$x$") ; axs[1].set_ylabel(r"$y$")

style.save(draw, "ultracell_harmonics", npanels=2)
