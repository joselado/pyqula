import numpy as np
import style
from pyqula import geometry, spinwaves
g = geometry.honeycomb_lattice()
s3 = np.sqrt(3.)
bonds = [np.array([1.,0.,0.]),np.array([-.5,s3/2,0.]),np.array([-.5,-s3/2,0.])]
axes = [] # the cubic axes x, y, z, with [111] along -z
for angle in [-90.,30.,150.]:
    p = np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle)),0.])
    axes.append(np.sqrt(2./3.)*p-np.array([0.,0.,1.])/s3)
K = 1.0 # Kitaev coupling
def J(r1,r2): # the exchange tensor of a pair
    d = r2-r1
    for b,e in zip(bonds,axes):
        if np.linalg.norm(d-b)<1e-6 or np.linalg.norm(d+b)<1e-6:
            return 2*K*np.outer(e,e) # 2K S^g S^g on a g bond
    return 0.
def kitaev(h): # the Kitaev model in a field h along [111]
    sm = spinwaves.SpinModel(g)
    sm.spins = 0.5*np.ones(2) # spin 1/2
    sm.add_exchange(J,rcut=1.1)
    sm.add_field([0.,0.,-h])
    return sm
Ts = np.linspace(0.05,4.,40) # temperatures
fields = np.linspace(2.5,6.,15) # fields above the threshold 2K
kmap = np.array([kitaev(h).get_magnon_thermal_hall(T=Ts,nq=36,method="derivative")/Ts
                 for h in fields]) # kappa_xy/T on the (field, T) plane
sm = kitaev(3.0)
kp = sm.get_magnon_thermal_hall(T=Ts,nq=24,method="plaquette")/Ts # plaquettes, as on the page
kd = sm.get_magnon_thermal_hall(T=Ts,nq=24,method="derivative")/Ts
print("largest kappa/T",np.max(kmap),"at h=3:",np.max(kd),"at T =",Ts[np.argmax(kd)])

def draw(axs, c):
    im = axs[0].imshow(kmap, origin="lower", aspect="auto", cmap=c.cmap,
                       extent=[Ts[0],Ts[-1],fields[0],fields[-1]])
    axs[0].set_xlabel("temperature $T$ [$K$]")
    axs[0].set_ylabel("field $h$ [$K$]")
    style.colorbar(im, axs[0], r"$\kappa_{xy}/T$")
    axs[1].plot(Ts, kp, color=c.blue, label="plaquettes")
    axs[1].plot(Ts, kd, color=c.orange, ls="--", label="derivative")
    axs[1].set_xlabel("temperature $T$ [$K$]")
    axs[1].set_ylabel(r"$\kappa_{xy}/T$ at $h=3K$")
    axs[1].legend()

style.save(draw, "spin_magnonthermalhall", npanels=2)
