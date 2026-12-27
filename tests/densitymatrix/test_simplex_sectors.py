"""Density matrix of the triangle integration when bands cross without mixing.

The two spins of a collinear magnet cross, and so do the folded bands of a
supercell. The occupations follow every band through the crossing, as the
response functions do (dostk/bandsectors.py), so the quantities that a mean
field and its response share are the same number on any mesh."""
import numpy as np

from pyqula import geometry
from pyqula.chitk import simplexchi
from pyqula.dmtk import simplexdm


def test_the_moment_is_the_splitting_times_the_transverse_response():
    """A magnet with the splitting D between its spins has the moment
    M = D chi, with chi the static transverse response at q=0, for any axis.
    This is the Goldstone mode of the mean field with U = D/M. The spins of
    the honeycomb lattice at half filling cross at the Fermi level, and with
    all the bands ordered by energy M was 0.060 for D chi = 0.046 on this
    mesh. The exact value is 0.048"""
    D,nk = 1.,20
    axis = np.array([1.,2.,2.])/3.
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange(D/2.*axis)
    sigma = np.array([[axis[2],axis[0]-1j*axis[1]],
            [axis[0]+1j*axis[1],-axis[2]]])
    dn,up = np.linalg.eigh(sigma)[1].T
    flip = np.kron(np.eye(2),np.outer(up,dn.conj())) # summed over the sites
    c = simplexchi.chi_triangle(h,energies=[0.],nk=nk,delta=1e-9,T=0.,
            pAs=[flip],pBs=[flip.conj().T])[1].ravel()[0]
    dm = simplexdm.get_dm(h,[(0,0,0)],nk=nk,T=0.)[(0,0,0)] # <c^dag_i c_j>
    M = np.sum(np.array(dm)*np.kron(np.eye(2),sigma))
    assert abs(M) > 0.05
    assert abs(abs(D*c)-abs(M)) < 1e-6*abs(M)


def test_a_folded_cell_has_the_fermi_level_and_the_energy_of_the_crystal():
    """On the mesh with the same k-points, the Fermi level, the band energy and
    the bond of the density matrix of a metal in a cell of 2x2 are the ones of
    the primitive cell. Its folded bands cross close to the Fermi level, that is
    just below half filling. It is so also when the bands come from an interpolation"""
    from pyqula.qtcitk import densitymatrix_qtci as qtci
    out = []
    for (n,nk) in ((1,16),(2,8)):
        h = geometry.square_lattice().get_supercell(n).get_hamiltonian(
                has_spin=False)
        mu = simplexdm.get_fermi4filling(h,0.45,nk=nk)
        h.add_onsite(-mu)
        V = {(0,0,0):np.ones(h.intra.shape),(1,0,0):np.ones(h.intra.shape)}
        for dm in (simplexdm.get_dm(h,list(V),nk=nk),
                qtci.get_dm_qtci(h,V,nk=nk,T=0.,tolerance=1e-9)):
            bond = np.array(dm[(1,0,0)] if n==1 else dm[(0,0,0)])
            i = int(np.argmin([np.linalg.norm(r-h.geometry.r[0]-[1.,0.,0.])
                    for r in h.geometry.r])) if n>1 else 0
            out.append([mu,simplexdm.band_energy(h,nk=nk)/n**2,
                    abs(bond[0,i])])
    assert np.max(np.abs(np.array(out)-out[0])) < 1e-6


def test_a_weak_rashba_coupling_of_a_folded_cell_has_a_linear_response():
    """The bond that flips the spin is proportional to a weak Rashba coupling.
    The two spins of a folded band are then as close as the coupling is weak,
    and the bands of the other folded momenta still cross them"""
    bond = []
    for x in (1e-4, 1e-3):
        h = geometry.square_lattice().get_supercell(2).get_hamiltonian()
        h.add_rashba(x)
        h.add_onsite(0.7)
        dm = simplexdm.get_dm(h,[(1,0,0)],nk=6,T=0.02)[(1,0,0)]
        bond.append(np.array(dm)[0,1]/x)
    assert abs(bond[1]) > 1e-2
    assert abs(bond[0]/bond[1] - 1.) < 1e-2
