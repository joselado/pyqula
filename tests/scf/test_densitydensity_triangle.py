"""integration="triangle" of the mean-field density matrix
(dmtk/simplexdm.py): the linear simplex (triangle, tetrahedron) integration
of the occupations on the uniform k-mesh."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.dmtk import simplexdm
from pyqula.scftk.densitydensity import Vinteraction


def _haldane():
    g = geometry.honeycomb_lattice()
    h = g.get_hamiltonian(has_spin=False)
    h.add_haldane(0.1) # complex eigenvectors, so a conjugation error shows
    h.add_sublattice_imbalance(0.2)
    return h


def _directions(h):
    return [(0,0,0)]+[tuple(int(x) for x in d) for d in h.get_dict()
            if tuple(d)!=(0,0,0)]


@pytest.mark.parametrize("p", [3])
def test_step_weights_match_sampling(p):
    """The T=0 vertex weights of one simplex are the integral of the
    barycentric coordinates over its occupied part, which a uniform
    sampling of the simplex reproduces, also with two equal energies"""
    rng = np.random.default_rng(p)
    lam = rng.dirichlet(np.ones(p),size=200000)
    for e in (np.sort(rng.normal(size=p)),np.array([0.,0.,0.5,1.2])[:p]):
        E = lam@e
        for mu in np.linspace(e[0]-0.1,e[-1]+0.1,9):
            out = np.zeros(p)
            c = simplexdm._step_weights(e,p,mu,out)
            ref = (lam*(E<mu)[:,None]).mean(axis=0)
            assert abs(c-np.sum(out))<1e-14
            assert np.max(np.abs(out-ref))<5e-3


@pytest.mark.parametrize("dim", [3])
def test_full_band_has_the_uniform_mesh_weight(dim):
    """Summed over the simplices that share it, every state of a fully
    occupied band weighs 1/nk^dim, the weight of the uniform mesh, at T=0
    and at T>0 far from the band"""
    nk = 6
    es = -1.-np.random.default_rng(0).random((nk**dim,2))
    for T in (0.,1e-2):
        w = simplexdm.simplex_weights(dim,nk,es,mu=0.,T=T)
        assert np.max(np.abs(w-1./nk**dim))<1e-13


def test_bloechl_band_energy_converges_faster():
    """With c_2 = 1/24 the Bloechl term removes the leading 1/nk^2 error
    of the band energy of a curved band at fixed filling"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.9) # a metal
    ref = simplexdm.band_energy(h,nk=512,bloechl=True)
    err = abs(simplexdm.band_energy(h,nk=32,bloechl=False)-ref)
    errb = abs(simplexdm.band_energy(h,nk=32,bloechl=True)-ref)
    assert err>1e-4 # the plain linear method is visibly off at nk=32
    assert errb<err/20.


def test_insulator_density_matrix_is_the_uniform_mesh_one():
    """With the Fermi level in a gap every simplex is full or empty, so the
    density matrix is exactly the one of exact diagonalization on the same
    mesh, for every lattice vector (the Bloch phase lives in the
    interpolated field)"""
    h = _haldane()
    ds = _directions(h)
    nk = 12
    dm = simplexdm.get_dm(h,ds,nk=nk,T=0.)
    ed = h.get_density_matrix(ds=ds,nk=nk,T=1e-10)
    for d in ds:
        assert np.max(np.abs(dm[d]-ed[d]))<1e-12, d


def test_refuses_finite():
    # a Bogoliubov-de Gennes Hamiltonian is accepted, see
    # test_densitydensity_bdg_energy.py
    g = geometry.chain().supercell(4)
    g.set_finite() # a finite system has no Brillouin zone
    with pytest.raises(ValueError):
        Vinteraction(g.get_hamiltonian(has_spin=True),U=1.,filling=0.3,
                integration="triangle",load_mf=False,write=False,verbose=0)


# ------------------------------------------------------------ the SCF loop

def _ferro(integration,nk,T,mf="ferro",seed=0,**kw):
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    np.random.seed(seed)
    scf = Vinteraction(h,U=FERRO_U,filling=FERRO_FILLING,nk=nk,
            integration=integration,T=T,mf=mf,tol=1e-9,maxiter=500,
            solver="broyden_mixing",
            load_mf=False,write=False,verbose=0,**kw)
    assert scf.converged
    dm = scf.dm[(0,0,0)]
    mz = (dm[0,0]-dm[1,1]).real; mx = 2*dm[0,1].real; my = 2*dm[0,1].imag
    return scf,np.sqrt(mz**2+mx**2+my**2)


FERRO_U, FERRO_FILLING = 6.0, 0.4 # a partly polarized metal


def test_filling_is_conserved_in_a_metal():
    """The Fermi level is located on the same simplices, where the charge
    is continuous in mu, so the converged density matrix holds the
    requested filling to rounding, at T=0 and at T>0"""
    for T in (1e-7,1e-2):
        scf,m = _ferro("triangle",24,T)
        n = scf.dm[(0,0,0)].shape[0]
        assert abs(np.trace(scf.dm[(0,0,0)]).real/n-FERRO_FILLING)<1e-9
        assert m>0.05 # the state is magnetic


def test_metal_agrees_with_dense_ed():
    """A partly polarized Hubbard ferromagnet at T=0.05: the triangle mean
    field, with the Bloechl term (the default, which is not variational),
    converges at second order in 1/nk to the one of exact diagonalization
    on a mesh dense enough for that T (nk=96 holds the magnetization to
    1e-5)"""
    scf24,m24 = _ferro("triangle",24,5e-2)
    scf48,m48 = _ferro("triangle",48,5e-2)
    # from the triangle state, which only saves iterations
    scfe,me = _ferro("ed",96,5e-2,mf=scf48.mf)
    assert abs(m48-me)<3e-3
    assert abs(m48-me)<abs(m24-me)/3. # about 4
    # with the Bloechl term the total energy is already at the level of
    # the reference at nk=24 (3e-5); without it, 7e-3
    assert abs(scf24.total_energy-scfe.total_energy)<1e-4
    assert abs(scf48.total_energy-scfe.total_energy)<1e-4
    assert abs(scf48.hamiltonian.fermi-scfe.hamiltonian.fermi)<2e-3


@pytest.mark.parametrize("integration,T,nk,err", [
        ("triangle",1e-2,8,1e-9),("triangle",0.,8,1e-9),
        ("qtci",1e-2,32,1e-6)])
def test_readouts_hold_the_filling_of_the_loop(integration,T,nk,err):
    """In a metal on a coarse mesh the sum over the k-points at the Fermi
    level of the triangles gives another charge. The filling and the
    density matrix of the converged Hamiltonian, on the mesh of the loop,
    are the ones of the loop, bonds and complex entries included, and they
    hold the filling at another temperature too. With "qtci" the bands are
    interpolated again, so this holds to the tolerance of that"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.5) # complex bond entries
    h.add_exchange([0.4,0.,0.1])
    scf = Vinteraction(h,U=2.,V1=0.3,filling=0.3,nk=nk,T=T,mf="ferro",
            integration=integration,tol=1e-4,load_mf=False,write=False,
            verbose=0)
    hs = scf.hamiltonian
    ds = list(scf.dm)
    dm = hs.get_density_matrix(ds=ds,nk=nk,T=T)
    assert max(np.max(np.abs(dm[d]-scf.dm[d])) for d in ds)<err
    for Tr in (None,0.,5e-2):
        assert abs(hs.get_filling(nk=nk,T=Tr)-0.3)<err
        n = np.trace(hs.get_density_matrix(nk=nk,T=Tr)).real/2
        assert abs(n-0.3)<err
