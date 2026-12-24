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


@pytest.mark.parametrize("integration,nk,err", [("triangle",8,1e-9),
        ("qtci",16,1e-6)])
def test_readouts_at_a_given_chemical_potential(integration,nk,err):
    """A loop at a given chemical potential holds no filling, and its
    readouts on its mesh are still the ones of the loop: the density matrix
    with its complex bonds, the charge and the band energy. At another
    temperature the chemical potential stays"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.5) # complex bond entries
    h.add_exchange([0.4,0.,0.1])
    scf = Vinteraction(h,U=2.,V1=0.3,fermi=-1.,nk=nk,T=1e-2,mf="ferro",
            integration=integration,tol=1e-4,load_mf=False,write=False,
            verbose=0)
    hs = scf.hamiltonian
    ds = list(scf.dm)
    dm = hs.get_density_matrix(ds=ds,nk=nk)
    assert max(np.max(np.abs(dm[d]-scf.dm[d])) for d in ds)<err
    n = np.trace(scf.dm[(0,0,0)]).real/2
    assert abs(hs.get_filling(nk=nk)-n)<err
    # the reference integrates the exact bands over the same simplices
    ref = simplexdm.get_dm(hs,ds,nk=nk,T=0.2)
    dm = hs.get_density_matrix(ds=ds,nk=nk,T=0.2)
    assert max(np.max(np.abs(dm[d]-ref[d])) for d in ds)<err
    # the energy, against the k-sum of a dense mesh, and against the one of
    # the state in a small field, which is integrated in the same way
    e = hs.get_total_energy(nk=nk)
    assert abs(e-hs.get_total_energy(nk=150))<1e-4
    hb = hs.copy()
    hb.add_exchange([0.,0.,1e-5])
    assert abs(hb.get_total_energy(nk=nk)-e)<2e-5


@pytest.mark.parametrize("integration",["ed","triangle"])
def test_readouts_take_the_mesh_of_the_loop(integration):
    """The state holds its filling on the mesh of its loop, so this is the
    mesh of a readout called without nk"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=True)
    h.add_exchange([0.4,0.2,0.1])
    h = h.get_mean_field_hamiltonian(U=1.,filling=0.3,nk=6,mf="ferro",
            integration=integration,write=False)
    assert abs(h.get_filling()-0.3)<1e-9
    assert abs(np.trace(h.get_density_matrix()).real/2-0.3)<1e-9
    assert abs(np.sum(h.get_vev())/2-0.3)<1e-9


def _loop_state(nk=12,integration="triangle"):
    """A ferromagnet with Rashba coupling at filling 0.3, from a triangle
    loop on a mesh whose points hold 0.33"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.1)
    h.add_exchange([0.3,0.1,0.2])
    return h.get_mean_field_hamiltonian(U=1.,filling=0.3,nk=nk,T=1e-3,
            mf="ferro",integration=integration,write=False)


def test_energy_differences_after_a_simplex_loop():
    """The band energy below any Fermi energy keeps the simplices, so its
    slope at the Fermi level is zero, and at a finite one it is close to the
    k-sum of a dense mesh. The energy of the same state as a supercell and
    as a Nambu Hamiltonian is the same number on the same k-points"""
    h = _loop_state()
    e0 = h.get_total_energy()
    assert abs(h.get_total_energy(fermi=1e-6)-e0)<1e-7
    assert abs(h.get_total_energy(fermi=0.7)
            -h.get_total_energy(nk=200,fermi=0.7))<4e-3
    def on_points(h):
        return h.get_total_energy(kp=h.geometry.get_kmesh(nk=h.nk))
    e = on_points(h)
    assert abs(e-e0)>1e-3 # the two quadratures differ on this mesh
    hn = h.copy()
    hn.setup_nambu_spinor()
    assert abs(on_points(hn)-e)<1e-10
    for n in [(2,1),(2,2)]:
        assert abs(on_points(h.get_supercell(n))/np.prod(n)-e)<1e-10


def test_readouts_without_the_simplex_weights():
    """The points of the mesh of a triangle loop do not hold its charge. The
    readouts of the states made from the one of the loop, which have no
    weights, are still close to it"""
    h = _loop_state()
    m = h.get_magnetization()[0]
    hn = h.copy()
    hn.setup_nambu_spinor()
    hs = [h.get_supercell(n) for n in [(2,1),(2,2)]]
    assert all(abs(hi.get_filling()-0.3)<0.01 for hi in hs)
    for hi in hs+[hn]:
        assert np.max(np.abs(hi.get_magnetization()-m))<3e-3


def test_operators_applied_inside_the_k_sum_take_the_simplices():
    """An operator given only by its action has the expectation value of its
    matrix after a simplex loop, at any temperature, and after a loop with a
    partly filled level. The unfolding projector depends on k and differs
    between the two ends of the zone of the supercell. Its value on the mesh
    of the loop is the one of a dense closed mesh to second order in 1/nk"""
    from pyqula.operators import Operator
    def blind(h,name):
        m = h.get_operator(name).get_matrix()
        return Operator(lambda v,k=None: m@v)
    for (integration,nk) in [("triangle",[6,8]),("qtci",8),("ed",6)]:
        h = _loop_state(nk=nk,integration=integration)
        for T in (None,0.,0.05):
            for s in ("sx","sy","sz"):
                assert abs(h.get_single_vev(blind(h,s),T=T)
                        -h.get_single_vev(s,T=T))<1e-6
    g = geometry.square_lattice().get_supercell(2,store_primal=True)
    h = g.get_hamiltonian()
    h.add_exchange([0.3,0.1,0.2])
    h.add_onsite(lambda r: 0.5*(np.sum((r-g.r[0])**2)<1e-2))
    h = h.get_mean_field_hamiltonian(U=1.,filling=0.3,nk=12,T=1e-2,
            mf="ferro",integration="triangle",write=False)
    n = 60 # trapezoid rule over the zone, both ends included
    x,c = np.arange(n+1)/n,np.ones(n+1)/n
    c[[0,-1]] /= 2.
    hk,op,ref = h.get_hk_gen(),h.get_operator("unfold"),0.
    for (kx,cx) in zip(x,c):
        for (ky,cy) in zip(x,c):
            k = [kx,ky,0.]
            e,v = np.linalg.eigh(hk(k))
            f = 1./(1.+np.exp(e/h.temperature))
            ref += cx*cy*np.sum(f*(np.conj(v)*op.m(v,k=k)).real)
    assert abs(h.get_single_vev("unfold")-ref)<0.01*ref


def test_moment_after_set_filling_is_converged():
    """set_filling fixes the charge on its own mesh, which is too coarse for
    the moment of a metal"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.add_exchange([0.2,0.1,0.2])
    for f in [0.2,0.35]:
        h.set_filling(f)
        ref = h.copy()
        ref.set_filling(f,nk=200)
        ref = ref.get_magnetization(nk=200)[0]
        err = np.max(np.abs(h.get_magnetization()[0]-ref))
        assert err<0.2*np.max(np.abs(ref))
        assert abs(h.get_filling()-f)<1e-9


def test_energy_of_a_simplex_loop_with_one_nk_per_direction():
    """The energy on the mesh [12,16] of the loop is integrated over its
    triangles, with and without nk, close to a dense mesh of the same bands,
    where the points of the mesh are 1e-3 off. The mesh [12,12] is the mesh
    12. A supercell repeated differently in each direction integrates over
    its own triangles, and one of a "qtci" loop, whose grid has the same
    points in every direction, sums the points"""
    h = _loop_state(nk=[12,16])
    e = h.get_total_energy()
    dense = h.get_total_energy(nk=200)
    assert abs(e-dense)<4e-4
    assert abs(h.get_total_energy(nk=[12,16])-e)<1e-12
    assert abs(h.get_supercell((2,1)).get_total_energy()/2-dense)<4e-4
    points = h.get_total_energy(kp=h.geometry.get_kmesh(nk=[12,16]))
    assert abs(points-dense)>8e-4
    h = _loop_state()
    assert abs(h.get_total_energy(nk=[12,12])-h.get_total_energy())<1e-12
    hs = _loop_state(nk=16,integration="qtci").get_supercell((2,1))
    assert abs(hs.get_filling()-0.3)<5e-3
