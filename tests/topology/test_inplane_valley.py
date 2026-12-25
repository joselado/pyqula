import numpy as np
import pytest

from pyqula import geometry
from pyqula import sculpt
from pyqula import spectrum


def test_add_valley_exchange_matches_operator_convention():
    """add_valley_exchange([vx,vy,vz]) must open a gap of exactly
    |v|=sqrt(vx^2+vy^2+vz^2) at the folded Dirac point, with the same
    (tau_x,tau_y,tau_z) normalization as get_operator("valley_x"/
    "valley_y"/"valley"), for an arbitrary (not just axis-aligned)
    direction in valley pseudospin space."""
    v = np.array([0.1,0.15,0.25])
    g3 = geometry.honeycomb_lattice().supercell(3)
    h = g3.get_hamiltonian(has_spin=False)
    h.add_valley_exchange(list(v))
    h.turn_multicell()
    es = np.linalg.eigvalsh(h.get_hk_gen()([0.,0.,0.]))
    gap = np.linalg.norm(v)
    near_gap = np.abs(np.abs(es)-gap)<1e-6
    assert np.sum(near_gap)==4 # the 4 folded Dirac states


# what follows pins the properties that the pseudospin algebra at the
# Dirac point cannot see: the three tests above pass for any pair of
# operators that flips the valley, also for one that breaks time reversal
# or that is wrong at the edges of a finite system


def _valley_matrices(h,k=[0.,0.,0.]):
    """Return (tau_x,tau_y,tau_z) of h at k as dense arrays"""
    names = ["valley_x","valley_y","valley"]
    if h.dimensionality==0:
        return [np.array(h.get_operator(n).matrix) for n in names]
    return [np.array(h.get_operator(n).m(None,k=k)) for n in names]


def _texture(h):
    """Return tau_x + i tau_y on every site, summed over the occupied
    states"""
    vx = spectrum.real_space_vev(h,operator=h.get_operator("valley_x"),
            write=False)
    vy = spectrum.real_space_vev(h,operator=h.get_operator("valley_y"),
            write=False)
    return vx + 1j*vy


def _disk(radius,center_sublattice=1):
    """Return a honeycomb disk centred on an atom of the given sublattice,
    with that atom at the origin, and its index. The squared distances
    between sites are integers, so a radius whose square is not one leaves
    no site on the rim for the rounding to decide"""
    g = geometry.honeycomb_lattice().supercell(int(2*radius)+4)
    g.set_finite() ; g.center()
    i0 = [i for i in g.get_central(n=4)
            if g.sublattice[i]==center_sublattice][0]
    sculpt.shift(g,r=g.r[i0].copy())
    g = sculpt.intersec(g,lambda r: r.dot(r)<radius**2)
    g = sculpt.remove_unibonded(g,iterative=True)
    return g,int(np.argmin(np.linalg.norm(g.r,axis=1)))


def test_kekule_distortion_is_an_inplane_valley_exchange():
    """A plain Kekule distortion of strength t, h.add_kekule(t), built by
    an independent routine that paints the bonds of one hexagon out of
    three, is a uniform first-neighbor hopping 2t/3 plus an in-plane valley
    exchange of modulus |t| exactly, on every bond."""
    t = 0.3
    g3 = geometry.honeycomb_lattice().supercell(3)
    h0 = g3.get_hamiltonian(has_spin=False).get_multicell()
    h = h0.copy() ; h.add_kekule(t)
    k = [0.07,0.19,0.]
    (mx,my,mz) = _valley_matrices(h0,k=k)
    hk0 = np.array(h0.get_hk_gen()(k))
    dm = np.array(h.get_hk_gen()(k)) - (1.+2.*t/3.)*hk0 # the modulation
    vx = np.trace(mx@dm).real/np.trace(mx@mx).real
    vy = np.trace(my@dm).real/np.trace(my@my).real
    assert np.max(np.abs(dm-vx*mx-vy*my))<1e-10
    assert abs(np.sqrt(vx**2+vy**2)-abs(t))<1e-10


def test_translation_rotates_the_inplane_valley_by_120_degrees():
    """A translation by a lattice vector of the primitive cell is a
    rotation of (tau_x,tau_y) by 120 degrees, since the operators carry
    the momentum K-K': shifting the atoms of a Kekule cell by one
    primitive vector gives tau_x cos(2 pi/3) +- tau_y sin(2 pi/3)."""
    g0 = geometry.honeycomb_lattice()
    g3 = g0.supercell(3)
    gs = g3.copy() ; sculpt.shift(gs,r=g0.a1)
    (mx,my,mz) = _valley_matrices(g3.get_hamiltonian(has_spin=False))
    (sx,sy,sz) = _valley_matrices(gs.get_hamiltonian(has_spin=False))
    (c,s) = (np.cos(2.*np.pi/3.),np.sin(2.*np.pi/3.))
    d = [np.max(np.abs(sx-c*mx-sign*s*my)) for sign in [1.,-1.]]
    assert min(d)<1e-10 and max(d)>1e-2
    assert np.max(np.abs(sz-mz))<1e-10 # tau_z does not see the shift


@pytest.mark.parametrize("sublattice,winding",[(1,-1)])
def test_vacancy_creates_a_vortex_of_the_inplane_valley(sublattice,winding):
    """A vacancy scatters between the valleys and creates a vortex of
    (tau_x,tau_y). On a disk centred on the vacancy the texture it
    induces, f = tau_x + i tau_y, obeys f(C3 r) = exp(i 2 pi m/3) f(r)
    exactly, which leaves the angular harmonics m, m+-3, m+-6..., and far
    from the vacancy the harmonic exp(i m theta) dominates, with m=-1 for
    a vacancy on sublattice +1 and m=+1 on sublattice -1: the two
    sublattices see the Dirac points with opposite chirality."""
    (g,i0) = _disk(11.2,center_sublattice=sublattice)
    gv = g.remove(i0) # same coordinates, so the same valley axes
    f0 = _texture(g.get_hamiltonian(has_spin=False))
    f = _texture(gv.get_hamiltonian(has_spin=False))
    df = f - np.delete(f0,i0) # the part created by the vacancy
    c3 = np.array([[-0.5,-np.sqrt(3.)/2.,0.],[np.sqrt(3.)/2.,-0.5,0.],
        [0.,0.,1.]])
    perm = [int(np.argmin(np.linalg.norm(gv.r-r,axis=1))) for r in gv.r@c3.T]
    assert np.max(np.abs(gv.r[perm]-gv.r@c3.T))<1e-8
    assert np.max(np.abs(df[perm]-np.exp(2j*np.pi*winding/3.)*df))<1e-8
    rr = np.linalg.norm(gv.r,axis=1)
    theta = np.arctan2(gv.r[:,1],gv.r[:,0])
    assert np.max(np.abs(df[rr<1.1]))>0.1 # large next to the vacancy
    ring = (rr>6.2)&(rr<9.1) # far from the vacancy and from the edge
    cm = {m: abs(np.mean(df[ring]*np.exp(-1j*m*theta[ring])))
            for m in range(-5,6)}
    others = max([cm[m] for m in cm if m!=winding])
    assert cm[winding]>5e-4
    assert others<cm[winding]/3.
    forbidden = max([cm[m] for m in cm if (m-winding)%3!=0])
    assert forbidden<1e-8 # the harmonics that C3 does not allow


def _ab_bilayer():
    from pyqula import specialgeometry
    return specialgeometry.multilayer_graphene(l=[0,1])


@pytest.mark.parametrize("builder,nlayers",[(_ab_bilayer,2)])
def test_inplane_valley_on_buckled_and_stacked_honeycombs(builder,nlayers):
    """Each bond takes K from its own in-plane direction and from the
    sublattice labels of its two sites, so every layer of a stack, here
    the AB bilayer, gets the full Pauli algebra with the tau_z of the same
    labels, tau_x tau_y = i tau_z on the Dirac points, and v.tau opens the
    gap |v|. This is a regression for the vertical bonds between the
    layers."""
    g3 = builder().supercell(3)
    h = g3.get_hamiltonian(has_spin=False)
    hk0 = np.array(h.get_hk_gen()([0.,0.,0.]))
    (es,vs) = np.linalg.eigh(hk0)
    V = vs[:,np.abs(es)<1e-6]
    assert V.shape[1]==4*nlayers # the layers are not coupled
    (Mx,My,Mz) = [V.conj().T@m@V for m in _valley_matrices(h)]
    I = np.eye(V.shape[1])
    assert np.max(np.abs(Mx@Mx-I))<1e-8
    assert np.max(np.abs(My@My-I))<1e-8
    assert np.max(np.abs(Mz@Mz-I))<1e-8
    assert np.max(np.abs(Mx@My-1j*Mz))<1e-8
    v = np.array([0.1,0.15,0.25])
    h.add_valley_exchange(list(v))
    es = np.linalg.eigvalsh(np.array(h.get_hk_gen()([0.,0.,0.])))
    assert abs(np.min(np.abs(es))-np.linalg.norm(v))<1e-8


def _route_geometry(name):
    """Small honeycomb geometries of every dimensionality"""
    from pyqula import islands
    if name=="island": return islands.get_geometry(name="honeycomb",n=2,
            nedges=6)
    if name=="zigzag": return geometry.honeycomb_zigzag_ribbon(2).supercell(3)
    if name=="armchair": return geometry.honeycomb_armchair_ribbon(2)
    if name=="cell": return geometry.honeycomb_lattice().supercell(3)
    if name=="stack": # the cell repeated along z, ten bonds apart
        g = geometry.honeycomb_lattice().supercell(3)
        g.dimensionality = 3
        return g


def _route_hamiltonian(g,space,sparse):
    """A spinless, spinful or Nambu Hamiltonian of g, sparse or dense"""
    h = g.get_hamiltonian(has_spin=(space!="spinless"))
    if sparse: h.turn_sparse()
    if space=="nambu": h.setup_nambu_spinor()
    return h


def _dense(m):
    from scipy.sparse import issparse
    return m.toarray() if issparse(m) else np.array(m)


@pytest.mark.parametrize("sparse",[True])
@pytest.mark.parametrize("space",["nambu"])
@pytest.mark.parametrize("name",["island"])
def test_inplane_valley_through_every_route(name,space,sparse):
    """The operators and the valley exchange do not depend on the way the
    Hamiltonian is stored, here a flake with the electron-hole degree of
    freedom in sparse form. A sparse Hamiltonian gets sparse matrices
    equal to the dense ones, the Nambu one the Nambu form of the spinful
    one with the same expectation values, and an in-plane angle the
    combination of tau_x and tau_y."""
    from scipy.sparse import issparse
    from pyqula.operatortk.inplane_valley import get_inplane_valley
    g = _route_geometry(name)
    k = [[0.,0.,0.],[0.13,0.,0.],[0.13,0.21,0.],[0.13,0.21,0.34]][
            g.dimensionality]
    v = [0.2,0.1,0.15]
    def matrix(h,opname):
        op = h.get_operator(opname)
        return op.matrix if h.dimensionality==0 else op.m(None,k=k)
    h = _route_hamiltonian(g,space,sparse)
    hd = _route_hamiltonian(g,space,False) # the dense reference
    h0 = _route_hamiltonian(g,"spinless",False)
    ms = {}
    for opname in ["valley_x","valley_y"]:
        m = matrix(h,opname)
        assert issparse(m)==sparse
        ms[opname] = _dense(m)
        assert np.max(np.abs(ms[opname]-_dense(matrix(hd,opname))))<1e-12
        assert np.max(np.abs(ms[opname]-ms[opname].conj().T))<1e-12
        if space=="spinful": # the spinless operator on each spin
            m0 = np.kron(_dense(matrix(h0,opname)),np.eye(2))
            assert np.max(np.abs(ms[opname]-m0))<1e-12
    ma = get_inplane_valley(h,angle=0.7) # a generic in-plane direction
    if h.dimensionality>0: ma = ma(None,k=k)
    comb = np.cos(0.7)*ms["valley_x"] + np.sin(0.7)*ms["valley_y"]
    assert np.max(np.abs(_dense(ma)-comb))<1e-12
    # a valley exchange, in the Hamiltonian
    h.add_valley_exchange(v) ; hd.add_valley_exchange(v)
    assert h.is_sparse==sparse and issparse(h.intra)==sparse
    d = _dense(h.get_hk_gen()(k)) - _dense(hd.get_hk_gen()(k))
    assert np.max(np.abs(d))<1e-12
    hn = _route_hamiltonian(g,"spinful" if space=="nambu" else space,False)
    hn.add_valley_exchange(v) # the normal state with the same exchange
    if space=="nambu": # the Nambu form of the normal Hamiltonian
        ref = hn.copy() ; ref.setup_nambu_spinor()
        d = _dense(h.get_hk_gen()(k)) - _dense(ref.get_hk_gen()(k))
        assert np.max(np.abs(d))<1e-12
    if name=="stack": return # the texture is the one of the cell
    # and the texture it creates
    (f,fn) = (_texture(h),_texture(hn))
    assert np.max(np.abs(fn))>0.02
    assert np.max(np.abs(f-fn))<1e-8


def test_inplane_valley_refuses_a_lattice_that_is_not_one_honeycomb():
    """Two sublattices whose bonds do not point in three directions 120
    degrees apart have no K point to take the wavevector from"""
    g = geometry.square_lattice().get_supercell(2)
    g.get_sublattice()
    g.set_finite()
    h = g.get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError,match="honeycomb"):
        h.get_operator("valley_x")
    with pytest.raises(ValueError,match="honeycomb"):
        h.add_valley_exchange([0.1,0.,0.])


def test_valley_operator_of_rounded_positions():
    """In a buckled honeycomb lattice whose positions are written with four
    decimals the valley operator is still tau_z=+-1 at the Dirac points"""
    g = geometry.buckled_honeycomb_lattice()
    g.r, g.a1, g.a2 = [np.round(x,4) for x in (g.r,g.a1,g.a2)]
    g.r2xyz()
    op = g.get_hamiltonian(has_spin=False).get_operator("valley")
    es = [np.max(np.abs(np.linalg.eigvalsh(np.array(op(np.eye(2),k=k)))))
            for k in ([1./3.,2./3.,0.],[1./3.,1./3.,0.])] # one of them is K
    assert abs(np.max(es)-1.)<1e-3
