# Tests of the triangle and qtci integrations of the second-harmonic
# conductivity (conductivitytk/shgsimplex.py). Each one checks the new
# k-integration against an independent path (the grid sum of shg.py, a
# brute-force quadrature of one simplex) or against an exact relation,
# never against a recorded number.
import numpy as np
import pytest

from pyqula import geometry
from pyqula import conductivity
from pyqula.conductivitytk import shg
from pyqula.conductivitytk import kubo
from pyqula.conductivitytk import shgsimplex


def _gapped_honeycomb(has_spin=False):
    """Two-band model with broken inversion, gap 0.6 t"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_sublattice_imbalance(0.3)
    return h


def _triangular_three_sublattice():
    """Three bands with no inversion and no degeneracy, so that the
    products of two resonances of three different bands are present"""
    g = geometry.honeycomb_lattice()
    g.x = np.array([-0.5,0.5,-1.0])
    g.y = np.array([0.,0.,np.sqrt(3)/2])
    g.z = np.zeros(3)
    g.xyz2r()
    g.has_sublattice = False
    g.get_fractional()
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite([-3.,0.5,3.])
    return h


def _quadrature(f, n=400):
    """Average of f(u,v) over the unit triangle u,v >= 0, u+v <= 1, by
    Gauss-Legendre on the square mapped onto the triangle (u = s(1-t),
    v = st, Jacobian s)"""
    x,w = np.polynomial.legendre.leggauss(n)
    x = 0.5*(x+1.) ; w = 0.5*w
    s,t = np.meshgrid(x,x,indexing="ij")
    ws = np.outer(w,w)*s
    return np.sum(ws*f(s*(1.-t),s*t))/np.sum(ws)


def _buffers():
    return np.zeros(4),np.zeros((4,4),dtype=np.complex128),np.zeros(48)


def test_simplex_averages_against_quadrature():
    """The Hermite-Genocchi average of one resonance over a triangle with a
    linear energy is exact. The average of a product of two resonances is
    exact when the two energies differ by a constant on the triangle, and
    the confluent cases (all vertex energies equal) reproduce the value at
    a point"""
    z = 0.7+0.05j
    x,F,hb = _buffers()
    for e in [np.array([0.0,1.0,0.3]),np.array([0.6,0.72,0.69]),
              np.array([0.7,0.7,0.70001])]:
        E = lambda u,v: e[0]+(e[1]-e[0])*u+(e[2]-e[0])*v
        ref = _quadrature(lambda u,v: 1./(z-E(u,v)))
        got = shgsimplex._single_average(e.copy(),3,z,x,F,hb)
        assert abs(got-ref)<1e-5*abs(ref)
        c = e+0.37 # C - A constant: x(k,s) is linear on the prism
        ref = _quadrature(lambda u,v: 1./((z-E(u,v))*(2*z-2*(E(u,v)+0.37))))
        got = shgsimplex._product_average(e.copy(),c.copy(),3,z,x,F,hb)
        assert abs(got-ref)<1e-5*abs(ref)
    a = np.full(3,0.6) ; c = np.full(3,0.9)
    got = shgsimplex._product_average(a,c,3,z,x,F,hb)
    assert abs(got-1./((z-0.6)*(2*z-1.8)))<1e-12
    a = np.full(3,0.6) ; c = np.full(3,0.6) # double resonance at a point
    got = shgsimplex._product_average(a,c,3,z,x,F,hb)
    assert abs(got-1./((z-0.6)*(2*z-1.2)))<1e-10


def test_triangle_agrees_with_the_grid_at_large_broadening():
    """At a broadening the grid resolves, the grid sum is converged and the
    triangle result must approach it at second order in 1/nk for a
    two-band model, where every resonant factor is integrated exactly on
    the interpolated bands"""
    h = _gapped_honeycomb()
    ws = [0.4,0.9,1.5,2.5]
    kw = dict(energies=ws,T=1e-3,delta=0.1,components="xxx")
    _,ref = h.get_shg_conductivity(nk=192,**kw)
    _,ref2 = h.get_shg_conductivity(nk=96,**kw)
    scale = np.max(np.abs(ref))
    assert np.max(np.abs(ref-ref2))<1e-3*scale # the grid is converged
    err = []
    for nk in [64,128]:
        _,s = h.get_shg_conductivity(nk=nk,integration="triangle",**kw)
        err.append(np.max(np.abs(s-ref))/scale)
    assert err[1]<1e-2
    assert 3.<err[0]/err[1]<5.


def _three_site_chain():
    """A chain with three sites per cell and no inversion"""
    g = geometry.chain()
    g.a1 = np.array([3.,0.,0.])
    g.x = np.array([0.0,1.0,2.1]) ; g.y = np.zeros(3) ; g.z = np.zeros(3)
    g.xyz2r()
    g.has_sublattice = False
    g.update_reciprocal() ; g.get_fractional()
    def tij(r1,r2): # first neighbors at distances 1.0, 1.1 and 0.9
        dr = np.linalg.norm(r1-r2)
        return -1. if 0.5<dr<1.2 else 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    h.add_onsite([-1.,0.3,1.2])
    return h


def test_qtci_reproduces_the_triangle_result_on_the_same_mesh():
    """With integration='qtci' the band energies and weights come from a
    quantics tensor cross interpolation; the simplex integral on top is the
    same, so on the same 2^R mesh the two agree to the interpolation
    tolerance"""
    h = _gapped_honeycomb()
    kw = dict(energies=[0.4,0.9,2.0],nk=64,T=1e-3,delta=1e-2,
            components=["xxx","yxy"])
    _,s_tri = h.get_shg_conductivity(integration="triangle",**kw)
    _,s_q = h.get_shg_conductivity(integration="qtci",tolerance=1e-8,**kw)
    for c in ["xxx","yxy"]:
        scale = np.max(np.abs(s_tri[c]))
        assert np.max(np.abs(s_q[c]-s_tri[c]))<1e-4*scale


def test_supercell_gives_the_response_of_the_primitive_cell():
    """The folded bands of a 2x2 cell cross, and they are followed through
    the crossings, so the cell gives the numbers of the primitive one on the
    same k-points. The response per area does not depend on the cell"""
    h = _gapped_honeycomb()
    kw = dict(energies=[0.4,1.0,1.6],T=0.05,delta=0.1,components="xxx",
            integration="triangle")
    _,s1 = h.get_shg_conductivity(nk=12,**kw)
    _,s2 = h.get_supercell(2).get_shg_conductivity(nk=6,**kw)
    assert np.max(np.abs(s1-s2))<1e-6*np.max(np.abs(s1))


def test_response_across_a_ladder_agrees_with_the_grid():
    """A ladder of two dimerized chains has a mirror that exchanges them and
    no inversion. A field across the ladder joins the bonding and the
    antibonding bands, so sigma_xyy and sigma_yxy come from the terms with
    bands of the two kinds, and the triangles give the mean over the mesh"""
    g = geometry.chain().get_supercell(2)
    r = np.array(g.r) ; y = np.array([0.,1.,0.])
    g.r = np.concatenate([r-y/2,r+y/2]) ; g.r2xyz()
    g.has_sublattice = False
    def tij(r1,r2): # along the chains
        d = np.abs(r1-r2)
        return 1. if abs(np.sum(d**2)-1.)<1e-3 and d[1]<0.5 else 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    m = np.diag([0.4,-0.4,0.4,-0.4]).astype(complex) # onsite energies
    m[0,1] = m[2,3] = 1.5 # the strong bond, inside the cell
    m[0,2] = 0.9 ; m[1,3] = 0.4 # the rungs
    h.intra = m + np.triu(m,1).T
    kw = dict(energies=[0.6,1.4],T=0.05,delta=0.1,
            components=["xxx","xyy","yxy"])
    _,sg = h.get_shg_conductivity(nk=1000,integration="grid",**kw)
    _,st = h.get_shg_conductivity(nk=300,integration="triangle",**kw)
    for c in kw["components"]:
        assert np.max(np.abs(st[c]-sg[c]))<5e-3*np.max(np.abs(sg[c]))


def _kernels_on_the_same_fields(h,trip,nk,ws,delta):
    """Both simplex kernels, the source kernel (the default) and the
    direct sum over simplices, on the same fields of the uniform mesh"""
    sym = shgsimplex._symmetrized_triplets(trip)
    tms,dirs,d,hkgen,cellvol,scale = shg._derivative_tensors(h)
    tol = 1e-6*scale
    cat = shgsimplex._term_catalogue(tms.shape[1])
    ks = kubo._kmesh(h,nk)
    es,W = shgsimplex._fields(tms,dirs,d,hkgen,ks,1e-3,
            np.array(sym,dtype=np.int64),cat,tol)
    terms,W = shgsimplex._prune(cat[0],W)
    out = [shgsimplex._sigma_from_fields(h.dimensionality,nk,es,terms,W,
            np.array(ws),delta,cellvol,tol,kernel=k)
            for k in ["sources","simplices"]]
    return out,terms


def test_source_kernel_equals_the_direct_sum():
    """The source kernel builds the coefficients of the simplex sum once
    and then sums them per frequency. It decides its Taylor branches on
    delta and the direct sum per frequency, but it keeps the rounding of
    every simplex within 3e-11 of its peak over the window, with the
    energy bins and the split along the Newton table, so the two agree to
    1e-12 of the largest value (measured 1e-14 to 6e-14; 5e-11 before the
    split), not to the discretization error. A two-band model (only
    single resonances and the exact product cases), a three-band one
    (products of three different bands, with the prism pieces) and a
    three-band chain (segments), at a broadening below the energy spacing
    of the mesh, where many nodes fall in the Taylor clusters"""
    cases = [(_gapped_honeycomb(),[(0,0,0)],40,[0.35,0.8,1.5,2.6]),
            (_triangular_three_sublattice(),[(0,0,0),(1,0,1)],24,
                [1.2,2.0,3.0,4.5]),
            (_three_site_chain(),[(0,0,0)],300,[0.8,1.4,2.2])]
    for h,trip,nk,ws in cases:
        for delta in [1e-3,2e-2]:
            (new,old),terms = _kernels_on_the_same_fields(h,trip,nk,ws,delta)
            scale = np.max(np.abs(old))
            assert scale>0.
            assert np.max(np.abs(new-old))<1e-12*scale
        three = (terms[:,0]==shgsimplex._PRODUCT) & (terms[:,3]!=terms[:,4]) \
                & ((terms[:,1]!=terms[:,3]) | (terms[:,2]!=terms[:,4]))
        if len(h.geometry.r)==3: # products of three different bands
            assert np.any(three)
    with pytest.raises(ValueError) as err:
        shgsimplex._sigma_from_fields(2,4,None,None,None,[1.],1e-2,1.,1e-6,
                kernel="direct")
    for name in shgsimplex._kernels: assert name in str(err.value)


def test_mesh_error_of_the_triangles_at_zero_frequency_is_reported():
    """The 1/w^2 prefactor multiplies the error of the linear interpolation,
    which goes down only as 1/nk^2. In a magnetic insulator at w = 0 it is
    larger than the response, and the grid of the same mesh has another
    error, so the estimate has to come from the triangles themselves"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_haldane(0.1)
    h.add_sublattice_imbalance(0.2)
    kw = dict(energies=[0.], delta=0.1, T=0., components="yyy")
    with pytest.warns(UserWarning, match="k-mesh") as record:
        s = conductivity.shg_conductivity(h, nk=40, integration="triangle",
                **kw)[1][0]
    ref = conductivity.shg_conductivity(h, nk=100, **kw)[1][0] # exact here
    error = abs(s-ref)
    assert error>abs(ref)
    text = str(record[0].message) # "can be as large as %.2g in a result"
    estimate = float(text.split("as large as ")[1].split()[0])
    assert 0.5*error<estimate<2.*error
