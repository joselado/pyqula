import numpy as np

from pyqula import geometry
from pyqula import chi
from pyqula.chitk import simplexchi


def _square(mu=0.1,has_spin=False):
    h = geometry.square_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_onsite(mu)
    return h


def _honeycomb(has_spin=False):
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=has_spin)
    h.add_onsite(-0.6)
    h.add_sublattice_imbalance(0.2)
    return h


def _chi(h,**kw):
    kw.setdefault("energies",[0.])
    kw.setdefault("mode","matrix")
    return np.array(chi.chiAB(h,**kw)[1])


def test_tiling_covers_the_occupied_part_of_a_simplex():
    """The sub-simplices of the part e < 0 of a segment, a triangle or a
    tetrahedron have the occupied volume and the barycentric weights of
    the step weights of the simplex density matrix, for random vertex
    values"""
    from pyqula.dmtk.simplexdm import _step_weights
    rng = np.random.default_rng(1)
    for p in (2,3,4):
        for trial in range(30):
            e = rng.normal(size=p)
            out = np.zeros((3,p,p))
            n = simplexchi._clip_neg(np.identity(p),e,p,simplexchi._R,
                                     simplexchi._NR,out,0)
            vols = [abs(simplexchi._det(out[i],p)) for i in range(n)]
            w = sum(v*out[i].mean(axis=0) for i,v in enumerate(vols)) \
                if n>0 else np.zeros(p)
            order = np.argsort(e)
            ref = np.zeros(p)
            frac = _step_weights(e[order],p,0.,ref)
            assert abs(sum(vols)-frac) < 1e-12
            assert np.max(np.abs(w[order]-ref)) < 1e-12


def test_triangle_matches_the_converged_grid_at_high_temperature():
    """At T = 0.1 t the uniform mesh converges exponentially, and the
    triangle integration of the same static and dynamic response has to
    reach it at second order in 1/nk"""
    h = _square()
    kw = dict(q=[0.37,0.21,0.],energies=[0.,1.],delta=0.3,T=0.1,
              mode="trace")
    grid = _chi(h,nk=64,**kw)
    tri = [_chi(h,nk=nk,integration="triangle",**kw) for nk in (24,48,96)]
    assert np.max(np.abs(tri[1]-grid)) < 2e-3*np.max(np.abs(grid))
    # second order: successive differences fall by about 4
    d1 = np.max(np.abs(tri[0]-tri[1]))
    d2 = np.max(np.abs(tri[1]-tri[2]))
    assert d1/d2 > 3.


def test_static_response_at_q0_is_the_density_of_states():
    """The static charge response at q = 0 summed over the sites is minus
    the density of states at the Fermi level (the compressibility), here
    of a spinful honeycomb metal at T = 0, with the DOS of the same
    triangle integration. A small q gives the same limit"""
    h = _honeycomb(has_spin=True)
    nk = 30
    c0 = _chi(h,q=[0.,0.,0.],nk=nk,delta=0.,T=0.,integration="triangle")
    dos = h.get_dos(energies=[0.],nk=nk,delta=0.,integration="triangle",
                    write=False)[1][0]
    assert abs(np.sum(c0[0]).real+dos) < 1e-10*dos
    cq = _chi(h,q=[1e-4,3e-5,0.],nk=nk,delta=0.,T=0.,integration="triangle")
    assert abs(np.sum(cq[0])-np.sum(c0[0])) < 1e-3*dos


def test_dynamic_response_has_an_exact_zero_broadening_limit():
    """The resolvent is integrated exactly, so delta = 0 is the retarded
    limit: it is close to a tiny delta, and the spectral weight of the
    charge response is positive at positive frequency"""
    h = _honeycomb()
    kw = dict(q=[0.21,0.07,0.],energies=np.linspace(0.05,5.,40),nk=24,T=0.,
              integration="triangle",mode="diagonal")
    c0 = _chi(h,delta=0.,**kw)
    c1 = _chi(h,delta=1e-6,**kw)
    assert np.max(np.abs(c0-c1)) < 1e-4*np.max(np.abs(c0))
    assert np.min(c0.imag) > -1e-12


def test_tetrahedra_in_3d():
    """The q = 0 sum rule and the small-q limit on a cubic metal, which
    goes through the tetrahedron tilings"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    h.add_onsite(0.5)
    nk = 12
    kw = dict(nk=nk,delta=0.,T=0.,integration="triangle",mode="trace")
    c0 = _chi(h,q=[0.,0.,0.],**kw)[0]
    dos = h.get_dos(energies=[0.],nk=nk,delta=0.,integration="triangle",
                    write=False)[1][0]
    assert abs(c0.real+dos) < 1e-10*dos
    cq = _chi(h,q=[1e-4,2e-5,3e-5],**kw)[0]
    assert abs(cq-c0) < 1e-3*dos


def _kernels_agree(h,rtol=1e-10,**kw):
    """the source kernel against the reference kernel, which evaluates
    every piece at every frequency"""
    out = {}
    for kernel in ("simplices","sources"):
        old = simplexchi.default_kernel
        simplexchi.default_kernel = kernel
        try: out[kernel] = _chi(h,integration="triangle",**kw)
        finally: simplexchi.default_kernel = old
    ref = out["simplices"]
    assert np.max(np.abs(out["sources"]-ref)) < rtol*np.max(np.abs(ref))


def test_source_kernel_matches_the_reference_kernel():
    """The source kernel builds the pieces once and sums every frequency
    over the bins of transition energy, by their moments far from the
    frequency and piece by piece near it. It has to give the reference
    kernel to 1e-10 of the largest value: at a finite and at zero
    broadening, at T = 0, at finite T with delta >= T and with delta < T
    (the resonance corrections), on a spinful model with the degenerate
    pairs of the spin copies, in 1D and in 3D"""
    ws = np.linspace(0.02,6.,40)
    h = _square()
    kw = dict(q=[0.3,0.1,0.],energies=ws,nk=40,mode="trace")
    _kernels_agree(h,delta=1e-3,T=0.,**kw)
    _kernels_agree(h,delta=0.,T=0.,**kw)
    _kernels_agree(h,delta=2e-3,T=2e-3,**kw)
    # delta < T, where the pieces of x that hold the resonance of a
    # frequency are corrected for that frequency, and the static response
    _kernels_agree(h,delta=1e-3,T=1e-2,**kw)
    _kernels_agree(h,delta=0.,T=2e-3,**kw)
    _kernels_agree(h,delta=0.,T=1e-3,q=[0.5,0.5,0.],energies=[0.],nk=40,
                   mode="trace")
    _kernels_agree(h,delta=0.,T=0.,q=[0.5,0.5,0.],energies=[0.],nk=40,
                   mode="trace")
    hs = _honeycomb(has_spin=True)
    kw = dict(q=[0.21,0.07,0.],energies=ws,nk=16,A="sz",B="sz",
              mode="matrix")
    _kernels_agree(hs,delta=1e-3,T=0.,**kw)
    _kernels_agree(hs,delta=5e-3,T=5e-3,**kw)
    _kernels_agree(hs,delta=1e-3,T=5e-3,**kw)
    mem = simplexchi.max_memory_gb # one component per block of the sources
    simplexchi.max_memory_gb = 1e-6
    try: _kernels_agree(hs,delta=1e-3,T=0.,**kw)
    finally: simplexchi.max_memory_gb = mem
    _kernels_agree(hs,delta=1e-2,T=0.,q=[0.,0.,0.],energies=ws,nk=16,
                   mode="diagonal")
    hc = geometry.chain().get_hamiltonian(has_spin=False)
    _kernels_agree(hc,delta=1e-3,T=0.,q=[0.13,0.,0.],energies=ws,nk=200,
                   mode="trace")
    h3 = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    h3.add_onsite(0.5)
    _kernels_agree(h3,delta=1e-2,T=0.,q=[0.11,0.23,0.05],energies=ws,nk=6,
                   mode="trace")
    _kernels_agree(h3,delta=1e-3,T=2e-2,q=[0.11,0.23,0.05],energies=ws,nk=6,
                   mode="trace")


def test_the_response_scales_with_the_unit_of_energy():
    """In a unit of energy u the response is the one of u=1 divided by u,
    also in joules, in both kernels, at zero and at finite temperature"""
    h = _honeycomb(has_spin=True)
    h.add_exchange([0.1,0.2,0.3])
    for kernel in simplexchi._kernels:
        for T in (0.,0.05):
            out = []
            for u in (1.,1.6e-19):
                ps = [np.diag(x) for x in np.identity(4)]
                c = simplexchi.chi_triangle(u*h,q=[0.1,0.2,0.],nk=6,
                        energies=u*np.array([0.,1.]),pAs=ps,pBs=ps,
                        delta=0.1*u,T=T*u,kernel=kernel)[1]
                out.append(u*c)
            assert np.max(np.abs(out[0])) > 1e-2
            assert np.max(np.abs(out[0]-out[1])) < 1e-8*np.max(np.abs(out[0]))


def test_the_response_of_a_supercell_is_that_of_the_primitive_cell():
    """The half-filled square lattice in a cell of 2x2 sites, whose folded
    bands cross on the whole Fermi surface. On the mesh with the same k-points
    its density response, summed over the sites with the phases of q, is the
    one of the primitive cell, at the nesting vector and at another q. At q=0
    the static response is minus the density of states at the Fermi level,
    where half of the Fermi surface runs along edges of the triangles, and
    each edge is shared by two of them. With all the bands ordered by energy
    and the edges left to the rounding it was 0.18 for 0.43. A reciprocal
    lattice vector exchanges the folded bands, and the mesh is still
    diagonalized once for all q"""
    nk = 16
    h1 = _square(mu=0.)
    h = geometry.square_lattice().get_supercell((2,2)).get_hamiltonian(
            has_spin=False)
    r = np.array(h.geometry.r)
    P = [np.diag(p) for p in np.eye(4)]
    eigen = simplexchi.MeshEigen(h,nk)
    kw = dict(energies=[0.,0.3],delta=0.05,T=0.)
    for q in (np.array([0.5,0.5,0.]),np.array([0.25,0.125,0.])):
        ref = simplexchi.chi_triangle(h1,q=q,nk=2*nk,pAs=[np.eye(1)],
                pBs=[np.eye(1)],**kw)[1][:,0,0]
        c = simplexchi.chi_triangle(h,q=2.*q,nk=nk,pAs=P,pBs=P,eigen=eigen,
                **kw)[1]
        ph = np.exp(-2j*np.pi*(r[:,:2]@q[:2])) # the sites are at integers
        c = np.einsum("i,wij,j->w",ph,c,ph.conj())/4.
        assert np.max(np.abs(c-ref)) < 1e-8
    assert eigen.ndiag == nk**2
    c0 = np.sum(simplexchi.chi_triangle(h,q=[0.,0.,0.],nk=nk,pAs=P,pBs=P,
            energies=[0.],delta=0.05)[1][0])/4.
    dos = h1.get_dos(energies=[0.],nk=2*nk,delta=0.,integration="triangle",
            write=False)[1][0]
    assert abs(c0+dos) < 1e-8*dos


def test_the_response_of_a_supercell_with_a_flat_band():
    """The Lieb lattice in a cell of 2x2, with the Fermi level at the van Hove
    singularity of its upper band. At zero energy the four folded momenta have
    the flat level at every k, and the folded bands still have to be followed
    through their crossings. The static density response per cell of the
    crystal is then the one of the primitive cell on the same k-points, 1.83.
    With all the bands ordered by energy it was 8.25"""
    g = geometry.lieb_lattice()
    out = []
    for (gi,cells) in ((g,1),(g.get_supercell(2),4)):
        h = gi.get_hamiltonian(has_spin=False)
        h.add_onsite(-2.)
        one = [np.eye(h.intra.shape[0])]
        out.append(simplexchi.chi_triangle(h,energies=[0.],nk=20*2//int(
                cells**0.5),delta=1e-9,T=0.,pAs=one,pBs=one)[1].ravel()[0]
                /cells)
    assert abs(out[0]) > 1.
    assert abs(out[1]-out[0]) < 1e-8*abs(out[0])
