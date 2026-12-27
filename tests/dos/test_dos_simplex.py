# Tests of the triangle (segment, tetrahedron) and qtci integrations of the
# density of states (dostk/simplexdos.py). Each one checks the simplex
# integration against an independent path -- the Lorentzian grid sum, the
# exact DOS of the chain and of graphene, a Zeeman-shifted copy of a
# spinless DOS -- or against an exact relation, never a recorded number.
import numpy as np
import pytest
from scipy.special import ellipk

from pyqula import geometry
from pyqula.dostk import simplexdos


def _graphene():
    return geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)


def _graphene_dos(E):
    """Exact DOS per unit cell of first-neighbor graphene with t=1, both
    bands, from the complete elliptic integral"""
    E = np.abs(np.asarray(E,dtype=float))
    out = np.zeros_like(E)
    m1 = (E>0)&(E<1); m2 = (E>1)&(E<3)
    z = lambda e: (1+e)**2-(e**2-1)**2/4
    Z0 = np.where(m1,z(E),4*E); Z1 = np.where(m1,4*E,z(E))
    ok = m1|m2
    m = np.minimum(Z1[ok]/Z0[ok],1.-1e-16)
    out[ok] = (2/np.pi**2)*E[ok]/np.sqrt(Z0[ok])*ellipk(m)
    return out


def test_triangle_gives_the_exact_dos_of_graphene_at_zero_delta():
    """At delta=0 the triangle DOS converges to the exact DOS of graphene,
    a quantity no Lorentzian sum can give. The energies avoid the
    logarithmic van Hove singularities at +-1 and the Dirac point"""
    h = _graphene()
    es = np.array([-2.5,-1.6,-0.6,0.3,0.8,1.3,2.2,2.9])
    _,d = h.get_dos(integration="triangle",energies=es,nk=301,delta=0.,
            write=False)
    assert np.max(np.abs(d-_graphene_dos(es))) < 1e-3


def test_segment_gives_the_exact_dos_of_the_chain():
    """In 1D the simplices are segments, and the DOS of the chain with t=1
    is 1/(pi sqrt(4-E^2)). A linear band on a segment has a constant
    density, so pointwise the error is first order in 1/nk (it is the
    slope of the band that varies across the segment): it must halve when
    nk doubles"""
    h = geometry.chain().get_hamiltonian(has_spin=False)
    es = np.linspace(-1.9,1.9,39)
    exact = 1./(np.pi*np.sqrt(4.-es**2))
    errs = []
    for nk in [1001,2001,4001]:
        _,d = h.get_dos(integration="triangle",energies=es,nk=nk,delta=0.,
                write=False)
        errs.append(np.max(np.abs(d/exact-1.)))
    assert errs[1] < 1e-2
    assert errs[2] < 0.7*errs[0]


@pytest.mark.parametrize("delta",[0.])
def test_triangle_obeys_the_sum_rule(delta):
    """The integral of the DOS is the number of bands. Two things keep it
    from being exact on a grid of energies: a flat triangle (the one
    centered on a K point when 3 does not divide nk, by C3 symmetry) is a
    delta function in energy that no grid point sees, and a triangle whose
    spread is below the energy step is sampled at one point or none. Both
    are of the order of the weight of a few triangles, 1/(2 nk^2) each,
    far below the factors of 2 and pi a normalization error would give."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_sublattice_imbalance(0.3)
    es = np.linspace(-8.,8.,8001)
    _,d = h.get_dos(integration="triangle",energies=es,nk=41,delta=delta,
            write=False)
    assert abs(np.trapezoid(d,es)-4.) < 1e-2


@pytest.mark.parametrize("axis",[1])
def test_operator_weight_of_a_zeeman_split_copy(axis):
    """With an exchange field J along an axis the copies of graphene with
    the spin up and down along it are the spinless DOS shifted by +J and
    -J (add_exchange adds J s), so the spin-weighted DOS is d0(E-J) -
    d0(E+J), with this sign, and the unweighted one is their sum. The
    axis y checks the operator branch with sy, which is imaginary and
    antisymmetric, so a transposed or conjugated operator flips the sign.
    J is larger than half the bandwidth so that the two copies do not
    cross: the bands are ordered by energy at each k, and where two copies
    cross that ordering puts a kink inside the triangles, which the
    linear interpolation only resolves as the mesh is refined"""
    J = 3.5
    h0 = _graphene()
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    m = np.zeros(3); m[axis] = J
    h.add_exchange(m)
    es = np.linspace(-6.5,6.5,131)+0.0037
    kw = dict(integration="triangle",nk=61,delta=0.,write=False)
    _,dp = h0.get_dos(energies=es+J,**kw) # the copy shifted by -J
    _,dm = h0.get_dos(energies=es-J,**kw) # the copy shifted by +J
    _,dtot = h.get_dos(energies=es,**kw)
    _,ds = h.get_dos(energies=es,operator=["sx","sy","sz"][axis],**kw)
    assert np.max(np.abs(dtot-(dp+dm))) < 1e-10
    assert np.max(np.abs(ds-(dm-dp))) < 1e-10
    assert np.max(np.abs(dp-dm)) > 0.1 # the test is not vacuous


def test_multiplet_average_is_basis_independent():
    """In spinful graphene every band is doubly degenerate, and the sx
    weight of one member of a pair depends on the basis eigh picks. The
    multiplet average does not: the sx-weighted DOS vanishes and the
    weight of the identity is the total DOS"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    es = np.linspace(-3.,3.,31)+0.0037
    kw = dict(integration="triangle",nk=31,delta=1e-2,write=False)
    _,dsx = h.get_dos(energies=es,operator="sx",**kw)
    _,dtot = h.get_dos(energies=es,**kw)
    _,did = h.get_dos(energies=es,operator=np.identity(4),**kw)
    assert np.max(np.abs(dsx)) < 1e-10
    assert np.max(np.abs(did-dtot)) < 1e-10


def test_qtci_reproduces_the_triangle_on_the_same_mesh():
    """The qtci path runs the triangle integration on a 2^R mesh whose
    band energies come from a cross interpolation, so on the same mesh it
    must agree with the plain triangle integration to the interpolation
    tolerance. On a mesh this small the interpolation visits about every
    point; the saving in diagonalizations appears at larger R"""
    h = _graphene()
    h.add_sublattice_imbalance(0.3)
    es = np.linspace(-3.2,3.2,81)+0.0037
    _,d_tri,n_tri = simplexdos.dos_triangle_counted(h,es,nk=128,delta=1e-2)
    _,d_q,n_q,ranks = simplexdos.dos_qtci_counted(h,es,nk=128,delta=1e-2,
            tolerance=1e-10)
    assert np.max(np.abs(d_q-d_tri)) < 1e-6*np.max(d_tri)
    assert n_q <= n_tri


def test_tetrahedron_agrees_with_the_grid_and_the_sum_rule():
    """In 3D the simplices are tetrahedra: on the cubic lattice the DOS at
    large delta matches a fine grid, and at delta=0 it integrates to one.
    At large delta the grid converges exponentially and the tetrahedra at
    second order, so the comparison is limited by the tetrahedra"""
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=False)
    es = np.linspace(-6.5,6.5,131)+0.0037
    _,d_tet = h.get_dos(integration="triangle",energies=es,nk=30,delta=0.2,
            write=False)
    _,d_grid = h.get_dos(integration="grid",energies=es,nk=60,delta=0.2,
            write=False)
    assert np.max(np.abs(d_tet-d_grid)) < 5e-3*np.max(d_grid)
    es = np.linspace(-6.2,6.2,2481)
    _,d0 = h.get_dos(integration="triangle",energies=es,nk=21,delta=0.,
            write=False)
    assert abs(np.trapezoid(d0,es)-1.) < 1e-3


def test_the_dos_scales_with_the_unit_of_energy():
    """In a unit of energy u the DOS at delta=0 is the one of u=1 divided
    by u, also in joules, and with the DOS of the sites of one mesh"""
    h = _graphene()
    h.add_sublattice_imbalance(0.5)
    es = np.array([-1.2,0.7,1.7])
    out = []
    for u in (1.,1.6e-19):
        d = simplexdos.dos_triangle(u*h,u*es,nk=6)[1]
        _,ld,_,mesh = simplexdos.ldos_triangle_counted(u*h,u*es,nk=6)
        assert np.min(d) > 0.
        assert np.allclose(np.sum(ld,axis=1),d,rtol=1e-8,atol=0.)
        assert np.allclose(simplexdos.dos_from_band_mesh(mesh,u*es,0.),d,
                rtol=1e-8,atol=0.)
        out.append(u*d)
    assert np.allclose(out[0],out[1],rtol=1e-8)


def test_the_dos_at_a_touching_of_folded_bands_is_that_of_the_chain():
    """At delta=0 and half filling the folded bands of a chain with an even
    number of sites per cell touch at a point of the mesh, exactly at E=0.
    The DOS per site is 1/(2 pi) for every cell, and so is the LDOS"""
    for n in (1,2,3,4,6):
        h = geometry.chain().get_supercell(n).get_hamiltonian(has_spin=False)
        _,d = h.get_dos(integration="triangle",energies=[0.],nk=100,
                write=False)
        l = h.get_ldos(integration="triangle",e=0.,nk=100,write=False)[2]
        assert abs(d[0]/n-1./(2.*np.pi)) < 1e-3
        assert np.max(np.abs(np.array(l)-1./(2.*np.pi))) < 1e-3


def test_the_dos_of_a_folded_cell_at_a_crossing_surface():
    """In a supercell the folded bands cross on a surface of the zone. At E=0,
    where the bands +e and -e of the half-filled lattice go through each
    other, the DOS per site is the exact one of the lattice: in 2D the
    elliptic integral at complex energy, in 3D 0.1427 (the integral of
    J0(2t)^3 over pi). With all the bands ordered by energy both of them lose
    weight at this energy, most of it in 3D"""
    delta = 0.05
    z = 1j*delta # G = 2/(pi z) K(m=(4/z)^2)
    exact2 = 2./(np.pi*delta)*ellipk(-(4./delta)**2)/np.pi
    from scipy.special import jv
    t = np.linspace(0.,200.,200001)
    exact3 = np.trapezoid(np.exp(-delta*t)*jv(0,2.*t)**3,t)/np.pi
    for (g,n,nk,exact) in (
            (geometry.square_lattice(),(2,2),100,exact2),
            (geometry.cubic_lattice(),(2,2,2),16,exact3)):
        h = g.get_supercell(n).get_hamiltonian(has_spin=False)
        kw = dict(integration="triangle",nk=nk,delta=delta,write=False)
        d = h.get_dos(energies=[0.],**kw)[1][0]/len(h.geometry.r)
        assert abs(d/exact-1.) < 5e-3
        l = np.array(h.get_ldos(e=0.,**kw)[2])
        assert np.max(np.abs(l/exact-1.)) < 5e-3


def test_a_nearly_flat_band_leaves_the_dos_of_the_other_bands():
    """Two decoupled orbitals, one with hopping 1 at the energy 20 and one
    at zero with a hopping t2 close to rounding. The DOS at 20.5 is the one of
    the first band alone, so it does not depend on t2"""
    from pyqula.multihopping import MultiHopping
    out = []
    for t2 in (0.,3e-11,2e-11):
        h = geometry.square_lattice().get_supercell((2,1)).get_hamiltonian(
                has_spin=False,is_multicell=True)
        t = np.diag([1.,t2]).astype(complex)
        h.set_multihopping(MultiHopping({
            (0,0,0):np.diag([20.,0.]).astype(complex),
            (1,0,0):t,(-1,0,0):t,(0,1,0):t,(0,-1,0):t}))
        _,d = h.get_dos(integration="triangle",energies=[0.,20.5],nk=12,
                write=False)
        out.append(d[1])
    assert out[0] > 0.1
    assert np.allclose(out,out[0],rtol=1e-8)
