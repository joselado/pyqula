"""h.get_1dh(k) is the 2d Hamiltonian as a chain along a2 at the momentum k
along a1. Its default k=[0.0], and any one-element list, raised a shape
error in the 2d Bloch phase; only a bare number worked."""
import numpy as np
import pytest

from pyqula import geometry


def eigs(m):
    return np.linalg.eigvalsh(np.array(m))


def test_the_chain_has_the_bands_of_the_2d_hamiltonian():
    """The chain at k along a1 and kc along a2 is the 2d Hamiltonian at
    (k, kc)"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    hk = h.get_hk_gen()
    for k in [0.,0.2,0.37]:
        for kc in [0.,0.3]:
            h1 = h.get_1dh(k=[k])
            e1 = eigs(h1.get_hk_gen()([kc,0.,0.]))
            assert np.max(np.abs(e1-eigs(hk([k,kc,0.]))))<1e-10


def test_the_drude_weight_of_the_chain_is_along_a2():
    """On a cell with a1=(1,0,0) and a2=(0,2,0) the chain runs along y with
    the band 2cos(k_y) + 2cos(2 pi k), and the first term is the plain chain
    in units of its hopping, so its Drude weight at a shifted Fermi level is
    the oracle"""
    k = 0.1
    h = geometry.square_lattice().get_supercell((1,2)).get_hamiltonian(
            has_spin=False)
    d = np.real(h.get_1dh(k=k).get_drude_weight(nk=200,T=0.05))
    h0 = geometry.bichain().get_hamiltonian(has_spin=False)
    h0.add_onsite(2*np.cos(2*np.pi*k))
    d0 = np.real(h0.get_drude_weight(nk=200,T=0.05))
    assert d0[0,0]>0.1 # a metal
    assert np.max(np.abs(d-np.diag([0.,d0[0,0],0.])))<1e-8
    # and a supercell of the chain repeats its sites along y
    g = h.get_1dh(k=k).get_supercell(2).geometry
    assert np.max(np.abs(g.a1-np.array([0.,4.,0.])))<1e-10
    assert np.max(np.abs(np.diff(np.sort(g.r[:,1]))-1.))<1e-10


@pytest.mark.parametrize("lattice",["diamond_lattice",
        "cubic_lattice_bipartite"])
def test_the_chain_of_a_3d_hamiltonian(lattice):
    """The chain at (k1,k2) along a3 of a 3d crystal, with Rashba and a
    tilted field, is the 3D Hamiltonian at (k1,k2,kc), and its lattice
    vector is a3, tilted in diamond and along z in the cubic lattice"""
    h = getattr(geometry,lattice)().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_zeeman([0.1,0.2,0.3])
    hk = h.get_hk_gen()
    h1 = h.get_1dh(k=[0.13,0.37])
    for kc in [0.,0.29]:
        e1 = eigs(h1.get_hk_gen()([kc,0.,0.]))
        assert np.max(np.abs(e1-eigs(hk([0.13,0.37,kc]))))<1e-10
    assert np.max(np.abs(h1.geometry.a1-h.geometry.a3))<1e-10
    # its doubled cell has the folded bands
    h2 = h1.get_supercell(2).get_dense()
    e2 = eigs(h2.get_hk_gen()([0.29,0.,0.]))
    e1 = [eigs(h1.get_hk_gen()([(0.29+n)/2.,0.,0.])) for n in range(2)]
    assert np.max(np.abs(e2-np.sort(np.concatenate(e1))))<1e-10


def test_a_shift_of_the_chain_keeps_its_structure():
    """Moving the origin of a chain tilted out of the xy plane keeps the
    distances between its sites, up to a lattice vector"""
    h = geometry.diamond_lattice().get_supercell([1,1,2]).get_hamiltonian()
    g = h.get_1dh(k=[0.13,0.37]).geometry
    def distances(g):
        d = g.r[:,None,:] - g.r[None,:,:]
        return np.min([np.linalg.norm(d+n*g.a1,axis=2) for n in range(-3,4)],
                axis=0)
    d0 = distances(g)
    g.shift([0.3,0.2,0.1])
    assert np.max(np.abs(g.frac_x))<0.5+1e-8 # the sites are in the cell
    assert np.max(np.abs(distances(g)-d0))<1e-10


def test_the_chain_of_a_mean_field_state():
    """The magnetization of a mean-field state is the average of those of
    its chains over the transverse momenta of the mesh of the loop, each
    one summed on the mesh of the loop along the chain. The interaction
    couples different transverse momenta, so a chain at one of them carries
    none, and its excitons are refused"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_rashba(0.3)
    h.add_zeeman([0.1,0.2,0.3])
    h = h.get_mean_field_hamiltonian(U=3.,V1=0.5,filling=0.5,nk=[3,8],
            mf="antiferro",T=0.3)
    m = h.get_magnetization()
    m1 = [h.get_1dh(k=k/3.).get_magnetization() for k in range(3)]
    assert np.max(np.abs(m1[1]-m1[0]))>1e-2 # the chains differ
    assert np.max(np.abs(np.mean(m1,axis=0)-m))<1e-10
    with pytest.raises(ValueError):
        h.get_1dh(k=0.2).get_exciton_energies()


def test_the_chain_of_long_range_and_non_reciprocal_hoppings():
    """With hoppings up to the third neighbor, Rashba, a tilted exchange
    and a hopping that is not the dagger of the backward one, along the
    chain and across it, the matrix of the chain is the 2D H(k)"""
    h = geometry.honeycomb_lattice().get_hamiltonian(tij=[1.,0.2,0.1,0.15,
            0.05])
    h.add_rashba(0.3)
    h.add_exchange([0.1,0.2,0.3])
    h = h.get_multicell()
    assert np.max([np.abs(t.dir[1]) for t in h.hopping])>1
    def compare(h):
        for (k,kc) in [(0.13,0.29),(0.37,0.41)]:
            m1 = np.array(h.get_1dh(k=k).get_hk_gen()([kc,0.,0.]))
            m = np.array(h.get_hk_gen()([k,kc,0.]))
            assert np.max(np.abs(m1-m))<1e-12
            assert np.max(np.abs(m-np.conjugate(m).T))>0.1 or \
                    not h.non_hermitian
    compare(h)
    for t in h.hopping: # more hopping to one side
        if t.dir[0]+3*t.dir[1]>0: t.m = 1.5*t.m
    h.non_hermitian = True
    compare(h)
