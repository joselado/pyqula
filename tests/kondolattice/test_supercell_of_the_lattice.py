"""A Kondo or Anderson lattice couples pairs of a conduction and a localized
site. In a supercell of it, or in a ribbon, the pairs are repeated with the
sites, so the mean field of the larger cell, on the folded k-mesh, has the
energy per cell and the fields of the unit cell, also with couplings between
different sites. The fields of a converged mean field are those of its own
cell, so its supercell is refused, and its ribbon and its film are ordinary
Hamiltonians with its bands.
"""

import numpy as np
import pytest

from pyqula import films, geometry, multicell, ribbon
from pyqula.andersonlattice import AndersonLatticeHamiltonian
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.kondotk import cotunneling, spinonchi


def _shells(values):
    """A coupling that depends on the distance only, one value per shell of
    the square lattice"""
    ds = np.sqrt([0., 1., 2., 4.])

    def coupling(rc, rm):
        d = np.linalg.norm(rc - rm)
        return sum(v for (v, di) in zip(values, ds) if abs(d - di) < 1e-3)
    return coupling


def _p_wave(rc, rm):
    d = rc - rm
    return (d[0] + 1j*d[1])/2. if abs(np.linalg.norm(d) - 1.) < 1e-3 else 0.


def _square():
    hc = geometry.square_lattice().get_hamiltonian()
    hc.add_rashba(0.2)
    return hc


def _cubic_lattice():
    """With hoppings of the localized sites too"""
    h = KondoLatticeHamiltonian(geometry.cubic_lattice().get_hamiltonian())
    h.add_zeeman([0.1, 0.05, 0.2])
    h.add_hamiltonian(h.geometry.get_hamiltonian(
        tij=lambda r1, r2: 0.15*(abs(np.linalg.norm(r1 - r2) - 1.) < 1e-3)))
    return h


KONDO = dict(filling=0.4, T=0.1, mf=(1., 0.))
CASES = { # the lattice, the supercell, its cells, both meshes, the coupling
    "J0 to J3": (lambda: KondoLatticeHamiltonian(_square()), 2, 4, 8, 4,
        dict(J=_shells([3., 0.6, 0.4, 0.3]), **KONDO)),
    "form factor": (lambda: KondoLatticeHamiltonian(_square()), (2, 1), 2,
        8, [4, 8], dict(J=4., form_factor=_p_wave, **KONDO)),
    # the sites of the cell in another order
    "sheared": (lambda: KondoLatticeHamiltonian(
        geometry.honeycomb_lattice().get_hamiltonian()), [[1, 1], [0, 1]], 1,
        6, 6, dict(J=4., **KONDO)),
    # the localized site of a pair is one cell above its conduction site
    "3d": (_cubic_lattice, np.diag([1, 1, 2]), 2, 4, [4, 4, 2],
        dict(J=_shells([5., 0.5]), **KONDO)),
    "Anderson, V0 to V3": (lambda: AndersonLatticeHamiltonian(_square()), 2,
        4, 8, 4, dict(U=4., V=_shells([1.5, 0.3, 0.2, 0.1]), tff=0.2, ef=0.3,
        T=0.05)),
}


@pytest.mark.parametrize("name", CASES)
def test_the_supercell_is_the_same_model(name):
    lattice, n, ncells, nk, nks, kwargs = CASES[name]
    h = lattice()
    kwargs = dict(tol=1e-8, return_total_energy=True, **kwargs)
    h1, e1 = h.get_mean_field_hamiltonian(nk=nk, **kwargs)
    h2, e2 = h.get_supercell(n).get_mean_field_hamiltonian(nk=nks, **kwargs)
    assert abs(e2/ncells - e1) < 1e-8
    fields = ["quasiparticle_weight", "rotor_coupling"] if \
        "Anderson" in name else ["hybridization", "local_occupation"]
    for field in fields + ["constraint_lambda"]:
        v1, v2 = [np.sort(np.abs(getattr(hi, field))) for hi in (h1, h2)]
        assert np.allclose(np.repeat(v1, ncells), v2, atol=1e-6)
    # every moment hybridizes
    v = np.abs(getattr(h2, fields[0]))
    assert np.sum(v > 0.1) >= len(h2._kondo_pairs)
    # the fields are those of the cell of the loop
    assert h1.get_supercell(1).geometry.r.shape == h1.geometry.r.shape
    with pytest.raises(NotImplementedError):
        h1.get_supercell(n)


def test_the_supercell_of_the_conduction_electrons():
    """The moments on a supercell M of the conduction electrons are the
    supercell M of the lattice of the unit cell, also when M is not
    diagonal"""
    hc = _square()
    M = [[1, 1], [-1, 1]]
    out = [h.get_mean_field_hamiltonian(J=_shells([3., 0.6, 0.4]), nk=4,
                tol=1e-8, return_total_energy=True, **KONDO)
           for h in (KondoLatticeHamiltonian(hc).get_supercell(M),
                     KondoLatticeHamiltonian(hc.get_supercell(M)))]
    assert abs(out[0][1] - out[1][1]) < 1e-8
    v = [np.sort(np.abs(h.hybridization)) for (h, e) in out]
    assert np.allclose(v[0], v[1], atol=1e-6) and v[0][-1] > 0.1


def test_the_ribbon_before_the_mean_field():
    """The moments of the edges relax: it is the lattice of the ribbon of
    the conduction electrons"""
    hc = _square()
    out = [h.get_mean_field_hamiltonian(J=_shells([3., 0.6]), filling=0.5,
                nk=8, T=0.05, mf=(1., 0.), tol=1e-8, return_total_energy=True)
           for h in (ribbon.bulk2ribbon(KondoLatticeHamiltonian(hc), n=3),
                     KondoLatticeHamiltonian(ribbon.bulk2ribbon(hc, n=3)))]
    assert abs(out[0][1] - out[1][1]) < 1e-8
    v = [np.sort(np.abs(h.hybridization)) for (h, e) in out]
    assert np.allclose(v[0], v[1], atol=1e-6)
    assert v[0][-1] - v[0][-3] > 1e-2  # the edge and the middle differ


def test_two_supercells_unfold_to_the_first_cell():
    """A state of the larger cell has weight on the first cell only at the
    bands of that cell, also when the localized sites of a pair were moved
    to the cell of their conduction site in each of the two steps"""
    h = _cubic_lattice()
    M = np.diag([1, 1, 2])
    k = np.array([0.13, 0.21, 0.37])
    hs = h.get_supercell(M).get_supercell(M)
    (es, ws) = np.linalg.eigh(hs.get_dense().get_hk_gen()(M@M@k))
    P = hs.get_operator("unfold", g0=h.geometry)
    w = np.sum(ws.conj()*np.array(P(ws, k=M@M@k)), axis=0).real
    e = np.linalg.eigvalsh(h.get_dense().get_hk_gen()(k))
    assert np.allclose(es[w > 0.1], e, atol=1e-10)


def test_the_closed_cluster_before_the_mean_field():
    """A cluster of n cells that closes on itself is the unit cell on the
    mesh of n points. Its folded bonds are only those of the hoppings, so a
    coupling between different sites is refused in it, and the supercell at
    nk=1 is the same cluster"""
    n = 6
    hc = geometry.chain().get_hamiltonian()
    for lattice, onsite, others, kwargs in (
            (KondoLatticeHamiltonian, dict(J=4.),
                [dict(J=_shells([3., 0.6])), dict(J=4., form_factor=_p_wave)],
                KONDO),
            (AndersonLatticeHamiltonian, dict(U=4., V=1.2),
                [dict(U=4., V=_shells([1.2, 0.6])),
                 dict(U=4., V=1.2, tff=0.2)], dict(T=0.1))):
        h = lattice(hc)
        ring = h.set_finite_system(n=n, periodic=True)
        kwargs = dict(tol=1e-8, return_total_energy=True, **kwargs)
        for coupling in [onsite] + others:
            e = h.get_mean_field_hamiltonian(nk=n, **coupling, **kwargs)[1]
            es = h.get_supercell(n).get_mean_field_hamiltonian(nk=1,
                    **coupling, **kwargs)[1]
            assert abs(es/n - e) < 1e-8
            if coupling is onsite:
                er = ring.get_mean_field_hamiltonian(**coupling, **kwargs)[1]
                assert abs(er/n - e) < 1e-8
            else:
                with pytest.raises(NotImplementedError):
                    ring.get_mean_field_hamiltonian(**coupling, **kwargs)


def _chain_with_a_hole(lattice, energy, **kwargs):
    """The converged mean field of a modulated chain of 4 sites whose site 1
    has no moment, by two routes: with the moment removed, and with every
    moment and a coupling that is zero on that one"""
    g = geometry.chain().get_supercell(4)
    hc = g.get_hamiltonian()
    hc.add_onsite(lambda r: 0.2*np.sin(r[0] + 0.3))
    r1 = g.r[1]

    def coupling(rc, rm):
        if np.linalg.norm(rc - rm) > 0.1: return 0.
        return 0. if np.linalg.norm(rm - r1) < 0.1 else energy
    name = "J" if lattice is KondoLatticeHamiltonian else "V"
    h = lattice(hc)
    h.remove_sites([1, 1, 1, 1, 1, 0, 1, 1])
    h1 = h.get_mean_field_hamiltonian(**{name: energy}, nk=20, **kwargs)
    h2 = lattice(hc).get_mean_field_hamiltonian(**{name: coupling}, rcut=0.5,
            nk=20, **kwargs)
    return h1, h2


def test_a_kondo_lattice_without_one_moment():
    """The moments left keep their own conduction sites: their fields and
    their tunneling spectra are those of the lattice with the coupling of
    that moment switched off, where it is a free spin"""
    h1, h2 = _chain_with_a_hole(KondoLatticeHamiltonian, 3., T=0.05,
            conduction_electrons=3., mf=(1., 0.), tol=1e-8)
    assert np.min(np.abs(h1.hybridization)) > 1.
    assert np.allclose(h1.hybridization, h2.hybridization, atol=1e-6)
    kw = dict(energies=np.linspace(-1., 1., 5), delta=0.1, T=0., nk=20)
    d1 = h1.get_cotunneling_didv(site=[0, 1, 2], **kw)[1]
    d2 = h2.get_cotunneling_didv(site=[0, 2, 3], **kw)[1]
    assert np.max(np.abs(d1 - d2)) < 1e-5*np.max(d2)
    # the fields of a converged state are those of all its sites
    with pytest.raises(NotImplementedError):
        h1.remove_sites([1, 1, 1, 1, 0, 1, 1])


def test_an_anderson_lattice_without_one_orbital():
    h1, h2 = _chain_with_a_hole(AndersonLatticeHamiltonian, 0.8, U=4.)
    Z = h2.quasiparticle_weight
    assert np.allclose(h1.quasiparticle_weight, Z[[0, 2, 3]], atol=1e-5)
    assert np.min(h1.quasiparticle_weight) > 0.05


def _open_bands(h, axis, n, k):
    """Bands at k of n layers of h along the last lattice vector, axis,
    assembled from the hoppings of h without those that leave the layers"""
    hop = h.get_multihopping().get_dict()
    N = h.intra.shape[0]
    m = np.zeros((n*N, n*N), dtype=complex)
    for d, t in hop.items():
        phase = np.exp(2j*np.pi*np.dot(k[:axis], d[:axis]))
        for i in range(max(0, -d[axis]), min(n, n - d[axis])):
            j = i + d[axis]
            m[i*N:(i+1)*N, j*N:(j+1)*N] += phase*np.array(t)
    return np.linalg.eigvalsh(m)


def test_the_ribbon_and_the_film_of_a_converged_lattice():
    """They hold the bulk mean field, hybridization included, up to the
    edge, and the readouts of the moments refuse them, since the pairs are
    those of one unit cell"""
    hc = geometry.honeycomb_lattice().get_hamiltonian()
    hc.add_rashba(0.3)
    hc.add_exchange([0.1, 0.05, 0.2])
    hk = KondoLatticeHamiltonian(hc).get_mean_field_hamiltonian(J=4.,
            filling=0.5, nk=6, T=0.05, mf=(2., 0.))
    assert np.min(np.abs(hk.hybridization)) > 1.
    hc = geometry.cubic_lattice().get_hamiltonian()
    hc.add_zeeman([0.1, 0.05, 0.2])
    ha = AndersonLatticeHamiltonian(hc).get_mean_field_hamiltonian(U=4.,
            V=1.5, nk=4, T=0.05)
    assert np.min(ha.quasiparticle_weight) > 0.1
    k = np.array([0.17, 0.31, 0.])
    for h, axis, cuts, readout in (
            (hk, 1, (ribbon.bulk2ribbon, multicell.bulk2ribbon),
                cotunneling.cotunneling_didv),
            (ha, 2, (lambda h, n: films.build(h, nz=n), multicell.bulk2film,
                lambda h, n: films.hamiltonian_film(h, nz=n)),
                spinonchi.spinon_spinchi)):
        e = _open_bands(h, axis, 3, k)
        for cut in cuts:
            hr = cut(h, n=3)
            assert hr.dimensionality == axis
            m = hr.get_dense().get_hk_gen()(k)
            assert np.allclose(np.linalg.eigvalsh(m), e, atol=1e-10)
            assert hr.temperature == h.temperature
            with pytest.raises(TypeError):
                readout(hr, energies=np.array([0.1, 0.2]))
