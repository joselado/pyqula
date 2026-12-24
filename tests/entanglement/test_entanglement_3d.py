"""Entanglement cuts of three-dimensional Hamiltonians, against correlation
matrices summed by hand over the momentum perpendicular to the cut, and the
entanglement spectrum of the topological insulators of the Fu-Kane-Mele
model, whose zero levels are the Dirac cones of the surface."""

import numpy as np
import pytest

from pyqula import geometry


def binary_entropy(zeta):
    z = zeta[(zeta > 1e-14) & (zeta < 1.-1e-14)]
    return -np.sum(z*np.log(z) + (1.-z)*np.log(1.-z))


@pytest.mark.parametrize("direction", [0, 1, 2])
def test_a_metal_with_complex_hoppings_against_its_bands(direction):
    """One orbital per site with E(k) = mu + 2 sum_a t_a cos(2 pi k_a +
    phi_a). The ground state of the ring of N sites at a parallel momentum
    fills the states with E<0, C(z-z') = (1/N) sum_kz exp(-2 pi i
    kz (z-z')) theta(-E), for the first half of the ring"""
    t, phi, mu, N = [1., 0.9, 0.8], [0.5, -0.3, 0.8], 0.33, 14
    def hopping(r1, r2):
        d = r2 - r1
        if abs(np.linalg.norm(d)-1.) > 1e-6: return 0.
        a = int(np.argmax(np.abs(d)))
        return t[a]*np.exp(1j*phi[a]*np.sign(d[a]))
    h = geometry.cubic_lattice().get_hamiltonian(tij=hopping, has_spin=False)
    h.add_onsite(mu)
    kz = np.arange(N)/N
    z = np.arange(N//2)
    phase = np.exp(-2j*np.pi*(z[:, None]-z[None, :])[:, :, None]*kz)
    def occupations(k1, k2):
        k = np.insert(np.array([[k1]*N, [k2]*N]), direction, kz, axis=0)
        E = mu + 2.*sum(t[a]*np.cos(2.*np.pi*k[a]+phi[a]) for a in range(3))
        return np.linalg.eigvalsh(np.sum(phase[:, :, E < 0.], axis=2)/N)
    kpar = (0.13, 0.29)
    args = dict(nsuper=N, direction=direction)
    s = h.get_entanglement_entropy(kpar=kpar, **args)
    assert abs(s - binary_entropy(occupations(*kpar))) < 1e-10
    assert s > 0.1
    # and the entropy per parallel unit cell, the mean over the zone
    nk = 5
    ks = np.arange(nk)/nk
    mean = np.mean([binary_entropy(occupations(k1, k2)) for k1 in ks
                    for k2 in ks])
    assert abs(h.get_entanglement_entropy(nk=nk, **args) - mean) < 1e-10


def fu_kane_mele(s):
    """The Fu-Kane-Mele model on the diamond lattice, with the bond of the
    first site to the cell -a1 scaled by s: a strong topological insulator
    for s>1 and a weak one for s<1"""
    h = geometry.diamond_lattice_minimal().get_hamiltonian()
    h.add_kane_mele(0.05)
    for t in h.hopping: # the block of two sites, spin up and down
        t.m = np.array(t.m)
        if tuple(t.dir) == (-1, 0, 0): t.m[0:2, 2:4] *= s
        if tuple(t.dir) == (1, 0, 0): t.m[2:4, 0:2] *= s
    return h


@pytest.mark.parametrize("direction", [0, 2])
def test_a_superconductor_against_the_projector_of_its_unit_cell(direction):
    """Spin-orbit coupling, a tilted exchange field and s-wave pairing, a
    region of scattered sites: C_A from the occupied states of the unit
    cell at the N momenta perpendicular to the cut, and half of the
    entropy, the Nambu basis being doubled"""
    h = fu_kane_mele(1.3)
    h.add_onsite(0.4)
    h.add_exchange([0.1, 0.2, 0.05])
    h.add_swave(0.3)
    N, kpar = 6, (0.13, 0.29)
    P = [] # the projector on the occupied states, conjugated
    hk = h.get_hk_gen()
    for l in range(N):
        e, v = np.linalg.eigh(np.array(hk(np.insert(kpar, direction, l/N))))
        v = v[:, e < 0.]
        P.append(np.conj(v)@v.T)
    cells = [0, 1, 2, 4] # the cells of the region, and one site of the 5th
    C = [[sum(P[l]*np.exp(-2j*np.pi*l*(a-b)/N) for l in range(N))/N
          for b in cells + [5]] for a in cells + [5]]
    C = np.block(C)[:-4, :-4]
    region = [2*c + s for c in cells for s in range(2)] + [10]
    zeta = np.linalg.eigvalsh(C)
    args = dict(nsuper=N, direction=direction, region=region, kpar=kpar)
    s = h.get_entanglement_entropy(**args)
    assert abs(s - binary_entropy(zeta)/2.) < 1e-9
    xi = h.get_entanglement_spectrum(**args)
    inside = np.abs(xi) < 15. # beyond, zeta is 0 or 1 to a few digits
    zeta = np.clip(zeta, 1e-14, 1.-1e-14)
    exact = np.sort(np.log((1.-zeta)/zeta))
    assert np.sum(inside) > 10
    assert np.max(np.abs(xi-exact)[inside]) < 1e-6


@pytest.mark.parametrize("s,cones", [(1.3, [3, 1, 1]), (0.6, [0, 2, 2])])
def test_the_dirac_cones_of_a_topological_insulator(s, cones):
    """At a time-reversal-invariant momentum of the surface each boundary
    has a Kramers pair at xi=0 or none. A strong topological insulator has
    an odd number of such momenta on every surface. The weak one, with the
    index (1,0,0), has an even one, none for the cut along a1"""
    h = fu_kane_mele(s)
    for direction in range(3):
        n = 0
        for k in np.ndindex(2, 2):
            xi = np.sort(np.abs(h.get_entanglement_spectrum(nsuper=8,
                kpar=np.array(k)/2., direction=direction)))
            if xi[0] < 1.: # two Kramers pairs, one per boundary
                n += 1
                assert xi[3] < 1e-4 and xi[4] > 3.
        assert n == cones[direction]
