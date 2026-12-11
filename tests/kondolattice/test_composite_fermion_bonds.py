import numpy as np
import pytest

from pyqula import algebra, geometry
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.multihopping import MultiHopping
from pyqula.scftk import kondolattice as loop

# The composite fermion of a conduction site coupled by Kondo bonds. A bond
# b = (c, m, R, J_b) couples the moment m of the cell 0 to the conduction
# site c of the cell R, and gives the term J'_b (sigma.S_m) c = (3J'_b/2) F_b
# in the equation of motion of c, with F_b = (2/3)(sigma.S_m) c and
# J' = J/2. The composite fermion of the site is F = sum_b (J_b/J_c) F_b
# with J_c = sqrt(sum_b J_b^2), so i d/dt c = eps c + (3J'_c/2) F exactly.
# In the mean field v F = sum_m H(k)[c, f_m] f_m with v = 3J_c/4, and the
# block identities of any quadratic Hamiltonian give, with G the inverse of
# z - H(k) + i Gamma and g_f the one of its f block,
#
#     v^2 G_FF = H_cf G_ff H_fc ,  v G_cF = G_cf H_fc ,  v G_Fc = H_cf G_fc ,
#     v^2 g_F = H_cf g_f H_fc .
#
# The equation of motion fixes only v F, so the norm J_c is a convention;
# the last test checks the physics of the one chosen.

# J by (parity of the moment, displacement of the conduction site in sites),
# on a chain in a cell of two sites: it depends on the moment and is not
# symmetric in R, so that a bond read at +R in place of -R, or the bonds of
# the moment in place of the bonds of the site, change the coupling
TABLE = {(0, 0): 1.6, (0, 1): 1.1, (0, 2): 0.7,
         (1, 0): 2.0, (1, -1): 0.9, (1, -3): 0.5, (1, 1): 0.4}
ZERO = [(0, 2), (1, -3)] # bonds with a zero field, in one direction only
# by hand: c_0 is touched by (0,0), (0,2), (1,-1), (1,1), (1,-3), and c_1
# by (0,1), (1,0); a bond with a zero field still counts
VSITE = 0.75*np.sqrt([1.6**2 + 0.7**2 + 0.9**2 + 0.4**2 + 0.5**2,
                      1.1**2 + 2.0**2])


def two_site_chain(zeeman=None, seed=1):
    """The chain in a cell of two sites with the bonds of TABLE, random
    complex fields on every bond except the two of ZERO, and a random
    level on each f site. Any field makes a quadratic Hamiltonian, so the
    block identities hold without a self-consistent loop"""
    g = geometry.chain().get_supercell(2)
    h0 = KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    if zeeman is not None: h0.add_zeeman(zeeman)
    pairs = h0._kondo_pairs
    r = np.array(h0.geometry.r)
    x0 = r[pairs[0][0]][0]

    def J(rc, rm):
        if abs(rc[1]-rm[1]) + abs(rc[2]-rm[2]) > 1e-6: return 0.0
        p = int(round(rm[0] - x0)) % 2
        d = rc[0] - rm[0]
        n = int(round(d))
        if abs(d - n) > 1e-6: return 0.0
        return TABLE.get((p, n), 0.0)

    bonds = loop.kondo_bonds(h0, pairs, J)
    assert len(bonds) == len(TABLE)
    rng = np.random.default_rng(seed)
    V = rng.normal(size=len(bonds)) + 1j*rng.normal(size=len(bonds))
    lam = 0.3*rng.normal(size=len(pairs))
    h1 = h0.get_dense()
    n = h1.intra.shape[0]
    extra = dict()

    def mat(d):
        if d not in extra: extra[d] = np.zeros((n, n), dtype=np.complex128)
        return extra[d]

    for idx, (ci, fi) in enumerate(pairs):
        for s in (0, 1): mat((0, 0, 0))[2*fi+s, 2*fi+s] += lam[idx]
    nzero = 0
    for b, (c, m, R, Jb) in enumerate(bonds):
        R = tuple(int(x) for x in R)
        disp = int(round(r[c][0] + 2*R[0] - r[pairs[m][0]][0]))
        assert abs(TABLE[(m, disp)] - Jb) < 1e-12
        if (m, disp) in ZERO:
            V[b] = 0.0
            nzero += 1
        f = pairs[m][1]
        for s in (0, 1): # V f^dag_{m,0} c_{c,R} + h.c.
            mat(R)[2*f+s, 2*c+s] += V[b]
            mat(tuple(-x for x in R))[2*c+s, 2*f+s] += np.conjugate(V[b])
    assert nzero == len(ZERO)
    h = h1.copy()
    h.set_multihopping(MultiHopping(h1.get_dict()) + MultiHopping(extra))
    h.kondo_bonds = list(bonds)
    h.kondo_form_factor = None
    h.hybridization = V
    return h, J


@pytest.mark.parametrize("zeeman,seed,scale,gamma_c,gamma_f", [
    (None, 1, 1.5, 0.0, 0.0),
    ([0., 0., 0.2], 2, 1.0, 0.11, 0.04),
    ([0.1, 0., 0.2], 3, 1.5, 0.11, 0.04)])
def test_composite_of_a_site_is_the_one_of_its_bonds(zeeman, seed, scale,
        gamma_c, gamma_f):
    """Every Green function of the composite fermion of both sites of the
    cell, against the inverse of z - H(k) + i Gamma with v written by hand
    from the couplings of the bonds that touch each site, with the
    hybridization rescaled, with widths on the orbitals, and with a Zeeman
    field that splits and that mixes the spins"""
    h, J = two_site_chain(zeeman, seed)
    pairs = h._kondo_pairs
    npair = len(pairs)
    energies = np.linspace(-3., 3., 7)
    delta = 0.07
    ks = [[0.13, 0., 0.], [0.37, 0., 0.]]
    k_, e_, G = h.get_composite_spectral_function(kpath=ks,
            energies=energies, delta=delta, J=J, green=True,
            site=list(range(npair)), hybridization_scale=scale,
            gamma_c=gamma_c, gamma_f=gamma_f)
    hkgen = h.get_hk_gen()
    size = dict(cc=0., FF=0., cF=0., Fc=0., gF=0.)
    for ik, k in enumerate(ks):
        hk = np.array(algebra.todense(hkgen(k)), dtype=np.complex128)
        n = hk.shape[0]
        isf = np.zeros(n, dtype=bool)
        for (ci, fi) in pairs: isf[[2*fi, 2*fi+1]] = True
        hk[np.outer(~isf, isf) | np.outer(isf, ~isf)] *= scale
        gamma = np.where(isf, gamma_f, gamma_c)
        forb = np.concatenate([[2*fi, 2*fi+1] for (ci, fi) in pairs])
        for iw, w in enumerate(energies):
            z = w + 1j*delta
            Gm = np.linalg.inv(z*np.identity(n) - hk + 1j*np.diag(gamma))
            Gf = np.linalg.inv(z*np.identity(len(forb))
                    - hk[np.ix_(forb, forb)] + 1j*np.diag(gamma[forb]))
            for j, (cj, fj) in enumerate(pairs):
                ref = dict(cc=0., FF=0., cF=0., Fc=0., gF=0.)
                for s in (0, 1): # average over the two spin components
                    c = 2*cj + s
                    f = np.array([2*fi + s for (ci, fi) in pairs])
                    fpos = np.array([2*m + s for m in range(npair)])
                    hcf = hk[c, f] # H[c_j, f_m], over m
                    hfc = np.conjugate(hcf)
                    ref["cc"] += Gm[c, c]/2.
                    ref["FF"] += hcf@Gm[np.ix_(f, f)]@hfc/2.
                    ref["cF"] += Gm[c, f]@hfc/2.
                    ref["Fc"] += hcf@Gm[f, c]/2.
                    ref["gF"] += hcf@Gf[np.ix_(fpos, fpos)]@hfc/2.
                v = VSITE[j]
                got = dict(cc=G["cc"][j, ik, iw], FF=v*v*G["FF"][j, ik, iw],
                        cF=v*G["cF"][j, ik, iw], Fc=v*G["Fc"][j, ik, iw],
                        gF=v*v*G["gF"][j, ik, iw])
                for key in ref:
                    assert abs(got[key] - ref[key]) < 1e-9, (key, j, ik, iw)
                    size[key] = max(size[key], abs(ref[key]))
    assert min(size.values()) > 1e-3 # not vacuous


def test_neighbor_coupling_with_a_vanishing_field_only_renormalizes_F():
    """The half-filled chain with an onsite coupling J=4, and the same chain
    with a coupling Jn=-2 to the two neighbors as well. At half filling the
    field of a neighbor bond vanishes by particle-hole symmetry, so the
    state and the bands are those of the onsite model, and the composite
    fermion of the site is the onsite one times J/J_c, with
    J_c = sqrt(J^2 + 2 Jn^2). So A_cc is the same and A_FF changes only by
    (J/J_c)^2. Here the couplings of the site sum to zero, which a norm
    from their sum cannot take"""
    J0, Jn = 4.0, -2.0

    def coupling(rc, rm):
        d = np.linalg.norm(rc - rm)
        if d < 1e-6: return J0
        return Jn if abs(d - 1.0) < 1e-6 else 0.0

    def chain():
        g = geometry.chain()
        return KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))

    kw = dict(filling=0.5, nk=100, tol=1e-8, maxiter=3000)
    h0 = chain().get_mean_field_hamiltonian(J=J0, mf=(1.0, 0.0), **kw)
    h1 = chain().get_mean_field_hamiltonian(J=coupling,
            mf=([1.0, 0.0, 0.0], 0.0), **kw)
    assert len(h1.kondo_bonds) == 3
    V = {b[2]: v for b, v in zip(h1.kondo_bonds, h1.hybridization)}
    assert abs(V[(0, 0, 0)] - h0.hybridization[0]) < 1e-7
    assert abs(V[(0, 0, 0)]) > 1.0 # the Kondo insulator
    assert abs(V[(1, 0, 0)]) < 1e-8 and abs(V[(-1, 0, 0)]) < 1e-8
    kws = dict(kpath=[[0.2, 0., 0.]], energies=np.linspace(-6., 6., 61),
            delta=0.05)
    k, e, A0 = h0.get_composite_spectral_function(J=J0, **kws)
    k, e, A1 = h1.get_composite_spectral_function(J=coupling, **kws)
    ratio = J0**2/(J0**2 + 2*Jn**2)
    assert np.max(np.abs(A1["cc"] - A0["cc"])) < 1e-6
    assert np.max(np.abs(A1["FF"] - ratio*A0["FF"])) < 1e-6
    assert np.max(A0["FF"]) > 0.1 # not vacuous
