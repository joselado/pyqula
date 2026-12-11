import numpy as np
import pytest

from pyqula import algebra, geometry
from pyqula.kondolattice import KondoLatticeHamiltonian
from pyqula.multihopping import MultiHopping

# The composite fermion of a Kondo bond. A bond b = (c, m, R, J_b) couples
# the moment m of the cell 0 to the conduction site c of the cell R, and
# gives the term J'_b (sigma.S_m) c = (3J'_b/2) F_b in the equation of
# motion of c, with F_b = (2/3)(sigma.S_m) c and J' = J/2. The composite
# fermion of the site is F = sum_b (J_b/J_c) F_b with J_c = sum_b J_b, so
# i d/dt c = eps c + (3J'_c/2) F exactly, and G_cc = g_c + g_c v^2 G_FF g_c,
# G_cF = g_c v G_FF with v = 3J_c/4. In the mean field
# F_b = (4 conj(V_b)/(3J_b)) f_m in the frame of the moment, which in
# momentum space carries the phase e^{-2 pi i k R_b}.

JR, JL = 2.4, 1.6 # coupling to the right and to the left neighbor
NK, T = 60, 0.02


def neighbors(rc, rm):
    """No onsite coupling, and different couplings to the two neighbors,
    so that R and -R are told apart"""
    d = rc[0] - rm[0]
    if abs(d - 1.0) < 1e-6: return JR
    if abs(d + 1.0) < 1e-6: return JL
    return 0.0


@pytest.fixture(scope="module")
def hchain():
    g = geometry.chain()
    h = KondoLatticeHamiltonian(g.get_hamiltonian(has_spin=True))
    h2 = h.get_mean_field_hamiltonian(J=neighbors, filling=0.5, nk=NK, T=T,
            mf=([0.4j, -0.3j], 0.0), tol=1e-9, maxiter=4000)
    assert h2 is not None
    return h2


def twisted(h, R, phase):
    """h with the field of the bond of the cell R multiplied by a phase:
    the element [f, c] of the hopping of direction R and its conjugate
    [c, f] of direction -R. Any field makes a quadratic Hamiltonian, so the
    equation of motion holds for it too, and a generic phase tells V from
    conj(V)"""
    hop = {d: np.array(algebra.todense(m), dtype=np.complex128)
            for d, m in h.get_multihopping().get_dict().items()}
    mR = tuple(-x for x in R)
    for s in (0, 1):
        hop[R][2+s, s] *= phase
        hop[mR][s, 2+s] *= np.conjugate(phase)
    out = h.copy()
    out.set_multihopping(MultiHopping(hop))
    return out


def test_composite_of_a_site_without_onsite_coupling(hchain):
    """The site has no onsite coupling, only the two neighbor bonds, with
    complex fields. The Green functions of the routine are those of the
    inverse of the Bloch matrix; the relations of the equation of motion
    hold with v = 3(JR + JL)/4; and the composite fermion is the sum of the
    composite fermions of the two bonds, each with its own field, coupling
    and Bloch phase, which builds Sigma = sum_bb' w_b G_{F_b F_b'} conj(w_b')
    with w_b = (3J_b/4) e^{-2 pi i k R_b}. A bond whose field is zero is
    still a bond of the site: its coupling stays in v"""
    assert all(b[2] != (0, 0, 0) for b in hchain.kondo_bonds)
    assert np.max(np.abs(np.imag(hchain.hybridization))) > 0.1
    v = 0.75*(JR + JL)
    energies = np.linspace(-4., 4., 17)
    delta = 0.05
    z = energies + 1j*delta
    for h in (hchain, twisted(hchain, (1, 0, 0), np.exp(0.7j)),
            twisted(hchain, (-1, 0, 0), 0.0)):
        hop = h.get_multihopping().get_dict()
        bonds = [(R, Jb, hop[R][2, 0]) for (c, m, R, Jb) in h.kondo_bonds]
        for kred in (0.13, 0.37):
            k = [kred, 0., 0.]
            ks, es, G = h.get_composite_spectral_function(kpath=[k],
                    energies=energies, delta=delta, J=neighbors, green=True)
            hk = np.array(algebra.todense(h.get_hk_gen()(k)))
            gc = 1./(z - hk[0, 0]) # the bare conduction electron
            # bond composites F_b = zb f, weighted as in the equation of
            # motion of c_k
            zb = [4*np.conj(V)/(3*Jb) for (R, Jb, V) in bonds]
            wb = [0.75*Jb*np.exp(-2j*np.pi*kred*R[0]) for (R, Jb, V) in bonds]
            for iw, w in enumerate(z):
                Gm = np.linalg.inv(w*np.identity(4) - hk)
                gcc, gcf = (Gm[0, 0] + Gm[1, 1])/2, (Gm[0, 2] + Gm[1, 3])/2
                gff = (Gm[2, 2] + Gm[3, 3])/2
                sigma = sum(wb[a]*zb[a]*gff*np.conj(zb[b])*np.conj(wb[b])
                        for a in range(2) for b in range(2))
                amp = sum(wb[a]*zb[a] for a in range(2))/v # F = amp f
                assert abs(G["cc"][0, iw] - gcc) < 1e-10
                assert abs(G["cc"][0, iw] - (gc[iw] + gc[iw]*sigma*gc[iw])) \
                        < 1e-10
                assert abs(G["FF"][0, iw]*v*v - sigma) < 1e-10
                assert abs(G["cF"][0, iw] - np.conj(amp)*gcf) < 1e-10
            assert np.max(np.abs(G["FF"][0])) > 1e-3 # not vacuous
            assert np.allclose(G["cF"][0], gc*v*G["FF"][0], atol=1e-10)
            assert np.allclose(G["Fc"][0], G["FF"][0]*v*gc, atol=1e-10)
