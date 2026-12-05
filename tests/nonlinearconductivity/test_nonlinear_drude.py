"""Physical invariants of the l-th order nonlinear Drude conductivity
(src/pyqula/conductivity.py, implemented in conductivitytk/nonlineardrude.py).

The headline test is the X-wave selection rule of Ezawa, arXiv:2411.16036
(Phys. Rev. B 111, 125420 (2025)): a collinear magnet whose spin-splitting
form factor is a harmonic of order l+1 generates a nonlinear spin current
only from order l upwards, so the lowest nonvanishing order reads off the
wave index -- d:1, f:2, g:3, i:5. That is the measurement of altermagnetic
order this module exists for, and it needs no spin-orbit coupling.

The p-wave magnet is not in that table. Its splitting only shifts the band
rigidly in k, by opposite amounts for the two spins, so it has no spin
current at any order (Ezawa, Sec. V), and the l = 0 entry vanishes for every
Hamiltonian since its integrand is a total derivative. This file used to
assert a p-wave threshold at l = 0, which was the k-mesh error of an exact
zero (3.2e-4 at nk=48, 1.1e-11 at nk=384); the tests of the two zeros below
replace it.

The absolute normalization is pinned separately against the paper's closed
form sigma_spin^{yyyyy;x} = 360 (e/hbar)^6 V^F J/(i w + 1/tau)^5 for the
i-wave altermagnet, and the k-derivative machinery against pyqula's own
current.hk_derivative.
"""

import numpy as np
import pytest

from pyqula import conductivity
from pyqula import current
from pyqula import geometry
from pyqula import specialhamiltonian
from pyqula.conductivitytk import nonlineardrude
from pyqula.multihopping import MultiHopping
from pyqula import multicell
from pyqula.specialhamiltoniantk import xwave


# lowest order at which each X-wave generates a nonlinear spin current. The
# p-wave magnet has none at any order, see
# test_pwave_magnet_has_no_spin_current_at_any_order
THRESHOLD = {"d":1,"f":2,"g":3,"i":5}

# The triangular models use t = -1, whose band runs over [-6,3]; the square
# ones over [-4,4]. A chemical potential a little above the band bottom puts
# the Fermi surface in the small, closed pocket around Gamma the analytic
# results describe.
BOTTOM = {"p":-4.,"d":-4.,"f":-6.,"g":-4.,"i":-6.}


def _model(wave,J=0.3):
    return xwave.xwave_magnet(wave=wave,J=J,t=-1.)


@pytest.mark.parametrize("wave",["d","i"])
def test_selection_rule(wave):
    """Every order below the threshold must vanish identically, and the
    threshold order must not. The d wave has the lowest threshold and the
    i wave the highest, which needs the fifth order.

    This is the whole deliverable in one assertion. The "vanish" side is a
    genuine zero, not a small number: the lower-order integrands are odd
    over the Brillouin zone and cancel to machine precision on any
    symmetric mesh, so the tolerance can be set far below the size of the
    surviving response rather than at some fraction of it."""
    l0 = THRESHOLD[wave]
    h = _model(wave)
    mu = BOTTOM[wave]+0.5
    orders = conductivity.nonlinear_drude_orders(h,lmax=l0+1,nk=48,T=0.02,
            fermi=mu)
    for l in range(l0):
        assert orders[l] < 1e-12, ("order %d should vanish for %s-wave"
                % (l,wave))
    # the surviving response varies between the waves, from 1.1e-2 (d) to
    # 0.56 (i) here, so the "nonzero" side is asserted well above the 1e-12
    # zeros rather than at any particular scale
    assert orders[l0] > 1e-3, ("order %d should be the threshold for "
            "%s-wave" % (l0,wave))


def test_pwave_magnet_has_no_spin_current_at_any_order():
    """A p-wave magnet is spin split but carries no spin current at any
    order (Ezawa, arXiv:2411.16036, Sec. V: "there is no spin-current
    generation in p-wave magnets").

    On the square lattice 2t cos kx + s J sin kx = sqrt(4t^2+J^2)
    cos(kx - s phi), so the two spin bands are one band shifted rigidly
    along kx by opposite amounts, and a zone integral does not see a rigid
    shift. On a k-mesh the shift is not a translation of the mesh, which
    splits the orders in two:

    * odd l vanish exactly on any mesh, since inversion maps eps_up(k)
      onto eps_dn(-k) and the two channels then cancel term by term;
    * even l are the mesh error of an exact zero, which falls exponentially
      with nk at finite T: 3.2e-4, 1.7e-5, 6.3e-8, 1.1e-11 at nk = 48, 96,
      192, 384. A genuine response, like the d-wave one at l = 1, does not
      move with nk.

    The coarse-mesh value at l = 0 is what used to be read as a p-wave
    threshold. The charge response at l = 1 is asserted as well, so that
    the zero is not the trivial one of a chemical potential in a gap."""
    h = _model("p")
    kw = dict(lmax=4,T=0.02,fermi=BOTTOM["p"]+0.5)
    coarse = conductivity.nonlinear_drude_orders(h,nk=192,**kw)
    fine = conductivity.nonlinear_drude_orders(h,nk=384,**kw)
    for l in (1,3): # symmetry zeros, on any mesh
        assert coarse[l] < 1e-12 and fine[l] < 1e-12
    for l in (0,2,4): # mesh error of a zero: gone at nk=384
        assert fine[l] < 1e-9
        assert fine[l] < 1e-2*coarse[l]
    charge = conductivity.nonlinear_drude_orders(h,channel="charge",nk=192,
            **kw)
    assert charge[1] > 1e-2 # the model is a metal, and conducts charge


def test_iwave_component_ratios_match_the_paper():
    """Ezawa's Eq. (i2Ds) gives sigma^{yyyyy;x} = sigma^{xxxxx;y} =
    -sigma^{xxxyy;y} for the 2D i-wave altermagnet. Those relative signs
    are a property of the l=6 harmonic and hold on the lattice too, well
    away from the continuum limit, so they pin the index bookkeeping (which
    index is the current and which are the field powers) independently of
    any overall scale."""
    h = _model("i",J=0.05)
    c = conductivity.nonlinear_drude_components(h,5,nk=200,T=0.01,fermi=-5.75)
    ref = c["yyyyy;x"]
    assert abs(ref) > 1e-6
    assert np.isclose(np.real(c["xxxxx;y"]/ref),1.,atol=1e-6)
    assert np.isclose(np.real(c["xxxyy;y"]/ref),-1.,atol=1e-6)


def test_iwave_absolute_scale_extrapolates_to_the_analytic_360():
    """Ezawa's closed form for the i-wave altermagnet is

      sigma_spin^{yyyyy;x} = 360 (e/hbar)^6 V^F J/(i omega + 1/tau)^5,

    derived from the continuum model, where d^6 eps_s/dk_y^5 dk_x = 360 s J
    is a constant. On the lattice that constant picks up corrections of
    order mu, so the ratio approaches 360 only as the Fermi pocket shrinks
    onto Gamma. Two chemical potentials and a linear (Richardson)
    extrapolation in mu recover it to better than a percent, which pins the
    absolute normalization -- every prefactor, the (2 pi)^D convention and
    the cell volume together.

    A plain assertion at one mu would either be loose enough to pass with a
    wrong prefactor or would just be fitting the lattice correction."""
    J = 0.02
    h = _model("i",J=J)
    ratios = []
    ds = [0.05,0.03]
    for (d,nk,T) in [(ds[0],800,0.0025),(ds[1],900,0.0015)]:
        mu = -6.+d
        s = conductivity.nonlinear_drude_conductivity(h,field="yyyyy",
                current="x",channel="spin",nk=nk,T=T,fermi=mu,tau=1.)
        vf = conductivity.fermi_volume(h,nk=nk,T=T,fermi=mu,channel="charge")/2.
        ratios.append(np.real(s)/(J*vf))
    # linear extrapolation of the two to mu -> band bottom
    r0 = ratios[1]+(ratios[1]-ratios[0])*(0.-ds[1])/(ds[1]-ds[0])
    assert np.isclose(r0,360.,rtol=0.02)


def test_spin_orbit_coupling_is_rejected():
    """With spin-orbit coupling the spin channels mix, the single-band
    Boltzmann derivation behind this formula no longer applies, and the
    quantum-metric and Berry-curvature-dipole channels of arXiv:2409.09241
    contribute as well. Silently dropping the spin off-diagonal blocks --
    which is what remove_spin would do -- would give a plausible-looking
    wrong number, so this must raise instead."""
    h = specialhamiltonian.dwave_altermagnet(J=0.3)
    h.add_rashba(0.2)
    with pytest.raises(ValueError):
        conductivity.nonlinear_drude_conductivity(h,field="x",current="y",
                nk=12,T=0.05)


def _direct_sum(hA,hB):
    """Two one-orbital Hamiltonians on the same lattice, combined into a
    single two-orbital Hamiltonian with block-diagonal hoppings.

    Band energies depend only on the hopping dictionary and the lattice
    vectors, not on where the sites sit, so giving the second orbital an
    arbitrary position is harmless. The point is to build a multiorbital
    Hamiltonian whose exact answer is known independently -- it is the sum
    of the two one-orbital answers -- which is what makes it a test of the
    multiband machinery rather than of itself."""
    g = hA.geometry.copy()
    g.r = np.array([[0.,0.,0.],[0.3,0.2,0.]])
    g.x,g.y,g.z = g.r[:,0],g.r[:,1],g.r[:,2]
    g.get_fractional()
    h = g.get_hamiltonian(has_spin=True,is_multicell=True,
            tij=lambda r1,r2: 0.0).get_multicell()
    dA = multicell.get_hopping_dict(hA.get_multicell())
    dB = multicell.get_hopping_dict(hB.get_multicell())
    out = dict()
    for key in set(dA)|set(dB):
        m = np.zeros((4,4),dtype=np.complex128) # (site,spin), site slowest
        m[0:2,0:2] = np.array(dA.get(key,np.zeros((2,2))),dtype=np.complex128)
        m[2:4,2:4] = np.array(dB.get(key,np.zeros((2,2))),dtype=np.complex128)
        out[key] = m
    h.set_multihopping(MultiHopping(out))
    return h


@pytest.mark.parametrize("l",[5])
def test_multiband_reproduces_the_exact_one_orbital_result(l):
    """A two-orbital Hamiltonian built as the direct sum of two decoupled
    one-orbital models, with the second pushed far above the Fermi level, is
    physically the first model alone -- but it is computed through the
    multiband path, where the band energies are eigenvalues and their
    derivatives come from perturbation theory rather than from the Bloch
    series directly.

    The value at the threshold order, l = 5, must survive to rounding."""
    hA = xwave.xwave_magnet(wave="i",J=0.3,t=-1.)
    hB = xwave.xwave_magnet(wave="i",J=0.15,t=-0.6)
    hB.intra = np.array(hB.intra)+np.eye(2)*12. # far above, never occupied
    h2 = _direct_sum(hA,hB)
    kw = dict(field="y"*l,current="x",nk=30,T=0.05,fermi=-5.0)
    one = conductivity.nonlinear_drude_conductivity(hA,**kw)
    two = conductivity.nonlinear_drude_conductivity(h2,**kw)
    assert abs(one) > 1e-2 # the threshold order: same number
    assert np.isclose(np.real(two),np.real(one),rtol=1e-8)


@pytest.mark.parametrize("l",[5])
def test_degenerate_bands_at_high_order(l):
    """Degenerate bands AND a sixth-order derivative at the same time --
    which is the case this module actually gets used for, and the one where
    each ingredient alone proves nothing.

    A supercell(2) of the i-wave model has folded bands that touch along
    whole curves, so the block (Kato) treatment is exercised everywhere, and
    the i-wave selection rule needs the expansion carried to sixth order. If
    the trace of the block effective Hamiltonian were mishandled at any
    order of the recursion, the fifth-order value at the threshold would
    drift.

    Meshes are matched: a supercell(2) at nk samples the primitive zone at
    2*nk per direction."""
    h = xwave.xwave_magnet(wave="i",J=0.3,t=-1.)
    kw = dict(field="y"*l,current="x",T=0.05,fermi=-5.0,channel="spin")
    prim = conductivity.nonlinear_drude_conductivity(h,nk=24,**kw)
    sup = conductivity.nonlinear_drude_conductivity(h.supercell(2),nk=12,**kw)
    # the threshold order survives folding, to machine precision
    assert abs(prim) > 1e-2
    assert np.isclose(np.real(sup),np.real(prim),rtol=1e-10)


def test_spin_degenerate_state_is_flagged():
    """A state whose two spin channels are the same is not an altermagnet,
    and any "spin response" it returns is rounding.

    A compensated Neel state on a bipartite lattice is PT symmetric and
    exactly spin degenerate -- an antiferromagnet. Its spin response is not
    caught by inspecting the answer: the two channels are diagonalized
    independently, so near a degeneracy their eigenvector gauges differ and
    the high-order derivatives drift apart far more than the band energies
    do (measured: bands agreeing to 1.2e-14 gave sigma_up and sigma_dn a
    factor of 8 apart). The diagnostic has to be the band splitting itself.

    Silently returning such a number would be the worst failure this module
    could have -- it looks exactly like the i-wave signal it is supposed to
    measure."""
    g = geometry.honeycomb_lattice().get_supercell(3)
    g.supercell_replica = None
    g.supercell_primal_index = None
    g.supercell_matrix = None
    c = np.mean(g.r,axis=0)
    g = g.remove(lambda r: np.sqrt(((r-c)**2).sum())<0.9)
    h = g.get_hamiltonian(has_spin=True)
    h.add_antiferromagnetism(0.35) # Neel: compensated but spin degenerate
    with pytest.warns(RuntimeWarning,match="degenerate to within rounding"):
        conductivity.nonlinear_drude_conductivity(h,field="yyy",current="x",
                nk=8,T=0.05,fermi=0.45)
