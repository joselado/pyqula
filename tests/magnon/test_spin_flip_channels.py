"""The two spin-flip channels of the TDHF magnons, channel= of the magnons.

A collinear magnet has two spin-flip channels. For a state polarized up,
S^- lowers the total Sz and creates the acoustic magnon, whose generator
has positive Casida norm 2 Sz; S^+ raises it, and in a ferrimagnet it
creates the exchange mode, the precession of the minority moments against
the majority ones, which is gapped by the exchange between them. For a
state polarized down the two exchange roles. channel="acoustic" (the
default) is the first, "exchange" the second, "both" the two together.

The ferrimagnet is the Lieb lattice at half filling with an onsite U,
whose ground state has one more site of one sublattice than of the other
per cell. For an onsite U the site-basis RPA of the transverse response is
exactly time-dependent Hartree-Fock, and the zeros of its kernel
chi0^-1 - U in the raising and lowering channels (chitk.kernelchern) are
computed with no pair basis and no Casida matrix, so they are the oracle
of the exchange mode. The Lieb lattice has inversion, and a collinear state
with real hoppings has E(q) = E(-q) anyway, so the sign of q is not tested
here; tests/chi/test_kernel_chern.py tests it on the acoustic channel.
"""
import functools
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk import spinflip
from pyqula.chitk import kernelchern as kc
from pyqula.meanfield import VJinteraction

NK = 6
QS = ([0., 0., 0.], [0.2, 0.1, 0.])


def _flip(h1):
    """The exact image of a collinear mean field under a spin flip: the
    up and down indices swapped in every hopping and in h.V"""
    h1 = h1.get_multicell()
    n = h1.intra.shape[0]
    P = np.zeros((n, n))
    for i in range(n//2): P[2*i, 2*i+1] = P[2*i+1, 2*i] = 1.
    h2 = h1.copy()
    h2.intra = P@h1.intra@P.T
    for t in h2.hopping: t.m = P@t.m@P.T
    h2.V = {k: P@np.array(m)@P.T for k, m in h1.V.items()}
    return h2


@functools.lru_cache(maxsize=None)
def _lieb(polarization):
    g = geometry.lieb_lattice()
    scf = VJinteraction(g.get_hamiltonian(), filling=0.5, mf="ferro", nk=NK,
                        tol=1e-10, mix=0.3, maxiter=3000, U=3.0, verbose=0)
    h = scf.hamiltonian
    if np.sum(h.get_vev("sz")) < 0.: h = _flip(h) # polarized up first
    return h if polarization == "up" else _flip(h)


@functools.lru_cache(maxsize=None)
def _ferromagnet(polarization):
    """The saturated Hubbard chain of test_goldstone.py, up or down"""
    h = geometry.chain().get_hamiltonian()
    mf = h.copy()
    mf.add_exchange([0., 0., 3.0])
    h = h.get_mean_field_hamiltonian(U=10.0, filling=0.5, mf=mf, nk=NK,
                                     tol=1e-10)
    if np.sum(h.get_vev("sz")) < 0.: h = _flip(h)
    return h if polarization == "up" else _flip(h)


def _casida_norm(p, v):
    """X^dag X - Y^dag Y of a vector of the Casida problem p, over |v|^2"""
    return (np.sum(np.abs(v[:p.n1])**2)
            - np.sum(np.abs(v[p.n1:])**2))/np.linalg.norm(v)**2


@pytest.mark.parametrize("polarization", ["up", "down"])
def test_acoustic_and_exchange_generators_of_a_ferrimagnet(polarization):
    """At Q=0 the generator of each channel is annihilated by its Casida
    matrix, since S^+ and S^- both commute with a spin-rotation invariant
    Hamiltonian, so ||Mv|| alone does not tell the two apart. The sign of
    the Casida norm does: positive in the acoustic channel, where the
    generator is the Goldstone mode, negative in the exchange one, where it
    is a de-excitation"""
    h = _lieb(polarization)
    sz = np.sum(h.get_vev("sz"))
    assert abs(abs(sz) - 1.) < 1e-6 # sigma_z, so one net spin 1/2 per cell
    pa = spinflip.magnon_matrix(h, Q=[0., 0., 0.], nk=NK, channel="acoustic")
    pe = spinflip.magnon_matrix(h, Q=[0., 0., 0.], nk=NK, channel="exchange")
    assert pa.op == (-1 if sz > 0 else 1) and pe.op == -pa.op
    for p, sign in ((pa, 1.), (pe, -1.)):
        v = spinflip.goldstone_vector(p)
        assert np.linalg.norm(p.M@v)/np.linalg.norm(v) < 1e-7
        assert sign*_casida_norm(p, v) > 0.1
    assert h.get_goldstone_residual(nk=NK) < 1e-7
    # the lowest energy kept: the Goldstone zero, and a gapped mode
    ea = h.get_magnon_energies(nk=NK, q=[0., 0., 0.])
    ee = h.get_magnon_energies(nk=NK, q=[0., 0., 0.], channel="exchange")
    assert abs(ea[0]) < 1e-4
    assert ee[0].real > 0.3 and abs(ee[0].imag) < 1e-8


@pytest.mark.parametrize("polarization", ["up", "down"])
def test_the_exchange_mode_is_the_zero_of_the_rpa_kernel(polarization):
    """The exchange mode against the site-basis RPA of the opposite
    circular channel, raising for a state polarized up and lowering for
    one polarized down, and the acoustic magnon against the other one, at
    Q=0 and at a generic Q. The kernel sees the zeros below the continuum
    of its channel, and the exchange mode is below it here"""
    h = _lieb(polarization)
    up = np.sum(h.get_vev("sz")) > 0.
    for Q in QS:
        for channel, rpa in (("acoustic", "lowering" if up else "raising"),
                             ("exchange", "raising" if up else "lowering")):
            p = spinflip.magnon_matrix(h, Q=Q, nk=NK, channel=channel)
            es = np.sort(h.get_magnon_energies(nk=NK, q=Q,
                                               channel=channel).real)
            K = kc.spin_rpa_kernel(h, nk=NK, channel=rpa)
            lo, hi = K.continuum(Q)
            assert abs(hi - np.min(p.pb.dE[p.m1])) < 1e-8 # the same pairs
            # the window starts above the Goldstone zero, measured by ||Mv||
            # in the test above; every other mode here is above 0.2
            wa = 0.05
            ref, _ = kc.kernel_modes(K, Q, (wa, hi*(1. - 1e-6)))
            assert len(ref) > 0
            mine = es[(es > wa) & (es < hi*(1. - 1e-6))]
            assert len(mine) == len(ref), (Q, channel, mine, ref)
            assert np.max(np.abs(mine - ref)) < 1e-8, (Q, channel, mine, ref)


@pytest.mark.parametrize("polarization", ["up", "down"])
def test_both_is_the_union_of_the_two_channels(polarization):
    h = _lieb(polarization)
    for Q in QS:
        ea = h.get_magnon_energies(nk=NK, q=Q, channel="acoustic")
        ee = h.get_magnon_energies(nk=NK, q=Q, channel="exchange")
        eb = h.get_magnon_energies(nk=NK, q=Q, channel="both")
        assert len(eb) == len(ea) + len(ee)
        assert np.max(np.abs(eb - np.sort_complex(np.concatenate([ea, ee])))) \
                < 1e-12
        eb2 = h.get_magnon_energies(nk=NK, q=Q, channel="both", n=3)
        assert np.max(np.abs(eb2 - eb[:3])) < 1e-12
    # the bands: the same union at every q-point of the path
    kw = dict(method="tdhf", nk=NK, qpath=[[0., 0., 0.], [0.5, 0., 0.]],
              nq=3)
    qs, eb = h.get_magnon_bands(channel="both", **kw)
    qa, ea = h.get_magnon_bands(**kw)
    qe, ee = h.get_magnon_bands(channel="exchange", **kw)
    for iq in range(3):
        u = np.sort_complex(np.concatenate([ea[qa == iq], ee[qe == iq]]))
        assert np.max(np.abs(eb[qs == iq] - u)) < 1e-12


def test_the_weights_of_both_channels_are_normalized_together():
    """At Q=0 the uniform generators are zero modes, so they are orthogonal
    in the Casida metric to every excitation of nonzero energy: the
    Goldstone mode holds all the weight, and the exchange channel holds
    none, which comes back as zero and not as normalized roundoff. At a
    generic Q both channels carry weight, and together it sums to one"""
    h = _lieb("up")
    es, w = spinflip.magnon_spectrum(h, Q=[0., 0., 0.], nk=NK, channel="both")
    assert abs(np.sum(w) - 1.) < 1e-10 and np.min(w) > -1e-12
    assert abs(es[0]) < 1e-4 and w[0] > 1. - 1e-6
    es, w = spinflip.magnon_spectrum(h, Q=[0., 0., 0.], nk=NK,
                                     channel="exchange")
    assert np.max(np.abs(w)) == 0.
    es, w = spinflip.magnon_spectrum(h, Q=QS[1], nk=NK, channel="both")
    assert abs(np.sum(w) - 1.) < 1e-10 and np.min(w) > -1e-12
    ee = h.get_magnon_energies(nk=NK, q=QS[1], channel="exchange")
    i = np.argmin(np.abs(es - ee[0]))
    assert w[i] > 1e-3 # the exchange magnon is seen by S^+ at finite Q


def test_a_nambu_hamiltonian_is_refused():
    """The pair basis has no electron-hole (Nambu) degree of freedom, and
    the maintainer kept the refusal on 1 December 2026"""
    h = _ferromagnet("up").copy()
    h.setup_nambu_spinor()
    for channel in ("acoustic", "both"):
        with pytest.raises(ValueError, match="Nambu"):
            h.get_magnon_energies(nk=NK, channel=channel)


def test_a_ferrimagnet_has_the_same_channels_polarized_up_or_down():
    for Q in QS:
        for channel in ("acoustic", "exchange", "both"):
            e1 = _lieb("up").get_magnon_energies(nk=NK, q=Q,
                                                 channel=channel)
            e2 = _lieb("down").get_magnon_energies(nk=NK, q=Q,
                                                   channel=channel)
            assert len(e1) == len(e2)
            assert np.max(np.abs(np.sort(e1.real) - np.sort(e2.real))) < 1e-8


def test_a_ferromagnet_has_the_same_magnons_polarized_up_or_down():
    """The saturated ferromagnet has no exchange channel at all, no
    minority electron to promote: "acoustic" is the same set for the two
    polarizations, "both" is that set, and "exchange" is refused"""
    for Q in ([0., 0., 0.], [0.1, 0., 0.]):
        e1 = _ferromagnet("up").get_magnon_energies(nk=NK, q=Q)
        e2 = _ferromagnet("down").get_magnon_energies(nk=NK, q=Q)
        eb = _ferromagnet("up").get_magnon_energies(nk=NK, q=Q,
                                                    channel="both")
        assert len(e1) == len(e2) == len(eb)
        assert np.max(np.abs(e1 - e2)) < 1e-8
        assert np.max(np.abs(e1 - eb)) < 1e-12
    for pol in ("up", "down"):
        with pytest.raises(ValueError, match="exchange mode"):
            _ferromagnet(pol).get_magnon_energies(nk=NK, channel="exchange")


def test_the_default_is_the_acoustic_channel():
    """No channel= is channel="acoustic", the channel of the magnons before
    channel= had these values, for every public entry point"""
    h = _lieb("down")
    for Q in QS:
        a = h.get_magnon_energies(nk=NK, q=Q)
        b = h.get_magnon_energies(nk=NK, q=Q, channel="acoustic")
        assert np.max(np.abs(a - b)) < 1e-12
    p0 = spinflip.magnon_matrix(h, Q=QS[1], nk=NK)
    p1 = spinflip.magnon_matrix(h, Q=QS[1], nk=NK, channel="acoustic")
    assert np.array_equal(p0.m1, p1.m1) and np.array_equal(p0.m2, p1.m2)


def test_both_is_refused_where_one_problem_is_needed():
    h = _lieb("up")
    with pytest.raises(ValueError, match="'acoustic' or 'exchange'"):
        h.get_goldstone_residual(nk=NK, channel="both")
    with pytest.raises(ValueError, match="'acoustic' or 'exchange'"):
        spinflip.magnon_matrix(h, nk=NK, channel="both")


def test_an_unknown_channel_is_refused_before_the_bands():
    h = _lieb("up")
    with pytest.raises(ValueError, match="channel must be one of") as err:
        h.get_magnon_bands(method="tdhf", nk=NK, channel="optical",
                           qpath=[[0., 0., 0.]])
    for n in spinflip.get_channel_names(): assert repr(n) in str(err.value)
