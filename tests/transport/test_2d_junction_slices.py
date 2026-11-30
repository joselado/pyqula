"""The dI/dV of a 2D junction is the k-average of the dI/dV of its 1D
junctions ht.generate(k). Each of them must be the 1D junction at that k
of the same leads, central part and build keywords, with every setting of
the 2D object (extra broadenings, the model selfenergy), and the normal
branch of kappa must have no pairing anywhere, the coupling matrices
given to build included (future_development/bug_audit_10.md, finding 1).

The oracle is the k-average taken by hand over 1D junctions built with
heterostructures.build from the 1D Hamiltonians at each k, with the
settings set on each of them."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures
from pyqula.transporttk import kappa as kmod

E, NK = 0.05, 4
KW = dict(energy=E, imode="grid", nk=NK)


def _h2d(D=0., onsite=1.):
    h = geometry.square_lattice().get_hamiltonian()
    h.add_onsite(onsite)
    h.add_swave(D) # Nambu, with or without pairing
    return h


def _by_hand(hl, hr, central=[], settings={}, c=1., **kwargs):
    """The k-average of the 1D junctions, built one by one"""
    out = []
    for k in np.linspace(0., 1., NK, endpoint=False):
        hk = heterostructures.build(hl.get_1dh(k), hr.get_1dh(k),
                central=[hc.get_1dh(k) for hc in central], **kwargs)
        for (name, value) in settings.items(): setattr(hk, name, value)
        hk.set_coupling(c)
        out.append(hk.didv(energy=E))
    return np.mean(out)


settings = {"extra delta": dict(extra_delta_left=0.1, extra_delta_right=0.2,
                                extra_delta_central=0.2),
            "minimal selfenergy": dict(use_minimal_selfenergy=True,
                                       minimal_selfenergy_gamma=0.5)}


@pytest.mark.parametrize("name", list(settings))
def test_the_settings_of_the_object_reach_every_k(name):
    hl, hr, hb = _h2d(), _h2d(0.1), _h2d(onsite=2.5)
    ht = heterostructures.build(hl, hr, central=[hb])
    ht.delta = 1e-5
    s = dict(delta=1e-5, **settings[name])
    for (key, value) in settings[name].items(): setattr(ht, key, value)
    ht.set_coupling(0.4)
    g = ht.didv(**KW)
    assert np.isclose(g, _by_hand(hl, hr, [hb], s, c=0.4), rtol=1e-10)
    assert abs(g - _by_hand(hl, hr, [hb], dict(delta=1e-5), c=0.4)) > 1e-3


def test_a_central_region_with_build_keywords():
    hl, hr, hb = _h2d(), _h2d(0.1), _h2d(onsite=2.5)
    kw = dict(coupling=lambda i, j: 0.5, scale_left_coupling=0.8)
    ht = heterostructures.build(hl, hr, central=[hb, hb], **kw)
    ht.set_coupling(0.4)
    g = ht.didv(**KW)
    assert np.isclose(g, _by_hand(hl, hr, [hb, hb], c=0.4, **kw), rtol=1e-10)
    assert abs(g - _by_hand(hl, hr, [hb, hb], c=0.4)) > 1e-3


def _coupling_matrices():
    """A hopping between two cells of the 1D junction, A, and an
    electron-hole block, P, of the same shape"""
    def chain(D):
        h = geometry.chain().get_hamiltonian()
        h.add_onsite(1.); h.add_swave(D)
        return h.get_no_multicell() # with intra and inter matrices
    A = chain(0.).inter
    P = chain(0.3).intra - chain(0.).intra # pairing only
    assert np.max(np.abs(P)) > 0.1
    return A, P


def test_the_normal_branch_drops_the_pairing_of_a_coupling_given_to_build():
    A, P = _coupling_matrices()
    ht = heterostructures.build(_h2d(), _h2d(0.1), right_coupling=A+P)
    normal = heterostructures.build(_h2d(), _h2d(), right_coupling=A)
    sc_branch = kmod.generate_HT(ht, SC=True)
    normal_branch = kmod.generate_HT(ht, SC=False)
    for x in (ht, normal, sc_branch, normal_branch): x.set_coupling(0.3)
    assert np.isclose(sc_branch.didv(**KW), ht.didv(**KW), rtol=1e-10)
    assert np.isclose(normal_branch.didv(**KW), normal.didv(**KW), rtol=1e-10)
    # the branch leaves the junction it was made from as it was
    assert np.allclose(ht.build_kwargs["right_coupling"], A+P)


def test_the_normal_branch_drops_the_pairing_of_the_central_part():
    """Pairing only in the central part: the normal branch is the junction
    built without it, and the pairing matters there"""
    hb = _h2d(0.1, onsite=0.5)
    ht = heterostructures.build(_h2d(), _h2d(), central=[hb, hb])
    normal = heterostructures.build(_h2d(), _h2d(),
                                    central=[_h2d(onsite=0.5)]*2)
    normal_branch = kmod.generate_HT(ht, SC=False)
    for x in (ht, normal, normal_branch): x.set_coupling(0.3)
    assert np.isclose(normal_branch.didv(**KW), normal.didv(**KW), rtol=1e-10)
    assert abs(ht.didv(**KW) - normal.didv(**KW)) > 1e-3
