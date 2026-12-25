import numpy as np

from pyqula import films
from pyqula import geometry
from pyqula import specialgeometry


def _bilayer():
    """Two decoupled honeycomb layers, spinful, with an onsite energy"""
    g = specialgeometry.multilayer_graphene(l=[0, 0])
    h = g.get_hamiltonian(has_spin=True)
    h.add_onsite(0.4)
    return g, h


def test_layer_projectors_of_a_nambu_hamiltonian_add_to_one():
    """The projectors on the two layers add up to the identity, so for a
    Nambu Hamiltonian their weights on every eigenstate add up to 1, and a
    function of the position that is 1 on the top layer is the same
    projector as the layer operator. Both used to be built as an onsite
    energy, -1 on the holes, and the two weights added up to anything
    between -1 and 1"""
    g, h = _bilayer()
    h.add_swave(0.2)
    zt = np.max(g.z)
    top = lambda r: 1.0 if abs(r[2]-zt) < 1e-3 else 0.0
    ops = [h.get_operator("layer", n=0), h.get_operator("layer", n=1), top]
    out = h.get_bands(kpath=[[0.13, 0.31, 0.]], operator=ops, write=False)
    w0, w1, wtop = out[2], out[3], out[4]
    assert np.allclose(w0+w1, 1., atol=1e-10)
    assert np.allclose(wtop, w1, atol=1e-10)
    # the expectation value of a one-body operator counts each electron
    # once, so the BdG form of a normal state gives its normal-state value
    g, hn = _bilayer()
    hb = hn.copy()
    hb.setup_nambu_spinor()
    for n in (0, 1):
        vn = hn.get_vev(operator=hn.get_operator("layer", n=n), nk=4)
        vb = hb.get_vev(operator=hb.get_operator("layer", n=n), nk=4)
        assert np.allclose(vn, vb, atol=1e-8)


def test_layers_of_a_film_with_heights_that_differ_by_rounding():
    """The heights of the sites of one layer of this pyrochlore film differ
    by 4e-16. Each projector holds one plane, in order of height, and they
    add up to the identity"""
    h = geometry.pyrochlore_lattice().get_hamiltonian(has_spin=False)
    h = films.hamiltonian_film(h, nz=4)
    z = np.array(h.geometry.z)
    planes = np.unique(np.round(z, 4))
    total = 0.
    for n in range(len(planes)):
        d = h.get_operator("layer", n=n).get_matrix().diagonal().real
        assert np.allclose(d, np.abs(z - planes[n]) < 1e-2)
        total = total + d
    assert np.allclose(total, 1.)
