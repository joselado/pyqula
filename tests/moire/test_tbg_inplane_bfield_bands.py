import numpy as np

from pyqula import specialgeometry
from pyqula.specialhopping import twisted_matrix


def _tbg_inplane(b, phi=0.172, nk=201, num_bands=4):
    """Twisted bilayer graphene at the smallest commensurate moire index
    with the interlayer hopping switched off (ti=0), so the only thing the
    in-plane field can do is act on each layer separately.

    The field moves the bands of a layer in momentum along the direction
    normal to it, at 121 degrees for phi=0.172. The cell has a1 along x and
    a2 at +60 degrees, so the K-M-K' line of the default k-path is at -60
    degrees, the same line, and the Dirac nodes stay on the path.

    Returns, for each k, the num_bands band energies closest to zero and
    their <zposition> (the layers sit at z = +-1.5). The 28-orbital cell is
    diagonalised densely and the bands are picked here rather than through
    get_bands(num_bands=...): the sparse solver starts from a random vector
    and, where the bands are degenerate, does not always return the same
    four of them."""
    g = specialgeometry.twisted_bilayer(1)
    h = g.get_hamiltonian(is_sparse=True, has_spin=False,
                          mgenerator=twisted_matrix(ti=0.0))
    h.turn_dense()
    if b != 0.:
        h.add_inplane_bfield(b=b, phi=phi)
    (k, e, c) = h.get_bands(operator="zposition", nk=nk)
    k, e, c = np.array(k), np.array(e), np.array(c)
    nb = len(e) // nk
    sel = np.argsort(np.abs(e.reshape(nk, nb)), axis=1)[:, :num_bands]
    return (np.take_along_axis(e.reshape(nk, nb), sel, 1),
            np.take_along_axis(c.reshape(nk, nb), sel, 1))


def _dirac_node_indices(e, c):
    """k-indices of the two Dirac nodes of the top layer on the k-path, in
    increasing order. The path crosses two valleys of the moire Brillouin
    zone, and by symmetry their nodes are equally close to zero energy (at
    b=0 the two |e| agree to 1e-15), so taking the single k of smallest |e|
    would pick one of the two valleys by rounding. Each node is a local
    minimum of the smallest |e| of the top-layer states along the path."""
    emin = np.where(c > 0.5, np.abs(e), np.inf).min(axis=1)
    inner = np.arange(1, len(emin) - 1)
    nodes = inner[(emin[inner] <= emin[inner - 1])
                  & (emin[inner] <= emin[inner + 1]) & (emin[inner] < 0.05)]
    assert len(nodes) == 2
    return nodes


def test_inplane_field_polarises_the_layers_and_shifts_them_in_momentum(
        tmp_path, monkeypatch):
    """An in-plane field enters through a Peierls phase proportional to the
    height of the bond above the mid-plane, so with the interlayer hopping
    off it is exactly a rigid momentum shift, opposite for the two layers.
    Three consequences, none of which the old references could see:

    * with no field the two decoupled layers are identical, so every band is
      exactly twofold degenerate; zposition, diagonalized inside each
      doublet, takes the state of each layer, which is how the top layer is
      found at b=0;
    * with the field on, the degeneracy is lifted and every state becomes
      fully layer-polarised (|<zposition>| = 1.5), because the field cannot
      hybridise layers that do not hop into each other;
    * the momentum shift is linear in the field, so each of the two Dirac
      nodes of the top layer on the k-path travels twice as far at b=0.04
      as at b=0.02.

    The old sum(c) reference was nk*Tr(zposition) restricted to the selected
    bands, which the layer symmetry sends to zero at b=0.04 just as it does
    at b=0 and at b=3.96 (b in flux quanta per unit area)."""
    monkeypatch.chdir(tmp_path)  # get_bands writes BANDS.OUT to cwd
    b = 0.04  # flux quanta per unit area

    (e0, c0) = _tbg_inplane(0.)
    p = np.sort(e0, axis=1)
    assert np.allclose(p[:, 1] - p[:, 0], 0., atol=1e-9)
    assert np.allclose(p[:, 3] - p[:, 2], 0., atol=1e-9)

    (e1, c1) = _tbg_inplane(b)
    p = np.sort(e1, axis=1)
    assert np.max(p[:, 1] - p[:, 0]) > 0.05  # degeneracy lifted
    assert np.allclose(np.abs(c1), 1.5, atol=1e-6)  # and fully layer-polarised

    # the shift of the Dirac node is linear in the field, in both valleys
    n0 = _dirac_node_indices(e0, c0)
    (eh, ch) = _tbg_inplane(b / 2.)
    n1, nh = _dirac_node_indices(e1, c1), _dirac_node_indices(eh, ch)
    assert np.all(n1 != n0)  # the field moves the nodes
    assert np.all(np.abs((n1 - n0) - 2 * (nh - n0)) <= 1)
