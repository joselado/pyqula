"""h.add_inplane_bfield(b) and h.add_peierls(B) take the field in the same
unit, flux quanta per unit area. A uniform in-plane field b along y has the
vector potential A_x = b z, so a bond along x at the height z picks up the
Peierls phase 2 pi b z per unit length, and a strip standing in the xz plane
in an in-plane field is the same system as the strip lying in the xy plane
in the same field out of the plane."""
import numpy as np
from pyqula import geometry
from pyqula import peierls


def _bond_phase(h):
    """Peierls phase of the hopping to the next cell of a spinless chain,
    in flux quanta"""
    h.turn_multicell()
    t = [t.m for t in h.hopping if tuple(t.dir) == (1, 0, 0)][0]
    return np.angle(np.asarray(t)[0, 0])/(2.*np.pi)


def test_inplane_field_in_flux_quanta_per_unit_area():
    b = 0.1
    for z in [0.5, 1.5]: # the phase is linear in the height of the bond
        g = geometry.chain()
        g.z = g.z + z
        g.xyz2r()
        h = g.get_hamiltonian(has_spin=False)
        h.add_inplane_bfield(b=b, phi=0.5) # field along y
        assert np.isclose(abs(_bond_phase(h)), b*z, atol=1e-12)
    # a strip of four rows in the xy plane, and the same strip rotated
    # about x into the xz plane: the out-of-plane field of add_peierls and
    # the in-plane field normal to the rotated strip give the same bands
    gxy = geometry.square_ribbon(4)
    gxz = gxy.copy()
    gxz.z, gxz.y = gxy.y.copy(), 0.*gxy.y
    gxz.xyz2r()
    hxy = gxy.get_hamiltonian(has_spin=False)
    hxz = gxz.get_hamiltonian(has_spin=False)
    hxy.add_peierls(b)
    hxz.add_inplane_bfield(b=b, phi=0.5)
    hoff = gxy.get_hamiltonian(has_spin=False)
    peierls.add_offplane_bfield(hoff, b=b) # the same unit as add_peierls
    for k in [0.1, 0.27, 0.4]:
        exy = np.linalg.eigvalsh(np.asarray(hxy.get_hk_gen()([k, 0., 0.])))
        exz = np.linalg.eigvalsh(np.asarray(hxz.get_hk_gen()([k, 0., 0.])))
        eoff = np.linalg.eigvalsh(np.asarray(hoff.get_hk_gen()([k, 0., 0.])))
        assert np.allclose(exy, exz, atol=1e-12)
        assert np.allclose(exy, eoff, atol=1e-12)
    # the symmetric gauge is the same field as the Landau one: on a finite
    # island the two spectra agree
    gi = geometry.square_lattice().get_supercell(4)
    gi.dimensionality = 0
    hl = gi.get_hamiltonian(has_spin=False)
    hs = hl.copy()
    hl.add_peierls(b)
    hs.add_peierls(b, gauge="symmetric")
    el = np.linalg.eigvalsh(np.asarray(hl.get_hk_gen()([0., 0., 0.])))
    es = np.linalg.eigvalsh(np.asarray(hs.get_hk_gen()([0., 0., 0.])))
    assert np.allclose(el, es, atol=1e-12)
    assert np.max(np.abs(el - np.linalg.eigvalsh(
        np.asarray(gi.get_hamiltonian(has_spin=False).intra)))) > 1e-2
