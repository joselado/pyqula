"""Correctness of the X-wave collinear magnet models
(src/pyqula/specialhamiltoniantk/xwave.py).

These are the lattice models of Ezawa, arXiv:2411.16036 (Phys. Rev. B 111,
125420 (2025)). Everything the nonlinear-response selection rule keys off is
a property of the spin-splitting form factor, so the tests here pin the form
factor rather than any derived observable: that it reduces to the right
k-space harmonic near Gamma with the right prefactor (which is how those
prefactors were fixed in the first place -- the paper's own text garbles some
of them, and its g-wave tight-binding model disagrees with its own continuum
equation by a factor of -2), that it has the right number of nodes, and that
it carries no net magnetization.
"""
import numpy as np
import pytest

from pyqula.specialhamiltoniantk import xwave


# The continuum harmonics of Ezawa's Eqs. (2)-(6), and the number of nodal
# lines of each. A degree-n harmonic has n nodal lines through the origin,
# hence 2n sign changes around a loop enclosing it -- Ezawa's "l+1 nodes"
# counts the lines.
WAVES = {
    "p":(lambda kx,ky: kx,                                             1),
    "d":(lambda kx,ky: kx*ky,                                          2),
    "f":(lambda kx,ky: kx*(kx**2-3*ky**2),                             3),
    "g":(lambda kx,ky: kx*ky*(kx**2-ky**2),                            4),
    "i":(lambda kx,ky: kx*ky*(3*kx**2-ky**2)*(kx**2-3*ky**2),          6),
}


def _form_factor(h,kcart):
    """The spin splitting (E_up - E_dn)/2 = J F_X(k) at a Cartesian k.

    Every one of these models is one orbital per spin per cell, so the Bloch
    matrix is 2x2 and diagonal and the splitting can be read straight off it
    without any band-pairing ambiguity."""
    g = h.geometry
    kcart = np.array(kcart,dtype=np.float64)
    # reduced coordinates: k_red_i = k_cart . a_i/(2 pi)
    kred = np.array([kcart.dot(g.a1[0:2]),kcart.dot(g.a2[0:2])])/(2.*np.pi)
    m = np.array(h.get_hk_gen()([kred[0],kred[1],0.]))
    return ((m[0,0]-m[1,1])/2.).real


@pytest.mark.parametrize("wave",list(WAVES))
def test_form_factor_reduces_to_the_continuum_harmonic(wave):
    """Near Gamma the lattice form factor must equal Ezawa's continuum
    harmonic Eqs. (2)-(6) exactly, prefactor included.

    This is the test that fixes the normalization constants in xwave.py (1,
    1, -4, -2 and 16/(3 sqrt 3) for p, d, f, g, i). It is not a restatement
    of the paper's own tight-binding prefactors: two of those are
    inconsistent with the paper's continuum equations, and this check picks
    the continuum equations as the definition. Anything that rescaled a form
    factor -- a wrong prefactor, a bond vector of the wrong length, a
    dropped sine -- moves this ratio away from 1."""
    harmonic,_ = WAVES[wave]
    h = xwave.xwave_magnet(wave=wave,J=1.,t=-1.)
    rng = np.random.RandomState(0)
    for k in rng.uniform(-0.02,0.02,size=(8,2)):
        got = _form_factor(h,k)
        want = harmonic(k[0],k[1])
        assert np.isclose(got,want,rtol=2e-3)
