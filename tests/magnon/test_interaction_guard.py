"""What the TDHF magnon route accepts as an interaction, and why.

The Goldstone theorem the whole route is validated by needs the
interaction to be invariant under a global spin rotation. A density-density
interaction always is, onsite or not. An exchange interaction is only
when all three of its spin channels are there: h.V holds its Ising part
Sz_i Sz_j, the only part expressible as a density-density matrix, and the
transverse part J/2 (S+_i S-_j + h.c.) is carried by the Sx_i Sx_j and
Sy_i Sy_j channels the exchange SCF records in h.Vchannels, each a
density-density matrix in a rotated spin frame
(bsetk.interaction.interaction_channels).

So what is refused now is narrower than it was, and each refusal says a
different thing:

  - an Ising bond coupling with no recorded channels. SzSz, SxSx/SySy (whose
    h.V is in a rotated frame) and a hand-built exchange matrix all look
    like this, and so would an isotropic exchange that lost its transverse
    part. Solving that last one anyway gives a perfectly ordinary looking
    dispersion gapped by of order J at Q=0 (measured 1.89 for J1=3 on the
    honeycomb), with nothing to say the acoustic branch should have been
    at zero;
  - recorded channels that differ, i.e. an anisotropic exchange. The
    kernel is right there (tests/magnon/test_exchange_rung.py checks it
    against a brute-force reference), but the magnon gap is real and there
    is no Goldstone mode to check.
"""
import pytest

from pyqula import geometry
from pyqula.bsetk.interaction import interaction_channels
from pyqula.bsetk.spinflip import check_su2_interaction
from pyqula.scftk.spinspin import _build_v


def test_an_exchange_interaction_is_refused():
    g = geometry.chain()
    h = g.get_hamiltonian()
    W = {d: 2*m for d, m in _build_v(h, J1=1.0).items()}
    with pytest.raises(ValueError, match="SzSz"):
        check_su2_interaction(W)
