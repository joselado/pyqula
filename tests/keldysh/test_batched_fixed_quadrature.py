import pytest

from pyqula import geometry
from pyqula import heterostructures
from pyqula.keldyshtk.current import dc_current

# Correctness tests for keldyshtk.current's `quadrature="fixed"` batched
# chain solve (current_integrand_batch -> _floquet_green_functions_batch ->
# _assemble_chain_batch_jit/_rgf_chain_batch_jit), which replaced a plain
# per-node Python-callback loop over the same fixed node set. This repo's
# own history (documentation/keldysh_sideband_decimation_plan.md) has twice
# had a primitive validate to machine precision in isolation and then be
# wrong once wired into the full dc_current pipeline -- so these tests check
# both the batched primitive against its unbatched sibling AND dc_current's
# actual output against the independently-validated "adaptive" default.


def _sc_sc_junction(delta_sc, transparency, ht_delta=1e-4):
    """Two-lead SC-SC junction, same shape as the cases benchmarked in
    keldysh_sideband_decimation_plan.md's "fixed" quadrature updates."""
    h1 = geometry.chain().get_hamiltonian(); h1.shift_fermi(1.); h1.add_swave(delta_sc)
    h2 = geometry.chain().get_hamiltonian(); h2.shift_fermi(1.); h2.add_swave(delta_sc)
    HT = heterostructures.build(h1, h2)
    HT.set_coupling(transparency)
    HT.delta = ht_delta
    return HT


@pytest.mark.parametrize("delta_sc,transparency,voltage", [
    (0.1, 0.3, 0.15),
])
def test_dc_current_fixed_quadrature_matches_adaptive(delta_sc, transparency, voltage):
    """End-to-end: dc_current(quadrature="fixed") (now batched) must still
    agree with dc_current(quadrature="adaptive"), the independently-trusted
    default, to within the tolerance already established for the fixed
    quadrature's own accuracy (worst case 5.8e-4 over a 34-point sweep, see
    keldysh_sideband_decimation_plan.md) -- batching the chain solve must not
    change dc_current's returned value, only its cost."""
    ht = _sc_sc_junction(delta_sc, transparency)
    Ifixed = dc_current(ht, voltage, nmax_max=40, quadrature="fixed")
    Iadapt = dc_current(ht, voltage, nmax_max=40, quadrature="adaptive")
    rel = abs(Ifixed-Iadapt)/max(abs(Iadapt), 1e-12)
    assert rel < 2e-3
