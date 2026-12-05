"""The shared Hilbert-space guards, and the routines that were converted to
use them.

The same requirement -- "this needs the spin degree of freedom", "this needs
the electron-hole (Nambu) degree of freedom" -- used to be hand-written at
each call site, so it was worded a dozen different ways and a new routine had
to reinvent both the wording and the remedy. check.require_spin/require_nambu/
require_sublattice are the single home for it. What these tests pin is the
part a user depends on: the error names what was being computed, what is
missing, and how to get it.
"""

import pytest

from pyqula import check, geometry


def spinless():
    return geometry.chain().get_hamiltonian(has_spin=False)


def spinful():
    return geometry.honeycomb_lattice().get_hamiltonian()


def test_require_sublattice_accepts_a_hamiltonian_or_a_geometry():
    g = geometry.square_lattice()
    assert not g.has_sublattice
    for obj in [g, g.get_hamiltonian()]:
        with pytest.raises(ValueError) as e:
            check.require_sublattice(obj, "the widget")
        msg = str(e.value)
        assert "the widget" in msg and "sublattice" in msg
    check.require_sublattice(geometry.honeycomb_lattice(), "the widget")


# Entry points that really reach a guard. Note that most Hamiltonian
# *methods* that add a spin term (add_exchange, add_zeeman, add_kane_mele)
# call turn_spinful() first and so promote a spinless Hamiltonian rather
# than rejecting it -- that is deliberate, and the guards below sit on the
# routines that cannot do that because they only *read* the spin.
SPINFUL_CALLS = [
    ("a spin operator", lambda h: h.get_operator("sx")),
]


@pytest.mark.parametrize("what,call", SPINFUL_CALLS,
                         ids=[c[0] for c in SPINFUL_CALLS])
def test_a_routine_needing_spin_says_so_on_a_spinless_hamiltonian(what, call):
    """Each routine of this kind used to raise its own hand-written message,
    in its own wording, sometimes without naming the remedy at all. The
    error must name the missing degree of freedom and how to get it."""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    with pytest.raises(ValueError) as e:
        call(h)
    msg = str(e.value)
    assert "spinful" in msg, (what, msg)
    assert "turn_spinful" in msg, (what, msg)


NAMBU_CALLS = [
    ("a pairing operator", lambda h: h.get_operator("spair")),
]


@pytest.mark.parametrize("what,call", NAMBU_CALLS,
                         ids=[c[0] for c in NAMBU_CALLS])
def test_a_routine_needing_nambu_says_so_without_it(what, call):
    h = geometry.honeycomb_lattice().get_hamiltonian()
    assert not h.has_eh
    with pytest.raises(ValueError) as e:
        call(h)
    msg = str(e.value)
    assert "Nambu" in msg, (what, msg)
    assert "setup_nambu_spinor" in msg, (what, msg)


UNUSED_KWARG_CALLS = [
    (lambda: geometry.chain().get_hamiltonian().generate_spin_spiral(
        qspiral=[0.3, 0., 0.], fractionl=True), "fractional"),
]


@pytest.mark.parametrize("call,suggestion", UNUSED_KWARG_CALLS,
                         ids=["spin_spiral"])
def test_a_mistyped_keyword_is_rejected_rather_than_swallowed(call, suggestion):
    """generate_spin_spiral took a **kwargs bag it never read, so a mistyped
    keyword was silently ignored and the routine ran with its default --
    the worst failure mode, because the result looks fine. The bag is gone,
    so Python itself rejects the typo, and from Python 3.13 on it also
    suggests the real name (3.12 only names the unexpected keyword, which
    for "fractionl" does not contain "fractional")."""
    import sys
    with pytest.raises(TypeError) as e:
        call()
    assert "unexpected keyword argument" in str(e.value)
    if sys.version_info >= (3, 13):
        assert suggestion in str(e.value)
