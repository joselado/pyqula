import pytest

from pyqula import specialhamiltonian


def test_unknown_mode_lists_the_accepted_ones():
    """Any mode other than 'th' or 'tri' stopped with an UnboundLocalError
    on 'pot'; the error must name the mode and the accepted ones"""
    with pytest.raises(ValueError) as e:
        specialhamiltonian.decorated_triangular(mode="hex")
    msg = str(e.value)
    assert "hex" in msg and "'th'" in msg and "'tri'" in msg


@pytest.mark.parametrize("mode", ["th", "tri"])
def test_accepted_modes_build_silently(mode, capsys):
    """The builder printed the lattice vectors on every call"""
    h = specialhamiltonian.decorated_triangular(mode=mode)
    assert h.intra.shape[0] == 3
    assert capsys.readouterr().out == ""
