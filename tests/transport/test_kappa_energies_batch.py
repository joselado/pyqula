"""`HT.get_kappa(energies=[...])` is documented next to `temp=`, but at the
default temp=0 the array form used to collide with get_kappa's own
`energies=[energy]` and raise TypeError -- it worked only at temp!=0."""
import numpy as np
import pytest

from pyqula import geometry, heterostructures


def _junction():
    g = geometry.chain()
    h1 = g.get_hamiltonian()
    h1.setup_nambu_spinor()
    h2 = g.get_hamiltonian()
    h2.add_swave(0.1)
    return heterostructures.build(h1, h2)


def test_batched_kappa_matches_the_scalar_calls_it_replaces():
    ht = _junction()
    es = [0.0, 0.01, 0.02]
    batched = ht.get_kappa(energies=es)
    assert np.array(batched).shape == (3,)
    one_by_one = [ht.get_kappa(energy=e) for e in es]
    assert np.allclose(batched, one_by_one, atol=1e-6), (batched, one_by_one)


def test_the_two_spellings_are_mutually_exclusive():
    """The reference says "mutually exclusive with energy"; make it true."""
    ht = _junction()
    with pytest.raises(ValueError, match="not both"):
        ht.get_kappa(energy=0.01, energies=[0.0, 0.01])


def test_the_default_coupling_is_the_one_set_on_the_junction():
    """get_kappa with no T takes the coupling of set_coupling, as
    LocalProbe.get_kappa takes its own T; it used to take 1e-2 whatever
    set_coupling gave (future_development/bug_audit_10.md, finding 9)"""
    ht = _junction()
    assert np.isclose(ht.get_kappa(energy=0.01), ht.get_kappa(energy=0.01, T=1e-2))
    ht.set_coupling(0.4)
    k = ht.get_kappa(energy=0.01)
    assert np.isclose(k, ht.get_kappa(energy=0.01, T=0.4), rtol=1e-12)
    assert abs(k-ht.get_kappa(energy=0.01, T=1e-2)) > 0.1
