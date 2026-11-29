"""The Kubo sum of the grid optical conductivity, kubo._sigma_sum, builds
the numerators ratio v^a_nm v^b_mn once, only for the band pairs that
contribute and only for the Cartesian axes where the velocity is not
zero, and then sums them over the frequencies. kubo._sigma_jit is the
direct form of the same sum, which redoes every product at every
frequency. The two must give the same tensor, for every channel and
every dimensionality, and the components on an axis with no bond must
stay exactly zero."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.conductivitytk import kubo


def _planar():
    """Spinful honeycomb with Rashba and an in-plane exchange: z is an
    inactive axis"""
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.1,0.05,0.2])
    h.add_sublattice_imbalance(0.3)
    return h


def _buckled():
    """Honeycomb with the B site lifted along z, as in silicene: the bonds
    have a z component, so v_z is not zero"""
    g = geometry.honeycomb_lattice()
    g.r[1] = g.r[1] + np.array([0.,0.,0.3])
    g.r2xyz()
    def tij(r1,r2): # first neighbours of the buckled cell
        d = np.linalg.norm(r1-r2)
        return 1. if 0.9<d<1.2 else 0.
    h = g.get_hamiltonian(has_spin=False,tij=tij)
    h.add_sublattice_imbalance(0.4)
    return h


def _chain():
    h = geometry.chain().get_hamiltonian(has_spin=True)
    h.add_rashba(0.1)
    h.add_exchange([0.,0.,0.3])
    return h


def _cubic():
    h = geometry.cubic_lattice().get_hamiltonian(has_spin=True)
    h.add_rashba(0.2)
    h.add_exchange([0.,0.,0.3])
    return h


_models = {"planar":(_planar,8),"buckled":(_buckled,8),"chain":(_chain,24),
        "cubic":(_cubic,4)}


@pytest.mark.parametrize("model",list(_models))
@pytest.mark.parametrize("T",[0.,0.1])
@pytest.mark.parametrize("channels",[(True,True),(False,True),(True,False)])
def test_pair_sum_agrees_with_the_direct_sum(model,T,channels):
    build,nk = _models[model]
    h = build()
    ks = kubo._kmesh(h,nk)
    es,vs,cellvol,scale = kubo._bands_and_velocities(h,ks)
    ratio,dE = kubo._response_weights(es,T,1e-6*scale,
            intraband=channels[0],interband=channels[1])
    ws = np.linspace(0.,4.,13)
    ref = kubo._sigma_jit(dE,ratio,vs,ws,0.1)
    out = kubo._sigma_sum(dE,ratio,vs,ws,0.1)
    assert out.shape==ref.shape==(len(ws),3,3)
    big = np.max(np.abs(ref))
    if big==0.: # no Drude weight at T=0
        assert np.all(out==0.)
        return
    assert np.max(np.abs(out-ref)) < 1e-12*big
    # the components with an axis on which no bond lies are exactly zero
    act = [a for a in range(3) if np.any(vs[:,a]!=0.)]
    for a in range(3):
        if a in act: continue
        assert np.all(out[:,a,:]==0.) and np.all(out[:,:,a]==0.)
    if model=="buckled": # z is active there
        assert 2 in act
        # the z bonds are intracell, so no band disperses along z and the
        # Drude part of zz vanishes, but the interband part does not
        if channels[1]: assert np.max(np.abs(out[:,2,2])) > 1e-3*big
