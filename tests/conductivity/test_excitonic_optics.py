"""Excitonic linear and second-harmonic response from the Tamm-Dancoff BSE
(src/pyqula/conductivitytk/excitonicoptics.py).

Without interaction both reduce to the single-particle responses, which
are pinned independently (the Kubo conductivity, and the second-harmonic
conductivity checked against a finite-field calculation), so that limit
fixes every prefactor and sign. With the interaction on, the result must
not depend on the gauge of the Bloch eigenvectors, must keep the D3h
pattern of the lattice, and the excitons must enhance the response at
their resonance.
"""
import numpy as np
import pytest

from pyqula import geometry
from pyqula.bsetk.interaction import density_interaction


def _gapped_honeycomb():
    h = geometry.honeycomb_lattice().get_hamiltonian(has_spin=False)
    h.add_sublattice_imbalance(1.0) # gap 2, at K and K'
    return h


def _zero(h):
    """A vanishing interaction, for the kernel="none" limit"""
    return {(0,0,0):np.zeros(h.intra.shape,dtype=np.complex128)}


def _coulomb(h):
    """The Coulomb tail of the excitons page of the guide; on the gapped
    honeycomb lattice it binds an exciton at 1.845, below the gap 2"""
    return density_interaction(h,Vr=lambda r1,r2:
            0.8/np.sqrt((r1-r2).dot(r1-r2)+0.25))


@pytest.mark.parametrize("method",["dense"])
@pytest.mark.parametrize("haldane",[0.15])
def test_linear_noninteracting_limit_is_kubo(haldane,method):
    """Without interaction the exciton sum is the interband Kubo formula
    at T=0, exactly and at any broadening; the Haldane term makes the
    Hall component finite, so it is checked as well"""
    h = _gapped_honeycomb()
    if haldane: h.add_haldane(haldane)
    es = [0.3,1.5,2.2,3.0]
    kw = dict(energies=es,nk=12,delta=0.1)
    (w,s0) = h.get_optical_conductivity(T=0.,intraband=False,**kw)
    (w,s1) = h.get_excitonic_optical_conductivity(V=_zero(h),
            kernel="none",method=method,**kw)
    assert np.max(np.abs(s0[:,:2,:2]))>1e-2
    assert np.allclose(s1,s0,atol=1e-8)


@pytest.mark.parametrize("method",["dense"])
@pytest.mark.parametrize("haldane",[0.05])
def test_shg_noninteracting_limit_is_the_single_particle_shg(haldane,method):
    """Without interaction the exciton sum reproduces shg_conductivity,
    without time reversal (Haldane term, gap 1.55). Below the
    resonances the two agree on the same mesh; on a resonance the
    k-derivative of the pair amplitudes needs the mesh to resolve the
    broadening, and the difference falls from 20% at nk=24 to 0.3% at
    nk=48 (measured at w=2.2, delta=0.1, no Haldane term)"""
    h = _gapped_honeycomb()
    if haldane: h.add_haldane(haldane)
    es = [0.,0.3,0.6]
    comps = ["xxx","xyy","yyy","yxx"]
    kw = dict(energies=es,nk=24,delta=0.1,components=comps)
    (w,s0) = h.get_shg_conductivity(T=0.,**kw)
    (w,s1) = h.get_excitonic_shg_conductivity(V=_zero(h),kernel="none",
            method=method,**kw)
    ref = max(np.max(np.abs(s0[c])) for c in comps)
    assert ref>1e-2
    for c in comps: assert np.allclose(s1[c],s0[c],atol=2e-4*ref)


@pytest.mark.parametrize("method",["dense"])
def test_interacting_shg_is_gauge_invariant_and_symmetric(method):
    """With the Coulomb tail, the response does not change when the
    eigenvectors are put in a different gauge, the components forbidden by
    the mirror y -> -y vanish, and xyy = -xxx below the gap, the C3
    relation, exactly on the mesh since the position operator is built on
    the bond vectors of the lattice"""
    h = _gapped_honeycomb()
    W = _coulomb(h)
    comps = ["xxx","xyy","yyy","yxx"]
    kw = dict(energies=[0.3,0.9],nk=21,delta=0.05,components=comps,V=W,
            method=method)
    (w,s) = h.get_excitonic_shg_conductivity(**kw)
    (w,sg) = h.get_excitonic_shg_conductivity(gauge="phase",**kw)
    ref = np.max(np.abs(s["xxx"]))
    assert ref>1e-2
    for c in comps: assert np.allclose(sg[c],s[c],atol=1e-10*ref)
    for c in ["yyy","yxx"]: assert np.allclose(s[c],0.,atol=1e-10*ref)
    assert np.allclose(s["xyy"],-s["xxx"],atol=1e-10*ref)


def test_interacting_shg_does_not_depend_on_the_cell_vectors():
    """The honeycomb lattice written with the vectors (a1, a2+3 a1), where
    a mesh of 3x6 cells closes on the same torus as with (a1, a2). The bond
    vectors of the position operator are the shortest images on that torus,
    many skewed cells away in the second case"""
    out = []
    g = geometry.honeycomb_lattice()
    for gi in (g, g.get_supercell([[1,0],[3,1]])):
        h = gi.get_hamiltonian(has_spin=False)
        h.add_sublattice_imbalance(1.0)
        h.add_haldane(0.05)
        (w,s) = h.get_excitonic_shg_conductivity(V=_coulomb(h),
                energies=[0.5,0.9],nk=[3,6],delta=0.1)
        out.append(np.array([s[c] for c in sorted(s)]))
    assert np.max(np.abs(out[0]))>0.1
    assert np.max(np.abs(out[1]-out[0]))<1e-10


def test_excitons_enhance_the_shg_at_their_resonance():
    """The lowest bright exciton, at E_1 = 1.845 below the gap 2, gives a
    second-harmonic resonance at w = E_1/2 that the single-particle
    response does not have; there the excitonic |chi_xxx| is about four
    times the independent-particle one"""
    h = _gapped_honeycomb()
    w0 = 1.8446/2.
    kw = dict(energies=[w0],nk=21,delta=0.05,components="xxx")
    (w,s) = h.get_excitonic_shg_conductivity(V=_coulomb(h),**kw)
    (w,s0) = h.get_excitonic_shg_conductivity(V=_zero(h),kernel="none",**kw)
    assert abs(s[0])>3.*abs(s0[0])


@pytest.mark.parametrize("spinful",[True])
def test_chebyshev_route_equals_the_dense_one(spinful):
    """The Chebyshev expansion of the resolvent at complex energy converges
    to the Lorentzian-broadened dense result itself, so the two routes
    agree on the same mesh, below the gap, on the bound exciton and above
    the gap. The spinful model has every exciton level four-fold degenerate,
    which a Krylov eigensolver cannot resolve and a polynomial of the
    matrix does not need to"""
    h = _gapped_honeycomb()
    if spinful: h.turn_spinful()
    kw = dict(energies=[0.,0.6,0.9225,1.845,2.5],nk=9,
            delta=0.05,V=_coulomb(h))
    (w,s0) = h.get_excitonic_optical_conductivity(**kw)
    (w,s1) = h.get_excitonic_optical_conductivity(method="kpm",**kw)
    assert np.max(np.abs(s0))>1e-2
    assert np.allclose(s1,s0,atol=1e-8*np.max(np.abs(s0)))
    comps = ["xxx","yxy"]
    (w,s0) = h.get_excitonic_shg_conductivity(components=comps,**kw)
    (w,s1) = h.get_excitonic_shg_conductivity(components=comps,
            method="kpm",**kw)
    ref = np.max(np.abs(s0["xxx"]))
    assert ref>1e-2
    for c in comps: assert np.allclose(s1[c],s0[c],atol=1e-8*ref)


def test_chebyshev_route_takes_a_screened_interaction():
    """The RPA-screened direct term is tabulated on the mesh, and the
    Chebyshev route takes it as it is and agrees with the dense one, for
    the absorption and for the second harmonic"""
    h = _gapped_honeycomb()
    kw = dict(energies=[0.9225,1.845,2.5],nk=12,delta=0.05,V=_coulomb(h))
    (w,s0) = h.get_excitonic_optical_conductivity(**kw)
    (w,s1) = h.get_excitonic_optical_conductivity(screening="rpa",**kw)
    (w,s2) = h.get_excitonic_optical_conductivity(screening="rpa",
            method="kpm",**kw)
    ref = np.max(np.abs(s1))
    assert np.max(np.abs(s1-s0))>1e-3*ref # the screening is there
    assert np.allclose(s2,s1,atol=1e-8*ref)
    (w,s1) = h.get_excitonic_shg_conductivity(screening="rpa",
            components="xxx",**kw)
    (w,s2) = h.get_excitonic_shg_conductivity(screening="rpa",
            components="xxx",method="kpm",**kw)
    assert np.allclose(s2,s1,atol=1e-8*np.max(np.abs(s1)))


def test_a_fully_polarized_chain_absorbs_no_light():
    """Above the saturation field the occupied band has one spin and the
    empty band the other one. The light conserves the spin, so every optical
    matrix element is exactly zero, and so are the absorption and the second
    harmonic of the Chebyshev expansion, although the excitons are there"""
    h = geometry.chain().get_hamiltonian()
    h.add_exchange([0.,0.,3.]) # more than half the bandwidth, 2
    kw = dict(V=density_interaction(h,U=1.),energies=[5.,6.],nk=8,method="kpm")
    assert np.all(h.get_excitonic_optical_conductivity(**kw)[1]==0.)
    assert np.all(h.get_excitonic_shg_conductivity(components="xxx",**kw)[1]==0.)


def _exciton_sums(h,es,nk,delta,s,comps,V):
    """The linear and second-harmonic responses written as explicit sums
    over the excitons of the dense BSE, with every energy E_n replaced by
    E_n + s and the dipoles and the position operator left at the bands,
    which is what a length-gauge scissor means"""
    from pyqula.conductivitytk import excitonicoptics as eo
    from pyqula.conductivitytk import shg, kubo
    res = eo._bse(h,nk,"dense",dict(V=V))
    pb = res.pairs
    E,U = res.E + s,res.U
    d,cellvol = eo._pair_dipoles(h,pb)
    R = np.conj(U.T)@d.T # R[n,a] = <n|R_a|0>
    X = eo._PositionOperator(h,pb,nk)
    Xn = [np.conj(U.T)@X.apply(a,U) for a in range(3)] # <n|X_a|m>
    norm = len(pb.kpoints)*cellvol
    w = np.array(es) + 1j*delta
    sig = np.zeros((len(w),3,3),dtype=np.complex128)
    for a in range(3):
        for c in range(3):
            chi = np.sum(np.conj(R[:,a,None])*R[:,c,None]/(E[:,None]-w)
                + np.conj(R[:,c,None])*R[:,a,None]/(E[:,None]+w),axis=0)
            hall = -1j*np.sum(np.conj(d[a])*d[c] - d[a]*np.conj(d[c]))
            sig[:,a,c] = (-1j*w*chi + hall)*shg._charge**2/norm
    def chi3(a,b,c):
        out = []
        for z in w:
            out.append(np.conj(R[:,a])@(Xn[b]/np.outer(2*z-E,z-E))@R[:,c]
                + np.conj(R[:,b])@(Xn[c]/np.outer(z+E,2*z+E))@R[:,a]
                - np.conj(R[:,c])@(Xn[a]/np.outer(z+E,z-E))@R[:,b])
        return np.array(out)*shg._charge**3/(2.*norm)
    out = {}
    for comp in comps:
        (a,b,c) = [kubo._index(x) for x in comp]
        out[comp] = -2j*w*(chi3(a,b,c) + chi3(a,c,b))
    return sig,out


@pytest.mark.parametrize("method",["kpm"])
def test_scissor_shifts_every_exciton_energy(method):
    """The scissor is the rigid shift E_n -> E_n + s of every exciton in
    the sums over excitons, with the dipoles and the position operator at
    the unshifted bands. The Chebyshev route agrees with those sums
    written out explicitly, with the Coulomb interaction on, for the absorption
    and for the second harmonic, and a zero scissor changes nothing"""
    h = _gapped_honeycomb()
    s = 0.272
    es = [0.6,1.2,1.845+0.272,2.5]
    comps = ["xxx","yxy"]
    kw = dict(energies=es,nk=6,delta=0.05,V=_coulomb(h),method=method)
    sig,shg = _exciton_sums(h,es,6,0.05,s,comps,_coulomb(h))
    (w,s1) = h.get_excitonic_optical_conductivity(scissor=s,**kw)
    ref = np.max(np.abs(sig))
    assert ref>1e-2
    assert np.allclose(s1,sig,atol=1e-8*ref)
    (w,s0) = h.get_excitonic_optical_conductivity(**kw)
    assert np.max(np.abs(s1-s0))>1e-2*ref # the scissor is there
    (w,s2) = h.get_excitonic_optical_conductivity(scissor=0.,**kw)
    assert np.allclose(s2,s0,atol=1e-12*ref)
    (w,x1) = h.get_excitonic_shg_conductivity(components=comps,scissor=s,
            **kw)
    ref = np.max(np.abs(shg["xxx"]))
    assert ref>1e-3
    for c in comps: assert np.allclose(x1[c],shg[c],atol=1e-8*ref)
