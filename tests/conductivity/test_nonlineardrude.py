"""Frequency dependence of the nonlinear Drude conductivity.

The static limit and the tau^l scaling are pinned in
tests/nonlinearconductivity/test_nonlinear_drude.py. What is pinned here is
the finite-frequency prefactor: for a field E(t) = E0 cos(w t) the l-th
order current at the harmonic l w comes from the recursive solution of the
relaxation-time Boltzmann equation,

  (1/tau - i p w) f_p = -q E d_k f_{p-1},  p = 1..l,

so the prefactor is prod_{p=1..l} 1/(1/tau - i p w), in the exp(-i w t)
convention of kubo.py and nonlinearkernel.py. The reference below does not
use that recursion: it solves the Boltzmann equation in the time domain,
along characteristics, at a small finite field, and takes the harmonics of
the current."""
import numpy as np
import pytest

from pyqula import geometry
from pyqula import specialgeometry
from pyqula.multihopping import MultiHopping
from pyqula.conductivitytk import nonlineardrude
from pyqula.conductivitytk import kubo
from pyqula.conductivitytk import nonlinearkernel
from pyqula.specialhamiltoniantk import xwave


def _chain():
    """Spinful chain with a complex second-neighbor hopping, which breaks
    k -> -k so that the even orders do not vanish. One band per spin, the
    two spins degenerate."""
    h = geometry.chain().get_hamiltonian(has_spin=True)
    hd = {R:np.array(m.todense() if hasattr(m,"todense") else m,
        dtype=complex) for (R,m) in h.get_hopping_dict().items()}
    t2 = 0.4*np.exp(0.7j)*np.eye(2)
    hd[(2,0,0)] = t2
    hd[(-2,0,0)] = np.conjugate(t2).T
    h.set_multihopping(MultiHopping(hd))
    h.shift_fermi(0.6)
    return h


def _time_domain_harmonics(h,T,tau,omega,E0,nk=400,ns=120,nt=16):
    """Charge current of the relaxation-time Boltzmann equation under
    E(t) = E0 cos(w t), q = -1, a = 1, at the harmonics 1w, 2w and 3w.

    The exact solution is f(k,t) = int_0^inf ds/tau e^{-s/tau}
    f0(eps(k - q [A(t) - A(t-s)])) with A(t) = E0 sin(w t)/w, the integral
    over s done with Gauss-Laguerre nodes. Returns c_l, the coefficient of
    e^{-i l w t} in j(t)."""
    hk = h.get_hk_gen()
    ks = np.arange(nk)/nk
    eps = np.array([np.linalg.eigvalsh(np.array(hk([k,0.,0.])))[0]
        for k in ks])
    c = np.fft.fft(eps)/nk
    m = np.fft.fftfreq(nk,d=1./nk)
    def band(dk): return np.real(np.fft.ifft(c*np.exp(1j*m*dk))*nk)
    vel = np.real(np.fft.ifft(1j*m*c)*nk) # d eps/dk on the mesh
    x,wx = np.polynomial.laguerre.laggauss(ns)
    ss = tau*x
    q = -1.
    def A(t): return E0*np.sin(omega*t)/omega
    ts = 2.*np.pi/omega*np.arange(nt)/nt
    J = []
    for t in ts:
        f = np.zeros(nk)
        for (s,w) in zip(ss,wx):
            f += w/(1.+np.exp(band(-q*(A(t)-A(t-s)))/T))
        J.append(2.*q*np.mean(vel*f)) # two spins, cell length 1
    J = np.array(J)
    return [np.mean(J*np.exp(1j*l*omega*ts)) for l in (1,2,3)]


@pytest.mark.parametrize("l",[2])
def test_harmonics_match_time_domain_boltzmann(l):
    """sigma at order l and frequency w is the amplitude of the current at
    l w: the coefficient of e^{-i l w t} is sigma (E0/2)^l. The finite field
    corrects this at relative order (E0 tau)^2 times ratios of the
    derivatives, 2e-4 here, while the old 1/(i w + 1/tau)^l was off
    by more than 50% at l = 2 and 3 and was the complex conjugate at l = 1"""
    h = _chain()
    T,tau,omega,E0 = 0.1,4.,0.5,5e-3
    cs = _time_domain_harmonics(h,T,tau,omega,E0)
    ref = cs[l-1]*(2./E0)**l
    s = nonlineardrude.nonlinear_drude_conductivity(h,field="x"*l,
            current="x",channel="charge",nk=400,T=T,tau=tau,omega=omega)
    assert abs(s-ref)<2e-3*abs(ref)


def test_first_order_matches_kubo():
    """At l = 1 the nonlinear Drude conductivity is the intraband
    (Drude) part of the optical conductivity, so at finite frequency it has
    to agree with kubo.optical_conductivity(interband=False) and with
    nonlinear_conductivity(order=1), both with the broadening delta =
    1/tau. This pins the time convention: the two references use
    exp(-i w t), and the opposite convention gives the complex conjugate"""
    h = geometry.square_lattice().get_hamiltonian(has_spin=True)
    h.shift_fermi(1.0)
    T,nk,tau,omega = 0.1,120,5.,0.5
    s = nonlineardrude.nonlinear_drude_conductivity(h,field="x",current="x",
            channel="charge",nk=nk,T=T,tau=tau,omega=omega)
    assert abs(np.imag(s))>0.1*abs(s)
    (w,sk) = kubo.optical_conductivity(h,energies=[omega],nk=nk,T=T,
            delta=1./tau,interband=False)
    assert abs(s-sk[0,0,0])<1e-6*abs(s)
    (w,sn) = nonlinearkernel.nonlinear_conductivity(h,order=1,
            energies=[omega],nk=nk,T=T,delta=1./tau,components="xx")
    assert abs(s-sn[0])<1e-6*abs(s)


def test_turned_crystal_gives_the_same_response():
    """The response along the crystal axis does not depend on how the
    crystal is oriented. The chain that h.get_1dh gives from the square
    lattice runs along y: its first-order response is the Drude weight of
    kubo.py, and its third-order one and the dc Drude term are those of the
    chain along x. A d-wave magnet turned to the xz plane gives the orders
    of the one in the xy plane, and its dc Drude tensor with y read as z.
    The dipole [D_x,D_y] of the curvature of the xy plane is refused there"""
    T,nk = 0.2,80
    hy = geometry.square_lattice().get_hamiltonian()
    hy = hy.get_1dh(0.25) # cos(2 pi/4) = 0, a chain of hopping 1
    hx = geometry.chain().get_hamiltonian()
    kw = dict(nk=nk,T=T)
    for h in (hx,hy): h.add_onsite(0.7)
    assert np.allclose(hy.geometry.a1,[0.,1.,0.])
    def drude(h,c,l):
        return nonlineardrude.nonlinear_drude_conductivity(h,field=c*l,
                current=c,channel="charge",**kw)
    ref = hy.get_drude_weight(**kw)[1,1]
    assert abs(ref)>0.1
    # a chain and a square lattice have the same cell volume, 1
    assert abs(drude(hy,"y",1)-ref)<1e-6*abs(ref)
    assert abs(drude(hy,"y",3)-drude(hx,"x",3))<1e-8*abs(drude(hx,"x",3))
    sy = hy.get_nonlinear_dc_conductivity(order=3,term="drude",**kw)
    sx = hx.get_nonlinear_dc_conductivity(order=3,term="drude",**kw)
    assert abs(sx["xxxx"])>0.1
    assert abs(sy["yyyy"]-sx["xxxx"])<1e-8*abs(sx["xxxx"])
    h = xwave.xwave_magnet(wave="d",J=0.3,t=-1.)
    h.shift_fermi(1.5)
    g = h.geometry
    ht = h.copy() # the same bands on lattice vectors in the xz plane
    ht.geometry.a1,ht.geometry.a2,ht.geometry.a3 = [
            np.array([a[0],-a[2],a[1]]) for a in (g.a1,g.a2,g.a3)]
    o = h.get_nonlinear_drude_orders(lmax=2,**kw)
    assert o[1]>1e-2
    assert np.allclose(ht.get_nonlinear_drude_orders(lmax=2,**kw),o,
            rtol=1e-8,atol=1e-10)
    s = h.get_nonlinear_dc_conductivity(order=3,term="drude",**kw)
    st = ht.get_nonlinear_dc_conductivity(order=3,term="drude",**kw)
    assert set(st)=={c.replace("y","z") for c in s}
    assert max(abs(st[c.replace("y","z")]-v) for (c,v) in s.items())<1e-8
    with pytest.raises(ValueError, match="xy plane"):
        ht.get_berry_curvature_dipole(**kw)


def test_dirac_point_with_a_thermal_weight_has_no_fifth_order():
    """Around a Dirac point the l-th order integrand goes as
    f'(E_D) q^(1-l), so in 2D the fifth order has no limit in nk once the
    temperature reaches the point, and it is refused. The third order, at
    the marginal logarithm, stays, and so does the fifth at a temperature
    that leaves no weight at the point, where two meshes agree"""
    h = geometry.honeycomb_lattice().get_hamiltonian()
    h.add_exchange([0.,0.,0.3])
    h.shift_fermi(-1.0) # the Dirac points of the two spins at -0.7 and -1.3
    def sigma(l,**kw):
        return h.get_nonlinear_drude_conductivity(field="y"*l,current="y",
                channel="spin",**kw)
    with pytest.raises(ValueError,match="touch"): sigma(5,nk=48,T=0.05)
    s3 = [sigma(3,nk=nk,T=0.05) for nk in (48,60)]
    assert abs(s3[0]-s3[1])<5e-3*abs(s3[1])
    s5 = [sigma(5,nk=nk,T=0.03) for nk in (60,72)]
    assert abs(s5[0]-s5[1])<1e-2*abs(s5[1])


def test_mesh_decides_on_a_touching():
    """The k-points next to a band touching carry 10% of the third order of
    the AB bilayer at mu=-0.5, where the bands touch quadratically, and the
    sum has still converged, so it is returned. The nodal line of the
    diamond lattice in a field gives a third order that grows with the mesh,
    0.29, 1.7 and 3.8 at nk=12, 18 and 24, and it is refused"""
    def sigma3(h,mu,nk):
        h.add_exchange([0.,0.,0.3])
        return h.get_nonlinear_drude_conductivity(field="yyy",current="y",
                channel="spin",T=0.05,fermi=mu,nk=nk)
    def hopping(r1,r2): # 1 inside a layer, 0.3 between the two
        d = np.array(r1)-np.array(r2)
        r = np.sqrt(d[0]**2+d[1]**2)
        if abs(d[2])<0.1: return 1.0*(abs(r-1.)<0.05)
        return 0.3*(r<0.05)
    g = specialgeometry.multilayer_graphene(l=[0,1])
    s = [sigma3(g.get_hamiltonian(tij=hopping),-0.5,nk) for nk in (100,120)]
    assert abs(s[0]-s[1])<5e-3*abs(s[1])
    with pytest.raises(ValueError,match="touch"):
        sigma3(geometry.diamond_lattice().get_hamiltonian(),-0.3,12)
