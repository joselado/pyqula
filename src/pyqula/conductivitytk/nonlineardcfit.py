# Laurent coefficients in the broadening of the dc limit of the general
# nonlinear recursion (nonlinearkernel.py), extracted on a Cauchy contour
# in the complex broadening. They are the cross-check of the recursion
# against the tau-decomposed dc formulas of nonlineardc.py; the derivation
# and the measured numbers are in future_development/nonlinear_response.md
# ("The dc limit and its Laurent structure in delta").
#
# At w_j = i delta for every field the order-n recursion gives
#
#   S(delta) = A_-n/delta^n + ... + A_-1/delta + A_0 + O(delta),
#
# meromorphic in delta, with poles at delta = -i dE_nm/p (p = 1..n) for
# every pair of bands in different degenerate multiplets on the mesh that
# the k-derivatives of H couple. Two bands of different spin, or any two of
# sectors that do not mix, give no pole however close they are. A
# degenerate pair has its denominator exactly p i delta and feeds the pole
# at the origin. In the semiclassical picture with the same adiabatic
# switching, f_p = -(q/hbar) E.d f_(p-1)/(p delta), against the Boltzmann
# f_p = -tau (q/hbar) E.d f_(p-1), so
#
#   tau^n  (the n-field Drude term)  ->  1/(n! delta^n)
#   tau    (one pole, the Berry curvature dipole at n = 2)  ->  1/delta
#
# which gives A_-2 = sigma^ND/(2 tau^2) and A_-1 = sigma^BCD/tau at second
# order, and A_-3 = sigma^ND3/(6 tau^3) at third. At third order A_-1 and
# A_-2 mix several tau structures. A_0 is the delta^0 term of the
# adiabatic switching and matches none of the quantum-metric conventions.
#
# A polynomial fit over a real ladder of delta fails because of the poles
# at |delta| = |dE_nm|/p; the contour is exact up to the aliasing
# A_(k+N) r^N, which is (r/R)^N relative with R the convergence radius.
import itertools

import numpy as np

from ..temperaturetk.defaults import fermi_surface_temperature
from . import kubo
from . import nonlinearkernel
from . import shg


_default_fraction = 0.3 # radius/convergence radius when no radius is given,
                        # (0.3)^24 = 3e-13 of aliasing with 24 points
_coupling_tol = 1e-8 # a matrix element of a derivative of H below this
                     # fraction of the largest one is zero. Its pole has a
                     # residue of 1e-16, the rounding of the sum
_resolution = 1e-4 # largest error of a coefficient, in units of the largest
                   # one of its power or of its natural size


def _coupled_pairs(verts,order):
    """Whether the order-n recursion gives a pole to the pair of bands
    (n,m), a (nk,n,n) array of booleans. The density matrix rho_nm is built
    from products of at most n vertices, the derivatives verts of H in the
    eigenbasis, so the pair needs a chain of at most n nonzero matrix
    elements from n to m"""
    linked = np.eye(next(iter(verts.values())).shape[1],dtype=bool)[None]
    for v in verts.values():
        v = np.abs(v)
        linked = linked | (v>_coupling_tol*np.max(v))
    return np.linalg.matrix_power(linked.astype(np.float64),order)>0.


def convergence_radius(h,order=2,nk=100,degeneracy_tol=1e-6):
    """Distance from the origin to the nearest pole off the origin of the
    order-n dc recursion on the nk mesh, min|dE_nm|/order over the pairs
    of bands that the derivatives of H couple (_coupled_pairs) and that are
    in different degenerate multiplets (consecutive bands closer than
    degeneracy_tol times the hopping scale, the grouping of
    nonlineardc.py). The mesh sum has its poles exactly there, so this is
    the radius of convergence of its Laurent series. Infinity when no two
    bands are coupled, as for a single band"""
    _check_order(order,h)
    tms,dirs,d,hkgen,cellvol,scale = shg._derivative_tensors(h)
    ks = kubo._kmesh(h,nk)
    axes = [a for a in range(3) if np.any(d[:,a]!=0.)] # the others are flat
    vertices = [v for m in range(1,order+1)
            for v in itertools.combinations_with_replacement(axes,m)]
    if len(vertices)==0: return np.inf # no bond, so no current
    gmin = np.inf
    nb = nonlinearkernel._batch_size(tms.shape[1],len(vertices),0)
    for i0 in range(0,len(ks),nb): # loop over batches of k-points
        es,f,verts = nonlinearkernel._batch_vertices(tms,dirs,d,hkgen,
                ks[i0:i0+nb],vertices,0.)
        new = np.diff(es,axis=1)>=degeneracy_tol*scale # a multiplet starts
        group = np.cumsum(np.pad(new,((0,0),(1,0))),axis=1)
        pair = _coupled_pairs(verts,order)
        pair = pair & (group[:,:,None]!=group[:,None,:])
        gaps = np.abs(es[:,:,None]-es[:,None,:])[pair]
        if gaps.size>0: gmin = min(gmin,float(np.min(gaps)))
    return gmin/order


def _check_order(order,h=None):
    if not isinstance(order,(int,np.integer)) or order<1: raise ValueError(
        "the order of the nonlinear conductivity is a positive integer, "
        "got "+repr(order))
    if h is not None and h.has_eh: raise NotImplementedError("the dc "
        "Laurent coefficients of the nonlinear conductivity are not "
        "implemented for Nambu (superconducting) Hamiltonians: the charge "
        "current operator there is not i[H,r]")


def _contour_error(s,ds,order,kmax):
    """The error of the samples s[j,component] of S(delta) on the contour
    points ds, as the root mean square of Fourier components of S that are
    zero, the largest over the components. The error of A_k is this one
    over radius^k.

    The Laurent series starts at the power -n, so the three Fourier
    components below it hold the rounding, and with it the aliasing of the
    powers N-n-3 to N-n-1 of the N points, r/R to that power. Of the three,
    only the ones that are not copies of a coefficient up to kmax are taken,
    and with none of them the error is not known, and zero is returned"""
    ms = np.arange(-order-1,max(-order-4,kmax-len(ds)),-1)
    if len(ms)==0: return 0.
    phases = (ds/np.abs(ds))[:,None]**(-ms[None,:]) # (npoints,nm)
    c = phases.T@s/len(ds) # one row per Fourier component
    return float(np.max(np.sqrt(np.mean(np.abs(c)**2,axis=0))))


def laurent_coefficients(h,order=2,radius=None,npoints=24,nk=100,T=None,
        components=None,powers=None,degeneracy_tol=1e-6):
    """Laurent coefficients A_k of the dc limit of the order-n recursion,
    S(delta) = sum_k A_k delta^k at w_j = i delta for every field, from a
    Cauchy contour of npoints points delta_j = radius exp(2 pi i
    (j+1/2)/npoints):

      A_k = mean_j S(delta_j) delta_j^(-k)

    radius must be below convergence_radius(h,order,nk), the nearest pole
    off the origin; None takes 0.3 of it, or of the hopping scale when
    there is no such pole. powers are the k returned,
    -(order+1) to 0 by default, so that the first is a zero of the
    recursion. components are strings of order+1 Cartesian labels, the
    current first, as in nonlinearkernel.nonlinear_conductivity, all of
    them by default. T is the temperature of the occupations,
    0.05 times the largest hopping (temperaturetk.defaults) for T=None, the default
    of the dc routines it is compared with; the chemical potential is zero
    (use h.shift_fermi).

    Returns (powers, array) for a single component string, the array
    holding A_k for each power, and (powers, dict) keyed by the component
    otherwise. The coefficients are complex; for a real static field they
    are real and the imaginary parts are rounding.

    Two coupled bands that are close leave a small contour, where the pole
    A_-n/delta^n is large and its rounding hides the higher coefficients.
    The error is measured on the contour itself (_contour_error), and a
    coefficient that is not resolved to 1e-4 raises a ValueError. The series
    is the one of a delta below the splitting of the two bands. For a delta
    above it, a degeneracy_tol larger than their largest splitting on the
    mesh, in units of the hopping, makes them one degenerate level, which is
    another series with other coefficients. Two bands
    that no derivative of H couples, as the two spins without spin-orbit
    coupling, do not limit the contour.

    With the mapping tau^n -> 1/(n! delta^n) and tau -> 1/delta, A_-2 is
    sigma^ND/(2 tau^2) and A_-1 is sigma^BCD/tau at second order and A_-3
    is sigma^ND3/(6 tau^3) at third (see the header of this module)"""
    _check_order(order,h)
    T = fermi_surface_temperature(T,h)
    if not isinstance(npoints,(int,np.integer)) or npoints<1:
        raise ValueError("npoints is the number of points of the contour, "
            "a positive integer, got "+repr(npoints))
    if powers is None: powers = np.arange(-order-1,1)
    powers = np.array(powers,dtype=np.int64)
    if powers.ndim!=1 or len(powers)==0: raise ValueError("powers are the "
        "integer powers k of the coefficients A_k, a nonempty list, got "
        +repr(powers))
    # A_k on the contour is A_k plus A_(k-N) r^(-N) + A_(k+N) r^N + ...;
    # the series starts at -order, so k-N has to stay below it
    if np.max(powers)>=npoints-order: raise ValueError("a contour of "
        +str(npoints)+" points aliases A_k onto A_(k-"+str(npoints)+"), "
        "which is nonzero for k >= "+str(npoints-order)+" at order "
        +str(order)+": use more points or lower powers, got powers up to "
        +str(int(np.max(powers))))
    R = convergence_radius(h,order=order,nk=nk,degeneracy_tol=degeneracy_tol)
    tms,dirs,d,hkgen,cellvol,scale = shg._derivative_tensors(h)
    if radius is None:
        radius = _default_fraction*(R if np.isfinite(R) else scale)
    if not radius>0.: raise ValueError("the radius of the contour in the "
        "complex broadening must be positive, got radius="+str(radius))
    if not radius<R: raise ValueError("the contour of radius "+str(radius)
        +" encloses a pole of the order-"+str(order)+" recursion, at "
        "|delta| = min|dE_nm|/order = "+str(R)+" on this mesh: use a "
        "radius below it, about 0.3 of it for 24 points")
    single = isinstance(components,str)
    if components is None: components = nonlinearkernel._all_components(order)
    if single: components = [components]
    ds = radius*np.exp(2j*np.pi*(np.arange(npoints)+0.5)/npoints)
    omegas = 1j*ds[:,None]*np.ones((1,order)) # every field at i delta
    s = nonlinearkernel.nonlinear_response(h,order,omegas,components,nk=nk,
            T=T,degeneracy_tol=degeneracy_tol)
    A = np.mean(s[:,None,:]*ds[:,None,None]**(-powers[None,:,None]),axis=0)
    # the natural size of A_k: n+1 vertices of the size of the hopping times
    # the bond, over n+k energies of the size of the hopping
    bond = np.max(np.abs(d*(np.abs(tms)>0.)[:,None]))
    natural = tms.shape[1]*scale*bond**(order+1)/cellvol
    error = _contour_error(s,ds,order,int(np.max(powers)))
    for (k,a) in zip(powers,A):
        size = max(natural*scale**float(-order-k),np.max(np.abs(a)))
        ek = error*radius**float(-k)
        if ek>_resolution*size: raise ValueError("the coefficient A_"+str(k)
            +" of the order-"+str(order)+" recursion is not resolved: the "
            "rounding of the contour of radius %.2g gives it an error of "
            "%.2g, for a size of %.2g. The radius is limited by two coupled "
            "bands at a distance of %.2g, and the series is the one of a "
            "delta below this splitting. For a delta above it, give a "
            "degeneracy_tol (now %.2g, in units of the hopping) larger than "
            "the largest splitting of the two bands on the mesh: they are "
            "then one degenerate level, which is another series"
            %(radius,ek,size,R*order,degeneracy_tol))
    if single: return powers,A[:,0]
    return powers,{c:A[:,i] for (i,c) in enumerate(components)}
