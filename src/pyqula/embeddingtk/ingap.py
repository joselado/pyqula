import numpy as np
from scipy.signal import find_peaks
from ..multicell import energy_unit


# library to target ingap states


ZERO_WIDTH = 1e-9 # the broadening, over the gap, at which a level is at zero
SAME_HEIGHT = 1e-2 # the relative difference of two peaks of the same height
GREEN_ERROR = 1e-7 # the error of the Green's function in the closer searches


def energy_ingap_state(EO,ne=51,**kwargs):
    """Return the energy of an in-gap state given an embedding object, the
    highest peak of the DOS of the embedded cell in a window that reaches
    0.95 of the distance from zero to each edge of the gap. Of two peaks of
    the same height, as the ones of a superconductor at E and -E, it is the
    one closest to zero, and the negative one when they are at the same
    distance. Without an in-gap state there the DOS only grows towards the
    edges, and a ValueError is raised.

    ne is the number of energies of the first search, whose broadening is the
    gap over ne. Three searches of 25 energies around the peak follow, each on
    two broadenings on each side of it and with a broadening 6 times smaller,
    so two levels merged in one peak in the first search, as E and -E close to
    the parity crossing of a magnetic impurity, are resolved. A peak at zero
    up to its broadening can still be such a pair, so the searches go on there
    until the broadening is ZERO_WIDTH times the gap. Zero is then a level
    closer to zero than that.

    Two peaks have the same height when they differ by less than SAME_HEIGHT,
    1e-2 of it, also away from the symmetry of a superconductor: of the two
    levels of a defect with a weak field the one closest to zero is returned.

    The energy is good to about 1e-12 of the hopping in 1d, against the closed
    formula of the Shiba state of a chain, and to 1e-9 or better in 2d, against
    the one of a square lattice from a k-sum. The error of the Green's
    function of the crystal, GREEN_ERROR or error=, sets both. In 3d the
    mesh nk of the tetrahedra sets it"""
    ev = EO.H.get_gap(mode="valence")
    ec = EO.H.get_gap(mode="conduction")
    if ev+ec<1e-6*energy_unit(EO.H):
        raise ValueError("an in-gap state needs a crystal with a gap at zero "
            "energy, and the bands of this one leave a gap of %g there; "
            "shift the Fermi energy into a gap with h.shift_fermi, or use "
            "get_ldos or multidos for a resonance of a metal"%(ev+ec))
    window = (-ev*0.95,ec*0.95)
    delta = (ev+ec)/ne # delta
    if "nk" not in kwargs:
        # inside the gap the bulk Green's function has no level to resolve,
        # so the k-mesh of the first broadening serves the smaller ones
        from ..embedding import resolve_nk
        kwargs["nk"] = resolve_nk(EO,None,delta=delta)
    from ..dostk.simplexdos import keep_green_mesh
    with keep_green_mesh(): # one mesh of the tetrahedra for all in 3d
        e = highest_peak(EO,np.linspace(*window,ne),delta,**kwargs)
        if e is None:
            raise ValueError("no in-gap state was found between %g and %g, "
                "0.95 of the gap of the crystal: the density of states of "
                "the embedded cell has no peak inside that window. A "
                "state closer to the edge of the gap is not resolved from "
                "the bands"%window)
        gap,i = ev+ec,0
        # an error of the Green's function of the crystal moves the level
        kwargs.setdefault("error",GREEN_ERROR)
        # look closer at the peak, and closer still at one around zero
        while i<3 or (abs(e)<20*delta and delta>ZERO_WIDTH*gap):
            i += 1
            es = np.linspace(max(e-2*delta,window[0]),
                             min(e+2*delta,window[1]),25)
            e1 = highest_peak(EO,es,4*delta/25,**kwargs)
            if e1 is None: break # nothing sharper than the peak before
            e,delta = e1,4*delta/25
        # the last windows are not symmetric around zero, so they can see one
        # of two peaks at E and -E higher: compare the two at the same distance
        if e>0. and -e>window[0]:
            dm,dp = EO.multidos(es=[-e,e],delta=delta,**kwargs)[1]
            if dm>(1.-SAME_HEIGHT)*dp: e = -e
    return e


def highest_peak(EO,es,delta,**kwargs):
    """The energy of the highest peak of the DOS of the embedded cell inside
    the window of the energies es, None without one (energy_ingap_state)"""
    (es,ds) = EO.multidos(es=es,delta=delta,**kwargs) # return DOS
    es,ds = np.array(es),np.array(ds)
    # the tails of the bands have no peak inside the window, and a peak has to
    # stand out of the numerical error of the DOS
    inds,info = find_peaks(ds,prominence=0.)
    inds = inds[info["prominences"]>1e-3*ds[inds]]
    if len(inds)==0: return None
    peaks,heights = np.array([lorentzian_peak(es,ds,i) for i in inds]).T
    highest = peaks[heights>(1.-SAME_HEIGHT)*np.max(heights)]
    dmin = np.min(np.abs(highest)) # the closest to zero
    return min([e for e in highest if abs(e)<dmin+1e-3*(es[-1]-es[0])])


def lorentzian_peak(es,ds,i):
    """The energy and the height of the peak of the DOS at the point i of
    the uniform mesh es. The inverse of a Lorentzian is a parabola, so the
    one through 1/ds at three points gives both, exactly for a single level,
    also on a mesh as coarse as the broadening"""
    a,b,c = 1./ds[i-1:i+2]
    if a+c==2.*b: return es[i],ds[i] # a flat top
    x = (a-c)/(2.*(a+c-2.*b)) # the vertex, in steps, between -1/2 and 1/2
    return es[i]+x*(es[1]-es[0]),1./(b-(a-c)*x/4.)
