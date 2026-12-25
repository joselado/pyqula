import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks


# library to target ingap states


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
    the parity crossing of a magnetic impurity, are resolved down to about
    1e-4 of the gap"""
    ev = EO.H.get_gap(mode="valence")
    ec = EO.H.get_gap(mode="conduction")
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
        for i in range(3): # look closer at the peak
            es = np.linspace(max(e-2*delta,window[0]),
                             min(e+2*delta,window[1]),25)
            e1 = highest_peak(EO,es,4*delta/25,**kwargs)
            if e1 is None: break # nothing sharper than the peak before
            e,delta = e1,4*delta/25
        # the last windows are not symmetric around zero, so they can see one
        # of two peaks at E and -E higher: compare the two at the same distance
        if e>0. and -e>window[0]:
            dm,dp = EO.multidos(es=[-e,e],delta=delta,**kwargs)[1]
            if dm>(1.-1e-3)*dp: e = -e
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
    fd = interp1d(es,-ds,kind="quadratic")
    peaks = [minimize_scalar(fd,bounds=(es[i-1],es[i+1]),method="bounded",
                options=dict(xatol=1e-8)).x for i in inds] # between the points
    heights = np.array([-fd(e) for e in peaks])
    highest = [e for (e,d) in zip(peaks,heights) if d>(1.-1e-3)*np.max(heights)]
    dmin = np.min(np.abs(highest)) # the closest to zero
    return min([e for e in highest if abs(e)<dmin+1e-3*(es[-1]-es[0])])
