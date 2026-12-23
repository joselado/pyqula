import inspect
import numpy as np


def names_delta(f):
    """True when the callable selfenergy f names delta in its signature,
    as a positional-or-keyword or a keyword-only parameter. Such a
    callable is handed energy=z and delta= and returns Sigma(z + i delta)
    itself; any other callable, a bare **kwargs included, is handed the
    energy z + i delta and no delta. A callable whose signature cannot be
    read counts as not naming it"""
    try: params = inspect.signature(f).parameters
    except (TypeError,ValueError): return False
    p = params.get("delta")
    return p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD,
                                        p.KEYWORD_ONLY)


# routines to create selfenergies for different types of leads

class Selfenergy():
    """Self-energy object"""
    def __init__(self,m=None): # pass
        self.m = m
    def __call__(self,**kwargs):
        return self.m



def metal(H,potential):
    """Return the selfenergy of a metallic lead, -1j times the modulus of
    the potential on every spin and electron-hole component of the site,
    so that the lead damps the electrons and the holes alike"""
    from ..operators import _site_diagonal
    gammas = [np.abs(potential(r)) for r in H.geometry.r] # damping per site
    return -1j*_site_diagonal(H,gammas).toarray() # beware of minus sign


def semimetal(H,potential,zero=0.):
    """Retarded selfenergy of a lead whose density of states grows as
    |E-zero|, a semimetal: -i Gamma |E-zero|, with Gamma the damping of
    metal(), and -i Gamma |E+zero| on the holes of a Nambu Hamiltonian,
    the particle-hole partner -conj(Sigma(-E)) of the electrons.
    Like every callable selfenergy it returns the retarded one,
    and embedded.object2selfenergy continues it below the real axis as
    Sigma(E-i0) = Sigma(E+i0)^dagger, which holds whatever the symmetries
    of the Hamiltonian, time reversal included; before, the retarded one
    was used for both signs of delta, and the spectral function of
    Embedded_Hamiltonian.get_ldos came out zero (bug_audit_6.md #13).
    |E-zero| has no analytic continuation off the real axis (it has no
    Kramers-Kronig real part), so it is marked analytic=False and the
    density matrices of the embeddings, contour integrals over complex
    energies, refuse it; the LDOS and the Green's function at real
    energies are right. It names delta, so it is handed the real energy
    and not E + i delta (names_delta)"""
    selfe = metal(H,potential) # selfenergy of a metal
    # the hole components of the Nambu spinor, two electrons and two holes
    hole = np.arange(len(selfe))%4>=2 if H.has_eh else np.zeros(len(selfe))
    signs = np.where(hole,-1.,1.) # E on the electrons, -E on the holes
    def f(energy=0.,delta=None,**kwargs):
        # retarded selfenergy of a semimetal
        return selfe*np.abs(signs*energy-zero)[:,None]
    f.analytic = False # see the docstring
    return f



def get_selfenergy_from_potential(*args,mode="metal",**kwargs):
    if mode=="metal": return metal(*args,**kwargs)
    elif mode=="semimetal": return semimetal(*args,**kwargs)
    else:
        raise ValueError("unknown mode; the accepted ones are 'metal' and "
                "'semimetal'")


