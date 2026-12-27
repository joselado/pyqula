# Mean-field (Hartree-Fock) treatment of spin-spin (S_i.S_j) interactions
# in spinful Hamiltonians.
#
# Sz_i Sz_j = 1/4 (n_iu - n_id)(n_ju - n_jd)
#           = 1/4 (n_iu n_ju - n_iu n_jd - n_id n_ju + n_id n_jd)
#
# is already a density-density interaction (sum of V_ab n_a n_b over
# spin-orbitals a,b) of exactly the form that scftk.densitydensity's
# generic Hartree-Fock engine decouples -- it does not know or care what the
# spin-orbital index physically represents. So SzSz needs no new decoupling
# math, only a v matrix with the right +/-1/4 sign pattern in the 2x2 spin
# blocks (see _build_v below), fed into the existing densitydensity() engine.
#
# SxSx and SySy are obtained by a global spin rotation that maps the physical
# x (or y) axis onto the computational z axis, running the SzSz machinery
# there, and rotating the converged Hamiltonian back. Concretely, writing
# c' = U c for a site-independent spin rotation U, a Hamiltonian h written in
# terms of c becomes h_tilde = U h U^dagger written in terms of c'; the
# density matrix transforms the same way. Requiring U^dagger sz U = sx (so
# that "Sz" measured with the primed operators is "Sx" of the original ones)
# is satisfied by the existing rotate_spin.global_spin_rotation machinery
# (exposed as Hamiltonian.global_spin_rotation) for:
#   x-axis: vector=[0,1,0], angle=+0.5   (undo with angle=-0.5)
#   y-axis: vector=[1,0,0], angle=-0.5   (undo with angle=+0.5)
# verified numerically against the Pauli matrices.

import numpy as np
from .oldnames import chemical_potential_names
from .oldnames import mean_field_names, exchange_names
from .. import keywords

from .. import specialhopping
from ..multihopping import MultiHopping
from ..rotate_spin import global_spin_rotation as _gsr
from ..checkclass import is_iterable
from ..multicell import energy_unit
from .convergence import loop_tol, loop_temperature, largest_coupling

# NOTE: densitydensity is imported lazily (inside each function, not here at
# module level). densitydensity.py itself does `from ..meanfield import
# identify_symmetry_breaking` at its very bottom, and meanfield.py imports
# this module (spinspin) to re-export SzSz/SxSx/SySy/Jinteraction -- an
# eager top-level import here would close that cycle and fail (with an
# AttributeError on a partially-initialized module) depending on which
# module a caller happens to import first.


def _build_v(h, J1=0.0, J2=0.0, J3=0.0, Jr=None, nd=None, rcut=None):
    """Build the spin-orbital interaction matrix for a J1/J2/J3 (plus
    optional general Jr(r) function) neighbor-shell SzSz coupling,
    following exactly the same neighbor-shell/hopping-dict construction as
    Vinteraction, but with the +/-1/4 sign pattern of
    Sz_i Sz_j = 1/4 (n_iu-n_id)(n_ju-n_jd) in the four spin blocks instead
    of Vinteraction's uniform value. Same key set (bond directions) as
    Vinteraction's v for the same geometry, since that is fixed purely by
    the geometry's neighbor shells, independent of which J's are zero.

    nd: precomputed h.geometry.neighbor_distances(), if the caller already
    has one (e.g. Jinteraction/VJinteraction, which call this -- and
    _build_density_v -- several times for the same h and would otherwise
    recompute this O(n^2) geometry search from scratch on every call).
    Computed here if not given, so single-channel callers (SzSz) are
    unaffected.

    rcut: range of the Jr tail, with the same meaning as for Vr (every
    pair up to rcut, whole distance shells; None keeps every pair of a 0d
    system and means 5.0 for a periodic one), see
    specialhopping.distance_cut_interaction. The pair of a site with
    itself is one of them, as it is for Vr: both enter as half the sum
    over ordered pairs, H = 1/2 sum_ij [Vr(r_ij) n_i n_j + Jr(r_ij) S_i.S_j],
    so Jr(0) is an onsite (Jr(0)/2) S_i.S_i, which at the mean-field level
    is a Hubbard U = -3 Jr(0)/4 (the three channels each give -Jr(0)/4
    n_up n_dn, and the same-spin entries drop out of Hartree-Fock), the
    way Vr(0) is a Hubbard U = Vr(0). Measured: Jr(0)=-4 alone converges
    to the Hamiltonian of U=3 to 2e-16 (tests/scf/test_vr_per_pair.py),
    and the kernel built from it agrees with a brute-force reference
    written with the same diagonal (tests/magnon/test_exchange_rung.py).
    A Jr meant as a bond coupling only has to return zero at zero
    distance."""
    if nd is None: nd = h.geometry.neighbor_distances() # distances to the neighbor shells
    # every cell that holds a pair of the three shells, however far
    v = specialhopping.shell_interaction(h.geometry, [J1/2., J2/2., J3/2.],
            nd)
    if Jr is not None: # every pair within rcut, whole distance shells,
        # halved as J1/J2/J3 are, see densitydensity.add_pair_interaction
        from .densitydensity import add_pair_interaction
        add_pair_interaction(v, h.geometry, Jr, rcut=rcut, name="Jr")
    from .sparsemeanfield import SZSZ # [[1,-1],[-1,1]]/4 on the spins
    for d in v: # up-up, up-down, down-up, down-down of every pair of sites
        v[d] = np.kron(np.asarray(v[d], dtype=np.complex128), SZSZ)
    from .densitydensity import require_one_orbital_per_site
    require_one_orbital_per_site(h,v)
    return v


def _callback_mf_constrains(h, constraints):
    if not constraints: return None
    from . import mfconstrains
    def callback_mf(mf):
        return mfconstrains.enforce_constrains(mf, h, constraints)
    return callback_mf


def _compose_callbacks(a, b):
    """Return a function applying `a` then `b`, skipping whichever of the
    two is None. Used to let an externally-supplied callback_mf (e.g. the
    lab-frame constraints wrapper built by _rotated_axis_exchange) compose
    with the one SzSz derives from its own `constraints` argument, instead
    of one silently overriding the other."""
    if a is None: return b
    if b is None: return a
    def combined(mf):
        return b(a(mf))
    return combined


@mean_field_names
def SzSz(h, J1=0.0, J2=0.0, J3=0.0, Jr=None, constraints=[], callback_mf=None,
        **kwargs):
    """Self-consistent Hartree-Fock mean field for a
    H = sum J1/J2/J3 (+ Jr(r)) Sz_i Sz_j
    spin-spin interaction (first/second/third neighbor shells, plus an
    optional general distance function Jr). J>0 is antiferromagnetic
    (Heisenberg-like sign convention), J<0 favors a ferromagnetic
    instability along z.

    Works for BdG (Nambu, h.has_eh=True) Hamiltonians too: densitydensity()
    already dispatches has_eh-aware Hartree-Fock+anomalous decoupling
    (scftk.densitydensity.get_mf) generically for any v matrix,
    including SzSz's +/-1/4 one, with no changes needed here -- verified
    that a bare SzSz run (no pre-existing pairing) on a Nambu Hamiltonian
    converges to a purely magnetic state (zero anomalous/pairing mean
    field) that exactly matches the non-Nambu SzSz result in the electron
    sector.

    callback_mf, if given, maps the mean field of each iteration, after
    `constraints`. scf.total_energy is the band energy minus half the
    expectation value of the mean field the loop used
    (densitydensity.get_dc_energy_mf): the energy of the decoupling for
    the named constraints, and for a callback_mf only when it is a
    projection on channels the decoupling does not mix or a rescaling of
    one, see VJinteraction. With no_net_moment the net moment is also
    removed from the density matrix before the mean field is built, which
    matters when the sum of J over the neighbours changes from site to
    site (an open chain, a flake), see densitydensity.get_dc_energy_mf.
    For J1=0.8 on an open 6-site chain at half filling, in an exchange
    field of 0.5 along the axis of the coupling, the Hellmann-Feynman slope
    missed by 7.5e-5 when only the mean field was projected, and misses by
    1e-10 now, in SzSz and in SxSx."""
    from .densitydensity import densitydensity
    if not h.has_spin: return NotImplemented # only for spinful systems
    h = h.get_multicell().get_dense()
    v = _build_v(h, J1, J2, J3, Jr)
    constrain_cb = _callback_mf_constrains(h, constraints)
    callback_mf = _compose_callbacks(constrain_cb, callback_mf)
    # the projection of the density matrix that no_net_moment needs, unless
    # SxSx/SySy pass the one of their own constraints
    from . import mfconstrains
    project_dm = mfconstrains.dm_projection(h, constraints)
    if project_dm is not None: kwargs["project_dm"] = project_dm
    scf = densitydensity(h, v=v, callback_mf=callback_mf, **kwargs)
    if getattr(scf, "hamiltonian", None) is not None:
        _record_ising_channels(scf.hamiltonian, v, "z")
    return scf


def _record_ising_channels(h, v, axis):
    """Record a single-axis exchange as h.Vchannels, the same x/y/z/d
    layout _run_anisotropic_scf writes, with the Ising matrix v in the
    `axis` channel and the other two at zero.

    Without it an SzSz/SxSx/SySy result carries an Ising h.V and nothing
    beside it, which is exactly what the Ising half of an isotropic
    exchange with its transverse part lost looks like, so every spin
    response refuses it. Recorded, it is an anisotropic exchange like
    VJinteraction(J1z=...) and gets the kernel of that interaction.

    For axis x or y the SCF ran in a rotated frame, so v is not the
    laboratory z channel: h.V is set to that channel, zero, to keep h.V and
    h.Vchannels in the same frame, which is what
    bsetk.interaction.interaction_channels assumes."""
    def zero():
        return {d: np.zeros(np.shape(m), dtype=np.complex128)
                for (d, m) in v.items()}
    ch = {"x": zero(), "y": zero(), "z": zero(), "d": None}
    ch[axis] = v
    if axis != "z": h.V = ch["z"]
    h.Vchannels = ch


_AXIS_ROTATION = {
        "x": dict(vector=[0., 1., 0.], angle=0.5),
        "y": dict(vector=[1., 0., 0.], angle=-0.5),
        }


def _rotate_mf_guess(h0, mf, coupling=0., **fwd):
    """Turn a user-supplied `mf=` guess -- given in the lab frame, as a
    string mode name (e.g. "ferroX"), a matrix, a dict, or a Hamiltonian --
    into a plain hopping dict expressed in the internally-rotated frame
    that SzSz(hr,...) actually gets called with. coupling is the unit of
    a named guess without any hopping, see meanfield.guess. Without this, an
    axis-appropriate guess like mf="ferroX" passed to SxSx would be handed
    unrotated to the internal (rotated) SzSz call, seeding a guess that has
    no overlap with the computational-z order parameter the rotated SCF
    loop actually looks for -- silently killing the intended instability."""
    if mf is None: return None
    from .mfconstrains import obj2mf
    if isinstance(mf, str):
        from ..meanfield import guess
        # resolve the guess in the lab frame first
        mf = guess(h0, mode=mf, coupling=coupling)
        if mf is None: return None # e.g. guess() modes that return nothing
    mf = obj2mf(mf, h0) # a hopping dict, whatever was given
    return {d: _gsr(m, **fwd) for (d, m) in mf.items()}


def _rotated_constrains_callback(h0, constraints, fwd, bwd, callback_mf=None):
    """Build a callback_mf that enforces `constraints` in the LAB frame (as
    the user expects -- e.g. "no_offplane_magnetism" meaning the real z
    axis) even though the mean field iterate SzSz(hr,...) actually mixes
    lives in the internally-rotated frame where `axis` is the computational
    z axis. Passing `constraints` straight through to the inner SzSz call
    would enforce it against the ROTATED frame's z axis instead -- e.g.
    "no_offplane_magnetism" under SxSx would silently constrain the
    physical x component (computational z in that frame), not z.

    A caller's own `callback_mf`, which SzSz accepts too, is applied in the
    lab frame as well, after the constraints."""
    if not constraints and callback_mf is None: return None
    from . import mfconstrains
    def callback_rot(mf_rot):
        mf_lab = _rotate_dict(mf_rot, **bwd) # mf lives in Hamiltonian convention
        if constraints:
            mf_lab = mfconstrains.enforce_constrains(mf_lab, h0, constraints)
        if callback_mf is not None: mf_lab = callback_mf(mf_lab)
        return _rotate_dict(mf_lab, **fwd) # back into the rotated SCF's frame
    return callback_rot


def _rotated_axis_exchange(h, axis, J1, J2, J3, Jr, constraints, **kwargs):
    fwd = _AXIS_ROTATION[axis]
    bwd = dict(fwd); bwd["angle"] = -fwd["angle"]
    h0 = h.get_multicell().get_dense() # keep the original, unrotated reference
    hr = h0.copy()
    # an interaction an earlier SCF left on the input is replaced by this
    # one, and an anisotropic one would refuse the rotation
    hr.V, hr.Vchannels = None, None
    hr.global_spin_rotation(**fwd) # rotate so that `axis` becomes computational z
    mf0 = kwargs.pop("mf", None)
    coupling = largest_coupling(density=[_build_v(h0, J1, J2, J3, Jr)])
    mf_rot = _rotate_mf_guess(h0, mf0, coupling=coupling, **fwd)
    callback_mf = _rotated_constrains_callback(h0, constraints, fwd, bwd,
            callback_mf=kwargs.pop("callback_mf", None))
    # the projection of the density matrix of no_net_moment removes the
    # net moment in every direction, so it is the same in the rotated frame
    from . import mfconstrains
    project_dm = mfconstrains.dm_projection(h0, constraints)
    if project_dm is not None: kwargs["project_dm"] = project_dm
    scf = SzSz(hr, J1, J2, J3, Jr, mf=mf_rot, callback_mf=callback_mf, **kwargs)
    if scf.hamiltonian is not None:
        v = scf.hamiltonian.V # the Ising matrix, in the rotated frame
        # the z channel SzSz recorded is an anisotropic exchange, which a
        # spin rotation refuses to carry; the channels are rewritten in the
        # laboratory frame right after
        scf.hamiltonian.Vchannels = None
        scf.hamiltonian.global_spin_rotation(**bwd) # rotate the result back
        _record_ising_channels(scf.hamiltonian, v, axis)
    # scf.mf/scf.dm/scf.v are left expressed in the internally-rotated frame;
    # scf.hamiltonian (the user-facing result, with h.V and h.Vchannels) and
    # scf.hamiltonian0 are in the original frame
    scf.hamiltonian0 = h0
    return scf


@mean_field_names
def SxSx(h, J1=0.0, J2=0.0, J3=0.0, Jr=None, constraints=[], **kwargs):
    """Self-consistent Hartree-Fock mean field for a
    H = sum J1/J2/J3 (+ Jr(r)) Sx_i Sx_j
    spin-spin interaction. Implemented by rotating the problem so that x
    becomes the computational z axis, running SzSz there, and rotating the
    converged Hamiltonian back -- see the module docstring. Works for BdG
    (Nambu, h.has_eh=True) Hamiltonians too: global_spin_rotation already
    handles the Nambu case correctly (see its docstring)."""
    if not h.has_spin: return NotImplemented
    return _rotated_axis_exchange(h, "x", J1, J2, J3, Jr, constraints, **kwargs)


@mean_field_names
def SySy(h, J1=0.0, J2=0.0, J3=0.0, Jr=None, constraints=[], **kwargs):
    """Self-consistent Hartree-Fock mean field for a
    H = sum J1/J2/J3 (+ Jr(r)) Sy_i Sy_j
    spin-spin interaction. Implemented by rotating the problem so that y
    becomes the computational z axis, running SzSz there, and rotating the
    converged Hamiltonian back -- see the module docstring. Works for BdG
    (Nambu, h.has_eh=True) Hamiltonians too: global_spin_rotation already
    handles the Nambu case correctly (see its docstring)."""
    if not h.has_spin: return NotImplemented
    return _rotated_axis_exchange(h, "y", J1, J2, J3, Jr, constraints, **kwargs)


def _rotate_dict(dd, vector, angle):
    """Rotate a dict of Hamiltonian-like (hopping/mean-field) matrices by a
    global spin rotation -- these live in the same convention as
    Hamiltonian.intra, for which R @ m @ R^dagger is the correct
    transformation (as used by Hamiltonian.global_spin_rotation, validated
    by SxSx/SySy)."""
    return {k: _gsr(m, vector=vector, angle=angle) for (k, m) in dd.items()}


@chemical_potential_names
@mean_field_names
@exchange_names
def Jinteraction(h0, J1x=0.0, J2x=0.0, J3x=0.0, J1y=0.0, J2y=0.0, J3y=0.0,
        J1z=0.0, J2z=0.0, J3z=0.0, Jxr=None, Jyr=None, Jzr=None,
        mf=None, filling=0.5, fermi=None, mix=0.6, nk=8, tol=None, maxiter=1000,
        T=None, verbose=0, constraints=[]):
    """Self-consistent anisotropic exchange mean field,
    H = sum Jx Sx_i Sx_j + Jy Sy_i Sy_j + Jz Sz_i Sz_j,
    combining all three channels in a single SCF loop: at every iteration
    the z channel is decoupled directly (Hartree-Fock density-density in
    the lab/computational spin basis) and the x/y channels are decoupled
    by rotating the density matrix into the frame where that axis is the
    computational z axis, applying the same decoupling there, and rotating
    the resulting mean field back before summing the three contributions
    -- see SxSx/SySy for the single-axis version of the same trick.

    Superseded by VJinteraction (this module) for new code -- VJinteraction
    is a superset (also handles V/U density-density in the same SCF loop,
    isotropic J1/J2/J3 exchange, and is where the Tier 1-3 SCF performance
    work landed) and is the one Hamiltonian.get_mean_field_hamiltonian
    calls by default. Jinteraction is kept as-is mainly for the
    VJinteraction-reduces-to-Jinteraction-with-only-J equivalence tests
    (tests/scf/test_vjinteraction.py) -- don't extend or optimize it
    further, only touch it if a bug is found here specifically.

    Unlike SxSx/SySy, `mf` (a string mode name, matrix, dict or Hamiltonian
    guess) is used directly in the lab frame with no rotation: the mf
    iterate driving this SCF loop always lives in the lab frame -- only the
    per-iteration x/y mean-field *contributions* are computed by a
    temporary excursion into a rotated frame, rotated back before being
    summed in.

    Only integration="ed" and the plain-mixing solver are supported (unlike
    Vinteraction/SzSz/SxSx/SySy, which forward to the full
    generic_densitydensity solver zoo).

    Works for BdG (Nambu, h0.has_eh=True) Hamiltonians too, and there J
    induces anomalous/pairing mean field on top of the usual magnetic one
    -- see _run_anisotropic_scf's docstring for how the x/y
    rotate-decouple-rotate-back trick extends to the anomalous sector.
    scf.total_energy subtracts the double counting of both the normal and
    the anomalous mean field (see _run_anisotropic_scf's total-energy
    tail), so it is the mean-field energy of a paired state too."""
    mu = fermi # the fixed chemical potential, None finds it from filling
    if not h0.has_spin: return NotImplemented # only for spinful systems, same as SzSz/SxSx/SySy
    h1 = h0.get_multicell().get_dense()
    nd = h1.geometry.neighbor_distances() # shared by all three _build_v calls below
    vz = _build_v(h1, J1z, J2z, J3z, Jzr, nd=nd)
    vx = _build_v(h1, J1x, J2x, J3x, Jxr, nd=nd)
    vy = _build_v(h1, J1y, J2y, J3y, Jyr, nd=nd)
    return _run_anisotropic_scf(h1, vx, vy, vz, mf, filling, mu, mix, nk,
            tol, maxiter, T, verbose, constraints)


def _build_density_v(h, V1=0.0, V2=0.0, V3=0.0, U=0.0, Vr=None, nd=None,
        rcut=None):
    """Build the spin-orbital density-density interaction matrix -- uniform
    across all four spin blocks (V1/V2/V3 neighbor shells, optional general
    Vr(r) function), plus an onsite U between up/down -- exactly mirroring
    Vinteraction's own construction (scftk/densitydensity.py).
    Kept as a small separate copy here (rather than refactoring Vinteraction
    to share it) to avoid touching that already-tested, widely-used code
    path; see _build_v's docstring for why the neighbor-shell key set this
    produces is independent of which of V1/V2/V3 happen to be zero.

    nd: see _build_v's docstring -- same precomputed-neighbor_distances
    reuse, since VJinteraction calls this alongside three _build_v calls
    for the same h."""
    from .. import specialhopping
    from .densitydensity import obj2geometryarray
    if nd is None: nd = h.geometry.neighbor_distances()
    v = specialhopping.shell_interaction(h.geometry, [V1/2., V2/2., V3/2.],
            nd)
    U = obj2geometryarray(U, h.geometry)
    if Vr is not None: # every pair within rcut, whole distance shells,
        # halved as V1/V2/V3 are, see densitydensity.add_pair_interaction
        from .densitydensity import add_pair_interaction, take_self_pair
        add_pair_interaction(v, h.geometry, Vr, rcut=rcut)
        U = U + take_self_pair(v) # Vr(r_i,r_i) is an onsite U
    from .sparsemeanfield import DENSITY # the same on every pair of spins
    for d in v:
        v[d] = np.kron(np.asarray(v[d], dtype=np.complex128), DENSITY)
    n = len(h.geometry.r)
    for i in range(n):
        v[(0, 0, 0)][2*i, 2*i+1] += U[i]/2.
        v[(0, 0, 0)][2*i+1, 2*i] += U[i]/2.
    from .densitydensity import require_one_orbital_per_site
    require_one_orbital_per_site(h,v)
    return v


# sentinel distinguishing "T left at its default" from "T explicitly passed
# as this function's own default value" -- needed because the numpy engine's
# sensible default (near-zero T, 1e-7) and the jax engine's own (T=1e-4, see
# vjinteraction_jax.default_T_jax) genuinely differ, so use_jax=True must be
# able to tell the two cases apart rather than colliding an explicit T=1e-7
# with "unset" (see the use_jax branch below)
_T_UNSET = object()

# the same for maxiter: the numpy loop stops at 1000 iterations and the jax
# engine at its own 2000, and maxiter=None (no limit) must stay reachable
_MAXITE_UNSET = object()

# the density-matrix backends of the numpy engine, integration=, and those
# that run on the sparse engine (scftk/sparsemeanfield.py) when h is sparse:
# exact diagonalization, the Chebyshev expansion, and the folded Bloch
# states of an ultracell (ultracelltk/meanfield.py)
_INTEGRATIONS = ("ed", "kpm", "ultracell")
_SPARSE_ENGINE = ("kpm", "ultracell")


@chemical_potential_names
@mean_field_names
def VJinteraction(h0, V1=0.0, V2=0.0, V3=0.0, U=0.0, Vr=None,
        J1=0.0, J2=0.0, J3=0.0, Jr=None, J1x=0.0, J1y=0.0, J1z=0.0,
        mf=None, filling=0.5, fermi=None, mix=None, nk=8, tol=None,
        maxiter=_MAXITE_UNSET, T=_T_UNSET, verbose=0, constraints=[],
        integration="ed", scale=None, npol=None, ne=None, cores=None,
        kpm_prec=None, kpm_radius=None, use_jax=False, solver=None,
        gmres_tol=None, gmres_restart=None, kick_steps=None, rcut=None,
        write=None, callback_mf=None, load_mf=False, collinear=False):
    """Self-consistent mean field combining density-density interactions
    (U onsite Hubbard, V1/V2/V3/Vr neighbor-shell -- same convention as
    Vinteraction) with spin-spin exchange in a single SCF loop. rcut is
    the range of Vr and Jr: every pair of sites up to rcut interacts and none
    beyond it; None keeps every pair of a finite (0d) system and means 5.0
    for a periodic one, see specialhopping.distance_cut_interaction. The
    pair of a site with itself is one of those pairs, so Vr(0) is an
    onsite Hubbard U = Vr(0) and Jr(0) an onsite (Jr(0)/2) S_i.S_i, a
    Hubbard U = -3 Jr(0)/4 at the mean-field level; a function meant as a
    bond coupling only has to return zero at zero distance (see _build_v).

    The loop converges to the stationary point of the mean-field energy
    that its initial guess mf leads to. It is not pushed off a saddle and
    it does not check the curvature, so a guess that keeps a symmetry of
    h0 (no moment, or the rotations of a flake) can end on the symmetric
    state when a state that breaks the symmetry is lower in energy; only
    rounding can take it away from there. A state that breaks a symmetry
    needs a guess that breaks it, and the total energies of the two
    states say which one is lower. mf=None starts from a random Hermitian
    guess on every entry the interaction couples, which breaks the spin
    rotation and the symmetries inside the cell, but not the translations
    of the cell (with collinear=True it has no spin-flip part).

    J1/J2/J3 (+ Jr, a general distance-dependent function) are isotropic
    Heisenberg-like exchange, J*(Sx_i Sx_j + Sy_i Sy_j + Sz_i Sz_j), for the
    first/second/third neighbor shells -- the same first/second/third
    neighbor-shell convention as V1/V2/V3. J1x/J1y/J1z are an additional,
    optional anisotropic correction, added on top of J1 for the
    first-neighbor shell only (e.g. the effective first-neighbor Jz
    coupling is J1+J1z); second/third neighbors stay purely isotropic. All
    default to 0, i.e. plain density-density with no spin-spin exchange.

    `filling` accepts either a scalar (a single, lattice-averaged Fermi
    level, the original/default behavior -- 0.5 means half of each site's
    2-orbital up+down capacity filled, i.e. 1 electron/site on average) or
    a per-SITE array (length len(h0.geometry.r), one target per site,
    same 0-to-1-fraction-of-2-orbital-capacity normalization as the scalar
    case). The array form enforces the LOCAL occupation <n_i>=filling[i]
    at every site independently, via a per-site onsite potential/Lagrange
    multiplier -- the hard local constraint an Abrikosov-pseudofermion
    mean-field treatment of a spin-1/2 Heisenberg model needs (Savary &
    Balents, "Quantum Spin Liquids: a review", arXiv:1601.03742, Sec. 4.1)
    -- rather than only the lattice-averaged filling a scalar Fermi level
    gives. See densitymatrix.full_dm_accumulate_sparse_local_fermi and
    _run_anisotropic_scf's array-filling branch for the mechanism
    (warm-started, co-converged with the mean field one diagonalization per
    outer SCF iteration, not solved to tight tolerance every iteration) and
    its performance-vs-exactness tradeoff. The total electron count,
    mean(filling), is fixed by the same Fermi search a scalar filling
    uses, so it is rounded to a whole number of k-states exactly as a
    scalar filling is (a uniform array reproduces the scalar result), and
    only the site-resolved differences are held to maxerror. The array
    needs one entry per site, each in [0,1]; anything else raises
    ValueError. Only supported for a
    normal-state (has_eh=False) Hamiltonian with fermi=None (the default),
    with integration="ed" or "kpm" (the KPM branch reads the occupation
    off the diagonal of its density matrix and takes the uniform part from
    the lagged Fermi level) -- combining an array filling with a BdG
    (has_eh=True) h0 or an explicit mu raises NotImplementedError (see
    _run_anisotropic_scf's own checks for why each is out of scope).
    scf.local_occupation (the converged <n_i> per site) and scf.lam /
    scf.hamiltonian.fermi (the converged per-site potentials) are exposed
    on the returned SCF object as diagnostics only when filling was given
    as an array.

    This works by combining the two existing SCF modes rather than
    inventing new decoupling math: density-density interactions and
    Sa_i Sa_j are both already density-density interactions in the
    spin-orbital basis (Vinteraction's uniform sign pattern across the
    four spin blocks vs. SzSz's +/-1/4 one -- see the module docstring and
    _build_v), and Hartree-Fock decoupling (get_mf_normal) is linear in the
    interaction matrix, so for a normal-state (non-BdG) Hamiltonian the
    density-density contribution is simply added into the z-channel matrix
    before entering the shared SCF loop -- no separate channel, and no
    rotation, needed for it (unlike the x/y channels, which do need the
    rotate-decouple-rotate-back trick).

    CAVEAT: this SCF convergence itself is unaffected by any combination
    of finite V and J (it's a plain linear combination, as above) -- bands,
    DOS, total energy, etc. all work normally on the result. But the
    resulting Hamiltonian's h.V only ever stores the combined z-channel
    matrix, never the separately built x/y-channel ones, so h.V has
    non-onsite support whenever ANY of V1/V2/V3/Vr/J1/J2/J3/Jr is nonzero,
    and it cannot by itself tell an isotropic J1 from an anisotropic J1z
    (both leave the same matrix there). The three channels are therefore
    ALSO stored, separately, as h.Vchannels = {"x": vx, "y": vy, "z": vz,
    "d": vd} -- that is what the spin-channel RPA
    (chitk.spinchi._channel_spin_U) reads to build a vertex matching this
    mean field, and what chitk.pairchi and bsetk.spinflip read to build the
    transverse rung of the exchange. get_magnon_bands/get_spinchi_full/
    get_spinchi_ladder sum the response of any interaction that couples
    different sites in the pair basis (see chitk.spinchi._use_pair_basis),
    since no site-separable vertex can carry the Fock rung of those bonds.

    For a BdG (Nambu, h0.has_eh=True) Hamiltonian, density-density and
    exchange are kept as separate contributions summed each SCF iteration
    (see _run_anisotropic_scf's docstring), but both get the same full
    normal+anomalous (pairing) treatment (identical to Vinteraction) -- J
    induces anomalous/pairing mean field here too, not just V/U.
    scf.total_energy subtracts the double counting of both the normal and
    the anomalous mean field of every channel (see _run_anisotropic_scf's
    total-energy tail).

    scf.total_energy is the band energy minus half the expectation value
    of the mean field the loop used, after `constraints` and callback_mf
    (densitydensity.get_dc_energy_mf). With the named constraints, which
    project on channels the decoupling does not mix, this is the energy
    of the constrained decoupling at the converged density matrix, also
    when h0 keeps what a constraint removes (a Zeeman field with
    no_magnetism, a pairing with no_SC). This holds for no_net_moment too
    when the onsite exchange coupling is not the same on every site, a U
    that changes from site to site or a J whose sum over the neighbours
    changes from site to site (an open chain, a flake), since the net
    moment is also removed from the density matrix before the mean field
    is built, in every integration, see densitydensity.get_dc_energy_mf.
    With a callback_mf of the caller
    it is the energy of a decoupling only when the callback is a linear
    map of that kind, a projection on some channels or a rescaling of
    one; for any other map it is the energy of no functional, and the
    number is not to be read as an energy.

    See Vinteraction and Jinteraction for further background on the
    density-density and exchange conventions respectively; only the
    plain-mixing solver is supported (unlike Vinteraction/SzSz/SxSx/SySy),
    and integration is restricted to "ed" (default), "kpm" or
    "ultracell". Through h.get_mean_field_hamiltonian, integration="qtci"
    or "triangle" (the linear simplex integration of the Fermi step,
    dmtk.simplexdm) is routed to scftk.densitydensity.Vinteraction
    instead, which has the density-density terms (U, V1, V2, V3, Vr) and
    no exchange terms J.

    integration="ultracell" is the mean field of an ultracell, a supercell
    solved in the folded Bloch states of its unit cell
    (u.get_mean_field_hamiltonian(), ultracelltk/meanfield.py). h0 must be
    the supercell that carries that basis; it is made sparse and goes
    through the sparse engine below, with the density matrix at the
    entries the mean field reads, the Fermi level and the band energy from
    one diagonalization of the ultracell per kpoint and iteration
    (ultracelltk.meanfield.SparseBackend). A Nambu h0 is shifted by its
    chemical potential first and solved in the BdG states of the ultracell,
    with the Fermi level of superscf.BdGFermiLevel at a filling. Not for a
    non-Hermitian h0, nor with a per-site filling.

    integration="ed" computes the per-iteration density matrix by exact
    diagonalization -- dense, or restricted to the sparse (direction,row,
    col) entries the mean field actually reads (see _build_sparse_pairs)
    for a normal-state (h0.has_eh=False) Hamiltonian. integration="kpm"
    instead gets those same sparse entries through
    kpmtk.densitymatrix_kpm's per-k Chebyshev-moment (Kernel Polynomial
    Method) engine -- the same one Vinteraction_kpm/densitydensity_kpm.py
    use -- never diagonalizing H(k) inside the loop (at a held filling
    the returned Hamiltonian is diagonalized once at the end, see below),
    and finds the Fermi energy (when
    fermi=None) the same diagonalization-free way, from the trace of the
    previous iteration's recursion (kpmtk.densitymatrix_kpm.LaggedFermi).
    From limits.sparse_mean_field_dimension states on, the "ed" loop of a
    normal-state Hamiltonian also keeps the interaction, the density
    matrix and the mean field as sparse matrices on the coupled pairs,
    while H(k) stays dense for the diagonalization. This changes the cost
    of an iteration and not its result, the guess, the convergence check
    or the type of anything returned (see _run_anisotropic_scf).

    Performance: integration="kpm" shares Vinteraction_kpm's engine, one
    block Chebyshev recursion over every orbital and k-point, with numba
    on the CPU (kpmtk/pairmomentsnumba.py) and with jax on the GPU when
    pyqula.gpu.set_gpu(True) (kpmtk/pairmomentsjax.py), in single
    precision there unless kpm_prec says otherwise; see Vinteraction_kpm's
    docstring for the measured crossover with integration="ed". For a
    small cell on a k-mesh, integration="ed" stays the faster choice.
    A dense h0 is only supported for a normal-state Hamiltonian, for the
    same reason the sparse ED path is restricted that way (see
    _run_anisotropic_scf's docstring): a BdG/Nambu VJinteraction call
    keeps `vd` in a differently-indexed (Nambu-reordered) basis that the
    sparse-position machinery of the dense KPM path does not know how to
    translate, so a dense Nambu h0 with integration="kpm" is converted to
    sparse and goes through the sparse engine below, and the resulting
    Hamiltonian is returned dense. A sparse h0 (is_sparse=True) goes through the
    sparse engine of scftk/sparsemeanfield.py, which holds every channel,
    the density matrix and the mean field as sparse matrices, with memory
    linear in the number of orbitals, takes a Nambu h0, and gives the
    dense KPM path's mean field to roundoff where both run.
    scale/npol/ne/cores are the same KPM tuning knobs as
    kpmtk.densitymatrix_kpm.get_dm_kpm (scale: KPM energy rescaling,
    estimated automatically when None; npol: number of Chebyshev moments,
    defaulting to kpmtk.densitymatrix_kpm.DEFAULT_NPOL when None; ne:
    number of energies sampled in the occupied window; cores: number of
    numba threads of the Chebyshev recursion during the call); kpm_prec is the
    precision of the Chebyshev recursion, None for single on the GPU and
    double on the CPU (kpmtk.densitymatrix_kpm.resolve_kpm_prec);
    kpm_radius truncates the recursion of every starting orbital to the
    sites within that many hops (kpmtk/truncation.py), None for the full
    recursion. integration="ed" and "ultracell" do not use any of the six,
    so passing one of them there raises a TypeError.

    NOTE: unlike the "ed" path, scf.dm after convergence under
    integration="kpm" only holds the sparse subset of entries the SCF loop
    itself needed (see _build_sparse_pairs), not a complete dense density
    matrix -- recomputing a fully dense one via exact diagonalization after
    convergence would defeat the point of avoiding diagonalization in the
    first place, so (mirroring Vinteraction_kpm/densitydensity_kpm.py,
    whose own scf.dm has the same property) this path skips that step.

    integration="kpm" also never forces h0 into a dense representation: the
    other integration modes (and Jinteraction) unconditionally call
    .get_dense() here, which is fine for them (they end up diagonalizing
    dense matrices anyway), but would defeat the point of KPM for a large,
    genuinely sparse h0 (h0.is_sparse=True, e.g. a big 0D flake/island
    where the *unit cell itself* -- h.intra -- is too large to hold as a
    dense array). If h0.is_sparse, h1 (hence every per-iteration
    Hamiltonian derived from it inside _run_anisotropic_scf) stays sparse
    for the whole SCF loop -- see that function's docstring for how the
    mean-field update step, which would otherwise silently densify it
    (scipy sparse + dense ndarray returns a dense matrix), is kept from
    doing so.

    The total-energy computation after the SCF loop converges also never
    diagonalizes: it used to call h.get_total_energy(nk=h.nk)
    unconditionally (spectrum.total_energy's own `if nbands is None: h =
    h.get_dense()` densifies and diagonalizes regardless of h.is_sparse
    unless `nbands` is explicitly given, which that call never did --
    forcing a dense diagonalization right after an otherwise
    sparsity-preserving SCF loop, for a huge sparse h0 exactly the
    scenario this mode exists for). integration="kpm" instead calls
    kpmtk.densitymatrix_kpm.get_total_energy_kpm, the band energy
    Tr(H rho) of the KPM density matrix from the trace moments the Fermi
    search uses, with the occupation coefficients of the density matrix
    -- see that function's docstring. The dense tail of Vinteraction_kpm
    (densitydensity_kpm.py) still diagonalizes for its total energy.
    After the energy, the dense route at a held filling diagonalizes the
    returned Hamiltonian once, to shift it from the Fermi level of the KPM
    count to the one that holds the charge on its own levels at T
    (densitydensity_kpm.hold_charge_on_levels), where the exact loop
    leaves it: a degenerate level at the Fermi energy is otherwise read
    as full or empty by the density matrix of the returned Hamiltonian (6
    electrons for 5 on a spinful 6-site ring). The sparse route takes the
    same step after its energy, by diagonalization while its k-mesh
    costs at most one diagonalization of dimension limits.densedimension,
    and from the levels of a window around the Fermi level otherwise
    (densitydensity_kpm.hold_charge_sparse).

    use_jax=True solves the same SCF fixed point a different way: instead of
    this function's own hardcoded plain-mixing loop, it builds a
    JAX-differentiable version of the one-iteration mean-field map and
    solves x=step(x) with a JAX-derivative-based root-finder --
    solver="newton" (default, uses jax.jacfwd for the exact Jacobian),
    "newton_krylov" (matrix-free, jax.jvp + GMRES, scales to larger systems
    than "newton"'s dense Jacobian), "fsolve" (scipy.optimize.fsolve/MINPACK
    with the same jax.jacfwd Jacobian as fprime, continuing with "newton"
    where it stops making progress), "linear_mixing" (plain
    linear mixing through the same machinery, for comparison/large systems),
    "error_gradient" (minimizes ||step(x)-x||^2 as a nonlinear
    least-squares problem via matrix-free Levenberg-Marquardt (jax.jvp/
    jax.vjp + scipy's lsqr), instead of root-finding step(x)=x -- see
    scftk.vjinteraction_jax's module docstring for why this,
    rather than minimizing the physical free energy directly, is what it
    does: the physical SCF solution turned out empirically to be a saddle
    point, not a minimum, of the free-energy functional), or
    "broyden_mixing" (regularized, limited-memory multisecant Broyden
    mixing following Marks & Luke, arXiv:0801.3098 -- a black-box mixing
    scheme, not a root-finder/gradient-based method like the others; see
    scftk.broydenmixing's module docstring for the algorithm).
    See scftk.vjinteraction_jax's module docstring for the
    algorithm and scftk.densitydensity_jax's module docstring
    (which implements the same idea for Vinteraction) for the solvers'
    relative performance/scaling tradeoffs -- both apply here unchanged,
    since vjinteraction_jax.py reuses those solver functions verbatim.
    Restricted to a normal-state (has_eh=False) Hamiltonian, dense exact
    diagonalization only (no integration="kpm"), and no constraints (needs
    concrete numpy arrays each iteration, incompatible with jax tracing) --
    combining use_jax=True with any of those raises NotImplementedError/
    TypeError rather than silently ignoring the request. gmres_tol/
    gmres_restart tune solver="newton_krylov"'s GMRES linear solve (unused
    otherwise). kick_steps (60 when not given) is the number of
    linear-mixing steps in each kick that moves solver="newton",
    "newton_krylov" and a stalled "fsolve" off a stationary point of the
    merit; the default was tuned on one system. Needs the optional jax extra (`pip install pyqula[jax]`).

    write is accepted so that every mean-field entry point takes it, as
    the spinless and KPM loops do (there it keeps the converged mean field
    out of MF.pkl); this loop writes no file whatever its value.
    load_mf=True starts from an MF.pkl in the working directory, written
    by one of those loops, when no mf is given and its shape fits; the
    default False never reads it, as in the other loops.

    collinear=True declares that every spin is along z: the Hamiltonian
    and the mean field have no entry between spin up and spin down, so
    H(k) is one matrix per spin and each is diagonalized alone, with one
    Fermi level for both (densitymatrix.
    full_dm_accumulate_sparse_with_fermi). Two diagonalizations of half
    the size cost about a quarter of one, which made an iteration of a
    Hubbard loop about 2 times cheaper, on 144 states at 16 k-points and
    on a 1296-state island. It is a restricted calculation: the loop
    cannot leave
    the collinear states, so it cannot find a spin flop, a canted or a
    spiral state, and it converges to the collinear state also where that
    one is unstable (an antiferromagnet along z in a field along z). The
    default loop leaves such a state through the rounding of its
    diagonalization, when it runs long enough. Without mf the random guess
    is drawn with no spin-flip entry. A Hamiltonian, a guess or a
    callback that couples the two spins above limits.degeneracy_tolerance
    raises a ValueError. Built for integration="ed" on a normal-state
    Hermitian Hamiltonian on the CPU; a Nambu or non-Hermitian one, "kpm",
    "ultracell", use_jax=True and the device raise NotImplementedError.

    callback_mf, if given, is a function taking the mean-field dictionary
    {(n1,n2,n3): matrix} computed from the density matrix of one iteration
    and returning the one the loop should use instead, applied after
    `constraints`. It acts on that newly computed mean field only, not on
    the mixed one that `constraints` are applied to again, so it can be any
    map and not only a projection (a rescaling of one channel, say). It is
    how a caller changes the decoupling in a way that no named constrain
    describes, e.g. spinon.SpinonHamiltonian's bond-only decoupling. The
    matrices are the engine's own, sparse on the sparse KPM path. Not
    available with use_jax=True, for the same reason `constraints` is
    not."""
    mu = fermi # the fixed chemical potential, None finds it from filling
    integration = keywords.canonical(integration,_INTEGRATIONS) # any case
    if not h0.has_spin: return NotImplemented # only for spinful systems, same as SzSz/SxSx/SySy/non-jax below -- checked first so the NotImplemented-sentinel contract holds regardless of use_jax
    if use_jax:
        from .densitydensity import require_hermitian, refuse_embedding
        require_hermitian(h0,"use_jax=True")
        refuse_embedding(h0,"use_jax=True")
        if integration != "ed":
            raise NotImplementedError("VJinteraction's use_jax=True only "
                    "supports integration=\"ed\" (dense exact "
                    "diagonalization) -- got integration=%r; \"kpm\" has no "
                    "jax counterpart" % (integration,))
        if constraints:
            raise NotImplementedError("VJinteraction's use_jax=True cannot "
                    "apply constraints (they need concrete numpy arrays each "
                    "iteration, incompatible with jax tracing); use the "
                    "default (numpy) engine instead")
        if callback_mf is not None:
            raise NotImplementedError("VJinteraction's use_jax=True cannot "
                    "apply a callback_mf (it needs concrete numpy arrays "
                    "each iteration, incompatible with jax tracing); use "
                    "the default (numpy) engine instead")
        if collinear:
            raise NotImplementedError("collinear=True is not built for "
                    "use_jax=True, whose engine diagonalizes the full "
                    "H(k); use the default (numpy) engine, or drop "
                    "collinear=True")
        if is_iterable(filling):
            raise NotImplementedError("VJinteraction's use_jax=True does "
                    "not support a per-site (array) filling, got %r; use "
                    "the default (numpy) engine, use_jax=False, for a "
                    "per-site filling target" % (filling,))
        # use_jax=True diagonalizes (integration="ed", enforced above), so
        # the KPM keywords have no effect, a TypeError as for "ed"
        from .densitydensity_kpm import refuse_kpm_keywords
        refuse_kpm_keywords(dict(scale=scale, npol=npol, ne=ne, cores=cores,
                kpm_prec=kpm_prec, kpm_radius=kpm_radius), "ed")
        from .vjinteraction_jax import VJinteraction_jax
        # T left at _T_UNSET (i.e. the caller never passed T at all) picks
        # the jax engine's own default (None -> vjinteraction_jax.
        # default_T_jax, 1e-4) instead of this function's own near-zero-T
        # default (1e-7 of the hopping, tuned for the numpy engine's
        # exact-diagonalization Fermi step -- too sharp for JAX's autodiff-through-eigh, which
        # needs finite smearing away from degeneracies); an explicitly
        # passed T (including literally 1e-7) is always forwarded as-is
        T_jax = None if T is _T_UNSET else T
        if mf is None and load_mf: # MF.pkl of an earlier run, if it fits
            from .densitydensity import load_cached_mf
            mf = load_cached_mf(h0.get_dense()) # this engine is dense
        maxite_jax = 2000 if maxiter is None or maxiter is _MAXITE_UNSET \
                else maxiter
        return VJinteraction_jax(h0, V1=V1, V2=V2, V3=V3, U=U, Vr=Vr, rcut=rcut,
                J1=J1, J2=J2, J3=J3, Jr=Jr, J1x=J1x, J1y=J1y, J1z=J1z,
                mf=mf, filling=filling, fermi=mu, nk=nk, tol=tol,
                maxiter=maxite_jax, T=T_jax, mix=mix, verbose=verbose,
                solver="newton" if solver is None else solver,
                gmres_tol=1e-6 if gmres_tol is None else gmres_tol,
                gmres_restart=20 if gmres_restart is None else gmres_restart,
                kick_steps=60 if kick_steps is None else kick_steps)
    if integration in _INTEGRATIONS and integration != "ed":
        from .densitydensity import refuse_embedding
        refuse_embedding(h0, "integration=\"%s\"" % integration)
    # solver/gmres_* choose among the use_jax=True engine's solvers; the
    # numpy engine below always runs plain linear mixing, so passing them
    # without use_jax=True is refused rather than silently ignored
    jax_only = {"solver": solver, "gmres_tol": gmres_tol,
            "gmres_restart": gmres_restart, "kick_steps": kick_steps}
    jax_only_set = {k: v for k, v in jax_only.items() if v is not None}
    if jax_only_set:
        from .densitydensity_jax import get_jax_solver_names
        raise NotImplementedError("VJinteraction's default (numpy) engine "
                "always runs plain linear mixing, so these use_jax=True-only "
                "kwargs have no effect and must not be silently ignored: %r. "
                "Pass use_jax=True to choose a solver; the accepted ones "
                "are %s" % (jax_only_set, ", ".join(repr(s) for s in
                get_jax_solver_names())))
    # the same for the KPM keywords, which only integration="kpm" uses
    # (an unknown integration is refused by _run_anisotropic_scf)
    if integration in _INTEGRATIONS and integration != "kpm":
        from .densitydensity_kpm import refuse_kpm_keywords
        refuse_kpm_keywords(dict(scale=scale, npol=npol, ne=ne, cores=cores,
                kpm_prec=kpm_prec, kpm_radius=kpm_radius), integration)
    if T is _T_UNSET: T = None # the default of the loop, loop_temperature
    # the plain-mixing factor: 0.6 halves the iterations of the exact loops,
    # while the KPM loop, whose Fermi level lags one iteration, keeps 0.3
    # (it diverged from 0.7 on, see future_development/mean_field_survey.md)
    if mix is None: mix = 0.3 if integration == "kpm" else 0.6
    maxiter = 1000 if maxiter is _MAXITE_UNSET else maxiter
    h1 = h0.get_multicell()
    if integration == "ultracell": h1.turn_sparse() # the sparse engine,
    # which a supercell solved in its ultracell states always takes
    elif integration != "kpm": h1 = h1.get_dense() # see docstring above
    # a dense Nambu h1 has no dense KPM route (see the docstring above),
    # so it takes the sparse engine, which gives the dense one's mean field
    # to roundoff, and the result is handed back dense as it came in
    dense_nambu_kpm = integration == "kpm" and h1.has_eh and not h1.is_sparse
    if dense_nambu_kpm: h1.turn_sparse()
    if integration in _SPARSE_ENGINE and h1.is_sparse: # the sparse engine,
        # with every channel as sparse matrices from a KD-tree
        # (sparsemeanfield)
        from .sparsemeanfield import interaction, SZSZ
        from .densitydensity import obj2geometryarray
        def channel(Ja): return interaction(h1, Ja, J2, J3, Vr=Jr, rcut=rcut,
                spin=SZSZ, name="Jr")
        vz, vx, vy = channel(J1+J1z), channel(J1+J1x), channel(J1+J1y)
        vd = interaction(h1, V1, V2, V3, U=obj2geometryarray(U, h1.geometry),
                Vr=Vr, rcut=rcut)
    else:
        nd = h1.geometry.neighbor_distances() # shared by the four below
        vz = _build_v(h1, J1+J1z, J2, J3, Jr, nd=nd, rcut=rcut)
        vd = _build_density_v(h1, V1, V2, V3, U, Vr, nd=nd, rcut=rcut)
        vx = _build_v(h1, J1+J1x, J2, J3, Jr, nd=nd, rcut=rcut)
        vy = _build_v(h1, J1+J1y, J2, J3, Jr, nd=nd, rcut=rcut)
    vz_exchange = vz # keep the pure exchange z channel and the density
    vd_reference = vd # part separately, see _run_anisotropic_scf
    if not h1.has_eh: # normal-state: fold density-density directly into vz
        vz = (MultiHopping(vz) + MultiHopping(vd)).get_dict()
        vd = None
    if mf is None and load_mf: # MF.pkl of an earlier run, if it fits
        from .densitydensity import load_cached_mf
        mf = load_cached_mf(h1)
    scf = _run_anisotropic_scf(h1, vx, vy, vz, mf, filling, mu, mix, nk,
            tol, maxiter, T, verbose, constraints, vd=vd,
            vz_exchange=vz_exchange, vd_reference=vd_reference,
            integration=integration, scale=scale, npol=npol, ne=ne,
            cores=cores, kpm_prec=kpm_prec, kpm_radius=kpm_radius,
            callback_mf=callback_mf, collinear=collinear)
    if dense_nambu_kpm: scf.hamiltonian.turn_dense() # in place, so V,
    # Vchannels and fermi stay on it
    return scf


def _site_resolved(x):
    """The site-resolved part of a per-site quantity, its mean removed:
    the array-filling branch of _run_anisotropic_scf fixes the uniform
    part (the total electron count) by a scalar Fermi search instead"""
    x = np.asarray(x)
    return x - np.mean(x)


def _channel_is_zero(v):
    """True if every matrix in this interaction channel's hopping dict is
    identically zero -- i.e. the J (or J1x/J1y) that built it via _build_v
    was 0. Used to skip an exchange channel's rotation and
    get_mf_normal calls entirely in _run_anisotropic_scf,
    since a zero interaction contributes exactly zero mean field regardless
    of the density matrix -- this is the difference between VJinteraction's
    pure density-density case (J1=J2=J3=J1x=J1y=0) and Vinteraction: without
    this check, VJinteraction always pays for three full exchange-channel
    passes (z, x, y) even when x and y are pure zero matrices."""
    from scipy.sparse import issparse
    return all((m.count_nonzero() == 0) if issparse(m) else not np.any(m)
            for m in v.values())


def _build_sparse_pairs(vlist, keys, n):
    """For each direction, the union of (row,col) index pairs actually read
    downstream from the lab-frame density matrix, across the given
    interaction matrices (whichever of vz/vx/vy/vd are not None):

    - get_mf_normal's density-density (compute_dd) term only ever reads
      dm[(0,0,0)]'s DIAGONAL, for whichever sites participate in any bond
      of any channel -- in practice that is normally every site, so this
      always includes the full diagonal at (0,0,0) unconditionally, rather
      than trying to track which subset that is. Crucially this means the
      full 2x2 SPIN BLOCK at each site, not just its two purely-diagonal
      (up-up, down-down) entries: whenever vx/vy is active, _rot_dm rotates
      dme_lab[(0,0,0)] before compute_dd reads its (rotated) diagonal, and
      a spin rotation mixes a 2x2 block's diagonal and off-diagonal entries
      together (rot @ [[a,b],[c,d]] @ rot^dagger's [0,0]/[1,1] entries
      depend on b,c too) -- so leaving a site's up-down/down-up entries at
      zero when no channel happens to touch them silently corrupts the
      rotated diagonal too, not just the (unused) unrotated off-diagonal.
      Caught by test_jinteraction_random_direction_guess_gives_collinear_moment
      (isotropic exchange collapsing onto the z axis instead of the guess
      direction -- the x/y mean-field contribution was being silently
      zeroed by this).
    - get_mf_normal's cross term (compute_cross) reads dm[d2][j,i] (note
      the swapped indices) for every (i,j) where v[d][i,j] is nonzero, i.e.
      it needs the TRANSPOSE of v[d]'s nonzero pattern at the OPPOSITE
      direction d2=-d, not v[d2]'s own pattern -- so each v[d] contributes
      to two masks: its own pattern at d (used directly by get_dc_energy
      and as the rotation input for vx/vy), and its transpose at d2.
    - _rot_dm/_rot_dict (used for vx/vy) rotate whichever 2x2 spin
      sub-blocks are present as a unit (R is block-diagonal in the 2x2
      spin index, see build_rotation_matrix), so correctness requires
      each touched site-pair's full 2x2 block, not individual entries.
      _build_v/_build_density_v's own construction always populates a
      site-pair's 4 spin sub-entries together (or, for the onsite-U cross
      term specifically, only the 2 off-diagonal ones -- but those live at
      a diagonal site-pair (i,i), whose other 2 entries are already forced
      in by the always-include-the-diagonal rule above), so a plain
      per-entry union already comes out block-complete with no special
      handling needed here.

    A short-range neighbor-shell v is overwhelmingly zero -- measured on a
    98-site/196-orbital system, 0.02%-0.34% nonzero per off-diagonal
    direction key -- so the result is normally a tiny fraction of the full
    n^2 grid; see dmtk.fulldm.full_dm_batch_d_sparse and
    densitymatrix.full_dm_accumulate_sparse for what computing only these
    entries buys over the dense (n,n)@(n,n) per-direction matmul."""
    all_dirs = set(keys)
    for v in vlist:
        if v is None: continue
        for d in v:
            all_dirs.add(d)
            all_dirs.add((-d[0], -d[1], -d[2]))
    masks = {d: np.zeros((n, n), dtype=bool) for d in all_dirs}
    for v in vlist:
        if v is None: continue
        for d, m in v.items():
            nz = (m != 0)
            masks[d] |= nz               # own-direction uses (get_dc_energy, rotation input)
            d2 = (-d[0], -d[1], -d[2])
            masks[d2] |= nz.T            # cross-term uses dm[d2][j,i] for v[d][i,j] != 0
    masks[(0, 0, 0)] |= np.kron(np.eye(n // 2, dtype=bool), np.ones((2, 2), dtype=bool))
    pairs = dict()
    for d, mask in masks.items():
        rows, cols = np.nonzero(mask)
        pairs[d] = (rows.astype(np.int64), cols.astype(np.int64))
    return pairs


def _block_rotate(m, rot):
    """rot @ m @ rot^dagger, applied to every site's own 2x2 spin
    sub-block of an (n,n) matrix independently, instead of a dense
    (n,n)@(n,n) matmul against the full R=kron(I_{n/2},rot) a global
    spin rotation used to be built as: R is block-diagonal with n/2
    IDENTICAL 2x2 blocks (rotate_spin.build_rotation_matrix), so it
    never mixes different sites -- only the 2 spin components within
    each one. Two small (n/2 * 4)-cost einsum contractions reproduce
    the same result as R @ m @ R^dagger at O(n^2) instead of O(n^3).

    Module-level (not a nested closure inside _run_anisotropic_scf, which
    is where this and _rot_dict/_rot_dm used to live) so it is directly
    importable/testable -- in particular, cross-checkable against
    vjinteraction_jax._block_rotate_jax's JAX port of this exact formula,
    which cannot itself reuse this numpy implementation (it must run inside
    a jax.jit/jax.grad trace, and this module must not gain a hard jax
    dependency -- jax is an optional extra), so the two are independent
    implementations of the same math kept in sync only by a cross-check
    test (tests/scf/test_vjinteraction_jax.py) rather than by sharing code.

    m is coerced to a plain ndarray first: superscf.get_mf_bdg's output
    (reached here whenever a rotated exchange channel gets the new
    get_mf_bdg treatment on a BdG h1, see compute_mf) goes through
    superconductivity.build_nambu_matrix, which -- for a dense input --
    returns a numpy.matrix (scipy sparse's own .todense(), not
    np.asarray); numpy.matrix forbids reshaping to more than 2 dimensions
    (raises "shape too large to be a matrix" on the 4D reshape below), so
    without this it would crash the moment a rotated channel's mean field
    (not just its input density matrix) needs a second rotation-related
    reshape."""
    from scipy.sparse import issparse, kron, identity
    if issparse(m): # the same rotation as a sparse block-diagonal matrix
        R = kron(identity(m.shape[0]//2), rot, format="csr")
        return (R @ m @ R.conj().T).tocsr()
    m = np.asarray(m)
    n = m.shape[0]
    n_orb = n//2
    m4 = m.reshape(n_orb, 2, n_orb, 2)
    out = np.einsum('ab,xbyc->xayc', rot, m4, optimize=True)
    out = np.einsum('xayc,dc->xayd', out, rot.conj(), optimize=True)
    return out.reshape(n, n)


def _rot_dict(dd, R):
    """Rotate a dict of Hamiltonian-like (hopping/mean-field) matrices:
    these live in the same convention as Hamiltonian.intra, for which
    R @ m @ R^dagger is the correct transformation (as used by
    Hamiltonian.global_spin_rotation, validated by SxSx/SySy)."""
    return {k: _block_rotate(m, R) for (k, m) in dd.items()}


def _rot_dm(dd, R):
    """Rotate a dict of *density matrices*, which need a different
    (conjugate-sandwiched) transformation than _rot_dict.

    get_density_matrix's off-diagonal (spin-flip) entries are stored in
    a transposed convention relative to a Hamiltonian matrix --
    normal_term_ij (scftk/densitydensity.py) deliberately
    reads dm[j,i] rather than dm[i,j] to reconstruct a
    physically-meaningful mean field from it. For a Hermitian matrix,
    transposing is the same as complex-conjugating, so a density matrix
    in this convention is the complex conjugate of the
    "Hamiltonian-convention" matrix at the same site/bond. Naively
    rotating it with R @ m @ R^dagger (_rot_dict) therefore silently
    flips the sign of the imaginary (y) Pauli component while leaving
    the real (x, z) ones untouched -- caught by checking that a
    random-direction initial guess converges to a moment collinear with
    it (only Jinteraction is affected: SzSz/SxSx/SySy rotate the whole
    Hamiltonian and run a native SCF in the rotated frame, never
    touching a raw density matrix directly, so they never hit this).
    Conjugating before and after the standard rotation corrects for it:
    if dm_stored = conj(dm_physical), then
    dm_stored' = conj(dm_physical') = conj(R @ conj(dm_stored) @ R^dagger)."""
    return {k: np.conj(_block_rotate(np.conj(m), R)) for (k, m) in dd.items()}


def _require_collinear_loop(h1, integration):
    """Refuse collinear=True where the loop does not diagonalize H(k) spin
    by spin: an embedded cell, a Nambu or non-Hermitian Hamiltonian, the
    engines that do not diagonalize the cell, and the device"""
    from .densitydensity import refuse_embedding
    refuse_embedding(h1, "collinear=True")
    if h1.has_eh:
        raise NotImplementedError("collinear=True is not built for a "
                "Nambu (Bogoliubov-de Gennes) Hamiltonian, whose loop "
                "diagonalizes the full electron-hole matrix; drop "
                "collinear=True")
    if integration != "ed":
        raise NotImplementedError("collinear=True is only built for "
                "integration=\"ed\", which diagonalizes H(k); "
                "integration=%r takes its density matrix another way and "
                "would gain nothing. Drop collinear=True" % (integration,))
    from ..densitymatrix import _require_collinear_route
    _require_collinear_route(h1) # non-Hermitian, or on the device


def _require_spin_diagonal(dd, what):
    """Raise unless no matrix of the dictionary dd couples spin up with
    spin down, see htk.eigenvectors.require_spin_blocks"""
    from ..htk.eigenvectors import require_spin_blocks
    from .. import algebra
    for m in dd.values():
        require_spin_blocks(np.asarray(algebra.todense(m))[None], what)


def _is_dense_guess(mf, fraction=0.1):
    """True when a starting mean field given as matrices fills more than
    fraction of the entries of one of them, as the mean field of a dense
    loop that started from a random guess does. The mixing never empties
    an entry, so such a start keeps the dense storage: sparse matrices
    that hold most of their entries cost more than dense ones"""
    if mf is None or isinstance(mf, str): return False
    from scipy.sparse import issparse
    from .mfconstrains import obj2mf
    for m in obj2mf(mf).values():
        nnz = m.count_nonzero() if issparse(m) else np.count_nonzero(m)
        if nnz > fraction*m.shape[0]*m.shape[1]: return True
    return False


def _collinear_band_energy(h):
    """The sum of the levels of h below zero per k-point, as
    h.get_total_energy(nk=h.nk) gives it, from the eigenvalues of each
    spin alone: the spectrum of a collinear H(k) is the union of the two
    (htk.eigenvectors.peigvalsh_bloch_spin_blocks)"""
    from ..htk.eigenvectors import peigvalsh_bloch_spin_blocks
    from ..klist import kmesh
    ks = kmesh(h.dimensionality, nk=h.nk)
    es = peigvalsh_bloch_spin_blocks(h.get_hk_gen(), ks) # (2,nk,N)
    return np.sum(es[es < 0.])/es.shape[1]


def _record_charge(scf, h, mu, filling, lagged, T, nk, engine):
    """Record on scf the charge of the density matrix it returns, see
    convergence.record_charge: from the trace moments of the last KPM
    expansion when lagged read them, otherwise from the diagonal of
    scf.dm when every electron entry of it was computed. A per-site
    filling asks for its mean in total"""
    from .convergence import (record_charge, dm_charge, has_full_diagonal,
            mesh_size)
    from .densitydensity import electron_dimension
    nstates = electron_dimension(h)
    count = getattr(lagged, "count", None)
    if count is not None: charge, measure = count*nstates, "kpm"
    elif has_full_diagonal(scf.dm, has_eh=h.has_eh):
        charge, measure = dm_charge(scf.dm, has_eh=h.has_eh), "trace"
    else: charge, measure = None, None
    charge0 = None if mu is not None else float(np.mean(filling))*nstates
    record_charge(scf, charge, charge0, T=T,
            nkpoints=mesh_size(nk, h.dimensionality),
            measure=measure, engine=engine)


class SiteStep:
    """The step of the per-site chemical potentials from the error of the
    occupations: gain times the error. In a metal with a large
    compressibility a fixed gain overshoots at every iteration and the loop
    goes around the solution forever, and in a narrow band it crawls. So the
    gain is halved when the error points against the one before, and grows
    while it does not, as in superscf.BdGFermiLevel. An error that keeps
    changing sign at the smallest gain does not come from this step. It is the
    mean field that goes from one side of the solution to the other, since the
    Hartree shift U n of a site moves its charge by more than the change it
    came from when U is much larger than the band width. field_overshoots
    says so, and the loop then halves its mixing"""
    smallest,largest = 1./64.,8. # of the starting gain
    def __init__(self,gain):
        self.gain = gain # the starting gain, an energy
        self.factor = 1. # the gain in use, over the starting one
        self.last = None # the last error
        self.field_overshoots = False # see above
    def __call__(self,error):
        if self.last is not None:
            if np.dot(self.last,error)<0.:
                self.field_overshoots = self.factor<=self.smallest
                self.factor = max(self.smallest,0.5*self.factor)
            else: self.factor = min(self.largest,1.5*self.factor)
        self.last = np.array(error)
        return self.gain*self.factor*error
    def restart(self):
        """Start again from the first gain, after a change of the mixing"""
        self.factor,self.last,self.field_overshoots = 1.,None,False


def _run_anisotropic_scf(h1, vx, vy, vz, mf, filling, mu, mix, nk,
        tol, maxiter, T, verbose, constraints, vd=None, vz_exchange=None,
        vd_reference=None, integration="ed", scale=None, npol=None, ne=None, cores=None,
        kpm_prec=None, kpm_radius=None, callback_mf=None, collinear=False):
    """Shared SCF core for Jinteraction/VJinteraction: decouples the
    z-channel matrix `vz` directly (Hartree-Fock density-density in the
    lab/computational spin basis) and the x/y-channel matrices `vx`/`vy`
    by rotating the density matrix into the frame where that axis is the
    computational z axis, applying the same decoupling there, and rotating
    the resulting mean field back before summing all three contributions
    -- see Jinteraction's docstring for the physics. `h1` must already be
    h0.get_multicell().get_dense().

    `vd`, if given, is an additional density-density interaction matrix
    (Vinteraction's convention) added to the mean field each iteration.

    `vd_reference` is the density-density part of the interaction whether
    or not it was folded into `vz` -- also purely for `h.Vchannels`, and
    also unused by the SCF. Defaults to `vd`.

    `vz_exchange` is the EXCHANGE part of `vz` alone, before a caller
    folded a density-density matrix into it (VJinteraction does that for a
    normal-state Hamiltonian, and then passes vd=None). It is not used by
    the SCF itself -- it exists so that the converged Hamiltonian can carry
    the three exchange channels separately in `h.Vchannels`, which is what
    lets the spin-channel RPA rebuild the vertex that matches this mean
    field instead of guessing it from the single matrix `h.V`. Defaults to
    `vz`, i.e. "nothing was folded in".
    For a normal-state h1, the caller should have already folded this into
    `vz` directly instead (Hartree-Fock decoupling is linear in the
    interaction, so this is equivalent and does not need a separate
    channel) and passed vd=None. `vd` as a genuinely separate argument only
    matters for a BdG (Nambu, h1.has_eh=True) h1, where it is decoupled with
    superscf.get_mf_bdg (both normal and anomalous/pairing -- the same
    function densitydensity.get_mf's has_eh branch delegates to, so this is
    identical to how Vinteraction already handles it).

    vx/vy/vz (the exchange channels) get exactly the same get_mf_bdg
    treatment as vd for a BdG h1 -- i.e. J induces anomalous/pairing mean
    field here too, not just V/U -- via compute_mf's `_decouple` helper
    below: a Sa_i Sa_j exchange term is, in the spin-orbital basis, just
    another density-density interaction with a different sign pattern (see
    _build_v's docstring), and Wick's theorem does not care what an
    interaction physically represents, only its v matrix and the density
    matrix it acts on. For the x/y channels this means rotating the FULL
    Nambu density matrix (not just its electron sector) into the frame
    where that axis is computational z, calling get_mf_bdg there, and
    rotating the whole Nambu-sized result back -- verified correct (not
    just "does not crash") because _rot_dm/_rot_dict's block-diagonal
    per-2-index-block rotation (_block_rotate) commutes with the
    electron/anomalous sector EXTRACTION get_mf_bdg does internally: pyqula's
    Nambu convention (sctk/reorder.py) groups each site's electron pair and
    hole pair as separate, identically-transforming (up,down)-like
    2-blocks, so rotate-then-extract-electron-sector gives exactly the same
    result as the old extract-electron-sector-then-rotate order (this is
    also how rotate_spin.global_spin_rotation already handles Nambu
    Hamiltonians directly, used unmodified by SxSx/SySy) -- the anomalous
    sector comes along for free using the identical rotation.

    This is NOT the same as the Phase-3b variant tried and reverted earlier
    (embedding vz/vx/vy into Nambu form once with zero pairing and calling
    plain get_mf_normal directly on the full dm, with no sector extraction
    at all) -- see compute_mf's docstring below for
    why that one was wrong (spurious triplet pairing, non-convergence)
    whenever vd was active at the same time as vz/vx/vy, not just
    unnecessary. get_mf_bdg extracts the electron and anomalous sectors
    correctly before decoupling either one, so it does not share that bug.

    vx/vy are skipped entirely (no rotation, no get_mf_normal
    call) when they are identically zero -- e.g. VJinteraction's pure
    density-density case (J1=J2=J3=J1x=J1y=0), where _build_v returns an
    all-zero matrix for every key regardless of geometry. vz and vd (when
    given) get the same treatment: vz can be identically zero for a Nambu
    VJinteraction call with only Jx/Jy set (J1=J2=J3=J1z=0), and vd for one
    with only J's and no V/U. A zero interaction contributes exactly zero
    mean field either way, so this changes no result, only the cost of
    computing it -- see _channel_is_zero.

    integration="kpm" (see VJinteraction's docstring) reuses exactly the
    same `sparse_pairs` positions the "ed" sparse path computes below
    (_build_sparse_pairs), just evaluating them via
    kpmtk.densitymatrix_kpm._dm_kpm_from_needed's per-k Chebyshev-moment
    engine instead of full_dm_accumulate_sparse's diagonalization, and
    finding the Fermi energy (mu=None) from the trace of the previous
    iteration's recursion (kpmtk.densitymatrix_kpm.LaggedFermi) instead of
    Hamiltonian.get_fermi4filling -- so for a dense h1 it is only
    available when use_sparse_dm is (i.e. has_eh=False); requesting it for
    a dense Nambu h1 raises NotImplementedError rather than silently
    falling back to ED or misreading vd's differently-indexed Nambu basis.
    A sparse h1 goes through the sparse engine instead (sparse_kpm below,
    scftk/sparsemeanfield.py), which needs no sparse_pairs, maps the
    entries into the Nambu basis itself, and so takes a Nambu h1.

    collinear=True (see VJinteraction's docstring) hands the keyword to
    the three density-matrix routines of the "ed" loop, which then
    diagonalize each spin alone. The mean field of a density matrix with
    no entry between the spins has none either, in every channel: the
    Fock term of an x or y exchange between collinear spins is a hopping
    that keeps the spin. So only the Hamiltonian, the guess and the
    callbacks are checked, here before the loop and at every
    diagonalization (htk.eigenvectors.require_spin_blocks). At the end of
    the call the dense scf.dm and the band energy come from the levels of
    each spin as well.

    The storage of the exact loop. integration="ed" on a normal Hermitian
    h1 of dimension limits.sparse_mean_field_dimension or more keeps the
    channels, the density matrix and the mean field as csr matrices on the
    coupled pairs (sparse_ed below), with the functions of
    scftk/sparsemeanfield.py that the KPM loop uses. The dense loop walks
    all n^2 entries of every direction several times per iteration: the
    numba loops of the decoupling, the mixing and the sum with the
    hoppings. An onsite U or a short-range V and J fills a few entries
    per site. h1 and H(k) stay dense, since the diagonalization needs them
    dense. Only the storage changes:
    - the density matrix is asked at the same pairs (_build_sparse_pairs)
      from the same kernels, with sparse_output=True
      (densitymatrix.PairAccumulator), so its entries are the same bit for
      bit;
    - the mean field is added to a copy of the dense hoppings at its stored
      entries (sparsemeanfield.update_dense_hamiltonian);
    - the convergence check is the summed change over the number of sites,
      as for dense matrices (diff_mf with per_site=True), so tol means the
      same. The mean over the stored entries that the KPM loop uses is a
      different number and is not used here;
    - scf.mf is handed back dense, scf.dm is the dense matrix of the last
      Hamiltonian as before, and h.V and h.Vchannels keep the dense
      matrices of the caller.
    - without mf the random start is the one of the dense storage, drawn
      on all n^2 entries. Plain mixing only scales those entries by 1-mix
      per iteration, so the start is kept once as dense matrices with a
      number, next to the sparse mean field, and dropped when the number
      is below 1e-20 (sparsemeanfield.DenseStart). The KPM loop draws its
      random guess on the coupled pairs instead, which is another guess.
    From the same guess the two storages give the same Hamiltonian after
    10 iterations, bit for bit for U alone and to 3e-15 with V1 or J1
    (future_development/mean_field_survey.md). Three cases keep the dense
    storage at any size: a Nambu or a non-Hermitian h1, whose density
    matrix is not built on the pairs; a callback_mf of the caller, which
    was written for dense matrices; and a starting mean field that is
    itself dense (_is_dense_guess)."""
    # the unit without any hopping, as the one of the spinons before the loop
    coupling = largest_coupling(
            exchange=[vx, vy, vz if vz_exchange is None else vz_exchange],
            density=[vd if vd_reference is None else vd_reference])
    unit = energy_unit(h1, coupling) # makes an occupation an energy, for tol
    maxerror = loop_tol(tol, h1, coupling) # the threshold of the loop
    T = loop_temperature(T, unit)
    from .densitydensity import (get_dm, get_mf, get_mf_normal, mix_mf,
            diff_mf, number_of_sites, update_hamiltonian, set_hoppings,
            hamiltonian2dict, SCF, random_hermitian_guess)
    from .mfconstrains import obj2mf
    from . import mfconstrains
    # what a Hamiltonian given as mf adds to h1, before h1 is prepared
    mf = obj2mf(mf, h1)
    has_eh = h1.has_eh
    # the projection of the density matrix that no_net_moment needs, before
    # the mean field is built (mfconstrains.dm_projection). It removes the
    # net moment in every direction, so it commutes with the rotations of
    # the x and y channels and is applied once, in the lab frame. It reads
    # the onsite block of every site, which the dense and the sparse_ed
    # density matrices hold (_build_sparse_pairs) and the sparse engine
    # computes when asked
    project_dm = mfconstrains.dm_projection(h1, constraints)
    integration = keywords.canonical(integration,_INTEGRATIONS) # any case
    if integration not in _INTEGRATIONS:
        raise ValueError("unknown integration %r for the spin-spin mean "
                "field; it must be one of %s" % (integration,
                    list(_INTEGRATIONS)))
    # a sparse h1 with integration="kpm" or "ultracell" goes through the
    # sparse engine (scftk/sparsemeanfield.py): the interaction, the
    # density matrix and the mean field are sparse matrices, and a Nambu
    # h1 is taken too. sparse_engine is that storage; use_kpm and
    # use_ultracell below choose how the density matrix, the Fermi level
    # and the band energy are computed
    sparse_engine = integration in _SPARSE_ENGINE and h1.is_sparse
    sparse_kpm = sparse_engine and integration == "kpm"
    use_ultracell = integration == "ultracell"
    if use_ultracell:
        from ..ultracelltk.meanfield import get_basis
        get_basis(h1) # an ultracell supercell, Hermitian, Nambu or not
        if not h1.is_sparse:
            raise ValueError("integration=\"ultracell\" runs on the sparse "
                    "engine and needs a sparse supercell; VJinteraction "
                    "makes it sparse")
    if integration == "kpm" and has_eh and not sparse_kpm:
        raise NotImplementedError("VJinteraction's integration=\"kpm\" path "
                "only supports a normal-state (has_eh=False) Hamiltonian "
                "when it is dense -- see _run_anisotropic_scf's docstring "
                "for why the Nambu case (vd in its own reordered basis) is "
                "out of scope there; a Hamiltonian built with is_sparse=True "
                "takes the sparse engine, which supports it")
    # a non-Hermitian h1 takes the biorthogonal density matrix, which only
    # the exact-diagonalization path builds (densitymatrix.biorthogonal_dm),
    # and whose mean field is decoupled without complex conjugation
    # (densitydensity.get_mf_normal_biorthogonal)
    non_hermitian = h1.non_hermitian
    if integration == "kpm":
        from .densitydensity import require_hermitian
        require_hermitian(h1, "integration=\"kpm\"")
    if non_hermitian and has_eh:
        raise NotImplementedError("the mean field of a non-Hermitian "
                "Hamiltonian is only implemented for a normal-state "
                "(non-Nambu) one")
    if collinear: _require_collinear_loop(h1, integration)
    # from limits.sparse_mean_field_dimension on, the exact loop of a
    # normal Hermitian h1 keeps the interaction, the density matrix and the
    # mean field sparse too, on the coupled pairs, while h1 and H(k) stay
    # dense (sparse_ed). sparse_mf is that storage, whichever engine has
    # it. A callback_mf of the caller keeps the dense storage, since it
    # was written for the dense matrices of this route
    from .. import limits
    from ..embedding import Embedding
    embedded = isinstance(h1, Embedding) # a cell with no Bloch matrices,
    # which gives its own density matrix, whole
    sparse_ed = (integration == "ed" and not has_eh and not non_hermitian
            and not embedded and not h1.is_sparse and callback_mf is None
            and h1.intra.shape[0] >= limits.sparse_mean_field_dimension
            and not _is_dense_guess(mf))
    sparse_mf = sparse_engine or sparse_ed
    if sparse_mf: from . import sparsemeanfield
    # per-site (array) filling -- see the array-filling branch of f() below
    # (near densitymatrix.full_dm_accumulate_sparse_local_fermi) for the
    # implementation and its normalization convention. Two combinations are
    # explicitly out of scope, rejected here (fail before any SCF work,
    # rather than partway through the loop):
    array_filling = is_iterable(filling)
    if array_filling and has_eh:
        raise NotImplementedError("A per-site (array) filling is not "
                "supported for a BdG (Nambu, has_eh=True) Hamiltonian -- "
                "enforcing a LOCAL occupation target in the presence of "
                "anomalous/pairing correlations needs a Nambu-aware "
                "extraction of <n_i> that has not been implemented (the "
                "normal-state sparse-dm machinery this array-filling path "
                "otherwise reuses, use_sparse_dm, is itself only available "
                "when has_eh=False); use a scalar filling (or fermi=) for a "
                "BdG Hamiltonian")
    if array_filling:
        filling_arr = np.asarray(filling, dtype=np.float64)
        nsites = len(h1.geometry.r)
        if filling_arr.shape != (nsites,):
            raise ValueError("A per-site (array) filling needs exactly one "
                    "value per site of the unit cell, %d here, got an array "
                    "of shape %s" % (nsites, filling_arr.shape))
        if np.any(filling_arr < 0.) or np.any(filling_arr > 1.):
            raise ValueError("A per-site (array) filling is a fraction of "
                    "each site's 2-orbital (up+down) capacity, so every "
                    "entry must lie in [0,1], got %s" % (filling_arr,))
    else:
        filling_arr = None
    if array_filling and use_ultracell:
        raise NotImplementedError("a per-site (array) filling is not "
                "implemented for integration=\"ultracell\"; use a scalar "
                "filling or fermi=")
    if array_filling and mu is not None:
        raise NotImplementedError("A per-site (array) filling cannot be "
                "combined with an explicit fermi= -- the array-filling branch "
                "of f() below only runs when mu is None (it solves its own "
                "per-site chemical potential in place of a caller-supplied "
                "one, see full_dm_accumulate_sparse_local_fermi's "
                "docstring); with mu explicitly given, f() would instead "
                "take the plain (non-array-aware) branch, which never sets "
                "scf.local_occupation, crashing the outer loop's occ_err "
                "check on the very first iteration. Leave fermi=None (the "
                "default) for a per-site filling target")
    h1.nk = nk
    h1.temperature = T # the smearing observables read it at
    h1.filling = h1.filling_nk = None # set after the loop at a held filling
    h1.simplex_filling = None # no simplex weights here
    h1.loop_terms = None # nor what a sum of loops left in the start
    h1.holds_filling = None # set after the loop too
    h1.integration = integration # how the density matrix is summed
    # union of the three exchange channels' bond directions (+ vd's, if
    # given): in general the neighbor-shell hopping-dict builder could
    # prune a channel's key set differently depending on which of its J's
    # (or V's) are zero, so the lab-frame density matrix must be requested
    # at the union, not just vz's keys
    v_dirs = {d: None for d in (set(vz) | set(vx) | set(vy) |
            (set(vd) if vd is not None else set()))}
    # the x/y rotations are fixed for the whole SCF loop, so build the small
    # 2x2 spin rotation matrices once via build_rotation_matrix instead of
    # paying a fresh matrix exponential on every one of the many
    # _rotate_dict/_rotate_dm calls compute_mf makes each iteration; the
    # backward rotation is just the forward matrix's dagger (R(-angle) =
    # R(angle)^dagger), so only Rx/Ry need to be built.
    # build_rotation_matrix(1,...) returns exactly the small 2x2 spin
    # rotation with no reshaping needed (kron with a 1x1 identity is a
    # no-op) -- the full (2n_orb)x(2n_orb) kron'd matrix this used to build
    # is never actually needed: see _block_rotate for why applying it is an
    # O(n_orb^2) per-site contraction with this small matrix, not an
    # O(n_orb^3) dense matmul against the big one.
    vx_active = not _channel_is_zero(vx)
    vy_active = not _channel_is_zero(vy)
    vz_active = not _channel_is_zero(vz)
    vd_active = vd is not None and not _channel_is_zero(vd)
    # the channels as the loop decouples them: the matrices of the caller,
    # or their sparse copies when only the storage of the loop is sparse
    lz, lx, ly, ld = vz, vx, vy, vd
    if sparse_ed:
        lz, lx, ly = [sparsemeanfield.as_sparse(v) for v in (vz, vx, vy)]
        if vd is not None: ld = sparsemeanfield.as_sparse(vd)
    Rx = Ry = Rxd = Ryd = None
    if vx_active or vy_active:
        from ..rotate_spin import build_rotation_matrix
        # daggers precomputed once here (rather than inside _rot_dict/_rot_dm,
        # which previously recomputed R.conj().T -- once for the forward
        # rotation, again explicitly at each of that channel's two call
        # sites in compute_mf/the total-energy tail -- on every one of the
        # maxiter SCF iterations for a rotation that never changes)
        if vx_active:
            Rx = build_rotation_matrix(1, **_AXIS_ROTATION["x"]); Rxd = Rx.conj().T
        if vy_active:
            Ry = build_rotation_matrix(1, **_AXIS_ROTATION["y"]); Ryd = Ry.conj().T

    # sparse density-matrix path: only compute the (row,col) entries that
    # normal_term_ii/jj/ij/ji actually read, instead of the full (n,n)
    # matrix per direction (see _build_sparse_pairs/full_dm_accumulate_sparse).
    # has_eh=False only: vd's Nambu-basis interaction matrix lives in the
    # reordered Nambu convention (sctk/reorder.py), not the plain
    # spin-orbital one _build_sparse_pairs assumes, so the Nambu case keeps
    # the existing dense get_dm call below rather than risk misreading that
    # reordering here -- a possible follow-up, not attempted in this pass.
    # An embedded cell takes that call too.
    use_sparse_dm = not has_eh and not sparse_engine and not embedded
    if use_sparse_dm:
        n_dm = vz[(0, 0, 0)].shape[0]
        sparse_pairs = _build_sparse_pairs(
                [vz, vx, vy] + ([vd] if vd is not None else []), v_dirs, n_dm)

    # per-site (array) filling state: `lam` (the per-site Lagrange
    # multiplier/local chemical potential) is warm-started at zero and
    # co-converged with `mf` across the SAME outer SCF loop below, one
    # cheap proportional update per outer iteration rather than a fresh
    # fsolve-to-tolerance every time -- see
    # densitymatrix.full_dm_accumulate_sparse_local_fermi's docstring for
    # why (each candidate lam needs a fresh diagonalization, unlike a
    # scalar Fermi shift). A one-element list, not a plain variable, purely
    # so f() below can mutate it in place as a closure cell (nonlocal would
    # also work but this matches this module's existing style of mutable
    # closure state, e.g. `outd` in densitymatrix._accumulate_dm_batch).
    lam_state = [np.zeros(len(h1.geometry.r))] if array_filling else [None]
    lam_step = SiteStep(mix*unit) if array_filling else None

    def _get_dm(h, shell=None):
        if use_sparse_dm:
            from ..densitymatrix import full_dm_accumulate_sparse
            delta = T if T != 0. else 1e-15 # see densitymatrix.full_dm's own T==0 guard
            return full_dm_accumulate_sparse(h, sparse_pairs, nk=nk,
                    delta=delta, collinear=collinear,
                    sparse_output=sparse_ed)
        return get_dm(h, v_dirs, nk=nk, T=T, integration="ed", shell=shell)

    # KPM density-matrix path (integration="kpm", only reached when
    # use_sparse_dm is True -- see the NotImplementedError check above):
    # same `sparse_pairs` positions as the ED sparse path, evaluated
    # through kpmtk.densitymatrix_kpm's per-k Chebyshev-moment engine
    # instead of diagonalizing H(k) -- see VJinteraction's docstring.
    use_kpm = integration == "kpm"
    # h1 keeps whatever is_sparse it was built with when integration="kpm"
    # (see VJinteraction's docstring) -- keep_sparse gates the per-iteration
    # re-sparsification below that stops the mean-field update from
    # silently densifying it again.
    keep_sparse = sparse_engine
    if sparse_engine: # the entries every channel reads, computed once
        from scipy.sparse import csr_matrix
        n_dm = h1.intra.shape[0]
        channels = [v for (v, active) in [(vz, vz_active), (vx, vx_active),
                (vy, vy_active), (vd, vd_active)] if active]
        # on whole 2x2 blocks when a channel is decoupled in a rotated
        # frame (see needed_entries)
        sparse_needed = sparsemeanfield.needed_entries(channels, n_dm,
                has_eh=has_eh, blocks=vx_active or vy_active,
                onsite_blocks=project_dm is not None)
        if array_filling: # the per-site occupation reads every diagonal
            r0, c0 = sparse_needed.get((0, 0, 0), (np.zeros(0, int),)*2)
            key = np.unique(np.concatenate([r0*n_dm + c0,
                    np.arange(n_dm)*(n_dm + 1)]))
            sparse_needed[(0, 0, 0)] = (key//n_dm, key % n_dm)
        if use_ultracell and has_eh: # the charge of the paired state,
            # superscf.get_charge_bdg, reads every electron diagonal
            r0, c0 = sparse_needed.get((0, 0, 0), (np.zeros(0, int),)*2)
            e = np.arange(n_dm)[np.arange(n_dm) % 4 < 2] # 4i and 4i+1
            key = np.unique(np.concatenate([r0*n_dm + c0, e*(n_dm + 1)]))
            sparse_needed[(0, 0, 0)] = (key//n_dm, key % n_dm)

        def _pad_dm(dm):
            """An empty matrix in every direction the mean field asks for
            and its opposite, where no entry was needed"""
            for d in list(v_dirs) + [tuple(-x for x in d) for d in v_dirs]:
                if d not in dm:
                    dm[d] = csr_matrix((n_dm, n_dm), dtype=np.complex128)
            return dm
    if use_ultracell: # the folded Bloch states, see ultracelltk.meanfield
        from ..ultracelltk.meanfield import SparseBackend
        ultracell = SparseBackend(nk=nk, T=T)
    if use_kpm:
        from ..kpmtk.densitymatrix_kpm import (DEFAULT_NPOL, LaggedFermi,
                _dm_kpm_from_needed, get_total_energy_kpm)
        if npol is None: npol = DEFAULT_NPOL # same default as get_dm_kpm
        from ..kpmtk.truncation import check_radius
        kpm_radius = check_radius(kpm_radius)
        # the Fermi level from the trace of the previous iteration's
        # recursion, see LaggedFermi; at T, because _get_dm_kpm builds the
        # density matrix with the Fermi-Dirac weight at this same T
        # with a per-site filling, the uniform part, the total count, is
        # the scalar search's at mean(filling), as in the ED branch
        lagged = None if mu is not None else LaggedFermi(
                float(np.mean(filling_arr)) if array_filling else filling, nk=nk,
                scale=scale, npol=npol, ne=ne, cores=cores, T=T,
                kpm_prec=kpm_prec, radius=kpm_radius)
        if sparse_kpm:
            from ..kpmtk.densitymatrix_kpm import (get_dm_kpm_sparse,
                    get_band_energy_kpm)

            def _get_dm_kpm(h, trace=False, slope=False): # see the dense
                # one below
                out = get_dm_kpm_sparse(h, sparse_needed, nk=nk,
                        scale=scale, npol=npol, ne=ne, cores=cores, T=T,
                        kpm_prec=kpm_prec, trace=trace, radius=kpm_radius,
                        slope=slope)
                for dm in (out[:2] if slope else
                        ((out[0],) if trace else (out,))): _pad_dm(dm)
                return out

        def _get_dm_kpm_dense(h, trace=False, slope=False):
            # scale=scale (the outer, possibly-None user override) is
            # estimated here on the shifted h, the one expanded, and the
            # trace that moves the Fermi level of the next iteration
            # (LaggedFermi) comes from this same expansion. The exact
            # search of the first iteration (and of every Nambu one) is
            # taken on h before the shift, with its own estimate, which is
            # deliberately not reused here: shifting can move the bandwidth
            # estimate by a near-2x factor (measured: 2.31 -> 4.09 on a
            # simple 1-site/spin chain), enough to push the pre-shift scale
            # below the post-shift spectrum's actual extent, and reusing it
            # was tried and made the Chebyshev recursion diverge to NaN
            # within one SCF iteration.
            out = _dm_kpm_from_needed(h, sparse_pairs, nk=nk, scale=scale,
                    npol=npol, ne=ne, cores=cores, T=T, kpm_prec=kpm_prec,
                    trace=trace, radius=kpm_radius, slope=slope)
            for dm in (out[:2] if slope else ((out[0],) if trace else (out,))):
                for d in v_dirs: # every requested direction must have a
                    if d not in dm: # key, even one with no needed entries
                        dm[d] = np.zeros((n_dm, n_dm), dtype=np.complex128)
            return out
        if not sparse_kpm: _get_dm_kpm = _get_dm_kpm_dense

    # _block_rotate/_rot_dict/_rot_dm used to be nested closures defined
    # right here -- now module-level (see their definitions above, right
    # before _run_anisotropic_scf), unchanged in behavior since none of
    # them closed over anything from this function's scope.
    # the caller's own callback_mf (see VJinteraction) acts on the mean
    # field computed from the density matrix only, after the constraints,
    # and not on the mixed one, so it need not be a projection
    callback_new = callback_mf
    callback_mf = _callback_mf_constrains(h1, constraints)

    # a Bogoliubov-de Gennes h1 at a filling, with exact diagonalization:
    # the Fermi level is found on the charge of the paired state, as an
    # offset from the one of the normal state that is converged in the
    # loop below together with the mean field, the same as in
    # densitydensity.densitydensity (superscf.BdGFermiLevel). The KPM
    # engine keeps the normal-state level (kpmtk LaggedFermi)
    bdg_fermi = None
    fermi_offset = [0.] # its unknown, a closure cell like lam_state
    if has_eh and mu is None and not use_kpm:
        from .superscf import BdGFermiLevel
        if use_ultracell: # the electrons in their own folded basis, and
            # kappa from the levels of their lattice-periodic part, see
            # ultracelltk.meanfield.SparseBackend.normal_fermi
            bdg_fermi = BdGFermiLevel(h1, filling, ultracell.normal_fermi,
                    compressibility=lambda hh:
                    ultracell.normal_compressibility(hh, filling))
        else:
            # the start holds a fraction of a state, and the search of the
            # compressibility rounds, see spectrum.bdg_start
            from ..spectrum import bdg_start, normal_fermi4filling
            search = lambda hh, f: normal_fermi4filling(hh, f, nk=hh.nk, T=T)
            bdg_fermi = BdGFermiLevel(h1, filling, search, T=T,
                    start=lambda hh, f: bdg_start(hh, f, nk=hh.nk, T=T))
        bdg_fermi.unit = unit # the same one

    def callback_h(hh):
        if mu is None:
            # T, because the density matrix is built with the Fermi-Dirac
            # weight at this same T -- see the identical comment in
            # densitydensity.densitydensity's own callback_h
            # a fractional charge, as densitydensity's callback_h holds it
            fermi = hh.get_fermi4filling(filling, nk=hh.nk, T=T,
                    fractional=True)
            hh.fermi = fermi
            hh.shift_fermi(-fermi)
        else:
            hh.shift_fermi(-mu)
        return hh

    hop0 = hamiltonian2dict(h1)
    if collinear: _require_spin_diagonal(hop0, "the Hamiltonian")
    h0_ref = h1.copy() # reference Hamiltonian before the mean field is added
                        # (sparse-backed when keep_sparse is, like h1 itself)

    def _decouple(v, dm):
        """Wick-decouple one exchange (or density-density) channel's
        interaction matrix `v` against a density matrix `dm` -- delegates to
        densitydensity.get_mf's own has_eh dispatch (get_mf_bdg for a BdG
        h1, get_mf_normal otherwise) rather than re-implementing that
        two-way branch locally, so a future change to that dispatch (e.g. a
        new has_eh-dependent kwarg) only needs updating in one place. See
        compute_mf's docstring for why vz/vx/vy (and, below, vd) now all go
        through this."""
        if sparse_mf: return sparsemeanfield.get_mf(v, dm, has_eh=has_eh)
        return get_mf(v, dm, has_eh=has_eh, non_hermitian=non_hermitian)

    def compute_mf(dm_lab):
        """vz/vx/vy are decoupled exactly like vd (get_mf_bdg, full
        normal+anomalous treatment) rather than get_mf_normal on an
        extracted electron-sector-only density matrix -- so J now induces
        anomalous/pairing mean field on a BdG Hamiltonian too, not just V/U;
        see _run_anisotropic_scf's docstring for the physics and why this
        is NOT the same as the Phase-3b variant tried and reverted earlier
        (that one called get_mf_normal, which has no notion of Nambu
        structure, directly on the full dm with no sector extraction at
        all -- wrong. get_mf_bdg extracts the electron and anomalous
        sectors internally, decouples each correctly, and reassembles, the
        same as vd already did -- generalizing that, not bypassing it).

        For the x/y channels, `dm_lab` (or vd's own dm_lab, unrotated) is
        rotated and the RESULT is rotated back as a whole Nambu-sized
        matrix, not just its electron sector: _rot_dm/_rot_dict apply the
        same small 2x2 spin rotation independently to every 2-index block
        of the matrix (_block_rotate), and pyqula's Nambu convention groups
        each site's electron pair and hole pair as separate such blocks
        (see _run_anisotropic_scf's docstring) -- so rotating the full
        matrix and then extracting a sector (as get_mf_bdg does internally)
        gives exactly the same electron-sector contribution as the old
        extract-then-rotate order, plus the new anomalous one for free."""
        if project_dm is not None: dm_lab = project_dm(dm_lab)
        if vz_active:
            mf = _decouple(lz, dm_lab)
        else: # vz identically zero -- skip the O(n^2) pass, same reasoning
              # as vx_active/vy_active (see _channel_is_zero)
            zero = dm_lab[(0, 0, 0)]*0.0
            mf = {d: zero.copy() for d in lz}
        if vx_active:
            dm_x = _rot_dm(dm_lab, Rx) # dm needs the conjugated rotation
            mf_x = _rot_dict(_decouple(lx, dm_x), Rxd) # mf does not
            mf = (MultiHopping(mf) + MultiHopping(mf_x)).get_dict()
        if vy_active:
            dm_y = _rot_dm(dm_lab, Ry)
            mf_y = _rot_dict(_decouple(ly, dm_y), Ryd)
            mf = (MultiHopping(mf) + MultiHopping(mf_y)).get_dict()
        if vd_active: # density-density: full normal+anomalous treatment
            mf_d = _decouple(ld, dm_lab) # vd is only ever given for has_eh=True h1
            mf = (MultiHopping(mf) + MultiHopping(mf_d)).get_dict()
        return mf

    def f(mf, start=None):
        # start: the dense random start of a sparse_ed loop, added to the
        # hoppings next to the sparse mean field (sparsemeanfield.DenseStart)
        # Shallow copy, not h1.copy() (== deepcopy) -- see the same change in
        # scftk/densitydensity.py's generic_densitydensity for the reasoning:
        # set_hoppings below goes through multicell.set_dictionary, which
        # rebinds h.intra/h.hopping to freshly copied matrices, so nothing
        # deep-copied here survives. `data` gets its own dict; every other
        # attribute (including is_sparse, which set_dictionary deliberately
        # does not touch) is inherited exactly as before. Each iteration
        # still yields a distinct Hamiltonian object.
        from copy import copy as _shallowcopy
        h = _shallowcopy(h1)
        h.data = dict(h1.data)
        if sparse_ed: # the stored entries, added to a dense copy
            hop = sparsemeanfield.update_dense_hamiltonian(hop0, mf)
            if start is not None: start.add_to(hop)
        else: hop = update_hamiltonian(hop0, mf)
        if keep_sparse:
            # update_hamiltonian adds the (always dense, see get_mf_normal)
            # mean field mf on top of h1's own (sparse) hoppings; scipy's
            # sparse+dense addition returns a dense numpy.matrix, which
            # set_hoppings would otherwise install straight into h.intra/
            # h.hopping[i].m -- silently densifying h despite h.is_sparse
            # staying (now incorrectly) True, since set_dictionary never
            # touches that flag. Re-sparsifying here keeps h genuinely
            # sparse-backed for every downstream KPM call on it.
            from scipy.sparse import csr_matrix
            hop = {d: csr_matrix(m) for d, m in hop.items()}
        set_hoppings(h, hop)
        local_occ = None # only set (and only exposed on scf) for array_filling
        if use_kpm:
            # never diagonalize H(k): the Fermi energy (mu=None) comes from
            # the Chebyshev-moment DOS integral of the previous iteration's
            # recursion (LaggedFermi), and the density matrix from
            # _get_dm_kpm's per-k Chebyshev recursion -- see
            # VJinteraction's docstring
            if lagged is not None:
                # per-site filling: the site-resolved lam of the previous
                # iteration as a per-site shift, the uniform part from the
                # lagged Fermi level, and the same proportional step on lam
                # as the ED branch below, with the occupation read off the
                # diagonal of the KPM density matrix
                if array_filling:
                    lam_used = lam_state[0]
                    h.shift_fermi(-lam_used)
                h = lagged.shift(h)
                mu_used = lagged.mu
                if lagged.wants_trace(h): # and the first order step that
                    # undoes the lag, or one more recursion at the Fermi
                    # level of h, see densitydensity_kpm
                    dm_lab, slope, trace = _get_dm_kpm(h, trace=True,
                            slope=True)
                    lagged.update(h, trace)
                    dm_lab = lagged.hold(h, dm_lab, slope)
                    if kpm_charge_error()>maxerror:
                        h = lagged.move(h)
                        dm_lab, slope, trace = _get_dm_kpm(h, trace=True,
                                slope=True)
                        lagged.update(h, trace)
                        dm_lab = lagged.hold(h, dm_lab, slope)
                    mu_used = h.fermi # the level of this density matrix
                else:
                    dm_lab = _get_dm_kpm(h)
                    lagged.update(h, None)
                if array_filling:
                    from scipy.sparse import issparse
                    m0 = dm_lab[(0, 0, 0)]
                    diag = np.real(m0.diagonal() if issparse(m0)
                            else np.diag(m0))
                    occ = (diag[0::2] + diag[1::2])/2.0
                    h.fermi = lam_used + mu_used # per-site, as in ED
                    lam_state[0] = lam_used + lam_step(_site_resolved(
                            filling_arr - occ))
                    local_occ = occ
            else:
                h.shift_fermi(-mu)
                dm_lab = _get_dm_kpm(h)
        elif use_ultracell:
            # one diagonalization of the ultracell per kpoint gives both the
            # Fermi level and the density matrix, as
            # full_dm_accumulate_sparse_with_fermi does for "ed" below
            if has_eh:
                # a Nambu shift is -mu on the electrons and +mu on the
                # holes, not a rigid one, so h is shifted first and then
                # solved; the Fermi level is that of the paired state, as
                # in the bdg_fermi branch below, and the shell of a
                # gapless state is filled in part too, on the ultracell
                # levels (ultracelltk.meanfield.SparseBackend.fill_shell)
                if mu is None: h = bdg_fermi.shift(h, fermi_offset[0])
                else: h.shift_fermi(-mu)
                dm_lab = ultracell.dm(h, sparse_needed,
                        shell=bdg_fermi.shell if mu is None else None)
                if mu is None:
                    fermi_offset[0] = bdg_fermi.step(fermi_offset[0], dm_lab)
            elif mu is None:
                dm_lab, fermi = ultracell.dm_with_fermi(h, sparse_needed,
                        filling)
                h.fermi = fermi
                h.shift_fermi(-fermi) # the eigenvectors are unaffected
            else:
                h.shift_fermi(-mu)
                dm_lab = ultracell.dm(h, sparse_needed)
            _pad_dm(dm_lab)
        elif use_sparse_dm and mu is None and array_filling:
            # per-site filling: no scalar Fermi shift trick available (see
            # densitymatrix.full_dm_accumulate_sparse_local_fermi's
            # docstring) -- one diagonalization at the WARM-STARTED lam
            # from the previous outer SCF iteration (lam_state[0], zero on
            # the very first call), then a cheap proportional update for
            # the NEXT outer iteration to use. `h`/`dm_lab` below are
            # shifted/computed with the PRE-update lam (lam_used), so they
            # stay mutually consistent -- exactly mirroring how the scalar
            # branch's `h`/`dm_lab` are both derived from the same `fermi`.
            #
            # Step size: reuses `mix` (already an SCF-wide knob, no new
            # kwarg needed) as the proportional gain,
            # lam_i += mix*unit*(filling_i - occ_i), with unit the largest
            # hopping, which makes it an energy, as the starting gain, then
            # adapted to the signs of the error (SiteStep). This is a Jacobian-free,
            # diagonal (site-decoupled) fixed-point update, not a Newton
            # step -- deliberately: a finite-difference Newton update would
            # need ~n_sites+1 diagonalizations per outer iteration just for
            # lam (see full_dm_accumulate_sparse_local_fermi's docstring),
            # multiplying the whole SCF loop's cost by that factor. Using
            # the same `mix` that already stably mixes `mf` each iteration
            # is a reasonable, documented default (comparable order of
            # magnitude: both are O(0.1-0.3) proportional gains acting on
            # an O(0.1-1) residual once per outer iteration) rather than a
            # tuned optimum -- a genuinely badly-conditioned local
            # compressibility (e.g. a near-flat band pinned exactly at the
            # target filling) could still need a smaller `mix`/more outer
            # iterations to converge, same as it would for `mf` itself.
            from ..densitymatrix import full_dm_accumulate_sparse_local_fermi
            delta = T if T != 0. else 1e-15 # see densitymatrix.full_dm's own T==0 guard
            #
            # Only the site-resolved (mean-free) part of lam is stepped
            # this way. Its uniform part, the total electron count, is set
            # exactly inside full_dm_accumulate_sparse_local_fermi by the
            # scalar path's own Fermi search (returned as mu): a fixed-gain
            # step on the total count overshoots a partially filled k-shell
            # forever near T=0 and crawls inside a gap at finite T.
            lam_used = lam_state[0] # mean-free, see the step below
            dm_lab, occ, mu_used = full_dm_accumulate_sparse_local_fermi(
                    h, sparse_pairs, filling_arr, lam_used, nk=nk, delta=delta,
                    collinear=collinear, sparse_output=sparse_ed)
            lam_total = lam_used + mu_used
            h.fermi = lam_total # per-site array -- see Hamiltonian.shift_fermi
            h.shift_fermi(-lam_total) # matches the shift dm_lab was computed at
            res = _site_resolved(filling_arr - occ)
            lam_state[0] = lam_used + lam_step(res) # warm start for next call
            local_occ = occ
        elif use_sparse_dm and mu is None:
            # combined: diagonalize the unshifted h once, deriving both the
            # Fermi energy and the density matrix from the same
            # eigenvectors, instead of callback_h's get_fermi4filling
            # paying for an independent diagonalization sweep first -- see
            # densitymatrix.full_dm_accumulate_sparse_with_fermi's docstring
            from ..densitymatrix import full_dm_accumulate_sparse_with_fermi
            delta = T if T != 0. else 1e-15 # see densitymatrix.full_dm's own T==0 guard
            dm_lab, fermi = full_dm_accumulate_sparse_with_fermi(
                    h, sparse_pairs, filling, nk=nk, delta=delta,
                    collinear=collinear, sparse_output=sparse_ed)
            h.fermi = fermi
            h.shift_fermi(-fermi) # cheap (adds a constant to the diagonal);
                                   # the eigenvectors above are unaffected by it
        elif bdg_fermi is not None:
            h = bdg_fermi.shift(h, fermi_offset[0])
            # the shell of a gapless state is filled in part, see
            # superscf.ShellFilling
            dm_lab = _get_dm(h, shell=bdg_fermi.shell)
            # the offset of the next call, as lam_state above
            fermi_offset[0] = bdg_fermi.step(fermi_offset[0], dm_lab)
        else:
            h = callback_h(h)
            dm_lab = _get_dm(h)
        mfnew = compute_mf(dm_lab)
        if callback_mf is not None: mfnew = callback_mf(mfnew)
        if callback_new is not None: mfnew = callback_new(mfnew)
        scf = SCF()
        scf.hamiltonian = h
        # z-channel matrix only (for a normal-state VJinteraction this
        # already includes the folded-in density-density vd, but never the
        # x/y channels, and never vd separately for a Nambu VJinteraction --
        # unlike Vinteraction/SzSz/SxSx/SySy, there is no single matrix
        # that fully captures this multi-channel interaction, so callers
        # relying on h.V alone should not assume it represents the whole
        # exchange+density-density mix). Vchannels below is what does.
        scf.hamiltonian.V = vz
        # ... and the three exchange channels separately, which h.V alone
        # cannot express (it is one matrix). The spin-channel RPA needs
        # them to build a vertex that matches this mean field: an isotropic
        # J and an anisotropic Jz leave the SAME z-channel matrix in h.V,
        # so anything reading only that has to either guess isotropy or
        # refuse. See chitk.spinchi._full_spin_U
        scf.hamiltonian.Vchannels = {"x": vx, "y": vy,
                "z": vz if vz_exchange is None else vz_exchange,
                "d": vd if vd_reference is None else vd_reference}
        scf.hamiltonian0 = h0_ref
        scf.mf = mfnew
        scf.dm = dm_lab
        scf.v = vz # see scf.hamiltonian.V above for what this does/doesn't capture
        scf.tol = maxerror
        scf.energy_unit = unit # see convergence.charge_tol
        if local_occ is not None:
            # per-site diagnostics for the array-filling path: the per-site
            # occupation <n_i> (fraction of that site's 2-orbital capacity,
            # same convention as `filling`) actually reached this call, and
            # the per-site Lagrange multiplier/local chemical potential
            # lam_i that produced it (also on scf.hamiltonian.fermi, mirroring
            # how the scalar path's converged Fermi energy ends up on
            # h.fermi) -- so a caller (e.g. the future SpinonHamiltonian)
            # can read back the converged per-site constraint diagnostics.
            scf.local_occupation = local_occ
            scf.lam = h.fermi
        return scf

    dense_start = None # the random start of a sparse_ed loop, see below
    if mf is None:
        # seed over v_dirs (the vz/vx/vy key union), not just vz's own keys:
        # a channel with only its own neighbor shells (e.g. J1x nonzero,
        # J1z=J2z=J3z=0) can have bond-direction keys absent from vz, and
        # a random start has to leave no channel at zero.
        #
        # random_hermitian_guess (densitydensity.py) is reused here rather
        # than a separate inline copy so a future fix to this
        # safety-critical invariant (see its own docstring for why: a
        # non-Hermitian guess is harmless for "ed" but blows up
        # integration="kpm"'s Chebyshev recursion) automatically applies
        # to both -- this call site's own scale=1e-1 predates that helper
        # existing at all, kept as-is rather than switched to the helper's
        # own 1.0 default.
        if sparse_engine: # on the pairs of sites some channel couples
            from ..multihopping import MultiHopping as _MH
            union = sum([_MH({d: abs(m) for (d, m) in v.items()})
                for v in [vz, vx, vy] + ([vd] if vd is not None else [])],
                _MH({(0, 0, 0): abs(vz[(0, 0, 0)])*0.}))
            mf = sparsemeanfield.random_guess(union.get_dict(), h1,
                scale=1e-1*unit)
        else: mf = random_hermitian_guess(v_dirs, h1.intra.shape,
                scale=1e-1*unit)
        if collinear: # the same random numbers, with no spin-flip entry
            for m in mf.values(): m[0::2, 1::2] = m[1::2, 0::2] = 0.
        if sparse_ed:
            # the same dense start as the dense storage, kept apart from
            # the sparse mean field, which starts empty: plain mixing only
            # scales the start down (sparsemeanfield.DenseStart)
            from scipy.sparse import csr_matrix
            dense_start = sparsemeanfield.DenseStart(mf)
            mf = {d: csr_matrix(m.shape, dtype=np.complex128)
                    for (d, m) in mf.items()}
    else:
        if isinstance(mf, str):
            from ..meanfield import guess
            mf = guess(h0_ref, mode=mf, coupling=coupling)
        mf = obj2mf(mf) # the matrix of a named guess
        if collinear: _require_spin_diagonal(mf, "the initial guess mf")
        # a dense start would keep the sparse loop dense, and its
        # convergence check would read a dense matrix (as_sparse)
        if sparse_mf: mf = sparsemeanfield.as_sparse(mf)

    ite = 0
    nsites_check = number_of_sites(h1) # the check is per site
    from .densitydensity import electron_dimension
    nstates = electron_dimension(h1) # electron states per cell

    def kpm_charge_error():
        """|N-N0| per cell of the last KPM density matrix, from the trace
        of its expansion, times unit, an energy for tol"""
        return lagged.error*nstates*unit

    def paired_residual():
        """The step of the offset of the paired chemical potential and
        |N-N0| itself, held to tol together (BdGFermiLevel.charge_miss)"""
        return max(bdg_fermi.residual, bdg_fermi.charge_miss(maxerror))
    kpm_lagged = use_kpm and lagged is not None
    if kpm_lagged:
        from .densitydensity_kpm import (kpm_single, kpm_charge_stop,
                KPM_CHARGE_PATIENCE)
        single = kpm_single(kpm_prec)
    misses = 0 # KPM stops with the field at rest and the charge off
    while True:
        scf = f(mf, dense_start)
        mfnew = scf.mf
        # sparse_ed only changes the storage, so its tol stays the summed
        # change per site of the dense matrices (diff_mf, per_site)
        diff = diff_mf(mfnew, mf, nsites_check, per_site=sparse_ed)
        if dense_start is not None: # the dense start is in the iterate
            diff += dense_start.diff_correction(mfnew, mf)/nsites_check
        if array_filling:
            # fold the per-site occupation residual into the same
            # convergence check as mf's own diff -- a converged-looking mf
            # with lam still off would silently return a Hamiltonian whose
            # local occupations do not match `filling`, exactly the failure
            # mode this array-filling path exists to prevent. Reuses
            # `maxerror` (no separate tolerance kwarg) for both, same as mf,
            # an occupation times the largest hopping being an energy.
            #
            # Only the site-resolved part is compared: the total count is
            # the scalar Fermi search's, which rounds mean(filling) to a
            # whole number of k-states exactly as a scalar filling does, so
            # an incommensurate target would otherwise never converge
            occ_err = unit*np.max(np.abs(_site_resolved(
                    filling_arr - scf.local_occupation)))
            diff = max(diff, occ_err)
            # see SiteStep. An occupation held to tol only alternates in sign
            # by its rounding, as in a symmetric state at half filling
            if lam_step.field_overshoots and occ_err >= maxerror:
                mix = mix/2.
                lam_step.restart()
        if use_kpm and lagged is not None:
            # the charge error of the lagged Fermi level, its filling error
            # times the number of states, held to tol in total as in
            # densitydensity_kpm (see LaggedFermi)
            if diff >= maxerror: misses = 0 # the field moves again
            elif single and kpm_charge_error() >= maxerror: # the field at
                # rest and, in single precision,
                misses += 1 # the charge off, in a row (KPM_CHARGE_PATIENCE)
                if misses >= KPM_CHARGE_PATIENCE:
                    kpm_charge_stop(scf, ite, kpm_charge_error(), single)
                    break
            diff = max(diff, kpm_charge_error())
        if bdg_fermi is not None: # the charge of the paired state
            diff = max(diff, paired_residual())
        mf = mix_mf(mfnew, mf, mix=mix)
        if callback_mf is not None: mf = callback_mf(mf)
        if dense_start is not None: # scaled by 1-mix, and constrained
            dense_start.mix(mix, callback_mf)
            if not dense_start.alive(): dense_start = None
        if verbose > 0: print("ERROR in the SCF cycle", ite, diff)
        if diff < maxerror:
            scf = f(mfnew) # last iteration, with the unmixed mean field
            if array_filling:
                # BUG (found post-hoc, fixed here): f()'s array-filling
                # branch mutates lam_state[0] as a side effect on EVERY
                # call, including this "last iteration" re-call -- so the
                # scf just built above was computed at a lam that is one
                # more (small) proportional step past the lam whose
                # occupation was actually checked against maxerror just
                # above (occ_err, folded into `diff`). For the mf-only
                # case re-evaluating at mfnew instead of the mixed mf is
                # safe by continuity (mfnew varies smoothly with mf near a
                # fixed point). Per-site occupation vs lam is NOT smooth in
                # general on a finite k-mesh with the default near-zero
                # smearing (T~1e-7): a single k-point eigenvalue crossing
                # zero as lam varies flips that state's occupation
                # contribution discontinuously, by O(1/(nk*n_orb)) --
                # confirmed empirically (a lam change of 2e-8 producing a
                # 0.038 jump in occupation on a small test system sitting
                # exactly at such a crossing). So, unlike the mf-only case,
                # this re-evaluated scf's OWN occupation must be checked
                # before trusting it -- silently trusting continuity here
                # is exactly what let scf.converged=True ship with
                # scf.local_occupation up to ~0.04 off target in ~5% of
                # random-seed runs before this fix.
                final_err = unit*np.max(np.abs(_site_resolved(
                        filling_arr - scf.local_occupation)))
                if final_err < maxerror:
                    scf.converged = True
                    break
                # else: this re-evaluation landed across a level crossing
                # and is no longer actually converged -- do NOT report
                # scf.converged=True. Fall through without breaking: mf and
                # lam_state[0] both already advanced (via the f() calls
                # above), so this is exactly equivalent to just continuing
                # the outer fixed-point loop for another iteration from
                # here, bounded by the same maxiter check below as always.
            elif bdg_fermi is not None:
                # the last call moved the offset one more step, so its
                # charge is checked again, as for the array filling above
                if paired_residual() < maxerror:
                    scf.converged = True
                    break
            else:
                # the KPM density matrix of the unmixed mean field took the
                # Fermi level of the previous Hamiltonian; one more step on
                # the same mean field takes that of this one, and a charge
                # that still misses tol makes the loop go on, as in
                # densitydensity_kpm.generic_densitydensity_kpm
                if kpm_lagged and kpm_charge_error() > maxerror:
                    scf = f(mfnew)
                if not kpm_lagged or kpm_charge_error() < maxerror:
                    scf.converged = True
                    break
                misses += 1
                if misses >= KPM_CHARGE_PATIENCE:
                    kpm_charge_stop(scf, ite, diff, single)
                    break
        if maxiter is not None and ite >= maxiter:
            scf.converged = False
            print("No convergence has been reached in", maxiter, "iterations, stopping")
            break
        ite += 1
    scf.iterations, scf.residual = ite, diff # as reached, for the error
    if sparse_ed: # handed back dense, as the dense storage gives it
        scf.mf = {d: m.toarray() for (d, m) in scf.mf.items()}
    if bdg_fermi is not None: # the charge of the paired state, N-N0
        scf.charge_error = bdg_fermi.error
        scf.fermi_held = bdg_fermi.held # what held its offset, if any
        scf.shell = bdg_fermi.shell # its fill, fired, mu and correction

    # whether the loop held one filling or ran at a given chemical
    # potential, for the dressed responses (chitk.channelchi.holds_number);
    # with or without Nambu, and at T=0 too. A filling per site is neither
    scf.hamiltonian.holds_filling = None if array_filling else (mu is None)
    from .superscf import record_loop_state
    record_loop_state(scf.hamiltonian,scf.tol) # a condensate or not, a cut or not
    if mu is None and not array_filling and not has_eh and not use_ultracell \
            and T is not None and T > 0.:
        # the filling the loop held, read back by the readouts
        # (temperaturetk.occupations), before scf.dm. The ultracell and a
        # loop at T=0 keep the rounded count, so they hold no fraction
        scf.hamiltonian.filling = filling
        scf.hamiltonian.filling_nk = nk
    if use_sparse_dm and not use_kpm:
        # scf.dm is a public field (Vinteraction/SzSz/SxSx/SySy's SCF
        # objects always expose a fully dense one, via densitydensity.py's
        # own get_dm), but the sparse path above only ever populated the
        # (row,col) entries the SCF loop itself needed (see
        # _build_sparse_pairs/full_dm_accumulate_sparse) -- leaving the
        # rest silently at zero would corrupt any external use of scf.dm
        # beyond the mean field itself (custom correlators, occupation
        # diagnostics, symmetry checks). Recompute it fully dense exactly
        # once here, for the converged (or not-converged-but-returned)
        # Hamiltonian only -- not once per SCF iteration -- reusing the
        # same dense get_dm the has_eh=True path below already relies on,
        # so this is one extra diagonalization for the whole call, not a
        # per-iteration cost.
        #
        # Skipped for integration="kpm": diagonalizing here would defeat
        # the point of avoiding diagonalization in the first place (the
        # whole reason to pick KPM), so scf.dm stays only the sparse subset
        # the SCF loop needed -- see VJinteraction's docstring, and
        # Vinteraction_kpm/densitydensity_kpm.py's scf.dm, which has the
        # same limitation for the same reason.
        #
        # With collinear=True each spin is diagonalized alone here too,
        # and the entries between the two spins are exactly zero, where
        # the full diagonalization leaves a rounding of 1e-16.
        scf.dm = get_dm(scf.hamiltonian, v_dirs, nk=nk, T=T, integration="ed",
                collinear=collinear)
    _record_charge(scf, scf.hamiltonian, mu,
            filling_arr if array_filling else filling,
            lagged if use_kpm else None, T, nk,
            "kpm" if use_kpm else "ultracell" if use_ultracell else
            "paired" if bdg_fermi is not None else "exact")
    # the convergence contract, see scftk/convergence.py: the charge of
    # the returned density matrix is within tol of the requested one
    from .convergence import check_charge
    if bdg_fermi is not None:
        check_charge(scf, bdg_fermi.cause(maxerror), bdg_fermi.held_message())
    elif use_kpm and has_eh and mu is None: # the normal Fermi level
        check_charge(scf, "kpm_nambu")
    else: check_charge(scf)

    # total energy: sum of occupied energies minus half the expectation
    # value of the mean field the loop used, in the lab frame, which is
    # the sum of the rotated decouplings of every channel after the
    # constraints and the caller's callback_mf (get_dc_energy_mf, normal
    # and pairing parts)
    h = scf.hamiltonian
    if use_ultracell:
        # the occupied ultracell levels of the last density matrix, at T=0
        # as the ED energy
        etot = ultracell.band_energy(h)
        ultracell.release()
    elif sparse_kpm:
        # Tr(H rho) from the KPM density matrix on the hoppings, which also
        # takes a Nambu h
        etot = get_band_energy_kpm(h, nk=nk, scale=scale, npol=npol, ne=ne,
                cores=cores, T=0., kpm_prec=kpm_prec,
                radius=kpm_radius) # as the ED energy, T=0
    elif use_kpm:
        # the energy does not diagonalize H(k):
        # h is already shifted to its own fermi=0 (see f()'s use_kpm
        # branch), so this is Tr(H rho) of the KPM density matrix at zero
        # energy, from the trace moments, instead of
        # spectrum.total_energy, whose own nbands=None default forces a
        # dense diagonalization regardless of use_kpm -- see
        # get_total_energy_kpm's docstring
        etot = get_total_energy_kpm(h, fermi=0.0, nk=nk, scale=scale,
                npol=npol, ne=ne, cores=cores, kpm_prec=kpm_prec,
                radius=kpm_radius)
    elif collinear: # the occupied levels of each spin
        etot = _collinear_band_energy(h)
    else:
        from .densitydensity import loop_band_energy
        etot = loop_band_energy(h) # None for an embedded cell
    if bdg_fermi is not None:
        etot += bdg_fermi.shell.correction # see densitydensity.densitydensity
    if mu is None:
        if array_filling:
            # per-site generalization of the scalar correction below: h.fermi
            # is now the converged per-site lam array (see f()'s array-filling
            # branch), and h.intra.shape[0]*filling (= 2*n_sites*filling for a
            # uniform scalar) generalizes to 2*sum_i(lam_i*filling_i) -- the
            # "2" is orbitals/site (up+down), matching filling's own
            # fraction-of-2-orbital-capacity convention (see
            # densitymatrix.full_dm_accumulate_sparse_local_fermi's
            # docstring); reduces exactly to the scalar formula when lam and
            # filling are both uniform.
            etot += 2.0*np.sum(np.asarray(h.fermi)*filling_arr)
        else:
            # electron_dimension, not h.intra.shape[0] -- see the identical
            # comment in densitydensity.densitydensity
            from .densitydensity import electron_dimension
            etot += h.fermi*electron_dimension(h)*filling
    # the band energy before the double counting, read by spinon.py
    scf.band_energy = etot if etot is None else np.real(etot)
    # the double counting of the mean field the loop used. Before, it was
    # that of the full decoupling of every channel, recomputed without the
    # constraints, which put the energy at 2 E_c - <H> when h0 keeps what a
    # constraint removes (0.43 off for no_magnetism in a Zeeman field of
    # 0.5 on a 6-site chain, 0.16 for no_SC with a pairing of 0.3 in h0)
    from .densitydensity import get_dc_energy_mf
    if etot is not None:
        etot = np.real(etot + get_dc_energy_mf(scf.mf, scf.dm, has_eh=has_eh))
    scf.total_energy = etot
    if bdg_fermi is not None: # the shift of the chemical potential of a
        bdg_fermi.shell.move_fermi(h) # filled shell, after the energy
    if use_kpm and not sparse_kpm and mu is None and not array_filling \
            and not has_eh:
        # the dense KPM loop at a held filling: after the energy, which is
        # read on the expansion, h goes from the Fermi level of the KPM
        # count to the one that holds the charge on its own levels at T,
        # where the exact loop leaves it, so that its readouts hold the
        # charge of the loop. This is the one diagonalization of the route
        from .densitydensity_kpm import hold_charge_on_levels
        hold_charge_on_levels(h, filling, T=T)
        # the level at zero holds a fraction at any T, T=0 included, so the
        # readouts take the filling of the loop, as after Vinteraction_kpm
        h.filling, h.filling_nk = filling, nk
    elif sparse_kpm and lagged is not None and not array_filling \
            and not has_eh:
        # the sparse loop takes the same step without a full
        # diagonalization on a large k-mesh or cell, see
        # densitydensity_kpm.hold_charge_sparse
        from .densitydensity_kpm import hold_charge_sparse
        if hold_charge_sparse(h, filling, lagged, T=T, nk=nk):
            h.filling, h.filling_nk = filling, nk
    mfconstrains.record_loop_shift(h, mu) # after every shift of h, see obj2mf
    return scf
