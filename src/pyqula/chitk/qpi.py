# library to deal with the spectral properties of the hamiltonian
from .. import keywords
import numpy as np
from .. import filesystem as fs
from .. import parallel
from .. import filewrite
from ..convolution import selfconvolve
from ..interpolation import periodic_grid2mesh
from ..kpointstk.kmesh import nk_per_direction
from ..qpitk.tmatrix import tmatrix_qmesh
from .chiAB import frequencies_and_broadening


@keywords.renamed_keywords(info="verbose")
def get_qpi(h,reciprocal=True,nk=20,energies=None,
        output_folder="MULTIQPI",nsuper=2,integrate=False,
        mode = "response",verbose=None,
        nunfold = 1, # flag for unfolding
        delta=None,write=None,impurity=None,**kwargs):
    """Compute the QPI, with the method selected by mode (see QPI_MODES):
    "pm" the autocorrelation of the k-resolved DOS, "response" a nesting
    function of the clean bands, "tmatrix" the T-matrix of a single
    impurity (given by impurity, see qpitk.tmatrix.impurity_matrix) and
    "born" its first order in the impurity.

    Returns (q, energies, qpi): the q-points, (nq,3), the energies, and the
    QPI intensity, (nenergies,nq), the shape get_qpi_impurity returns.
    Unless write=False it also writes, in output_folder, the QPI and the
    k-resolved DOS at each energy and an index of those files, and the DOS
    per unit cell of h and unit of energy (weighted with the operator, if
    any) to DOS.OUT.

    The maps of a Nambu Hamiltonian are the ones of its electron part, what
    STM measures. "pm" takes operator="electron" when no operator is given
    and projects operator="unfold" on the electrons; any other operator is
    used as it is given. "response" has the energies alone, which do not
    tell the electrons from the holes, so it refuses such a Hamiltonian.

    The q-points are the multiples of 1/nk of nsuper x nsuper Brillouin
    zones centered at Gamma, see qpitk.tmatrix.tmatrix_qmesh. In "tmatrix"
    and "born", and in the other modes with reciprocal=False, they are the
    coefficients of the reciprocal lattice vectors, so each one joins two
    points of the k-mesh and the sum over the mesh is exact. In "pm" and
    "response" with reciprocal=True (the default) they are Cartesian, in
    units of 2*pi/a, with a the shorter of |a1| and |a2|, those of the
    primitive cell when the map is unfolded (kpointstk.mapping.get_k2K).
    This is the same mesh when a1 is along x, a2 along y and both have the
    same length; otherwise most of them fall between the points of the
    k-mesh, where the map is interpolated linearly from it. Their window is
    nsuper in these units along x and y, whatever the lattice vectors are

    energies: the energies of the maps, by default 80 from -4 to 4 times the
    largest hopping

    delta: the broadening, by default 0.1 times the largest hopping

    verbose: None (the default) prints what each mode always printed, the
    energy being done in mode="response"; True also prints the k-points
    of mode="pm"; False prints nothing"""
    write = filewrite.resolve(write,True) # the call, else the global switch
    if h.dimensionality!=2:
        raise ValueError("the QPI is only implemented for 2d Hamiltonians")
    mode = keywords.canonical(mode,QPI_MODES) # any case
    if mode not in QPI_MODES:
        raise ValueError("unknown QPI mode "+repr(mode)+"; the accepted "
                "ones are "+", ".join(repr(m) for m in get_qpi_modes()))
    energies,delta = frequencies_and_broadening(h,energies,delta,span=4.,ne=80)
    if QPI_MODES[mode] is not None: # single impurity, from the T-matrix
        if kwargs.get("operator") is not None or nunfold!=1:
            raise NotImplementedError("get_qpi(mode="+repr(mode)+") "
                    "computes the impurity directly in the primitive cell "
                    "and takes neither an operator nor nunfold (got "
                    "operator="+str(kwargs.get("operator"))+", nunfold="
                    +str(nunfold)+")")
        qs0 = tmatrix_qmesh(nk,nsuper) # on the k-mesh
        out = QPI_MODES[mode](h,qs0,energies,nk=nk,delta=delta,
                impurity=impurity)
        es = energies
        dosa = np.array([np.mean(o[1]) for o in out]) # clean DOS
        return _finish_qpi(out,qs0,es,dosa,integrate,write,output_folder)
    if impurity is not None:
        raise ValueError("get_qpi(mode="+repr(mode)+") does not take an "
                "impurity; use mode='tmatrix' or mode='born'")
    if mode=="response": # built from the bare eigenvalues alone
        # it takes no operator and does no unfolding, and both used to be
        # dropped without a word, returning the plain QPI of the supercell
        if kwargs.get("operator") is not None or nunfold!=1:
            raise NotImplementedError("get_qpi(mode='response') is built "
                    "from the eigenvalues alone and takes neither an "
                    "operator nor nunfold (got operator="
                    +str(kwargs.get("operator"))+", nunfold="+str(nunfold)
                    +"); use mode='pm' to weight or unfold the QPI")
        if h.has_eh:
            raise ValueError("get_qpi(mode='response') requires a "
                    "Hamiltonian without the Nambu degree of freedom: it is "
                    "built from the eigenvalues alone, which count the "
                    "holes as electrons; use mode='pm', which takes the "
                    "electron part")
    unfold = mode=="pm" and nunfold!=1 # unfold onto the primal zone
    # the maps below are read at the q-points in the coordinates of the
    # k-mesh, which are the primal cell's when unfolding, so they are
    # mapped with the primal geometry then (the same map for an n x n
    # supercell, a rotated one for the sqrt(3) x sqrt(3) cell)
    gq = check_nunfold(h,nunfold) if unfold else h.geometry
    if reciprocal: # Cartesian q, in the units of the other momentum maps
        fR = gq.get_k2K_generator()
    else:  fR = lambda x: x # get identity
    qs0 = tmatrix_qmesh(nk,nsuper) # on the k-mesh, centered at Gamma
    qs = np.array([fR(q) for q in qs0]) # convert
    if mode=="pm": # poor man mode, the autocorrelation of the k-DOS
        from ..fermisurface import fermi_surface_generator
        if h.has_eh: # the electron part, which is what STM measures
            kwargs["operator"] = _electron_operator(h,kwargs.get("operator"))
        # when unfolding, the mesh is [0,1)^2 in the reduced coordinates
        # of the primal cell, computed at its image M@k in the supercell,
        # so it is primal whatever the supercell matrix M
        es,ks,ds = fermi_surface_generator(h,reciprocal=False,verbose=bool(verbose),
                energies=energies,delta=delta,
                full_bz=True, # the whole first Brillouin zone
                primal_mesh=unfold,nsuper=1,nk=nk,**kwargs)
        kdos = ds.T.reshape([len(es)]+nk_per_direction(nk,2))
        kqpi = parallel.pcall(selfconvolve,kdos) # compute in parallel
    elif mode=="response": # nesting function of the bands
        from .epsilon import epsilonk
        kqpi,kdos = epsilonk(h,energies=energies,nk=nk,delta=delta,
                verbose=verbose is not False)
        es = energies # redefine the energies
    dosa = np.mean(kdos,axis=(1,2))/np.pi # DOS, kdos has no 1/pi
    # both maps are on the k-mesh, read them at the momenta
    out = [(periodic_grid2mesh(o,qs),periodic_grid2mesh(d,qs))
            for (o,d) in zip(kqpi,kdos)]
    return _finish_qpi(out,qs0,es,dosa,integrate,write,output_folder)


def _electron_operator(h,operator):
    """The operator of the autocorrelation for a Nambu Hamiltonian. The
    spectral weight, unfolded or not, is the one of the electrons, and an
    operator chosen by the caller stays as it is"""
    if operator is None: return "electron"
    if isinstance(operator,str) and operator=="unfold":
        return h.get_operator("unfold")@h.get_operator("electron")
    return operator


def _finish_qpi(out,qs0,es,dosa,integrate,write,output_folder):
    """Turn the list of (qpi,kdos) pairs of every energy into the arrays
    get_qpi returns, and write them"""
    kqpi = np.array([o[0] for o in out]).T # convert to array
    if integrate:
        # the mean over the energies up to each one, itself included
        kqpi = [np.mean(kqpi[:,0:i+1],axis=1) for i in range(len(es))]
        kqpi = [kp-np.min(kp) for kp in kqpi]
        kqpi = np.array(kqpi).T
    kdos = np.array([o[1] for o in out]).T # convert to array
    if write: write_qpi(output_folder,qs0,es,kqpi,kdos,dosa)
    return qs0,np.array(es),kqpi.T


def _qpi_tmatrix(h,qs,energies,**kwargs):
    from ..qpitk.tmatrix import get_qpi_tmatrix
    return get_qpi_tmatrix(h,qs,energies,born=False,**kwargs)


def _qpi_born(h,qs,energies,**kwargs):
    from ..qpitk.tmatrix import get_qpi_tmatrix
    return get_qpi_tmatrix(h,qs,energies,born=True,**kwargs)


# the QPI modes of get_qpi: a single-impurity mode maps to the function
# computing it, while "pm" and "response" (None) are computed in its body
QPI_MODES = {"pm": None, "response": None,
        "tmatrix": _qpi_tmatrix, "born": _qpi_born}


def get_qpi_modes():
    """Names of the QPI modes accepted by get_qpi"""
    return list(QPI_MODES)


def write_qpi(output_folder,qs0,es,kqpi,kdos,dosa):
    """Write the QPI and the k-resolved DOS of every energy to
    output_folder, which is emptied first, and the DOS to DOS.OUT"""
    fs.rmdir(output_folder) # remove folder
    fs.mkdir(output_folder) # create folder
    fo = open(output_folder+"/"+output_folder+".TXT","w")
    for i in range(len(es)): # loop over energies
        filename = output_folder+"_"+str(es[i])+"_.OUT" # name
        name = output_folder+"/"+filename
        np.savetxt(name,np.array([qs0[:,0],qs0[:,1],kqpi[:,i]]).T)
        np.savetxt(name+"_FS",np.array([qs0[:,0],qs0[:,1],kdos[:,i]]).T)
        fo.write(filename+"\n")
        name = output_folder+"/DOS.OUT"
    name = "DOS.OUT"
    np.savetxt(name,np.array([es,dosa]).T)
    fo.close()



def check_nunfold(h,nunfold):
    """Return the primal geometry the QPI is unfolded onto, after checking
    that nunfold is the size of the supercell. The supercell matrix itself
    is read from the geometry, so nunfold only has to agree with it, and it
    is read as get_supercell reads a size: the linear size, nunfold**2
    primal cells, so np.sqrt(3) for the sqrt(3) x sqrt(3) cell and n for
    an n x n one"""
    g0 = getattr(h.geometry,"primal_geometry",None)
    if g0 is None:
        raise ValueError("get_qpi unfolds (nunfold="+str(nunfold)+") only "
                "a supercell built with store_primal=True, which the "
                "unfolding operator needs as well")
    from ..unfolding import get_supercell_map
    M = get_supercell_map(h.geometry,g0)[0] # A_S = M@A_0
    ncells = abs(np.linalg.det(np.array(M,dtype=float)))
    if abs(nunfold**2-ncells)>1e-6*ncells:
        raise ValueError("nunfold="+str(nunfold)+" does not match this "
            "supercell, which holds "+str(int(round(ncells)))+" primal "
            "cells; nunfold is its linear size, the square root of that, "
            "as in get_supercell (np.sqrt(3) for the sqrt(3) x sqrt(3) "
            "cell)")
    return g0
